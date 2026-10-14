from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import grain.python as grain
import jax.numpy as jnp
import numpy as np
from absl import flags

from fedig.data.fl_datasource import (
    FLCohortDataSource,
    FLRoundDataSource,
    H100InMemoryFLSource,
    encode_image_record,
    make_image_decoder,
)
from fedig.data.loader import (
    FederatedBatch,
    H100PrefetchIterator,
    build_fl_dataloader,
    create_fl_dataloader,
    prefetch_to_device,
)
from fedig.data.partitioners import (
    ClientPartitioner,
    DirichletPartitioner,
    DomainPartitioner,
    IIDPartitioner,
    IndexListPartitioner,
    PrecomputedCSRPartitioner,
)

if not hasattr(grain, "sources"):
    grain.sources = type("sources", (), {"RandomAccessDataSource": grain.RandomAccessDataSource})
if not hasattr(grain, "samplers"):
    grain.samplers = type("samplers", (), {"IndexSampler": grain.IndexSampler})
if not hasattr(grain, "sharding"):
    grain.sharding = type("sharding", (), {"NoSharding": grain.NoSharding})
if not hasattr(grain, "transforms"):
    grain.transforms = type(
        "transforms",
        (),
        {"Transformation": grain.Transformation, "MapTransform": grain.MapTransform},
    )

# Ensure Grain absl flags are parsed in non-absl environments
if not flags.FLAGS.is_parsed():
    flags.FLAGS.mark_as_parsed()


class VectorizedNormalize(grain.MapTransform):
    """Operates on the full (C, [K,] B, H, W, C) array at once using SIMD/NumPy."""

    def __init__(
        self,
        key: str = "image",
        mean: np.ndarray | None = None,
        std: np.ndarray | None = None,
        scale_255: bool = True,
    ):
        self.key = key
        self.mean = np.asarray(mean, dtype=np.float32) if mean is not None else None
        self.std = np.asarray(std, dtype=np.float32) if std is not None else None
        self.scale_255 = scale_255

    def map(self, batch: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        for k in (self.key, "x", "image"):
            if k in batch:
                arr = batch[k].astype(np.float32)
                if self.scale_255 and arr.max() > 1.0:
                    arr = arr / 255.0
                if self.mean is not None:
                    arr = arr - self.mean
                if self.std is not None:
                    arr = arr / self.std
                batch[k] = arr
                break
        return batch


@dataclass
class DatasetSplit:
    """An in-memory dataset split (e.g. test or validation)."""

    x: Any  # Shape: (N, H, W, C) or (N, D)
    y: np.ndarray  # Shape: (N,)
    groups: np.ndarray | None = None  # Shape: (N,) optional group IDs
    source: Any = None  # Optional underlying DataSource if streaming/lazy

    def to_jax(self) -> tuple[Any, jnp.ndarray]:
        if hasattr(self.x, "to_jax"):
            return self.x.to_jax(), jnp.asarray(self.y)
        return jnp.asarray(self.x), jnp.asarray(self.y)


def _wrap_for_dataloader(op: Any) -> Any:
    """Ensure an operation is compatible with classic grain.DataLoader iterator protocol."""
    if isinstance(op, grain.Transformation):
        return op

    def _iter_transform(parent: Any) -> Any:
        for element in parent:
            if hasattr(element, "data") and hasattr(element, "metadata"):
                new_data = op(element.data)
                yield grain.Record(metadata=element.metadata, data=new_data)
            else:
                yield op(element)

    return _iter_transform


class ClientSliceDataSource(grain.sources.RandomAccessDataSource):
    """Grain RandomAccessDataSource for a single federated client's local dataset."""

    def __init__(self, x: np.ndarray, y: np.ndarray):
        self.x = np.asarray(x, dtype=np.float32)
        self.y = np.asarray(y, dtype=np.int32)

    def __len__(self) -> int:
        return len(self.x)

    def __getitem__(self, idx: int) -> dict[str, np.ndarray]:
        return {"x": self.x[idx], "y": self.y[idx]}

    def __repr__(self) -> str:
        return f"ClientSliceDataSource(num_samples={len(self.x)})"


class FederatedClientDataSource(grain.sources.RandomAccessDataSource):
    """Grain RandomAccessDataSource for synchronized multi-client federated batches.

    For each record index, generates a multi-client batch of shape:
        x: (num_clients, batch_size, ...)
        y: (num_clients, batch_size)
    ready for parallel vectorized execution across clients via JAX vmap.
    """

    def __init__(
        self,
        client_data: Sequence[tuple[np.ndarray, np.ndarray] | grain.sources.RandomAccessDataSource],
        batch_size: int = 64,
        seed: int = 42,
    ):
        self.num_clients = len(client_data)
        self.batch_size = batch_size
        self.seed = seed

        self.client_x: list[Any] = []
        self.client_y: list[Any] = []
        self.client_sizes: list[int] = []
        self.client_sources: list[grain.sources.RandomAccessDataSource] = []

        all_in_memory = True
        for item in client_data:
            if isinstance(item, tuple) and len(item) == 2:
                x_k, y_k = item
                arr_x = np.asarray(x_k, dtype=np.float32)
                arr_y = np.asarray(y_k, dtype=np.int32)
                self.client_x.append(arr_x)
                self.client_y.append(arr_y)
                self.client_sizes.append(len(arr_x))
                self.client_sources.append(ClientSliceDataSource(arr_x, arr_y))
            elif isinstance(item, grain.sources.RandomAccessDataSource) or hasattr(item, "__len__"):
                all_in_memory = False
                self.client_sources.append(item)
                self.client_sizes.append(len(item))
                if hasattr(item, "x") and hasattr(item, "y"):
                    self.client_x.append(item.x)
                    self.client_y.append(item.y)
                else:
                    self.client_x.append(None)
                    self.client_y.append(None)
            else:
                raise TypeError(f"Unsupported client data item: {type(item)}")

        if self.num_clients > 0 and any(s == 0 for s in self.client_sizes):
            empty_clients = [i for i, s in enumerate(self.client_sizes) if s == 0]
            raise ValueError(
                f"FederatedClientDataSource received client(s) with 0 samples (client indices: {empty_clients}). "
                "Ensure your dataset partition pipeline provides at least 1 sample per client."
            )

        self.is_uniform_length = len(set(self.client_sizes)) == 1
        if all_in_memory and self.is_uniform_length and self.num_clients > 0:
            self.stacked_x = np.stack(self.client_x, axis=0)  # (K, N, ...)
            self.stacked_y = np.stack(self.client_y, axis=0)  # (K, N)
        else:
            self.stacked_x = None
            self.stacked_y = None

        max_client_size = max(self.client_sizes) if self.client_sizes else 0
        self.epoch_batches = (
            max(1, (max_client_size + self.batch_size - 1) // self.batch_size) if max_client_size > 0 else 0
        )

    def __len__(self) -> int:
        if self.num_clients == 0:
            return 0
        # Virtual sequence length enabling Grain's repeat/sampler pipelines to stream continuously
        return 10_000_000

    def __getitem__(self, idx: int) -> dict[str, np.ndarray]:
        if self.num_clients == 0 or len(self) == 0:
            raise IndexError("Index out of bounds: FederatedClientDataSource has 0 clients.")

        if idx < 0:
            idx = idx + len(self)
        if idx < 0 or idx >= len(self):
            raise IndexError(f"Index {idx} out of range [0, {len(self)}) for FederatedClientDataSource.")

        seed = int((self.seed + idx) & 0x7FFFFFFF)
        rng = np.random.default_rng(seed)

        if self.is_uniform_length and self.stacked_x is not None and self.stacked_y is not None:
            N = self.stacked_x.shape[1]
            replace = N < self.batch_size
            indices = np.stack(
                [rng.choice(N, size=self.batch_size, replace=replace) for _ in range(self.num_clients)],
                axis=0,
            )
            row_idx = np.arange(self.num_clients)[:, None]
            batch_x = self.stacked_x[row_idx, indices]
            batch_y = self.stacked_y[row_idx, indices]
        else:
            bx_list = []
            by_list = []
            for k in range(self.num_clients):
                N_k = self.client_sizes[k]
                replace = N_k < self.batch_size
                sub_idx = rng.choice(N_k, size=self.batch_size, replace=replace)
                src = self.client_sources[k]
                if hasattr(src, "get_batch"):
                    bx, by = src.get_batch(sub_idx)
                elif hasattr(src, "x") and hasattr(src, "y") and src.x is not None and isinstance(src.x, np.ndarray):
                    bx = src.x[sub_idx]
                    by = src.y[sub_idx]
                else:
                    items = [src[i] for i in sub_idx]
                    bx = np.stack([item["x"] for item in items], axis=0)
                    by = np.stack([item["y"] for item in items], axis=0)
                bx_list.append(bx)
                by_list.append(by)
            batch_x = np.stack(bx_list, axis=0)
            batch_y = np.stack(by_list, axis=0)

        return {"x": batch_x, "y": batch_y}

    def __repr__(self) -> str:
        return f"FederatedClientDataSource(num_clients={self.num_clients}, batch_size={self.batch_size})"


class VectorizedClientDataLoader:
    """Vectorized data loader storing client datasets in memory and powered by Grain.

    Provides fast, reproducible, vectorized batch generation across all clients
    simultaneously for synchronized communication rounds using Grain underneath.
    Supports multithreading, multiple worker processes, and prefetching.
    """

    def __init__(
        self,
        client_data: list[tuple[np.ndarray, np.ndarray]],
        batch_size: int = 64,
        seed: int = 42,
        *,
        worker_count: int = 0,
        num_workers: int | None = None,
        num_threads: int = 0,
        prefetch_buffer_size: int = 2,
        worker_buffer_size: int | None = None,
        operations: Sequence[Any] | None = None,
        device_prefetch: bool = False,
        device: Any | None = None,
    ):
        """
        Args:
            client_data: List of (x_k, y_k) arrays for each client k.
            batch_size: Per-client batch size.
            seed: Initial random seed.
            worker_count: Number of multi-process workers for Grain (0 = in-process).
            num_workers: Alias for worker_count.
            num_threads: Number of background reader threads for Grain prefetching.
            prefetch_buffer_size: Buffer size for Grain prefetching.
            worker_buffer_size: Buffer size per worker process. Defaults to prefetch_buffer_size.
            operations: Optional sequence of Grain transformations to apply to batches.
            device_prefetch: If True, uses prefetch_to_device() to asynchronously stage batches into accelerator HBM.
            device: Target JAX device for prefetch (default: first GPU or default device).
        """
        self.num_clients = len(client_data)
        self.batch_size = batch_size
        self.seed = seed
        self.rng = np.random.default_rng(seed)

        self.worker_count = num_workers if num_workers is not None else worker_count
        self.num_threads = num_threads
        self.prefetch_buffer_size = prefetch_buffer_size
        self.worker_buffer_size = worker_buffer_size or prefetch_buffer_size
        self.operations = list(operations) if operations is not None else []
        self.device_prefetch = device_prefetch
        self.device = device

        # Create the underlying Grain DataSource
        self._grain_source = FederatedClientDataSource(
            client_data=client_data,
            batch_size=batch_size,
            seed=seed,
        )

        # Expose legacy attributes for full backward compatibility
        self.client_x = self._grain_source.client_x
        self.client_y = self._grain_source.client_y
        self.client_sizes = self._grain_source.client_sizes
        self.is_uniform_length = self._grain_source.is_uniform_length
        self.stacked_x = self._grain_source.stacked_x
        self.stacked_y = self._grain_source.stacked_y

        # Build Grain dataset pipeline
        self._build_grain_pipeline()

    def _build_grain_pipeline(self) -> None:
        """Construct the Grain MapDataset -> IterDataset pipeline with prefetching/workers."""
        if self.num_clients == 0:
            self._grain_dataset = None
            self._grain_iter_dataset = None
            self._grain_iterator = None
            return

        ds = grain.MapDataset.source(self._grain_source).repeat(None)

        for op in self.operations:
            if hasattr(ds, "apply") and isinstance(op, grain.Transformation):
                ds = ds.apply(op)
            else:
                ds = ds.map(op)

        self._grain_dataset = ds

        read_options = (
            grain.ReadOptions(
                num_threads=self.num_threads,
                prefetch_buffer_size=self.prefetch_buffer_size,
            )
            if self.num_threads > 0
            else None
        )

        iter_ds = ds.to_iter_dataset(read_options=read_options)

        if self.worker_count > 0:
            mp_opts = grain.MultiprocessingOptions(
                num_workers=self.worker_count,
                per_worker_buffer_size=self.worker_buffer_size,
            )
            iter_ds = iter_ds.mp_prefetch(options=mp_opts)

        self._grain_iter_dataset = iter_ds
        if self.device_prefetch:
            self._grain_iterator = prefetch_to_device(iter_ds, size=self.prefetch_buffer_size, device=self.device)
        else:
            self._grain_iterator = iter(iter_ds)

    @property
    def grain_source(self) -> FederatedClientDataSource:
        """Return the underlying Grain DataSource."""
        return self._grain_source

    @property
    def grain_dataset(self) -> grain.MapDataset | None:
        """Return the underlying Grain MapDataset."""
        return self._grain_dataset

    @property
    def grain_iter_dataset(self) -> grain.IterDataset | None:
        """Return the underlying Grain IterDataset."""
        return self._grain_iter_dataset

    @property
    def epoch_batches(self) -> int:
        """Return the logical number of batches in one federated epoch."""
        return self._grain_source.epoch_batches

    def get_client_source(self, client_id: int) -> grain.sources.RandomAccessDataSource:
        """Return a Grain RandomAccessDataSource for a single client."""
        if client_id < 0:
            client_id = client_id + self.num_clients
        if not (0 <= client_id < self.num_clients):
            raise IndexError(f"Client index {client_id} out of bounds (total clients: {self.num_clients})")
        return self._grain_source.client_sources[client_id]

    def get_client_dataset(
        self,
        client_id: int,
        shuffle: bool = True,
        repeat: bool = True,
        seed: int | None = None,
    ) -> grain.MapDataset:
        """Return a Grain MapDataset for a single client with optional shuffle and repeat."""
        src = self.get_client_source(client_id)
        ds = grain.MapDataset.source(src)
        if shuffle:
            s = self.seed + client_id if seed is None else seed
            ds = ds.shuffle(seed=s)
        if repeat:
            ds = ds.repeat(None)
        return ds

    def as_grain_dataloader(self, worker_count: int | None = None) -> grain.DataLoader:
        """Return a classic grain.DataLoader instance on the federated data source."""
        if self.num_clients == 0 or len(self._grain_source) == 0:
            raise ValueError("Cannot create Grain DataLoader for empty client dataset (num_clients == 0).")
        wc = self.worker_count if worker_count is None else worker_count
        sampler = grain.IndexSampler(
            num_records=len(self._grain_source),
            shuffle=False,
            seed=self.seed,
            shard_options=grain.NoSharding(),
            num_epochs=None,
        )
        grain_ops = [_wrap_for_dataloader(op) for op in self.operations]

        return grain.DataLoader(
            data_source=self._grain_source,
            sampler=sampler,
            operations=grain_ops,
            worker_count=wc,
            worker_buffer_size=self.worker_buffer_size,
        )

    def sample_batch(self) -> FederatedBatch:
        """Sample a batch of size `batch_size` from all clients simultaneously using Grain."""
        if self.num_clients == 0:
            trailing_shape = (
                self.client_x[0].shape[1:]
                if (self.client_x and self.client_x[0] is not None and hasattr(self.client_x[0], "shape"))
                else ()
            )
            return FederatedBatch(
                x=jnp.empty((0, self.batch_size, *trailing_shape), dtype=jnp.float32),
                y=jnp.empty((0, self.batch_size), dtype=jnp.int32),
            )

        if self._grain_iterator is None:
            self._build_grain_pipeline()

        item = next(self._grain_iterator)
        if isinstance(item, FederatedBatch):
            return item
        return FederatedBatch(
            x=jnp.asarray(item["x"]),
            y=jnp.asarray(item["y"]),
        )

    def __iter__(self) -> "VectorizedClientDataLoader":
        return self

    def __next__(self) -> FederatedBatch:
        if self.num_clients == 0:
            raise StopIteration
        return self.sample_batch()

    def close(self) -> None:
        """Cleanly close Grain iterators and release worker resources."""
        if hasattr(self, "_grain_iterator") and self._grain_iterator is not None:
            if hasattr(self._grain_iterator, "close"):
                try:
                    self._grain_iterator.close()
                except Exception:
                    pass
            self._grain_iterator = None

    def __enter__(self) -> "VectorizedClientDataLoader":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


def holdout_validation(
    client_data: list[Any],
    val_fraction: float = 0.2,
    seed: int = 42,
) -> tuple[list[Any], DatasetSplit]:
    """Hold out a fraction of every training client's data as a pooled validation split.

    The validation set is drawn only from training-domain data, so hyperparameter
    selection and early stopping never touch the test split.
    """
    rng = np.random.default_rng(seed + 12345)
    train_clients: list[Any] = []
    val_x: list[Any] = []
    val_y: list[Any] = []
    for item in client_data:
        if isinstance(item, tuple) and len(item) == 2:
            x_k, y_k = item
            n = len(x_k)
            n_val = int(round(n * val_fraction)) if n > 1 else 0
            n_val = min(max(n_val, 0), max(n - 1, 0))
            perm = rng.permutation(n)
            val_idx, tr_idx = perm[:n_val], perm[n_val:]
            train_clients.append((x_k[tr_idx], y_k[tr_idx]))
            val_x.append(x_k[val_idx])
            val_y.append(y_k[val_idx])
        elif hasattr(item, "subset") and hasattr(item, "labels"):
            n = len(item)
            n_val = int(round(n * val_fraction)) if n > 1 else 0
            n_val = min(max(n_val, 0), max(n - 1, 0))
            perm = rng.permutation(n)
            val_idx, tr_idx = perm[:n_val], perm[n_val:]
            train_clients.append(item.subset(tr_idx))
            if len(val_idx) > 0:
                val_x.append(item.subset(val_idx))
                val_y.append(item.labels[val_idx])

    if val_x and any(isinstance(v, np.ndarray) for v in val_x):
        return train_clients, DatasetSplit(x=np.concatenate(val_x, axis=0), y=np.concatenate(val_y, axis=0))
    elif val_x and hasattr(val_x[0], "concatenate"):
        combined = val_x[0].concatenate(val_x)
        return train_clients, DatasetSplit(
            x=combined.x,
            y=combined.labels,
            groups=getattr(combined, "slides", getattr(combined, "groups", None)),
            source=combined,
        )
    trailing = client_data[0][0].shape[1:] if (client_data and isinstance(client_data[0], tuple)) else ()
    return train_clients, DatasetSplit(x=np.zeros((0, *trailing), dtype=np.float32), y=np.zeros((0,), dtype=np.int32))


__all__ = [
    "ClientPartitioner",
    "ClientSliceDataSource",
    "DatasetSplit",
    "DirichletPartitioner",
    "DomainPartitioner",
    "FLCohortDataSource",
    "FLRoundDataSource",
    "FederatedBatch",
    "FederatedClientDataSource",
    "H100InMemoryFLSource",
    "H100PrefetchIterator",
    "IIDPartitioner",
    "IndexListPartitioner",
    "PrecomputedCSRPartitioner",
    "VectorizedClientDataLoader",
    "VectorizedNormalize",
    "build_fl_dataloader",
    "create_fl_dataloader",
    "encode_image_record",
    "holdout_validation",
    "make_image_decoder",
    "prefetch_to_device",
]
