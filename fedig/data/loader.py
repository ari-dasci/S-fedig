"""High-performance Grain DataLoader with H100 asynchronous PCIe double buffering."""

import queue
import threading
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from typing import Any

import grain.python as grain
import jax
import jax.numpy as jnp
import numpy as np

from fedig.data.fl_datasource import FLCohortDataSource, FLRoundDataSource
from fedig.data.partitioners import ClientPartitioner


def get_default_accelerator_device() -> Any:
    """Return primary GPU device if available; otherwise fall back to primary JAX device."""
    try:
        gpus = jax.devices("gpu")
        if gpus:
            return gpus[0]
    except Exception:
        pass
    try:
        return jax.devices()[0]
    except Exception:
        return None


def wrap_for_grain_dataloader(op: Any) -> Any:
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


_wrap_for_dataloader = wrap_for_grain_dataloader


def build_fl_dataloader(
    cohort_source: grain.RandomAccessDataSource,
    worker_count: int = 8,
    worker_buffer_size: int = 2,
    operations: Sequence[Any] | None = None,
    read_options: grain.ReadOptions | None = None,
    enable_profiling: bool = False,
) -> grain.DataLoader:
    """Instantiate a Grain DataLoader yielding cohort rounds using POSIX SharedMemory IPC.

    Args:
        cohort_source: DataSource instance where 1 record == 1 full FL communication round.
        worker_count: Number of background multiprocessing worker processes (default 8).
        worker_buffer_size: Prefetch buffer size per worker in POSIX shared memory (default 2).
        operations: Optional Grain transformations to apply on cohort batches.
        read_options: Optional Grain ReadOptions.
        enable_profiling: Whether to enable Grain tracing/profiling hooks.

    Returns:
        Configured grain.DataLoader instance.
    """
    sampler = grain.IndexSampler(
        num_records=len(cohort_source),
        shuffle=False,
        shard_options=grain.NoSharding(),
        num_epochs=1,
    )

    ops = tuple(_wrap_for_dataloader(op) for op in operations) if operations is not None else ()
    dl = grain.DataLoader(
        data_source=cohort_source,
        sampler=sampler,
        operations=ops,
        worker_count=worker_count,
        worker_buffer_size=worker_buffer_size,
        read_options=read_options,
        enable_profiling=enable_profiling,
    )
    n_c = getattr(cohort_source, "clients_per_round", getattr(cohort_source, "num_clients", None))
    if n_c is not None:
        try:
            dl.num_clients = n_c  # type: ignore[attr-defined]
        except AttributeError:
            pass
    return dl


@dataclass
class FederatedBatch:
    """A synchronized multi-client batch ready for vectorized processing with JAX vmap."""

    x: jnp.ndarray  # Shape: (num_clients, batch_size, H, W, C) or (num_clients, batch_size, D)
    y: jnp.ndarray  # Shape: (num_clients, batch_size)
    client_ids: jnp.ndarray | None = None
    client_weights: jnp.ndarray | None = None
    round_idx: Any = None

    def __getitem__(self, key: str) -> Any:
        if hasattr(self, key):
            val = getattr(self, key)
            if val is not None:
                return val
        raise KeyError(key)

    def __contains__(self, key: str) -> bool:
        return hasattr(self, key) and getattr(self, key) is not None

    def get(self, key: str, default: Any = None) -> Any:
        if hasattr(self, key):
            val = getattr(self, key)
            if val is not None:
                return val
        return default


_SENTINEL = object()


class H100PrefetchIterator(Iterator[Any]):
    """Asynchronous H100 GPU double-buffer prefetcher.

    Uses a dedicated background worker thread to pull batches from Grain and
    execute asynchronous PCIe Gen5 Host-to-Device (H2D) memory transfers (jax.device_put)
    into GPU HBM3 while the H100 tensor cores execute the current round.
    """

    def __init__(
        self,
        dataloader: Iterable[Any],
        buffer_size: int = 2,
        device: Any | None = None,
        as_federated_batch: bool = False,
    ) -> None:
        self.dataloader = dataloader
        self.buffer_size = max(1, buffer_size)
        self.device = device if device is not None else get_default_accelerator_device()
        self.as_federated_batch = as_federated_batch
        self._iterator = iter(dataloader)
        self._queue: queue.Queue[Any] = queue.Queue(maxsize=self.buffer_size)
        self._exception: Exception | None = None
        self._stop_event = threading.Event()
        self._thread = threading.Thread(target=self._prefetch_loop, daemon=True)
        self._thread.start()

    def _prefetch_loop(self) -> None:
        try:
            for raw_batch in self._iterator:
                if self._stop_event.is_set():
                    break
                device_batch = self._transfer_to_device(raw_batch)
                self._queue.put(device_batch)
            self._queue.put(_SENTINEL)
        except Exception as exc:
            self._exception = exc
            self._queue.put(_SENTINEL)

    def _transfer_to_device(self, batch: Any) -> Any:
        if isinstance(batch, FederatedBatch):
            return FederatedBatch(
                x=jax.device_put(batch.x, device=self.device) if self.device is not None else batch.x,
                y=jax.device_put(batch.y, device=self.device) if self.device is not None else batch.y,
                client_ids=jax.device_put(batch.client_ids, device=self.device)
                if self.device is not None and batch.client_ids is not None
                else batch.client_ids,
                client_weights=jax.device_put(batch.client_weights, device=self.device)
                if self.device is not None and batch.client_weights is not None
                else batch.client_weights,
                round_idx=batch.round_idx,
            )

        def _put(x: Any) -> Any:
            if isinstance(x, (np.ndarray, jnp.ndarray)):
                if self.device is not None:
                    return jax.device_put(x, device=self.device)
                return jnp.asarray(x)
            return x

        res = jax.tree.map(_put, batch)
        if self.as_federated_batch and isinstance(res, dict) and "x" in res and "y" in res:
            return FederatedBatch(
                x=res["x"],
                y=res["y"],
                client_ids=res.get("client_ids"),
                client_weights=res.get("client_weights"),
                round_idx=res.get("round_idx"),
            )
        return res

    def __iter__(self) -> "H100PrefetchIterator":
        return self

    def __next__(self) -> Any:
        item = self._queue.get()
        if item is _SENTINEL:
            if self._exception is not None:
                raise self._exception
            raise StopIteration
        return item

    def close(self) -> None:
        self._stop_event.set()
        try:
            while not self._queue.empty():
                self._queue.get_nowait()
        except Exception:
            pass

    def __len__(self) -> int:
        if hasattr(self.dataloader, "__len__"):
            return len(self.dataloader)  # type: ignore
        raise TypeError(f"Underlying dataloader {type(self.dataloader)} has no __len__")

    @property
    def num_clients(self) -> int | None:
        return getattr(self.dataloader, "num_clients", None)


def get_device_memory_stats(device: Any | None = None) -> dict[str, float]:
    """Retrieve current and peak GPU memory statistics in megabytes (MB)."""
    dev = device if device is not None else get_default_accelerator_device()
    if dev is None or not hasattr(dev, "memory_stats"):
        return {"bytes_in_use_mb": 0.0, "peak_bytes_in_use_mb": 0.0}
    try:
        stats = dev.memory_stats()
        if not stats:
            return {"bytes_in_use_mb": 0.0, "peak_bytes_in_use_mb": 0.0}
        return {
            "bytes_in_use_mb": float(stats.get("bytes_in_use", 0)) / (1024 * 1024),
            "peak_bytes_in_use_mb": float(stats.get("peak_bytes_in_use", 0)) / (1024 * 1024),
            "bytes_reserved_mb": float(stats.get("bytes_reserved", 0)) / (1024 * 1024),
            "peak_bytes_reserved_mb": float(stats.get("peak_bytes_reserved", 0)) / (1024 * 1024),
        }
    except Exception:
        return {"bytes_in_use_mb": 0.0, "peak_bytes_in_use_mb": 0.0}


def prefetch_to_device(
    dataloader: Iterable[Any],
    size: int = 2,
    device: Any | None = None,
    as_federated_batch: bool = True,
) -> H100PrefetchIterator:
    """Asynchronously copies batches from Grain host workers into accelerator HBM."""
    return H100PrefetchIterator(
        dataloader=dataloader,
        buffer_size=size,
        device=device,
        as_federated_batch=as_federated_batch,
    )


def create_fl_dataloader(
    base_source: Any,
    partitioner: ClientPartitioner,
    clients_per_round: int,
    batch_size: int,
    num_rounds: int,
    local_steps: int = 1,
    num_workers: int = 4,
    read_threads: int = 8,
    worker_buffer_size: int = 2,
    seed: int = 42,
    operations: Sequence[Any] | None = None,
    device_prefetch: bool = True,
    device: Any | None = None,
) -> Any:
    """Create a high-throughput Grain DataLoader yielding synchronized FL rounds."""
    if isinstance(base_source, (str, list)) and all(
        isinstance(p, str) for p in (base_source if isinstance(base_source, list) else [base_source])
    ):
        # Out-of-core ArrayRecord path
        cohort_source = FLRoundDataSource(
            array_record_paths=base_source,
            partitioner=partitioner,
            decode_fn=lambda b: {"x": np.frombuffer(b, dtype=np.uint8)},
            clients_per_round=clients_per_round,
            local_steps=local_steps,
            batch_size=batch_size,
            num_rounds=num_rounds,
            seed=seed,
            reader_threads=read_threads,
        )
    else:
        cohort_source = FLCohortDataSource(
            base_source=base_source,
            partitioner=partitioner,
            clients_per_round=clients_per_round,
            batch_size=batch_size,
            num_rounds=num_rounds,
            local_steps=local_steps,
            seed=seed,
        )

    read_options = (
        grain.ReadOptions(
            num_threads=read_threads,
            prefetch_buffer_size=worker_buffer_size * 2,
        )
        if read_threads > 0
        else None
    )

    loader = build_fl_dataloader(
        cohort_source=cohort_source,
        worker_count=num_workers,
        worker_buffer_size=worker_buffer_size,
        operations=operations,
        read_options=read_options,
    )

    if device_prefetch:
        return H100PrefetchIterator(loader, buffer_size=worker_buffer_size, device=device)
    return loader


__all__ = [
    "FederatedBatch",
    "H100PrefetchIterator",
    "build_fl_dataloader",
    "create_fl_dataloader",
    "get_default_accelerator_device",
    "get_device_memory_stats",
    "prefetch_to_device",
    "wrap_for_grain_dataloader",
]
