"""In-memory federated data sources, evaluation splits and validation holdout."""

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import Any

import grain.python as grain
import numpy as np
from absl import flags

from fedig.data.partitioners import (
    ClientPartitioner,
    DirichletPartitioner,
    DomainPartitioner,
    IIDPartitioner,
    IndexListPartitioner,
    PrecomputedCSRPartitioner,
)

# Grain reads absl flags; mark them parsed when running outside an absl.app entry point.
if not flags.FLAGS.is_parsed():
    flags.FLAGS.mark_as_parsed()


@dataclass
class DatasetSplit:
    """An evaluation split. ``x`` is an array (uint8 images or float features) or a lazy sliceable array."""

    x: Any  # Shape: (N, H, W, C) or (N, D)
    y: np.ndarray  # Shape: (N,)
    groups: np.ndarray | None = None  # Shape: (N,) optional group IDs
    source: Any = None  # Optional underlying DataSource if streaming/lazy


class FederatedClientDataSource(grain.RandomAccessDataSource):
    """Grain source where record ``i`` is one synchronized round: ``x (C, B, ...)``, ``y (C, B)``.

    Client data keeps its storage dtype (uint8 images stay uint8 until the on-device preprocessing).
    Each client is either an in-memory ``(x, y)`` tuple or a source exposing ``get_batch(indices)``.
    """

    def __init__(self, client_data: Sequence[Any], batch_size: int = 64, seed: int = 42):
        self.num_clients = len(client_data)
        self.batch_size = batch_size
        self.seed = seed
        self.client_sources: list[Any] = []
        self.client_sizes: list[int] = []
        for item in client_data:
            if isinstance(item, tuple) and len(item) == 2:
                x_k, y_k = np.asarray(item[0]), np.asarray(item[1], dtype=np.int32)
                self.client_sources.append((x_k, y_k))
                self.client_sizes.append(len(x_k))
            elif hasattr(item, "get_batch"):
                self.client_sources.append(item)
                self.client_sizes.append(len(item))
            else:
                raise TypeError(f"Unsupported client data item: {type(item)}")
        empty = [i for i, s in enumerate(self.client_sizes) if s == 0]
        if empty:
            raise ValueError(f"FederatedClientDataSource received client(s) with 0 samples: {empty}.")

    def __len__(self) -> int:
        # Virtual sequence length so Grain can stream rounds continuously.
        return 10_000_000 if self.num_clients else 0

    def __getitem__(self, idx: int) -> dict[str, np.ndarray]:
        rng = np.random.default_rng(int((self.seed + idx) & 0x7FFFFFFF))
        bx, by = [], []
        for src, n_k in zip(self.client_sources, self.client_sizes):
            sub_idx = rng.choice(n_k, size=self.batch_size, replace=n_k < self.batch_size)
            if isinstance(src, tuple):
                bx.append(src[0][sub_idx])
                by.append(src[1][sub_idx])
            else:
                x_k, y_k = src.get_batch(sub_idx)
                bx.append(x_k)
                by.append(y_k)
        return {"x": np.stack(bx), "y": np.stack(by).astype(np.int32)}

    def __repr__(self) -> str:
        return f"FederatedClientDataSource(num_clients={self.num_clients}, batch_size={self.batch_size})"


class VectorizedClientDataLoader:
    """Infinite iterator of synchronized client rounds (numpy dicts) built on a Grain pipeline."""

    def __init__(
        self,
        client_data: Sequence[Any],
        batch_size: int = 64,
        seed: int = 42,
        *,
        worker_count: int = 0,
        num_threads: int = 0,
        prefetch_buffer_size: int = 2,
    ):
        self.source = FederatedClientDataSource(client_data, batch_size=batch_size, seed=seed)
        self.num_clients = self.source.num_clients
        self.batch_size = batch_size
        ds = grain.MapDataset.source(self.source)
        read_options = (
            grain.ReadOptions(num_threads=num_threads, prefetch_buffer_size=prefetch_buffer_size)
            if num_threads > 0
            else None
        )
        iter_ds = ds.to_iter_dataset(read_options=read_options)
        if worker_count > 0:
            iter_ds = iter_ds.mp_prefetch(
                grain.MultiprocessingOptions(num_workers=worker_count, per_worker_buffer_size=prefetch_buffer_size)
            )
        self._iter_ds = iter_ds

    def __iter__(self) -> Iterator[dict[str, np.ndarray]]:
        return iter(self._iter_ds)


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
        n = len(item[0]) if isinstance(item, tuple) else len(item)
        n_val = min(max(int(round(n * val_fraction)) if n > 1 else 0, 0), max(n - 1, 0))
        perm = rng.permutation(n)
        val_idx, tr_idx = perm[:n_val], perm[n_val:]
        if isinstance(item, tuple):
            x_k, y_k = item
            train_clients.append((x_k[tr_idx], y_k[tr_idx]))
            val_x.append(x_k[val_idx])
            val_y.append(y_k[val_idx])
        elif hasattr(item, "subset") and hasattr(item, "labels"):
            train_clients.append(item.subset(tr_idx))
            if len(val_idx) > 0:
                val_x.append(item.subset(val_idx))
                val_y.append(item.labels[val_idx])

    if val_x and isinstance(val_x[0], np.ndarray):
        return train_clients, DatasetSplit(x=np.concatenate(val_x, axis=0), y=np.concatenate(val_y, axis=0))
    if val_x and hasattr(val_x[0], "concatenate"):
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
    "DatasetSplit",
    "DirichletPartitioner",
    "DomainPartitioner",
    "FederatedClientDataSource",
    "IIDPartitioner",
    "IndexListPartitioner",
    "PrecomputedCSRPartitioner",
    "VectorizedClientDataLoader",
    "holdout_validation",
]
