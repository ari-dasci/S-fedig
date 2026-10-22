"""Grain DataLoader construction and asynchronous host-to-device prefetching."""

import queue
import threading
from collections.abc import Iterable, Iterator, Sequence
from typing import Any

import grain.python as grain
import jax
import numpy as np


def get_default_accelerator_device() -> Any:
    """Return the primary GPU device if available; otherwise the primary JAX device."""
    try:
        return jax.devices("gpu")[0]
    except RuntimeError:
        return jax.devices()[0]


def build_fl_dataloader(
    cohort_source: grain.RandomAccessDataSource,
    worker_count: int = 8,
    worker_buffer_size: int = 2,
    read_options: grain.ReadOptions | None = None,
) -> grain.DataLoader:
    """Grain DataLoader over a source where 1 record == 1 full FL round (POSIX shared-memory IPC)."""
    sampler = grain.IndexSampler(
        num_records=len(cohort_source),
        shuffle=False,
        shard_options=grain.NoSharding(),
        num_epochs=1,
    )
    return grain.DataLoader(
        data_source=cohort_source,
        sampler=sampler,
        worker_count=worker_count,
        worker_buffer_size=worker_buffer_size,
        read_options=read_options,
    )


_SENTINEL = object()


class H100PrefetchIterator(Iterator[dict[str, jax.Array]]):
    """Background-thread prefetcher that stages fused round blocks in device memory.

    Pulls host batches ``{"x": (C, B, ...), "y": (C, B)}`` from the loader, stacks ``rounds_per_step``
    of them into ``(rounds_per_step, C, B, ...)`` in their storage dtype (uint8 images stay uint8 to
    minimize PCIe traffic) and issues one ``jax.device_put`` per block while the accelerator executes
    the previous block. Incomplete trailing blocks are dropped.
    """

    def __init__(
        self,
        dataloader: Iterable[Any],
        buffer_size: int = 2,
        device: Any | None = None,
        rounds_per_step: int = 1,
        keys: Sequence[str] = ("x", "y"),
    ) -> None:
        self.dataloader = dataloader
        self.device = device if device is not None else get_default_accelerator_device()
        self.rounds_per_step = max(1, rounds_per_step)
        self.keys = tuple(keys)
        self._iterator = iter(dataloader)
        self._queue: queue.Queue[Any] = queue.Queue(maxsize=max(1, buffer_size))
        self._exception: BaseException | None = None
        self._stop_event = threading.Event()
        self._thread = threading.Thread(target=self._prefetch_loop, daemon=True)
        self._thread.start()

    def _put(self, item: Any) -> bool:
        while not self._stop_event.is_set():
            try:
                self._queue.put(item, timeout=0.1)
                return True
            except queue.Full:
                continue
        return False

    def _stack(self, block: list[Any]) -> dict[str, jax.Array]:
        out = {}
        for k in self.keys:
            arrs = [np.asarray(b[k]) for b in block]
            host = arrs[0][None] if len(arrs) == 1 else np.stack(arrs)
            out[k] = jax.device_put(host, self.device)
        return out

    def _prefetch_loop(self) -> None:
        try:
            block: list[Any] = []
            for raw in self._iterator:
                if self._stop_event.is_set():
                    return
                block.append(raw)
                if len(block) == self.rounds_per_step:
                    if not self._put(self._stack(block)):
                        return
                    block = []
        except BaseException as exc:  # surfaced to the consumer in __next__
            self._exception = exc
        self._put(_SENTINEL)

    def __iter__(self) -> "H100PrefetchIterator":
        return self

    def __next__(self) -> dict[str, jax.Array]:
        item = self._queue.get()
        if item is _SENTINEL:
            if self._exception is not None:
                raise self._exception
            raise StopIteration
        return item

    def close(self) -> None:
        self._stop_event.set()
        while True:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break
        self._thread.join(timeout=5.0)

    @property
    def num_clients(self) -> int | None:
        return getattr(self.dataloader, "num_clients", None)


def get_device_memory_stats(device: Any | None = None) -> dict[str, float]:
    """Current and peak accelerator memory statistics in MB (zeros when unavailable, e.g. on CPU)."""
    dev = device if device is not None else get_default_accelerator_device()
    stats = dev.memory_stats() if hasattr(dev, "memory_stats") else None
    if not stats:
        return {"bytes_in_use_mb": 0.0, "peak_bytes_in_use_mb": 0.0}
    mb = 1024 * 1024
    return {
        "bytes_in_use_mb": stats.get("bytes_in_use", 0) / mb,
        "peak_bytes_in_use_mb": stats.get("peak_bytes_in_use", 0) / mb,
        "bytes_reserved_mb": stats.get("bytes_reserved", 0) / mb,
        "peak_bytes_reserved_mb": stats.get("peak_bytes_reserved", 0) / mb,
    }


__all__ = [
    "H100PrefetchIterator",
    "build_fl_dataloader",
    "get_default_accelerator_device",
    "get_device_memory_stats",
]
