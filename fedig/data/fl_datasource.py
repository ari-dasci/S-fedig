"""Out-of-core federated round data source for Grain and the ArrayRecord image record codec."""

import concurrent.futures
import threading
from collections.abc import Callable, Sequence
from typing import Any

import grain.python as grain
import numpy as np

from fedig.data.partitioners import ClientPartitioner


def encode_image_record(image: np.ndarray, label: int | np.integer) -> bytes:
    """Fast zero-copy serialization for image (uint8) + label (int32)."""
    img_bytes = np.ascontiguousarray(image, dtype=np.uint8).tobytes()
    lbl_val = int(label)
    return lbl_val.to_bytes(4, byteorder="little", signed=True) + img_bytes


def make_image_decoder(
    shape: tuple[int, ...] = (32, 32, 3),
    dtype: np.dtype | type = np.uint8,
) -> Callable[[bytes], dict[str, np.ndarray]]:
    """Create a high-speed zero-copy decoder for image + label records."""

    def decode_fn(b: bytes) -> dict[str, np.ndarray]:
        label = int.from_bytes(b[:4], byteorder="little", signed=True)
        img = np.frombuffer(b[4:], dtype=dtype).reshape(shape)
        return {"x": img, "y": np.int32(label)}

    return decode_fn


class FLRoundDataSource(grain.RandomAccessDataSource):
    """Treats each federated communication round as a single element.

    Assembles cohort tensors of shape `(C, K, B, *features)` (or `(C, B, *features)`)
    in background Grain worker processes with:
      1. Deterministic cohort & sample indexing per round index.
      2. Monotonic index sorting & deduplication (`np.unique(..., return_inverse=True)`).
      3. Threaded C++ batch reads to maximize NVMe read-ahead coalescing without GIL contention.
      4. Single decode per unique record + vectorized inverse gathering.
    """

    def __init__(
        self,
        array_record_paths: str | Sequence[str],
        partitioner: ClientPartitioner,
        decode_fn: Callable[[bytes], dict[str, np.ndarray]],
        clients_per_round: int,
        local_steps: int,
        batch_size: int,
        num_rounds: int,
        seed: int = 0,
        squeeze_steps: bool = False,
        reader_threads: int = 16,
        label_map: np.ndarray | None = None,
    ) -> None:
        self.array_record_paths = (
            [array_record_paths] if isinstance(array_record_paths, str) else list(array_record_paths)
        )
        self.partitioner = partitioner
        self.decode_fn = decode_fn
        self.clients_per_round = clients_per_round
        self.local_steps = local_steps
        self.batch_size = batch_size
        self.num_rounds = num_rounds
        self.seed = seed
        self.squeeze_steps = squeeze_steps and (local_steps == 1)
        self.reader_threads = max(1, reader_threads)
        # Per-record labels replacing the stored ones (e.g. fixed label noise), indexed by global record id.
        self.label_map = label_map

        self._source: grain.ArrayRecordDataSource | None = None
        self._executor: concurrent.futures.ThreadPoolExecutor | None = None
        self._lock = threading.Lock()

    def __len__(self) -> int:
        return self.num_rounds

    def _init_worker_state(self) -> None:
        """Lazily initialize ArrayRecord reader and ThreadPoolExecutor inside worker process."""
        if self._source is None:
            with self._lock:
                if self._source is None:
                    paths = self.array_record_paths[0] if len(self.array_record_paths) == 1 else self.array_record_paths
                    self._source = grain.ArrayRecordDataSource(paths)
                    self._executor = concurrent.futures.ThreadPoolExecutor(max_workers=self.reader_threads)

    def __getitem__(self, round_idx: int) -> dict[str, Any]:
        self._init_worker_state()
        assert self._source is not None
        assert self._executor is not None

        # 1. Deterministic RNG for this round
        rng = np.random.default_rng([self.seed, round_idx])

        # 2. Sample cohort of C clients without replacement
        num_avail_clients = self.partitioner.num_clients
        replace_cohort = self.clients_per_round > num_avail_clients
        cohort_ids = rng.choice(
            num_avail_clients,
            size=self.clients_per_round,
            replace=replace_cohort,
        ).astype(np.int32)

        # 3. Sample K * B global indices for each selected client
        samples_per_client = self.local_steps * self.batch_size
        total_samples = self.clients_per_round * samples_per_client
        flat_indices = np.empty(total_samples, dtype=np.int64)

        for i, cid in enumerate(cohort_ids):
            c_pool = self.partitioner.get_client_indices(int(cid))
            replace_samples = len(c_pool) < samples_per_client
            chosen = rng.choice(c_pool, size=samples_per_client, replace=replace_samples)
            flat_indices[i * samples_per_client : (i + 1) * samples_per_client] = chosen

        # 4. Monotonic sorting & deduplication for NVMe coalescing
        unique_sorted_indices, inverse_map = np.unique(flat_indices, return_inverse=True)

        # 5. Fetch raw bytes in parallel via C++ ArrayRecord thread pool
        raw_bytes_list: list[bytes]
        try:
            raw_bytes_list = self._source[unique_sorted_indices.tolist()]  # type: ignore
        except (TypeError, AttributeError, IndexError):
            src = self._source
            raw_bytes_list = list(self._executor.map(src.__getitem__, unique_sorted_indices))

        # 6. Decode only the unique records
        if len(raw_bytes_list) > 64:
            decoded_unique = list(self._executor.map(self.decode_fn, raw_bytes_list))
        else:
            decoded_unique = [self.decode_fn(b) for b in raw_bytes_list]

        # 7. Stack unique records and reconstruct full cohort layout via inverse mapping
        target_shape_prefix = (
            (self.clients_per_round, self.batch_size)
            if self.squeeze_steps
            else (self.clients_per_round, self.local_steps, self.batch_size)
        )

        batch: dict[str, Any] = {}
        if decoded_unique:
            feature_keys = decoded_unique[0].keys()
            for k in feature_keys:
                unique_arr = np.stack([d[k] for d in decoded_unique], axis=0)
                reconstructed = unique_arr[inverse_map]
                feat_dims = unique_arr.shape[1:]
                batch[k] = np.ascontiguousarray(reconstructed.reshape(*target_shape_prefix, *feat_dims))
        if self.label_map is not None:
            batch["y"] = self.label_map[flat_indices].astype(np.int32).reshape(target_shape_prefix)

        # 8. Compute client weights for cohort
        all_weights = self.partitioner.get_client_weights()
        cohort_weights = all_weights[cohort_ids].astype(np.float32)
        sum_w = cohort_weights.sum()
        if sum_w > 0:
            cohort_weights = cohort_weights / sum_w

        batch["client_ids"] = cohort_ids
        batch["client_weights"] = cohort_weights
        batch["round_idx"] = np.int32(round_idx)

        return batch

    def __getstate__(self) -> dict[str, Any]:
        """Strip C++ handles and executor when pickling to Grain multiprocessing workers."""
        state = self.__dict__.copy()
        state["_source"] = None
        state["_executor"] = None
        state["_lock"] = None
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        self._source = None
        self._executor = None
        self._lock = threading.Lock()
