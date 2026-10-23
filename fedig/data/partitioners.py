"""Memory-efficient client partitioners using compact 1D arrays and CSR index representation."""

from collections.abc import Sequence
from typing import Protocol, runtime_checkable

import numpy as np


@runtime_checkable
class ClientPartitioner(Protocol):
    """Protocol mapping a client_id in [0, num_clients) to its global dataset indices."""

    @property
    def num_clients(self) -> int: ...

    def get_client_indices(self, client_id: int) -> np.ndarray: ...

    def get_client_weights(self) -> np.ndarray:
        """Returns relative client sample weights (e.g. n_k / N) for weighted FedAvg."""
        ...


class IIDPartitioner:
    """Uniform random split across clients with CSR contiguous storage."""

    def __init__(self, total_samples: int, num_clients: int, seed: int = 42) -> None:
        if num_clients <= 0:
            raise ValueError(f"num_clients must be positive, got {num_clients}")
        if total_samples < num_clients:
            raise ValueError(f"total_samples ({total_samples}) must be >= num_clients ({num_clients})")

        self._num_clients = num_clients
        self._total_samples = total_samples
        rng = np.random.default_rng(seed)
        perm = rng.permutation(total_samples).astype(np.int64)

        splits = np.array_split(perm, num_clients)
        counts = [len(s) for s in splits]
        self._client_offsets = np.zeros(num_clients + 1, dtype=np.int64)
        self._client_offsets[1:] = np.cumsum(counts, dtype=np.int64)
        self._indices_flat = np.concatenate(splits, axis=0).astype(np.int64)

    @property
    def num_clients(self) -> int:
        return self._num_clients

    @property
    def indices_flat(self) -> np.ndarray:
        return self._indices_flat

    @property
    def client_offsets(self) -> np.ndarray:
        return self._client_offsets

    def get_client_indices(self, client_id: int) -> np.ndarray:
        if client_id < 0 or client_id >= self._num_clients:
            raise IndexError(f"client_id {client_id} out of range [0, {self._num_clients})")
        start = self._client_offsets[client_id]
        end = self._client_offsets[client_id + 1]
        return self._indices_flat[start:end]

    def get_client_weights(self) -> np.ndarray:
        counts = self._client_offsets[1:] - self._client_offsets[:-1]
        return (counts / max(1, self._total_samples)).astype(np.float32)

    def save_csr(self, npz_path: str) -> None:
        """Save CSR partition representation to .npz file for zero-copy memory mapping."""
        np.savez(npz_path, indices=self._indices_flat, offsets=self._client_offsets)


class DirichletPartitioner:
    """Non-IID label-skew partitioning via Dirichlet(alpha) distribution.

    Stores CSR-style contiguous 1D arrays (`indices_flat` and `client_offsets`)
    to minimize host RAM usage and eliminate Python list overhead across multiprocessing workers.
    """

    def __init__(
        self,
        labels: np.ndarray | Sequence[int],
        num_clients: int,
        alpha: float = 0.5,
        min_size: int = 10,
        seed: int = 42,
    ) -> None:
        if num_clients <= 0:
            raise ValueError(f"num_clients must be positive, got {num_clients}")

        self._num_clients = num_clients
        labels = np.asarray(labels)
        n_samples = len(labels)
        unique_classes = np.unique(labels)
        rng = np.random.default_rng(seed)

        effective_min_size = min(min_size, n_samples // num_clients)
        current_min_size = 0
        attempts = 0
        idx_batch: list[list[int]] = [[] for _ in range(num_clients)]

        while current_min_size < effective_min_size and attempts < 100:
            attempts += 1
            idx_batch = [[] for _ in range(num_clients)]
            for k in unique_classes:
                idx_k = np.where(labels == k)[0]
                rng.shuffle(idx_k)
                proportions = rng.dirichlet(np.repeat(alpha, num_clients))
                proportions = np.array(
                    [p * (len(idx_j) < (n_samples / num_clients)) for p, idx_j in zip(proportions, idx_batch)]
                )
                p_sum = proportions.sum()
                if p_sum > 0:
                    proportions = proportions / p_sum
                else:
                    proportions = np.ones(num_clients) / num_clients
                split_points = (np.cumsum(proportions) * len(idx_k)).astype(int)[:-1]
                for idx_j, idx in zip(idx_batch, np.split(idx_k, split_points)):
                    idx_j.extend(idx.tolist())
            current_min_size = min(len(idx_j) for idx_j in idx_batch) if idx_batch else 0

        if current_min_size == 0 or any(len(idx_j) == 0 for idx_j in idx_batch):
            splits = np.array_split(rng.permutation(n_samples), num_clients)
            idx_batch = [s.tolist() for s in splits]

        # Convert to CSR format: single flat array + client offsets
        counts = [len(idx_j) for idx_j in idx_batch]
        self._client_offsets = np.zeros(num_clients + 1, dtype=np.int64)
        self._client_offsets[1:] = np.cumsum(counts, dtype=np.int64)
        self._indices_flat = np.concatenate([np.asarray(idx_j, dtype=np.int64) for idx_j in idx_batch], axis=0)

    @property
    def num_clients(self) -> int:
        return self._num_clients

    @property
    def indices_flat(self) -> np.ndarray:
        return self._indices_flat

    @property
    def client_offsets(self) -> np.ndarray:
        return self._client_offsets

    def get_client_indices(self, client_id: int) -> np.ndarray:
        if client_id < 0 or client_id >= self._num_clients:
            raise IndexError(f"client_id {client_id} out of range [0, {self._num_clients})")
        start = self._client_offsets[client_id]
        end = self._client_offsets[client_id + 1]
        return self._indices_flat[start:end]

    def get_client_weights(self) -> np.ndarray:
        counts = self._client_offsets[1:] - self._client_offsets[:-1]
        total = max(1, len(self._indices_flat))
        return (counts / total).astype(np.float32)

    def save_csr(self, npz_path: str) -> None:
        """Save CSR partition representation to .npz file for zero-copy memory mapping."""
        np.savez(npz_path, indices=self._indices_flat, offsets=self._client_offsets)


class PrecomputedCSRPartitioner:
    """Zero-copy partitioner loading indices and offsets via mmap_mode='r'.

    Ensures multiple Grain multiprocessing workers share the exact same physical RAM pages.
    """

    def __init__(self, csr_npz_path: str) -> None:
        self.csr_npz_path = str(csr_npz_path)
        self._load()

    def _load(self) -> None:
        data = np.load(self.csr_npz_path, mmap_mode="r")
        if "indices" in data:
            self._indices_flat = data["indices"]
        elif "indices_flat" in data:
            self._indices_flat = data["indices_flat"]
        else:
            raise KeyError("CSR file must contain 'indices' or 'indices_flat'")

        if "offsets" in data:
            self._client_offsets = data["offsets"]
        elif "client_offsets" in data:
            self._client_offsets = data["client_offsets"]
        else:
            raise KeyError("CSR file must contain 'offsets' or 'client_offsets'")

        self._num_clients = len(self._client_offsets) - 1

    @property
    def num_clients(self) -> int:
        return self._num_clients

    @property
    def indices_flat(self) -> np.ndarray:
        return self._indices_flat

    @property
    def client_offsets(self) -> np.ndarray:
        return self._client_offsets

    def get_client_indices(self, client_id: int) -> np.ndarray:
        if client_id < 0 or client_id >= self._num_clients:
            raise IndexError(f"client_id {client_id} out of range [0, {self._num_clients})")
        start = self._client_offsets[client_id]
        end = self._client_offsets[client_id + 1]
        return self._indices_flat[start:end]

    def get_client_weights(self) -> np.ndarray:
        counts = self._client_offsets[1:] - self._client_offsets[:-1]
        total = max(1, len(self._indices_flat))
        return (counts / total).astype(np.float32)

    @classmethod
    def from_arrays(
        cls,
        indices_flat: np.ndarray,
        client_offsets: np.ndarray,
        npz_path: str,
    ) -> "PrecomputedCSRPartitioner":
        """Save provided arrays to disk and return an mmap-backed partitioner."""
        np.savez(npz_path, indices=indices_flat, offsets=client_offsets)
        return cls(npz_path)

    def __getstate__(self) -> dict[str, str]:
        return {"csr_npz_path": self.csr_npz_path}

    def __setstate__(self, state: dict[str, str]) -> None:
        self.csr_npz_path = state["csr_npz_path"]
        self._load()


class IndexListPartitioner:
    """Explicit partitioner backed by a sequence of per-client index arrays."""

    def __init__(self, partitions: Sequence[np.ndarray | Sequence[int]]) -> None:
        self._partitions = [np.asarray(p, dtype=np.int64) for p in partitions]
        self._num_clients = len(self._partitions)
        counts = np.array([len(p) for p in self._partitions], dtype=np.int64)
        total = max(1, counts.sum())
        self._weights = (counts / total).astype(np.float32)

    @property
    def num_clients(self) -> int:
        return self._num_clients

    def get_client_indices(self, client_id: int) -> np.ndarray:
        return self._partitions[client_id]

    def get_client_weights(self) -> np.ndarray:
        return self._weights


DomainPartitioner = IndexListPartitioner


def beta_skew_partition(
    groups: np.ndarray,
    n_groups: int,
    aligned_groups: Sequence[int],
    num_clients: int,
    alpha: float = 8.5,
    beta: float = 2.0,
    seed: int = 42,
    skew_mode: str = "unidirectional",
) -> list[list[int]]:
    """Split samples across clients so each client has its own spurious-correlation strength.

    Client ``k`` draws a strength ``delta_k`` (``skew_mode`` as in
    :func:`fedig.data.waterbirds.partition_waterbirds_indices`, of which this is the group-agnostic version). Each
    group is spread across clients with affinity ``delta_k`` for ``aligned_groups`` (label and spurious attribute
    agree) and ``1 - delta_k`` for the others, so high-delta clients see the correlation and low-delta clients see
    it weakened or reversed.
    """
    rng = np.random.default_rng(seed)
    client_indices: list[list[int]] = [[] for _ in range(num_clients)]

    if skew_mode == "bidirectional":
        half = num_clients // 2
        deltas = np.zeros(num_clients)
        deltas[:half] = rng.beta(alpha, beta, size=half)
        deltas[half:] = rng.beta(beta, alpha, size=num_clients - half)
    elif skew_mode in ("extreme", "u_shaped"):
        deltas = rng.beta(0.5, 0.5, size=num_clients)
    else:
        deltas = np.array([rng.beta(alpha, beta) for _ in range(num_clients)])

    aligned = set(int(g) for g in aligned_groups)
    for g in range(n_groups):
        g_indices = np.where(groups == g)[0]
        rng.shuffle(g_indices)
        affinities = deltas if g in aligned else (1.0 - deltas) + 1e-4
        counts = rng.multinomial(len(g_indices), affinities / (affinities.sum() + 1e-8))
        start = 0
        for k, count in enumerate(counts):
            client_indices[k].extend(g_indices[start : start + count].tolist())
            start += count
    return client_indices


def group_partition(groups: np.ndarray, n_groups: int) -> list[list[int]]:
    """One client per group (``skew_mode="groups"``): client mixtures then span exactly the Group DRO set."""
    return [np.where(groups == g)[0].tolist() for g in range(n_groups)]
