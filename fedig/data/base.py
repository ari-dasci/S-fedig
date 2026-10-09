"""Vectorized data structures and federated batch samplers for JAX."""

from dataclasses import dataclass

import jax.numpy as jnp
import numpy as np


@dataclass
class FederatedBatch:
    """A synchronized multi-client batch ready for vectorized processing with JAX vmap."""

    x: jnp.ndarray  # Shape: (num_clients, batch_size, H, W, C)
    y: jnp.ndarray  # Shape: (num_clients, batch_size)


@dataclass
class DatasetSplit:
    """An in-memory dataset split (e.g. test or validation)."""

    x: np.ndarray  # Shape: (N, H, W, C) or (N, D)
    y: np.ndarray  # Shape: (N,)
    groups: np.ndarray | None = None  # Shape: (N,) optional group IDs

    def to_jax(self) -> tuple[jnp.ndarray, jnp.ndarray]:
        return jnp.asarray(self.x), jnp.asarray(self.y)


class VectorizedClientDataLoader:
    """Vectorized data loader storing client datasets in memory.

    Provides fast, reproducible, vectorized batch generation across all clients
    simultaneously for synchronized communication rounds.
    """

    def __init__(
        self,
        client_data: list[tuple[np.ndarray, np.ndarray]],
        batch_size: int = 64,
        seed: int = 42,
    ):
        """
        Args:
            client_data: List of (x_k, y_k) arrays for each client k.
            batch_size: Per-client batch size.
            seed: Initial random seed.
        """
        self.num_clients = len(client_data)
        self.batch_size = batch_size
        self.rng = np.random.default_rng(seed)

        self.client_x: list[np.ndarray] = []
        self.client_y: list[np.ndarray] = []
        self.client_sizes: list[int] = []

        for x_k, y_k in client_data:
            self.client_x.append(np.asarray(x_k, dtype=np.float32))
            self.client_y.append(np.asarray(y_k, dtype=np.int32))
            self.client_sizes.append(len(x_k))

        # Check if all clients have the same sample count (for fully vectorized array slicing)
        self.is_uniform_length = len(set(self.client_sizes)) == 1
        if self.is_uniform_length and self.num_clients > 0:
            self.stacked_x = np.stack(self.client_x, axis=0)  # (K, N, H, W, C)
            self.stacked_y = np.stack(self.client_y, axis=0)  # (K, N)
        else:
            self.stacked_x = None
            self.stacked_y = None

    def sample_batch(self) -> FederatedBatch:
        """Sample a batch of size `batch_size` from all clients simultaneously."""
        if self.num_clients == 0:
            trailing_shape = self.client_x[0].shape[1:] if self.client_x else ()
            return FederatedBatch(
                x=jnp.empty((0, self.batch_size, *trailing_shape), dtype=jnp.float32),
                y=jnp.empty((0, self.batch_size), dtype=jnp.int32),
            )

        if self.is_uniform_length and self.stacked_x is not None and self.stacked_y is not None:
            N = self.stacked_x.shape[1]
            replace = N < self.batch_size
            indices = np.stack(
                [self.rng.choice(N, size=self.batch_size, replace=replace) for _ in range(self.num_clients)],
                axis=0,
            )

            # Vectorized indexing
            row_idx = np.arange(self.num_clients)[:, None]
            batch_x = self.stacked_x[row_idx, indices]
            batch_y = self.stacked_y[row_idx, indices]
        else:
            # Irregular client sizes: sample per client then stack
            bx_list = []
            by_list = []
            for k in range(self.num_clients):
                N_k = self.client_sizes[k]
                replace = N_k < self.batch_size
                idx = self.rng.choice(N_k, size=self.batch_size, replace=replace)
                bx_list.append(self.client_x[k][idx])
                by_list.append(self.client_y[k][idx])
            batch_x = np.stack(bx_list, axis=0)
            batch_y = np.stack(by_list, axis=0)

        return FederatedBatch(x=jnp.asarray(batch_x), y=jnp.asarray(batch_y))


def holdout_validation(
    client_data: list[tuple[np.ndarray, np.ndarray]],
    val_fraction: float = 0.2,
    seed: int = 42,
) -> tuple[list[tuple[np.ndarray, np.ndarray]], DatasetSplit]:
    """Hold out a fraction of every training client's data as a pooled validation split.

    The validation set is drawn only from training-domain data, so hyperparameter
    selection and early stopping never touch the test split.
    """
    rng = np.random.default_rng(seed + 12345)
    train_clients: list[tuple[np.ndarray, np.ndarray]] = []
    val_x: list[np.ndarray] = []
    val_y: list[np.ndarray] = []
    for x_k, y_k in client_data:
        n = len(x_k)
        n_val = int(round(n * val_fraction)) if n > 1 else 0
        n_val = min(max(n_val, 0), max(n - 1, 0))
        perm = rng.permutation(n)
        val_idx, tr_idx = perm[:n_val], perm[n_val:]
        train_clients.append((x_k[tr_idx], y_k[tr_idx]))
        val_x.append(x_k[val_idx])
        val_y.append(y_k[val_idx])
    if val_x and sum(len(v) for v in val_x) > 0:
        return train_clients, DatasetSplit(x=np.concatenate(val_x, axis=0), y=np.concatenate(val_y, axis=0))
    trailing = client_data[0][0].shape[1:] if client_data else ()
    return train_clients, DatasetSplit(
        x=np.zeros((0, *trailing), dtype=np.float32), y=np.zeros((0,), dtype=np.int32)
    )
