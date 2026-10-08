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

    x: np.ndarray  # Shape: (N, H, W, C)
    y: np.ndarray  # Shape: (N,)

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
