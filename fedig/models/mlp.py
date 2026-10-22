"""Nonlinear MLP Backbone in Flax NNX for pre-extracted representations."""

import jax.numpy as jnp
from flax import nnx


class MLPBackbone(nnx.Module):
    """Nonlinear MLP feature projector for pre-extracted embeddings.

    Projects high-dimensional embeddings (e.g. 2048-dim ResNet-50) down to hidden_dim
    with LayerNorm and ReLU.
    """

    def __init__(
        self,
        in_features: int = 2048,
        hidden_dim: int = 512,
        *,
        dtype: jnp.dtype = jnp.float32,
        param_dtype: jnp.dtype = jnp.float32,
        rngs: nnx.Rngs,
    ):
        self.in_features = in_features
        self.hidden_dim = hidden_dim
        self.emb_dim = hidden_dim
        self.fc1 = nnx.Linear(in_features, hidden_dim, dtype=dtype, param_dtype=param_dtype, rngs=rngs)
        self.norm = nnx.LayerNorm(hidden_dim, dtype=dtype, param_dtype=param_dtype, rngs=rngs)

    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        # Expected input shape: (..., in_features)
        h = self.fc1(x)
        h = self.norm(h)
        return nnx.relu(h)
