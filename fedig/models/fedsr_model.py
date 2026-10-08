"""FedSR Probabilistic Representation Model in Flax NNX."""

import jax
import jax.numpy as jnp
from flax import nnx


class FedSRModel(nnx.Module):
    """Backbone + Latent Gaussian Heads (mu, log_var) + Linear Classifier.

    Architecture:
        x -> backbone -> embedding (emb_dim)
        embedding -> mu_layer (z_dim)
        embedding -> log_var_layer (z_dim)
        z = mu + exp(0.5 * log_var) * eps
        z -> classifier -> logits (num_classes)
    """

    def __init__(
        self,
        backbone: nnx.Module,
        emb_dim: int,
        z_dim: int = 128,
        num_classes: int = 2,
        *,
        rngs: nnx.Rngs,
    ):
        self.backbone = backbone
        self.emb_dim = emb_dim
        self.z_dim = z_dim
        self.num_classes = num_classes

        self.mu_layer = nnx.Linear(emb_dim, z_dim, rngs=rngs)
        self.log_var_layer = nnx.Linear(emb_dim, z_dim, rngs=rngs)
        self.classifier = nnx.Linear(z_dim, num_classes, rngs=rngs)

    def __call__(
        self,
        x: jnp.ndarray,
        rng: jax.Array | None = None,
        return_embedding: bool = False,
    ) -> jnp.ndarray | tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
        emb = self.backbone(x)
        mu = self.mu_layer(emb)
        log_var = self.log_var_layer(emb)

        if rng is not None:
            eps = jax.random.normal(rng, shape=mu.shape, dtype=mu.dtype)
            std = jnp.exp(0.5 * log_var)
            z = mu + std * eps
        else:
            z = mu

        logits = self.classifier(z)
        if return_embedding:
            return logits, mu, log_var, z
        return logits
