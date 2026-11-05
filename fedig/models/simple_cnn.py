"""Lightweight Convolutional Backbone and Standard Classifier in Flax NNX."""

import jax.numpy as jnp
from flax import nnx


class SimpleCNNBackbone(nnx.Module):
    """4-layer ConvNet backbone for fast CPU verification and lightweight runs."""

    def __init__(
        self,
        in_channels: int = 3,
        hidden_dim: int = 32,
        emb_dim: int = 64,
        *,
        dtype: jnp.dtype = jnp.float32,
        param_dtype: jnp.dtype = jnp.float32,
        rngs: nnx.Rngs,
    ):
        self.emb_dim = emb_dim
        self.conv1 = nnx.Conv(
            in_channels, hidden_dim, (3, 3), padding=1, dtype=dtype, param_dtype=param_dtype, rngs=rngs
        )
        self.conv2 = nnx.Conv(
            hidden_dim, hidden_dim, (3, 3), strides=(2, 2), padding=1, dtype=dtype, param_dtype=param_dtype, rngs=rngs
        )
        self.conv3 = nnx.Conv(
            hidden_dim, emb_dim, (3, 3), strides=(2, 2), padding=1, dtype=dtype, param_dtype=param_dtype, rngs=rngs
        )
        self.fc = nnx.Linear(emb_dim, emb_dim, dtype=dtype, param_dtype=param_dtype, rngs=rngs)

    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        # Expected input shape: (B, H, W, C)
        h = nnx.relu(self.conv1(x))
        h = nnx.relu(self.conv2(h))
        h = nnx.relu(self.conv3(h))
        # Global average pooling over spatial dimensions
        h = jnp.mean(h, axis=(1, 2))
        return nnx.relu(self.fc(h))


class FlatCNNBackbone(nnx.Module):
    """The SimpleCNNBackbone convolutions, flattened instead of global-average-pooled.

    Keeping the spatial layout lets it learn digit shape far faster than pooling local 9x9 patches, which is what
    an invariant predictor needs on Colored MNIST.
    """

    def __init__(
        self,
        in_channels: int = 3,
        hidden_dim: int = 32,
        emb_dim: int = 64,
        image_size: int = 28,
        *,
        dtype: jnp.dtype = jnp.float32,
        param_dtype: jnp.dtype = jnp.float32,
        rngs: nnx.Rngs,
    ):
        self.emb_dim = emb_dim
        self.conv1 = nnx.Conv(
            in_channels, hidden_dim, (3, 3), padding=1, dtype=dtype, param_dtype=param_dtype, rngs=rngs
        )
        self.conv2 = nnx.Conv(
            hidden_dim, hidden_dim, (3, 3), strides=(2, 2), padding=1, dtype=dtype, param_dtype=param_dtype, rngs=rngs
        )
        self.conv3 = nnx.Conv(
            hidden_dim, emb_dim, (3, 3), strides=(2, 2), padding=1, dtype=dtype, param_dtype=param_dtype, rngs=rngs
        )
        side = -(-image_size // 4)  # two stride-2 convolutions with padding 1 round up
        self.fc = nnx.Linear(side * side * emb_dim, emb_dim, dtype=dtype, param_dtype=param_dtype, rngs=rngs)

    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        h = nnx.relu(self.conv1(x))
        h = nnx.relu(self.conv2(h))
        h = nnx.relu(self.conv3(h))
        return nnx.relu(self.fc(h.reshape(h.shape[0], -1)))


class StandardClassifier(nnx.Module):
    """Standard Backbone + Linear Classifier head in Flax NNX."""

    def __init__(
        self,
        backbone: nnx.Module,
        emb_dim: int,
        num_classes: int = 2,
        *,
        dtype: jnp.dtype = jnp.float32,
        param_dtype: jnp.dtype = jnp.float32,
        rngs: nnx.Rngs,
    ):
        self.backbone = backbone
        self.classifier = nnx.Linear(emb_dim, num_classes, dtype=dtype, param_dtype=param_dtype, rngs=rngs)
        self.num_classes = num_classes
        self.emb_dim = emb_dim

    def __call__(self, x: jnp.ndarray, return_emb: bool = False) -> jnp.ndarray | tuple[jnp.ndarray, jnp.ndarray]:
        emb = self.backbone(x)
        logits = self.classifier(emb).astype(jnp.float32)
        if return_emb:
            return logits, emb
        return logits
