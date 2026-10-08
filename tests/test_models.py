"""Unit tests for Flax NNX model architectures."""

import jax
import jax.numpy as jnp
from flax import nnx

from fedig.models import create_model
from fedig.models.fedsr_model import FedSRModel
from fedig.models.resnet import ResNet18Backbone
from fedig.models.simple_cnn import SimpleCNNBackbone, StandardClassifier


def test_simple_cnn_forward():
    rngs = nnx.Rngs(0)
    x = jnp.ones((4, 28, 28, 3), dtype=jnp.float32)

    backbone = SimpleCNNBackbone(in_channels=3, hidden_dim=32, emb_dim=64, rngs=rngs)
    emb = backbone(x)
    assert emb.shape == (4, 64)

    classifier = StandardClassifier(backbone=backbone, emb_dim=64, num_classes=2, rngs=rngs)
    logits = classifier(x)
    assert logits.shape == (4, 2)

    logits, emb_out = classifier(x, return_emb=True)
    assert logits.shape == (4, 2)
    assert emb_out.shape == (4, 64)


def test_resnet18_forward():
    rngs = nnx.Rngs(0)
    x = jnp.ones((2, 32, 32, 3), dtype=jnp.float32)

    backbone = ResNet18Backbone(in_channels=3, rngs=rngs)
    emb = backbone(x)
    assert emb.shape == (2, 512)

    classifier = StandardClassifier(backbone=backbone, emb_dim=512, num_classes=5, rngs=rngs)
    logits = classifier(x)
    assert logits.shape == (2, 5)


def test_fedsr_model_forward():
    rngs = nnx.Rngs(0)
    x = jnp.ones((3, 28, 28, 3), dtype=jnp.float32)
    backbone = SimpleCNNBackbone(in_channels=3, emb_dim=64, rngs=rngs)

    sr_model = FedSRModel(backbone=backbone, emb_dim=64, z_dim=32, num_classes=2, rngs=rngs)

    # Deterministic pass (rng is None)
    logits = sr_model(x)
    assert logits.shape == (3, 2)

    # Probabilistic pass with RNG
    rng_sample = jax.random.PRNGKey(42)
    logits, mu, log_var, z = sr_model(x, rng=rng_sample, return_embedding=True)
    assert logits.shape == (3, 2)
    assert mu.shape == (3, 32)
    assert log_var.shape == (3, 32)
    assert z.shape == (3, 32)


def test_create_model_factory():
    rngs = nnx.Rngs(0)
    m1 = create_model("simple_cnn", num_classes=10, rngs=rngs)
    assert isinstance(m1, StandardClassifier)
    assert m1.num_classes == 10

    m2 = create_model("simple_cnn", num_classes=10, is_fedsr=True, z_dim=64, rngs=rngs)
    assert isinstance(m2, FedSRModel)
    assert m2.z_dim == 64
