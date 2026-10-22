"""Unit tests for Flax NNX model architectures."""

import jax
import jax.numpy as jnp
from flax import nnx

from fedig.models import create_model
from fedig.models.efficientnet import EfficientNetB0Backbone, load_pretrained_efficientnet_weights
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


def test_efficientnet_b0_forward():
    rngs = nnx.Rngs(0)
    # Using 64x64 for swift testing in CPU unit test suite
    x = jnp.ones((2, 64, 64, 3), dtype=jnp.float32)

    backbone = EfficientNetB0Backbone(in_channels=3, rngs=rngs)
    emb = backbone(x)
    assert emb.shape == (2, 1280)


def test_efficientnet_b0_classifier_and_grad():
    rngs = nnx.Rngs(0)
    x = jnp.ones((2, 64, 64, 3), dtype=jnp.float32)
    y = jnp.array([1, 7], dtype=jnp.int32)

    model = create_model("efficientnet_b0", num_classes=8, rngs=rngs)
    assert isinstance(model, StandardClassifier)
    assert model.num_classes == 8

    # Forward
    logits = model(x)
    assert logits.shape == (2, 8)

    logits, emb = model(x, return_emb=True)
    assert logits.shape == (2, 8)
    assert emb.shape == (2, 1280)

    # Autodiff test through depthwise conv + squeeze-excitation
    graphdef, params = nnx.split(model, nnx.Param)

    def loss_fn(p):
        m = nnx.merge(graphdef, p)
        pred = m(x)
        return jnp.mean(optax.softmax_cross_entropy_with_integer_labels(pred, y))

    import optax

    grads = jax.grad(loss_fn)(params)
    assert grads is not None


def test_efficientnet_b0_fedsr():
    rngs = nnx.Rngs(0)
    x = jnp.ones((2, 64, 64, 3), dtype=jnp.float32)

    model = create_model("efficientnet_b0", num_classes=8, is_fedsr=True, z_dim=128, rngs=rngs)
    assert isinstance(model, FedSRModel)
    assert model.z_dim == 128

    logits = model(x)
    assert logits.shape == (2, 8)


def test_efficientnet_b0_pretrained_loading():
    rngs = nnx.Rngs(0)
    backbone = EfficientNetB0Backbone(in_channels=3, rngs=rngs)
    loaded = load_pretrained_efficientnet_weights(backbone)
    assert loaded is True

    x = jnp.ones((1, 64, 64, 3), dtype=jnp.float32)
    emb = backbone(x)
    assert emb.shape == (1, 1280)
    assert not jnp.allclose(emb, 0.0)


def test_resnet18_pretrained_loading():
    rngs = nnx.Rngs(0)
    model = create_model("resnet18", num_classes=7, pretrained=True, rngs=rngs)
    assert model.num_classes == 7
    x = jnp.ones((2, 64, 64, 3), dtype=jnp.float32)
    logits, emb = model(x, return_emb=True)
    assert logits.shape == (2, 7)
    assert emb.shape == (2, 512)
    assert not jnp.allclose(emb, 0.0)


def test_resnet18_stem_selected_by_resolution():
    """Large inputs use the 7x7/s2 + maxpool stem (4x smaller layer1 maps); small inputs keep full resolution."""
    small = ResNet18Backbone(image_size=32, rngs=nnx.Rngs(0))
    large = ResNet18Backbone(image_size=224, rngs=nnx.Rngs(0))
    assert small.stem_type == "3x3"
    assert large.stem_type == "7x7"
    assert ResNet18Backbone(image_size=32, pretrained=False, stem_type="7x7", rngs=nnx.Rngs(0)).stem_type == "7x7"
    x = jnp.ones((1, 224, 224, 3))
    stem_out = nnx.max_pool(large.conv1(x), (3, 3), strides=(2, 2), padding=((1, 1), (1, 1)))
    assert stem_out.shape == (1, 56, 56, 64)
    assert large(x).shape == (1, 512)


def test_resnet18_batchnorm_and_group_norm_options():
    bn = ResNet18Backbone(image_size=32, rngs=nnx.Rngs(0))
    gn = ResNet18Backbone(image_size=32, norm_type="group_norm", rngs=nnx.Rngs(0))
    assert isinstance(bn.norm1, nnx.BatchNorm)
    assert isinstance(gn.norm1, nnx.GroupNorm)
    assert len(jax.tree.leaves(nnx.state(bn, nnx.BatchStat))) > 0
    assert len(jax.tree.leaves(nnx.state(gn, nnx.BatchStat))) == 0


def test_resnet18_pretrained_loads_batchnorm_running_stats():
    backbone = ResNet18Backbone(pretrained=True, rngs=nnx.Rngs(0))
    assert backbone.stem_type == "7x7"
    assert not jnp.allclose(backbone.norm1.mean[...], 0.0)
    assert not jnp.allclose(backbone.norm1.var[...], 1.0)
