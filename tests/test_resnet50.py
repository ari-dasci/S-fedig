"""The JAX ResNet-50 reproduces torchvision's features (embedding extraction must match the torch-CPU pipeline)."""

import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx

from fedig.models.resnet import ResNet50Backbone, assign_torchvision_resnet_weights


def test_resnet50_shapes():
    model = ResNet50Backbone(rngs=nnx.Rngs(0))
    model.eval()
    assert model(jnp.zeros((2, 64, 64, 3))).shape == (2, 2048)


def test_resnet50_matches_torchvision():
    torch = pytest.importorskip("torch")
    torchvision = pytest.importorskip("torchvision")

    torch.manual_seed(0)
    ref = torchvision.models.resnet50(weights=None)
    ref.fc = torch.nn.Identity()
    # Non-trivial running statistics so eval-mode BatchNorm is actually exercised.
    with torch.no_grad():
        for m in ref.modules():
            if isinstance(m, torch.nn.BatchNorm2d):
                m.running_mean.uniform_(-0.1, 0.1)
                m.running_var.uniform_(0.5, 1.5)
                m.weight.uniform_(0.5, 1.5)
                m.bias.uniform_(-0.1, 0.1)
    ref.eval()

    model = ResNet50Backbone(rngs=nnx.Rngs(0))
    raw = {k: v.numpy() for k, v in ref.state_dict().items()}
    n_bn = sum(isinstance(m, torch.nn.BatchNorm2d) for m in ref.modules())
    n_conv = sum(isinstance(m, torch.nn.Conv2d) for m in ref.modules())
    assert assign_torchvision_resnet_weights(model, raw) == n_conv + 4 * n_bn
    model.eval()

    x = np.random.default_rng(0).normal(size=(2, 64, 64, 3)).astype(np.float32)
    with torch.no_grad():
        expected = ref(torch.from_numpy(x).permute(0, 3, 1, 2)).numpy()
    got = np.asarray(model(jnp.asarray(x)))
    # Random weights give features up to ~500, so float32 accumulation over 50 layers needs a scale-relative atol.
    np.testing.assert_allclose(got, expected, rtol=1e-4, atol=1e-5 * float(np.abs(expected).max()))


def test_resnet50_classifier_and_remat():
    from fedig.models import create_model

    x = jnp.asarray(np.random.default_rng(0).integers(0, 255, (2, 32, 32, 3)), jnp.float32) / 255.0
    outs = []
    for remat in (False, True):
        model = create_model("resnet50", num_classes=4, remat=remat, rngs=nnx.Rngs(0))
        assert isinstance(model.classifier, nnx.Linear)  # linear head, no MLP
        model.eval()
        outs.append(np.asarray(model(x)))
    assert outs[0].shape == (2, 4)
    np.testing.assert_allclose(outs[0], outs[1], rtol=1e-5, atol=1e-5)


def test_resnet50_v1_weights_option(monkeypatch):
    import fedig.models.resnet as resnet
    from fedig.models import create_model

    seen = []
    monkeypatch.setattr(resnet, "_load_pretrained", lambda backbone, url, filename, name, cache_dir: seen.append(url))
    create_model("resnet50_v1", num_classes=4, pretrained=True, rngs=nnx.Rngs(0))
    create_model("resnet50", num_classes=4, pretrained=True, rngs=nnx.Rngs(0))
    assert seen == [resnet.RESNET50_V1_SAFETENSORS_URL, resnet.RESNET50_SAFETENSORS_URL]
    with pytest.raises(ValueError):
        ResNet50Backbone(weights="v3", rngs=nnx.Rngs(0))
