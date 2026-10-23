"""Tests for the on-device DomainBed (PACS) and FLamby (Fed-ISIC2019) augmentation pipelines."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from fedig.config import ExperimentConfig
from fedig.data.augment import (
    _hsv_to_rgb,
    _rgb_to_hsv,
    color_jitter,
    get_augmentation,
    random_resized_crop_coords,
)
from fedig.training.runner import run_federated_training


def _images(shape, seed=0):
    return jax.random.randint(jax.random.PRNGKey(seed), shape, 0, 256).astype(jnp.uint8)


@pytest.mark.parametrize(
    "name,size,out",
    [("domainbed", 224, 224), ("domainbed", 32, 32), ("flamby_isic", 224, 200), ("flamby_isic", 32, 29)],
)
def test_train_transform_shapes_range_and_randomness(name, size, out):
    aug = get_augmentation(name, size)
    x = _images((2, 3, size, size, 3))
    fn = jax.jit(aug.train)
    a = fn(jax.random.PRNGKey(1), x)
    assert a.shape == (2, 3, out, out, 3)
    assert a.dtype == jnp.float32
    assert float(a.min()) >= 0.0 and float(a.max()) <= 1.0
    assert jnp.array_equal(a, fn(jax.random.PRNGKey(1), x))
    assert not jnp.array_equal(a, fn(jax.random.PRNGKey(2), x))
    # Samples get independent transforms.
    same = jnp.broadcast_to(x[0, 0], x.shape)
    b = fn(jax.random.PRNGKey(3), same)
    assert not jnp.allclose(b[0, 0], b[1, 2])


def test_eval_transforms():
    assert get_augmentation("domainbed", 224).eval is None
    assert get_augmentation("none", 224) is None
    isic = get_augmentation("flamby_isic", 224)
    x = _images((5, 224, 224, 3))
    crop = isic.eval(x)
    assert crop.shape == (5, 200, 200, 3) and crop.dtype == jnp.uint8
    assert jnp.array_equal(crop, x[:, 12:212, 12:212])
    assert get_augmentation("flamby_isic", 224) is isic  # cached: compiled eval kernels are reused


def test_random_resized_crop_stays_inside_and_covers_scale():
    for seed in range(20):
        rows, cols = random_resized_crop_coords(jax.random.PRNGKey(seed), 100, 80, 16)
        assert float(rows.min()) >= -0.5 and float(rows.max()) <= 99.5
        assert float(cols.min()) >= -0.5 and float(cols.max()) <= 79.5
        h = float(rows.max() - rows.min()) * 16 / 15
        w = float(cols.max() - cols.min()) * 16 / 15
        assert 0.7 * 8000 * 0.95 <= h * w <= 8000 * 1.05


def test_hsv_roundtrip_and_color_jitter_range():
    rgb = jax.random.uniform(jax.random.PRNGKey(0), (64, 3))
    assert jnp.allclose(_hsv_to_rgb(_rgb_to_hsv(rgb)), rgb, atol=1e-5)
    img = jax.random.uniform(jax.random.PRNGKey(1), (8, 8, 3))
    out = color_jitter(jax.random.PRNGKey(2), img)
    assert out.shape == img.shape and float(out.min()) >= 0.0 and float(out.max()) <= 1.0
    assert jnp.allclose(color_jitter(jax.random.PRNGKey(2), img, 0.0, 0.0, 0.0, 0.0), img, atol=1e-5)


def test_flamby_rotation_uses_reflected_borders():
    """On a constant image every output pixel is the (brightness-adjusted) constant or a black dropout hole,
    so rotation / scaling never introduce black borders (reflect-101 like albumentations)."""
    aug = get_augmentation("flamby_isic", 224)
    x = jnp.full((16, 224, 224, 3), 128, jnp.uint8)
    out = np.asarray(jax.jit(aug.train)(jax.random.PRNGKey(0), x))
    for img in out:
        values = np.unique(np.round(img, 5))
        nonzero = values[values > 0]
        assert len(nonzero) == 1
        assert np.mean(img == 0) <= 8 * 16 * 16 / (200 * 200) + 1e-6


def test_config_resolves_augmentation_per_dataset():
    assert ExperimentConfig(dataset="pacs").augmentation == "domainbed"
    assert ExperimentConfig(dataset="vlcs").augmentation == "domainbed"
    assert ExperimentConfig(dataset="fed_isic2019").augmentation == "flamby_isic"
    assert ExperimentConfig(dataset="camelyon17").augmentation == "none"
    assert ExperimentConfig(dataset="pacs", augmentation="none").augmentation == "none"


def test_vlcs_config_defaults():
    config = ExperimentConfig(dataset="vlcs")
    assert config.image_shape == (224, 224, 3) and config.num_classes == 5
    assert config.num_clients == 3 and config.test_domain == "VOC2007"
    assert config.model == "resnet18" and config.batch_size == 32


@pytest.mark.parametrize("dataset", ["pacs", "fed_isic2019"])
def test_training_with_augmentation_smoke(dataset):
    config = ExperimentConfig(
        method="fedig",
        dataset=dataset,
        data_dir="/nonexistent",
        rounds=2,
        eval_every=2,
        batch_size=2,
        eval_batch_size=4,
        image_shape=(32, 32, 3),
        samples_per_client=8,
        max_samples_eval=8,
        no_log=True,
    )
    result = run_federated_training(config)
    assert 0.0 <= result["final_test_acc"] <= 1.0


def test_color_jitter_matches_sequential_torchvision_order():
    """The vectorized jitter equals applying the four ops one by one in the sampled permutation."""
    from fedig.data import augment as A

    img = jax.random.uniform(jax.random.PRNGKey(5), (8, 8, 3))
    for seed in range(10):
        key = jax.random.PRNGKey(seed)
        kp, kb, kc, ks, kh = jax.random.split(key, 5)
        fb = jax.random.uniform(kb, (), minval=0.7, maxval=1.3)
        fc = jax.random.uniform(kc, (), minval=0.7, maxval=1.3)
        fs = jax.random.uniform(ks, (), minval=0.7, maxval=1.3)
        fh = jax.random.uniform(kh, (), minval=-0.3, maxval=0.3)
        ops = [
            lambda x: jnp.clip(x * fb, 0, 1),
            lambda x: A._blend(x, jnp.mean(A._grayscale(x)), fc),
            lambda x: A._blend(x, A._grayscale(x), fs),
            lambda x: A._shift_hue(x, fh),
        ]
        ref = img
        for o in jax.random.permutation(kp, 4):
            ref = ops[int(o)](ref)
        assert jnp.allclose(ref, color_jitter(key, img), atol=1e-5)
