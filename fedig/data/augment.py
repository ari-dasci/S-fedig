"""On-device training augmentation (pure JAX, runs inside the jitted training step).

Batches cross PCIe as uint8 and are augmented in HBM; train transforms return float32 images in [0, 1]
(``preprocess_model_input`` then applies ImageNet normalization), eval transforms are deterministic.

Pipelines:
* ``domainbed`` (PACS, VLCS), as in DomainBed ``datasets.py``:
  RandomResizedCrop(224, scale=(0.7, 1)) -> RandomHorizontalFlip -> ColorJitter(0.3, 0.3, 0.3, 0.3)
  -> RandomGrayscale(p=0.1). Eval: identity (images are stored at 224x224).
"""

import functools
import math
from collections.abc import Callable
from dataclasses import dataclass

import jax
import jax.numpy as jnp

GRAY_WEIGHTS = jnp.array([0.299, 0.587, 0.114], jnp.float32)


@dataclass(frozen=True)
class Augmentation:
    """Train transform ``(rng, x[..., H, W, 3] uint8) -> float32 in [0, 1]`` and eval transform ``x -> x``."""

    name: str
    train: Callable[[jax.Array, jax.Array], jax.Array]
    eval: Callable[[jax.Array], jax.Array] | None = None


def _to_unit_float(x: jax.Array) -> jax.Array:
    if jnp.issubdtype(x.dtype, jnp.integer):
        return x.astype(jnp.float32) / 255.0
    return x.astype(jnp.float32)


def _per_sample(fn: Callable[[jax.Array, jax.Array], jax.Array]) -> Callable[[jax.Array, jax.Array], jax.Array]:
    """Apply a single-image transform to any leading batch shape with independent keys."""

    def apply(rng: jax.Array, x: jax.Array) -> jax.Array:
        lead, img = x.shape[:-3], x.shape[-3:]
        flat = x.reshape(-1, *img)
        out = jax.vmap(fn)(jax.random.split(rng, flat.shape[0]), flat)
        return out.reshape(*lead, *out.shape[1:])

    return apply


def _fix_index(index: jax.Array, size: int, mode: str) -> jax.Array:
    if mode == "nearest":
        return jnp.clip(index, 0, size - 1)
    if mode == "mirror":  # reflect-101 (d c b | a b c d | c b a), as scipy / jax map_coordinates
        s = max(size - 1, 1)
        return jnp.abs((index + s) % (2 * s) - s)
    raise ValueError(f"Unsupported border mode: {mode}")


def _sample(img: jax.Array, rows: jax.Array, cols: jax.Array, mode: str) -> jax.Array:
    """Bilinear sampling of an (H, W, C) image at fractional coordinates (out_h, out_w).

    Equivalent to per-channel ``map_coordinates(order=1)``, but each corner is one gather of whole pixels.
    """
    h, w = img.shape[0], img.shape[1]
    r0, c0 = jnp.floor(rows), jnp.floor(cols)
    fr, fc = (rows - r0)[..., None], (cols - c0)[..., None]
    r0, c0 = r0.astype(jnp.int32), c0.astype(jnp.int32)
    ra, rb = _fix_index(r0, h, mode), _fix_index(r0 + 1, h, mode)
    ca, cb = _fix_index(c0, w, mode), _fix_index(c0 + 1, w, mode)
    top = img[ra, ca] * (1.0 - fc) + img[ra, cb] * fc
    bottom = img[rb, ca] * (1.0 - fc) + img[rb, cb] * fc
    return top * (1.0 - fr) + bottom * fr


# ----------------------------------------------------------------------------- colour ops (float [0, 1])


def _grayscale(img: jax.Array) -> jax.Array:
    return jnp.sum(img * GRAY_WEIGHTS, axis=-1, keepdims=True)


def _blend(img: jax.Array, other: jax.Array, factor: jax.Array) -> jax.Array:
    return jnp.clip(factor * img + (1.0 - factor) * other, 0.0, 1.0)


def _rgb_to_hsv(rgb: jax.Array) -> jax.Array:
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    maxc, minc = jnp.max(rgb, axis=-1), jnp.min(rgb, axis=-1)
    delta = maxc - minc
    safe = jnp.where(delta > 0, delta, 1.0)
    rc, gc, bc = (maxc - r) / safe, (maxc - g) / safe, (maxc - b) / safe
    h = jnp.where(maxc == r, bc - gc, jnp.where(maxc == g, 2.0 + rc - bc, 4.0 + gc - rc))
    h = jnp.where(delta > 0, (h / 6.0) % 1.0, 0.0)
    s = jnp.where(maxc > 0, delta / jnp.where(maxc > 0, maxc, 1.0), 0.0)
    return jnp.stack([h, s, maxc], axis=-1)


def _hsv_to_rgb(hsv: jax.Array) -> jax.Array:
    # Branch-free closed form: c_n = v - v * s * clip(min(k_n, 4 - k_n), 0, 1), k_n = (n + 6h) mod 6.
    h, s, v = hsv[..., 0:1], hsv[..., 1:2], hsv[..., 2:3]
    k = (jnp.array([5.0, 3.0, 1.0], jnp.float32) + h * 6.0) % 6.0
    return v - v * s * jnp.clip(jnp.minimum(k, 4.0 - k), 0.0, 1.0)


def _shift_hue(img: jax.Array, shift: jax.Array) -> jax.Array:
    hsv = _rgb_to_hsv(img)
    return _hsv_to_rgb(hsv.at[..., 0].set((hsv[..., 0] + shift) % 1.0))


def color_jitter(rng: jax.Array, img: jax.Array, brightness=0.3, contrast=0.3, saturation=0.3, hue=0.3) -> jax.Array:
    """torchvision ColorJitter: factors sampled per image, the four ops applied in random order.

    The (expensive) hue op is applied exactly once: the cheap ops placed before it in the permutation run
    first, then hue, then the cheap ops after it (inactive steps use factor 1, i.e. identity).
    """
    k_perm, kb, kc, ks, kh = jax.random.split(rng, 5)
    fb = jax.random.uniform(kb, (), minval=1 - brightness, maxval=1 + brightness)
    fc = jax.random.uniform(kc, (), minval=1 - contrast, maxval=1 + contrast)
    fs = jax.random.uniform(ks, (), minval=1 - saturation, maxval=1 + saturation)
    fh = jax.random.uniform(kh, (), minval=-hue, maxval=hue)
    # Brightness, contrast and saturation are all torchvision blends clip(f * x + (1 - f) * target) with
    # target 0, the mean gray level and the per-pixel gray image respectively.
    factors = jnp.stack([fb, fc, fs])
    perm = jax.random.permutation(k_perm, 4)  # op 3 is hue
    hue_pos = jnp.argmax(perm == 3)
    # The three cheap ops in their permuted order (stable sort pushes hue to the end).
    cheap = perm[jnp.argsort(perm == 3, stable=True)[:3]]

    def cheap_pass(x: jax.Array, before_hue: bool) -> jax.Array:
        for i in range(3):
            op = cheap[i]
            active = (i < hue_pos) if before_hue else (i >= hue_pos)
            gray = _grayscale(x)
            target = jnp.where(op == 0, 0.0, jnp.where(op == 1, jnp.mean(gray), gray))
            f = jnp.where(active, factors[op], 1.0)
            x = jnp.clip(f * x + (1.0 - f) * target, 0.0, 1.0)
        return x

    return cheap_pass(_shift_hue(cheap_pass(img, True), fh), False)


# ----------------------------------------------------------------------------- DomainBed (PACS, VLCS)


def random_resized_crop_coords(
    rng: jax.Array, height: int, width: int, out_size: int, scale=(0.7, 1.0), ratio=(3 / 4, 4 / 3), attempts: int = 10
) -> tuple[jax.Array, jax.Array]:
    """torchvision RandomResizedCrop: up to 10 (area, aspect) proposals, falling back to the full image."""
    k_area, k_ratio, k_pos = jax.random.split(rng, 3)
    area = height * width * jax.random.uniform(k_area, (attempts,), minval=scale[0], maxval=scale[1])
    log_r = jax.random.uniform(k_ratio, (attempts,), minval=math.log(ratio[0]), maxval=math.log(ratio[1]))
    w = jnp.round(jnp.sqrt(area * jnp.exp(log_r)))
    h = jnp.round(jnp.sqrt(area / jnp.exp(log_r)))
    valid = (w > 0) & (h > 0) & (w <= width) & (h <= height)
    first = jnp.argmax(valid)
    ok = valid[first]
    h = jnp.where(ok, h[first], height)
    w = jnp.where(ok, w[first], width)
    ky, kx = jax.random.split(k_pos)
    top = jnp.floor(jax.random.uniform(ky) * (height - h + 1))
    left = jnp.floor(jax.random.uniform(kx) * (width - w + 1))
    grid = (jnp.arange(out_size, dtype=jnp.float32) + 0.5) / out_size
    rows = top + grid[:, None] * h - 0.5
    cols = left + grid[None, :] * w - 0.5
    return jnp.broadcast_to(rows, (out_size, out_size)), jnp.broadcast_to(cols, (out_size, out_size))


def domainbed_train(rng: jax.Array, img: jax.Array, out_size: int = 224) -> jax.Array:
    k_crop, k_flip, k_jitter, k_gray = jax.random.split(rng, 4)
    x = _to_unit_float(img)
    rows, cols = random_resized_crop_coords(k_crop, img.shape[0], img.shape[1], out_size)
    # Horizontal flip folded into the sampling grid (selecting on the sampled image duplicates the gather).
    cols = jnp.where(jax.random.bernoulli(k_flip), cols[:, ::-1], cols)
    # The barrier materializes the crop once; otherwise XLA re-fuses the gather into every jitter pass.
    x = color_jitter(k_jitter, jax.lax.optimization_barrier(_sample(x, rows, cols, mode="nearest")))
    return jnp.where(jax.random.bernoulli(k_gray, 0.1), jnp.broadcast_to(_grayscale(x), x.shape), x)


@functools.lru_cache(maxsize=None)
def get_augmentation(name: str, image_size: int) -> Augmentation | None:
    """Cached so the same object (and compiled kernels keyed on it) is reused across calls."""
    if name == "none":
        return None
    if name == "domainbed":
        return Augmentation(name, _per_sample(functools.partial(domainbed_train, out_size=image_size)))
    raise ValueError(f"Unknown augmentation: {name}")
