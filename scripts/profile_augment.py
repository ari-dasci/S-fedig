"""Time each on-device augmentation stage in isolation on the default accelerator.

One jitted call per stage on a (batch, size, size, 3) uint8 batch (a PACS round is 3 clients x 32 = 96):

    uv run python scripts/profile_augment.py --batch 96 --image-size 224
"""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

from fedig.data import augment as A  # noqa: E402


def _time(fn, x: jax.Array, iters: int) -> float:
    f = jax.jit(fn)
    jax.block_until_ready(f(jax.random.PRNGKey(0), x))
    times = []
    for i in range(iters):
        t0 = time.perf_counter()
        jax.block_until_ready(f(jax.random.PRNGKey(i + 1), x))
        times.append(time.perf_counter() - t0)
    return float(np.median(times)) * 1e3


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--batch", type=int, default=96)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--iters", type=int, default=50)
    args = parser.parse_args()
    size = args.image_size

    x = jax.device_put(np.random.default_rng(0).integers(0, 256, (args.batch, size, size, 3), dtype=np.uint8))
    xf = jax.jit(lambda v: v.astype(jnp.float32) / 255.0)(x)

    def crop(rng, img):
        rows, cols = A.random_resized_crop_coords(rng, size, size, size)
        return A._sample(A._to_unit_float(img), rows, cols, mode="nearest")

    stages = {
        "uint8 -> float (floor)": (lambda rng, v: v.astype(jnp.float32) / 255.0, x),
        "random resized crop": (A._per_sample(crop), x),
        "hue shift": (A._per_sample(lambda rng, img: A._shift_hue(img, 0.1)), xf),
        "color jitter (no hue)": (A._per_sample(lambda rng, img: A.color_jitter(rng, img, hue=0.0)), xf),
        "color jitter": (A._per_sample(A.color_jitter), xf),
        "domainbed (full)": (A.get_augmentation("domainbed", size).train, x),
        "flamby_isic (full)": (A.get_augmentation("flamby_isic", size).train, x),
    }
    print(f"Device: {jax.devices()[0]} | batch {args.batch} x {size}x{size}x3 | median of {args.iters}")
    for name, (fn, inp) in stages.items():
        print(f"  {name:<24}: {_time(fn, inp, args.iters):8.3f} ms")


if __name__ == "__main__":
    main()
