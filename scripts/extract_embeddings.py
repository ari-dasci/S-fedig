"""Extract frozen ImageNet ResNet-50 embeddings in JAX (on the GPU when available).

Uses :class:`fedig.models.resnet.ResNet50Backbone` with torchvision's ``IMAGENET1K_V2`` weights (via
``timm/resnet50.tv2_in1k``), the weights behind the torch-CPU ``scripts/extract_waterbirds_embeddings.py``, so all
embedding benchmarks share one feature extractor (checked against torchvision in ``tests/test_resnet50.py``).
Images stay uint8 up to the device; /255 + ImageNet normalization run inside the jitted forward pass.

    uv run python scripts/extract_embeddings.py --dataset celeba      # from the CelebA ArrayRecord bundle
    uv run python scripts/extract_embeddings.py --dataset spawrious   # every Spawrious image (all benchmarks)
    uv run python scripts/extract_embeddings.py --dataset waterbirds  # from metadata.csv + images (JAX re-extraction)

Outputs (next to the source data unless ``--output``):
  * celeba / waterbirds: ``<name>_resnet50.npz`` with ``{train,val,test}_{x,y,groups}`` (the Waterbirds layout)
  * spawrious: ``spawrious_resnet50.npz`` with ``x``, ``y`` and the per-record ``cls/loc/folder/rank`` metadata
"""

import argparse
import concurrent.futures
import csv
import os
import sys
import time
from collections.abc import Callable
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx

from fedig.methods.base import IMAGENET_MEAN, IMAGENET_STD, preprocess_model_input
from fedig.models.resnet import ResNet50Backbone


def make_feature_fn(pretrained: bool = True) -> Callable[[np.ndarray], np.ndarray]:
    """Jitted uint8 (B, H, W, 3) -> float32 (B, 2048) ResNet-50 features (eval-mode BatchNorm)."""
    model = ResNet50Backbone(pretrained=pretrained, rngs=nnx.Rngs(0))
    model.eval()
    graphdef, state = nnx.split(model)
    mean, std = jnp.asarray(IMAGENET_MEAN, jnp.float32), jnp.asarray(IMAGENET_STD, jnp.float32)

    @jax.jit
    def forward(state, x):
        return nnx.merge(graphdef, state)(preprocess_model_input(x, jnp.float32, mean, std))

    return lambda x: np.asarray(forward(state, jnp.asarray(x)))


def extract(
    n: int, get_batch: Callable[[int, int], tuple[np.ndarray, np.ndarray]], feature_fn: Callable, batch_size: int
) -> tuple[np.ndarray, np.ndarray]:
    """(features, labels) of ``n`` images read with ``get_batch(start, stop) -> (uint8 images, labels)``.

    The next batch is read while the device runs. Batches are padded to ``batch_size`` (one compilation) and run one
    by one from Python, never inside ``lax.map``.
    """
    feats = np.empty((n, 2048), np.float32)
    labels = np.empty(n, np.int32)
    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as ex:
        nxt = ex.submit(get_batch, 0, min(batch_size, n)) if n else None
        for start in range(0, n, batch_size):
            stop = min(start + batch_size, n)
            x, labels[start:stop] = nxt.result()
            if stop < n:
                nxt = ex.submit(get_batch, stop, min(stop + batch_size, n))
            pad = batch_size - len(x)
            if pad:
                x = np.concatenate([x, np.zeros((pad, *x.shape[1:]), x.dtype)])
            feats[start:stop] = feature_fn(x)[: stop - start]
            if (start // batch_size) % 50 == 0:
                print(f"    {stop}/{n} images ({stop / max(time.perf_counter() - t0, 1e-9):.0f} img/s)", flush=True)
    return feats, labels


def arrayrecord_reader(path: str, image_size: int):
    """``(n, get_batch)`` over an ArrayRecord file of uint8 image records."""
    import grain.python as grain

    from fedig.data.fl_datasource import make_image_decoder

    src = grain.ArrayRecordDataSource(path)
    decode = make_image_decoder((image_size, image_size, 3))

    def get_batch(start: int, stop: int) -> tuple[np.ndarray, np.ndarray]:
        recs = [decode(src[i]) for i in range(start, stop)]
        return np.stack([r["x"] for r in recs]), np.array([r["y"] for r in recs], np.int32)

    return len(src), get_batch


def extract_celeba(data_dir: str | None, batch_size: int, feature_fn: Callable) -> tuple[str, dict[str, np.ndarray]]:
    from fedig.data.celeba import CELEBA_EMBEDDINGS, resolve_celeba_dir

    root = resolve_celeba_dir(data_dir)
    meta_path = os.path.join(root or "", "celeba_partition.npz")
    if not os.path.isfile(meta_path):
        raise FileNotFoundError("CelebA bundle not found; run scripts/convert_celeba_to_arrayrecord.py first.")
    meta = np.load(meta_path)
    image_size = int(meta["image_size"])
    out = {}
    for split in ("train", "val", "test"):
        print(f"  CelebA {split} ...")
        n, get_batch = arrayrecord_reader(os.path.join(root, f"celeba_{split}.arrayrecord"), image_size)
        out[f"{split}_x"], out[f"{split}_y"] = extract(n, get_batch, feature_fn, batch_size)
        out[f"{split}_groups"] = np.asarray(meta[f"{split}_groups"], np.int32)
    return os.path.join(root, CELEBA_EMBEDDINGS), out


def extract_spawrious(data_dir: str | None, batch_size: int, feature_fn: Callable) -> tuple[str, dict[str, np.ndarray]]:
    from fedig.data.spawrious import SPAWRIOUS_EMBEDDINGS, resolve_spawrious_dir

    root = resolve_spawrious_dir(data_dir)
    meta_path = os.path.join(root or "", "spawrious_partition.npz")
    if not os.path.isfile(meta_path):
        raise FileNotFoundError("Spawrious bundle not found; run scripts/convert_spawrious_to_arrayrecord.py first.")
    meta = np.load(meta_path)
    print("  Spawrious (all images) ...")
    n, get_batch = arrayrecord_reader(os.path.join(root, "spawrious_train.arrayrecord"), int(meta["image_size"]))
    out = dict(zip(("x", "y"), extract(n, get_batch, feature_fn, batch_size)))
    out.update({k: np.asarray(meta[k]) for k in ("cls", "loc", "folder", "rank")})
    return os.path.join(root, SPAWRIOUS_EMBEDDINGS), out


def extract_waterbirds(
    data_dir: str | None, batch_size: int, feature_fn: Callable
) -> tuple[str, dict[str, np.ndarray]]:
    from PIL import Image

    from fedig.data.waterbirds import _resolve_image_file, resolve_waterbirds_dir

    root = resolve_waterbirds_dir(data_dir)
    if root is None:
        raise FileNotFoundError("Waterbirds metadata.csv not found.")
    with open(os.path.join(root, "metadata.csv")) as f:
        rows = list(csv.DictReader(f))
    out = {}
    for split_id, split in enumerate(("train", "val", "test")):
        split_rows = [r for r in rows if int(r["split"]) == split_id]
        print(f"  Waterbirds {split} ({len(split_rows)}) ...")

        def get_batch(start: int, stop: int, split_rows=split_rows) -> tuple[np.ndarray, np.ndarray]:
            # Same as torchvision Resize((224, 224)) on PIL images (bilinear, antialiased).
            imgs = []
            for r in split_rows[start:stop]:
                with Image.open(_resolve_image_file(root, r["img_filename"])) as img:
                    imgs.append(np.asarray(img.convert("RGB").resize((224, 224), Image.Resampling.BILINEAR)))
            return np.stack(imgs).astype(np.uint8), np.array([int(r["y"]) for r in split_rows[start:stop]], np.int32)

        out[f"{split}_x"], out[f"{split}_y"] = extract(len(split_rows), get_batch, feature_fn, batch_size)
        out[f"{split}_groups"] = 2 * out[f"{split}_y"] + np.array([int(r["place"]) for r in split_rows], np.int32)
    return os.path.join(os.path.dirname(root), "waterbirds_resnet50_jax.npz"), out


EXTRACTORS = {"celeba": extract_celeba, "spawrious": extract_spawrious, "waterbirds": extract_waterbirds}


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract frozen ResNet-50 embeddings in JAX.")
    parser.add_argument("--dataset", required=True, choices=sorted(EXTRACTORS))
    parser.add_argument("--data-dir", type=str, default=None)
    parser.add_argument("--output", type=str, default=None, help="Output .npz (default: next to the data).")
    parser.add_argument("--batch-size", type=int, default=256)
    args = parser.parse_args()

    print(f"JAX devices: {jax.devices()}")
    default_out, arrays = EXTRACTORS[args.dataset](args.data_dir, args.batch_size, make_feature_fn())
    out = args.output or default_out
    np.savez(out, **arrays)
    print(f"Saved {out} ({os.path.getsize(out) / 2**20:.1f} MB)")


if __name__ == "__main__":
    main()
