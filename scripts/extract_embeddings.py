"""Extract frozen ImageNet ResNet-50 (ResNet-18 for DomainBed datasets) embeddings in JAX (on the GPU when available).

Uses :class:`fedig.models.resnet.ResNet50Backbone` with torchvision's ``IMAGENET1K_V2`` weights (via
``timm/resnet50.tv2_in1k``), the weights behind the torch-CPU ``scripts/extract_waterbirds_embeddings.py``, so all
embedding benchmarks share one feature extractor (checked against torchvision in ``tests/test_resnet50.py``).
Images stay uint8 up to the device; /255 + ImageNet normalization run inside the jitted forward pass.

    uv run python scripts/extract_embeddings.py --dataset celeba      # from the CelebA ArrayRecord bundle
    uv run python scripts/extract_embeddings.py --dataset spawrious   # every Spawrious image (all benchmarks)
    uv run python scripts/extract_embeddings.py --dataset waterbirds  # from metadata.csv + images (JAX re-extraction)
    uv run python scripts/extract_embeddings.py --dataset covid_cxr   # ResNet-18, every DomainBed bundle found
    uv run --extra text python scripts/extract_embeddings.py --dataset civil_comments  # DistilBERT [CLS]

Outputs (next to the source data unless ``--output``):
  * celeba / waterbirds: ``<name>_resnet50.npz`` with ``{train,val,test}_{x,y,groups}`` (the Waterbirds layout)
  * spawrious: ``spawrious_resnet50.npz`` with ``x``, ``y`` and the per-record ``cls/loc/folder/rank`` metadata
  * pacs / vlcs / covid_cxr: ``<name>_<test>_resnet18.npz`` per leave-one-domain-out bundle, with
    ``{train,val,test}_{x,y}``, the client ``offsets`` and the bundle's split metadata (ImageNet torchvision
    ResNet-18 weights, eval-mode BatchNorm: the frozen-backbone / linear-probe setting of Salaudeen et al.)
  * civil_comments: ``civil_comments_distilbert.npz`` with ``x`` (768-d [CLS] of ``distilbert-base-uncased``, at most
    512 tokens), ``y``, ``group`` (the 16 identity x toxicity groups) and ``id`` of the single-identity comments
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

from fedig.config import DOMAINBED_DATASETS
from fedig.methods.base import IMAGENET_MEAN, IMAGENET_STD, preprocess_model_input
from fedig.models.resnet import ResNet18Backbone, ResNet50Backbone


def make_feature_fn(pretrained: bool = True, backbone: str = "resnet50") -> Callable[[np.ndarray], np.ndarray]:
    """Jitted uint8 (B, H, W, 3) -> float32 (B, D) ImageNet features (eval-mode BatchNorm; D = 2048 / 512)."""
    if backbone == "resnet18":  # the ImageNet 7x7 stem
        model = ResNet18Backbone(pretrained=pretrained, stem_type="7x7", rngs=nnx.Rngs(0))
    else:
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
    feats = None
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
            f = feature_fn(x)[: stop - start]
            if feats is None:
                feats = np.empty((n, f.shape[-1]), np.float32)
            feats[start:stop] = f
            if (start // batch_size) % 50 == 0:
                print(f"    {stop}/{n} images ({stop / max(time.perf_counter() - t0, 1e-9):.0f} img/s)", flush=True)
    return (np.empty((0, 0), np.float32) if feats is None else feats), labels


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


def extract_domainbed(
    dataset: str, test_domains: list[str], data_dir: str | None, batch_size: int, feature_fn: Callable
) -> list[tuple[str, dict[str, np.ndarray]]]:
    """Features of each leave-one-domain-out bundle (written by the dataset's ArrayRecord converter)."""
    from fedig.data import DOMAINBED_SPECS
    from fedig.data.arrayrecord import find_arrayrecord_bundle
    from fedig.data.domainbed import DOMAINBED_PROTOCOL, resolve_domainbed_dir

    spec = DOMAINBED_SPECS[dataset]
    dirs = [data_dir, resolve_domainbed_dir(spec, data_dir)]
    outputs = []
    for domain in test_domains:
        domain = spec.canonical_domain(domain)
        bundle = find_arrayrecord_bundle(
            dirs, [spec.bundle_prefix(domain)], {"protocol": DOMAINBED_PROTOCOL, "test_domain": domain}
        )
        if bundle is None:
            print(f"  [{domain}] no bundle; run scripts/convert_{dataset}_to_arrayrecord.py --test-domain {domain}")
            continue
        meta = np.load(bundle.partition)
        image_size = int(meta["image_size"])
        out = {
            k: meta[k] for k in ("offsets", "protocol", "test_domain", "train_domains", "val_fraction", "split_seed")
        }
        prefix = bundle.partition.removesuffix("_partition.npz")
        for split in ("train", "val", "test"):
            print(f"  {spec.name} {domain} {split} ...")
            n, get_batch = arrayrecord_reader(f"{prefix}_{split}.arrayrecord", image_size)
            out[f"{split}_x"], out[f"{split}_y"] = extract(n, get_batch, feature_fn, batch_size)
        outputs.append((os.path.join(os.path.dirname(prefix), spec.embeddings_file(domain)), out))
    return outputs


TEXT_BUCKETS = (64, 128, 256, 512)  # token lengths; one compilation each, the padding mask keeps [CLS] unchanged


def extract_civil_comments(
    data_dir: str | None, batch_size: int, max_samples: int | None = None
) -> tuple[str, dict[str, np.ndarray]]:
    """Frozen DistilBERT [CLS] embeddings of the single-identity CivilComments comments (Salaudeen et al.)."""
    from fedig.data.civil_comments import (
        CIVIL_COMMENTS_EMBEDDINGS,
        CIVIL_COMMENTS_GROUPS,
        CIVIL_COMMENTS_PROTOCOL,
        parquet_files,
        read_civil_comments,
        resolve_civil_comments_dir,
    )
    from fedig.models.distilbert import DistilBertEncoder, load_distilbert_tokenizer, load_pretrained_distilbert_weights

    root = resolve_civil_comments_dir(data_dir)
    if root is None or not parquet_files(root):
        raise FileNotFoundError("CivilComments parquet not found; run download_datasets.py --dataset civil_comments")
    data = read_civil_comments(root)
    if max_samples is not None and max_samples < len(data["y"]):  # smoke tests: a random subset of every group
        keep = np.sort(np.random.default_rng(0).permutation(len(data["y"]))[:max_samples])
        data = {k: v[keep] for k, v in data.items()}
    for g, name in enumerate(CIVIL_COMMENTS_GROUPS):
        print(f"  Env {g:2d} {name:<26} {int(np.sum(data['group'] == g)):6d} comments")

    tokens = [e.ids for e in load_distilbert_tokenizer(TEXT_BUCKETS[-1]).encode_batch(list(data["text"]))]
    model = DistilBertEncoder(rngs=nnx.Rngs(0))
    load_pretrained_distilbert_weights(model)
    graphdef, state = nnx.split(model)

    @jax.jit
    def forward(state, packed):  # (B, 2, T): token ids and attention mask
        return nnx.merge(graphdef, state)(packed[:, 0], packed[:, 1])

    feature_fn = lambda packed: np.asarray(forward(state, jnp.asarray(packed)))  # noqa: E731
    lengths = np.array([len(t) for t in tokens])
    bucket_of = np.searchsorted(TEXT_BUCKETS, lengths)
    x = np.empty((len(tokens), 768), np.float32)
    for b, width in enumerate(TEXT_BUCKETS):
        rows = np.flatnonzero(bucket_of == b)
        print(f"  {len(rows)} comments with <= {width} tokens")

        def get_batch(start: int, stop: int, rows=rows, width=width) -> tuple[np.ndarray, np.ndarray]:
            packed = np.zeros((stop - start, 2, width), np.int32)
            for i, r in enumerate(rows[start:stop]):
                packed[i, 0, : lengths[r]] = tokens[r]
                packed[i, 1, : lengths[r]] = 1
            return packed, data["y"][rows[start:stop]]

        if len(rows):
            x[rows] = extract(len(rows), get_batch, feature_fn, batch_size)[0]
    arrays = {k: data[k] for k in ("y", "group", "id")}
    arrays.update(x=x, protocol=CIVIL_COMMENTS_PROTOCOL, groups=np.array(CIVIL_COMMENTS_GROUPS), max_tokens=512)
    return os.path.join(root, CIVIL_COMMENTS_EMBEDDINGS), arrays


EXTRACTORS = {"celeba": extract_celeba, "spawrious": extract_spawrious, "waterbirds": extract_waterbirds}


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract frozen ImageNet ResNet embeddings in JAX.")
    parser.add_argument(
        "--dataset", required=True, choices=sorted([*EXTRACTORS, *DOMAINBED_DATASETS, "civil_comments"])
    )
    parser.add_argument("--data-dir", type=str, default=None)
    parser.add_argument("--output", type=str, default=None, help="Output .npz (default: next to the data).")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument(
        "--test-domain", type=str, default="all", help="DomainBed datasets: held-out domains, comma-separated or all"
    )
    parser.add_argument("--max-samples", type=int, default=None, help="civil_comments: random subset (smoke tests)")
    args = parser.parse_args()

    print(f"JAX devices: {jax.devices()}")
    if args.dataset == "civil_comments":
        outputs = [extract_civil_comments(args.data_dir, args.batch_size, args.max_samples)]
    elif args.dataset in DOMAINBED_DATASETS:
        from fedig.data import DOMAINBED_SPECS
        from fedig.data.domainbed import DOMAINBED_EMBEDDING_BACKBONE

        domains = args.test_domain.split(",") if args.test_domain != "all" else DOMAINBED_SPECS[args.dataset].domains
        feature_fn = make_feature_fn(backbone=DOMAINBED_EMBEDDING_BACKBONE)
        outputs = extract_domainbed(args.dataset, list(domains), args.data_dir, args.batch_size, feature_fn)
    else:
        outputs = [EXTRACTORS[args.dataset](args.data_dir, args.batch_size, make_feature_fn())]
    if args.output and len(outputs) != 1:
        raise ValueError("--output needs exactly one output file (pass a single --test-domain)")
    for default_out, arrays in outputs:
        out = args.output or default_out
        np.savez(out, **arrays)
        print(f"Saved {out} ({os.path.getsize(out) / 2**20:.1f} MB)")


if __name__ == "__main__":
    main()
