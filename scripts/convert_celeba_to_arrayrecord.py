"""Pack CelebA (``flwrlabs/celeba`` parquet shards) into uint8 ArrayRecord files for the Blond_Hair/Male benchmark.

Writes into ``--output-dir`` (default: the CelebA directory):
  - celeba_{train,val,test}.arrayrecord  official splits, Group DRO preprocessing (center crop 178, resize)
  - celeba_partition.npz                 per-split group ids g = 2*Blond_Hair + Male, plus protocol metadata

Federated clients are formed at load time (``fedig.data.celeba``), so one bundle serves every seed and skew mode.
"""

import argparse
import concurrent.futures
import glob
import os
import sys
import time
from collections.abc import Iterator
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from fedig.data.celeba import (
    CELEBA_CENTER_CROP,
    CELEBA_PARQUET_DIR,
    CELEBA_PREPROCESS,
    CELEBA_PROTOCOL,
    CELEBA_SPURIOUS,
    CELEBA_TARGET,
    celeba_groups,
    resolve_celeba_dir,
)
from fedig.data.spurious import resize_rgb_uint8, write_image_records

SPLITS = {"train": "train", "val": "valid", "test": "test"}  # our name -> parquet shard prefix


def _shards(root: str, prefix: str) -> list[str]:
    return sorted(glob.glob(os.path.join(root, CELEBA_PARQUET_DIR, f"{prefix}-*.parquet")))


def _iter_split(
    shards: list[str], image_size: int, max_samples: int | None, groups_out: list[np.ndarray], workers: int
) -> Iterator[tuple[np.ndarray, int]]:
    """Yield preprocessed (image, Blond_Hair) pairs in shard order; group ids are appended to ``groups_out``."""
    import pyarrow.parquet as pq

    remaining = max_samples
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        for shard in shards:
            for batch in pq.ParquetFile(shard).iter_batches(
                batch_size=1024, columns=["image", CELEBA_TARGET, CELEBA_SPURIOUS]
            ):
                cols = batch.to_pydict()
                n = len(cols[CELEBA_TARGET]) if remaining is None else min(remaining, len(cols[CELEBA_TARGET]))
                blond = np.asarray(cols[CELEBA_TARGET][:n], np.int32)
                groups_out.append(celeba_groups(blond, np.asarray(cols[CELEBA_SPURIOUS][:n], np.int32)))
                images = ex.map(
                    lambda im: resize_rgb_uint8(im["bytes"], image_size, CELEBA_CENTER_CROP), cols["image"][:n]
                )
                yield from zip(images, blond.tolist())
                if remaining is not None:
                    remaining -= n
                    if remaining <= 0:
                        return


def convert_celeba(
    data_dir: str | None = None,
    output_dir: str | None = None,
    image_size: int = 224,
    max_samples: int | None = None,
    workers: int = 16,
) -> str:
    """Write the CelebA bundle; returns the output directory."""
    root = resolve_celeba_dir(data_dir)
    if root is None or not _shards(root, "train"):
        raise FileNotFoundError(
            f"CelebA parquet shards not found (looked for {CELEBA_PARQUET_DIR}/train-*.parquet). "
            "Run: uv run python scripts/download_datasets.py --dataset celeba"
        )
    out_dir = output_dir or root
    os.makedirs(out_dir, exist_ok=True)
    print(f"CelebA -> ArrayRecord ({CELEBA_PROTOCOL}): {root} -> {out_dir}, {image_size}x{image_size} uint8")

    t0 = time.perf_counter()
    meta: dict[str, np.ndarray] = {}
    for name, prefix in SPLITS.items():
        groups: list[np.ndarray] = []
        path = os.path.join(out_dir, f"celeba_{name}.arrayrecord")
        write_image_records(path, _iter_split(_shards(root, prefix), image_size, max_samples, groups, workers))
        meta[f"{name}_groups"] = np.concatenate(groups) if groups else np.zeros(0, np.int32)
        counts = np.bincount(meta[f"{name}_groups"], minlength=4)
        print(f"  {name}: groups (nonblond F, nonblond M, blond F, blond M) = {counts.tolist()}")

    n_train = len(meta["train_groups"])
    np.savez(
        os.path.join(out_dir, "celeba_partition.npz"),
        indices=np.arange(n_train, dtype=np.int64),
        offsets=np.array([0, n_train], dtype=np.int64),
        protocol=CELEBA_PROTOCOL,
        preprocess=CELEBA_PREPROCESS,
        image_size=image_size,
        target=CELEBA_TARGET,
        spurious=CELEBA_SPURIOUS,
        **meta,
    )
    print(f"  Done in {time.perf_counter() - t0:.1f}s. Runs with --dataset celeba --data-dir {out_dir}")
    return out_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Pack CelebA parquet shards into uint8 ArrayRecord files.")
    parser.add_argument("--data-dir", type=str, default=None, help="CelebA directory (auto-discover).")
    parser.add_argument("--output-dir", type=str, default=None, help="Output directory (defaults to data-dir).")
    parser.add_argument("--image-size", type=int, default=224, help="Spatial resolution (default: 224).")
    parser.add_argument("--max-samples", type=int, default=None, help="Optional cap per split (smoke tests).")
    parser.add_argument("--workers", type=int, default=16, help="Decode/resize threads.")
    args = parser.parse_args()
    convert_celeba(args.data_dir, args.output_dir, args.image_size, args.max_samples, args.workers)


if __name__ == "__main__":
    main()
