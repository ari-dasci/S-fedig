"""Convert Fed-ISIC-2019 to ArrayRecord bundles (leave-one-center-out, training-center validation)."""

import argparse
import io
import os
import sys
import time
from pathlib import Path

# Ensure repo root is on sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
from array_record.python import array_record_module
from PIL import Image

from fedig.data.fed_isic2019 import (
    FED_ISIC2019_CENTERS,
    FED_ISIC2019_CLASSES,
    FED_ISIC2019_PREPROCESS,
    FED_ISIC2019_PROTOCOL,
    FED_ISIC2019_SPLIT_SEED,
    FED_ISIC2019_VAL_FRACTION,
    center_holdout,
    resize_short_side_center_crop,
    resolve_fed_isic2019_dir,
)
from fedig.data.fl_datasource import encode_image_record

FED_ISIC2019_HF_TRAIN_URL = (
    "https://huggingface.co/datasets/flwrlabs/fed-isic2019/resolve/main/data/train-00000-of-00001.parquet"
)
FED_ISIC2019_HF_TEST_URL = (
    "https://huggingface.co/datasets/flwrlabs/fed-isic2019/resolve/main/data/test-00000-of-00001.parquet"
)


def _find_isic_parquet_files(dir_path: str) -> list[str]:
    """Find all parquet files in dir_path and its immediate subdirectories."""
    found = []
    if not os.path.isdir(dir_path):
        return found
    for root, _, files in os.walk(dir_path):
        for f in files:
            if f.endswith(".parquet") and ("train" in f or "test" in f or "isic" in f.lower()):
                found.append(os.path.join(root, f))
    return sorted(found)


def _load_isic_raw_from_parquet(parquet_paths: list[str]) -> dict[int, list[tuple[bytes, int]]]:
    """Load raw image bytes and labels grouped by center from Parquet file(s)."""
    import pyarrow.parquet as pq

    records_by_center: dict[int, list[tuple[bytes, int]]] = {c: [] for c in FED_ISIC2019_CENTERS}

    for p_path in parquet_paths:
        print(f"  Reading Fed-ISIC-2019 records from Parquet: {p_path} ...")
        table = pq.read_table(p_path)
        center_col = table["center"].to_pylist()
        labels_col = table["label"].to_pylist()
        images_col = table["image"].to_pylist()

        for c, lbl, img_entry in zip(center_col, labels_col, images_col):
            c_int = int(c)
            if c_int in records_by_center:
                if isinstance(img_entry, dict) and "bytes" in img_entry:
                    img_bytes = img_entry["bytes"]
                elif isinstance(img_entry, bytes):
                    img_bytes = img_entry
                else:
                    continue
                records_by_center[c_int].append((img_bytes, int(lbl)))

    return records_by_center


def _load_isic_raw_from_folders(data_dir: str) -> dict[int, list[tuple[bytes, int]]]:
    """Load raw image bytes and labels grouped by center from extracted directories."""
    records_by_center: dict[int, list[tuple[bytes, int]]] = {c: [] for c in FED_ISIC2019_CENTERS}
    for c in FED_ISIC2019_CENTERS:
        for c_dirname in [f"center_{c}", f"center{c}", str(c)]:
            cdir = os.path.join(data_dir, c_dirname)
            if os.path.isdir(cdir):
                for cls_idx in range(len(FED_ISIC2019_CLASSES)):
                    cls_name = FED_ISIC2019_CLASSES[cls_idx].lower()
                    for cls_dir_cand in [str(cls_idx), cls_name]:
                        cls_path = os.path.join(cdir, cls_dir_cand)
                        if os.path.isdir(cls_path):
                            for fname in sorted(os.listdir(cls_path)):
                                fpath = os.path.join(cls_path, fname)
                                try:
                                    with open(fpath, "rb") as f:
                                        b = f.read()
                                    if len(b) > 0:
                                        records_by_center[c].append((b, cls_idx))
                                except OSError:
                                    continue
    return records_by_center


def _process_image_to_uint8(img_bytes: bytes, target_size: int = 224) -> np.ndarray:
    """Decode image bytes to a (target_size, target_size, 3) uint8 centre crop of the short-side resize."""
    with Image.open(io.BytesIO(img_bytes)) as pil_img:
        return resize_short_side_center_crop(pil_img, target_size)


def _write_records(path: str, records: list[tuple[bytes, int]], image_size: int) -> None:
    writer = array_record_module.ArrayRecordWriter(path, "group_size:1")
    for img_b, lbl in records:
        writer.write(encode_image_record(_process_image_to_uint8(img_b, image_size), lbl))
    writer.close()
    print(f"  -> {path} ({os.path.getsize(path) / 2**20:.1f} MB, {len(records)} records)")


def _load_records(data_dir: str | None) -> tuple[dict[int, list[tuple[bytes, int]]], str, str | None]:
    """Raw (image bytes, label) records per center from parquet or folders, downloading them if missing."""
    resolved_src = resolve_fed_isic2019_dir(data_dir)
    target_search_dir = resolved_src or (
        os.path.abspath(os.path.expanduser(data_dir)) if data_dir else os.path.abspath("./data/fed_isic2019")
    )
    os.makedirs(target_search_dir, exist_ok=True)

    parquet_files = _find_isic_parquet_files(target_search_dir)
    records_by_center = None
    if parquet_files:
        records_by_center = _load_isic_raw_from_parquet(parquet_files)
    elif resolved_src and os.path.isdir(resolved_src):
        records_by_center = _load_isic_raw_from_folders(resolved_src)

    if not records_by_center or all(len(recs) == 0 for recs in records_by_center.values()):
        print("  Fed-ISIC-2019 source not found locally. Downloading from Hugging Face flwrlabs/fed-isic2019 ...")
        from scripts.download_datasets import _download_file

        p_train = os.path.join(target_search_dir, "train-00000-of-00001.parquet")
        p_test = os.path.join(target_search_dir, "test-00000-of-00001.parquet")
        ok_tr = _download_file(FED_ISIC2019_HF_TRAIN_URL, p_train)
        ok_te = _download_file(FED_ISIC2019_HF_TEST_URL, p_test)
        if not (ok_tr and ok_te):
            raise RuntimeError("Failed to download flwrlabs/fed-isic2019 from Hugging Face.")
        records_by_center = _load_isic_raw_from_parquet([p_train, p_test])
    return records_by_center, target_search_dir, resolved_src


def convert_fed_isic2019(
    data_dir: str | None = None,
    output_dir: str | None = None,
    image_size: int = 224,
    test_center: int | str = "all",
    val_fraction: float = FED_ISIC2019_VAL_FRACTION,
    split_seed: int = FED_ISIC2019_SPLIT_SEED,
    max_train_samples_per_center: int | None = None,
    max_eval_samples: int | None = None,
) -> None:
    """Pack Fed-ISIC-2019 for leave-one-center-out evaluation (one bundle per held-out test center).

    Writes ``fed_isic2019_center<t>_{train,val,test}.arrayrecord`` and ``fed_isic2019_center<t>_partition.npz``:
      * train: the five training centers (one client each) minus their validation holdout
      * val:   pooled class-stratified ``val_fraction`` holdout of every training center (model selection)
      * test:  the full held-out center
    The holdout is :func:`fedig.data.fed_isic2019.center_holdout`, identical to the in-memory loader.
    ``test_center="all"`` writes one bundle per center.
    """
    test_centers = FED_ISIC2019_CENTERS if str(test_center) == "all" else [int(test_center)]
    if any(t not in FED_ISIC2019_CENTERS for t in test_centers):
        raise ValueError(f"test_center {test_center} invalid. Must be 'all' or in {FED_ISIC2019_CENTERS}")

    records_by_center, target_search_dir, resolved_src = _load_records(data_dir)
    out_dir = output_dir or resolved_src or target_search_dir
    os.makedirs(out_dir, exist_ok=True)

    splits = {}
    for c in FED_ISIC2019_CENTERS:
        recs = records_by_center.get(c, [])[:max_train_samples_per_center]
        splits[c] = (recs, *center_holdout(np.array([lbl for _, lbl in recs]), c, val_fraction, split_seed))

    for t in test_centers:
        t0 = time.perf_counter()
        prefix = os.path.join(out_dir, f"fed_isic2019_center{t}")
        train_centers = [c for c in FED_ISIC2019_CENTERS if c != t]
        print("=" * 80)
        print(f"  Fed-ISIC-2019 -> ArrayRecord ({FED_ISIC2019_PROTOCOL})")
        print(f"  Output         : {prefix}_*")
        print(f"  Test center    : {t} (100%)")
        print(f"  Train centers  : {train_centers} ({val_fraction:.0%} of each held out for validation)")
        print(f"  Image size     : {image_size}x{image_size} uint8 (short side resize + centre crop)")
        print("=" * 80)

        train_records: list[tuple[bytes, int]] = []
        val_records: list[tuple[bytes, int]] = []
        offsets = [0]
        for c in train_centers:
            recs, tr_idx, va_idx = splits[c]
            train_records += [recs[i] for i in tr_idx]
            val_records += [recs[i] for i in va_idx]
            offsets.append(len(train_records))
            print(f"  Client center {c}: {len(tr_idx)} train / {len(va_idx)} val")

        _write_records(f"{prefix}_train.arrayrecord", train_records, image_size)
        _write_records(f"{prefix}_val.arrayrecord", val_records[:max_eval_samples], image_size)
        _write_records(f"{prefix}_test.arrayrecord", records_by_center.get(t, [])[:max_eval_samples], image_size)
        np.savez(
            f"{prefix}_partition.npz",
            indices=np.arange(len(train_records), dtype=np.int64),
            offsets=np.array(offsets, dtype=np.int64),
            protocol=FED_ISIC2019_PROTOCOL,
            test_center=t,
            train_centers=np.array(train_centers, dtype=np.int32),
            image_size=image_size,
            preprocess=FED_ISIC2019_PREPROCESS,
            val_fraction=val_fraction,
            split_seed=split_seed,
        )
        print(f"  Done in {time.perf_counter() - t0:.1f}s. Runs with --dataset fed_isic2019 --test-domain {t}")
    print(f"  --data-dir {out_dir} will use these bundles automatically.")


def main():
    parser = argparse.ArgumentParser(description="Repack Fed-ISIC-2019 into ArrayRecord files (leave-one-center-out)")
    parser.add_argument("--data-dir", type=str, default=None, help="Parquet files or center folders (auto-discover)")
    parser.add_argument("--output-dir", type=str, default=None, help="Output directory (defaults to data-dir)")
    parser.add_argument("--image-size", type=int, default=224, help="Spatial resolution (default: 224)")
    parser.add_argument(
        "--test-center",
        type=str,
        default="all",
        choices=["all", *map(str, FED_ISIC2019_CENTERS)],
        help="Held-out center, or 'all' to write one bundle per center (default: all)",
    )
    parser.add_argument("--val-fraction", type=float, default=FED_ISIC2019_VAL_FRACTION, help="Per-center holdout")
    parser.add_argument("--split-seed", type=int, default=FED_ISIC2019_SPLIT_SEED, help="Seed of the holdout split")
    parser.add_argument("--max-train-samples", type=int, default=None, help="Optional sample cap per center")
    parser.add_argument("--max-eval-samples", type=int, default=None, help="Optional sample cap for eval splits")
    args = parser.parse_args()
    convert_fed_isic2019(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        image_size=args.image_size,
        test_center=args.test_center,
        val_fraction=args.val_fraction,
        split_seed=args.split_seed,
        max_train_samples_per_center=args.max_train_samples,
        max_eval_samples=args.max_eval_samples,
    )


if __name__ == "__main__":
    main()
