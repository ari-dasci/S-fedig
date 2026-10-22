"""Convert FLamby Fed-ISIC-2019 dataset to Google ArrayRecord format with CSR partitioning."""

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


def convert_fed_isic2019(
    data_dir: str | None = None,
    output_dir: str | None = None,
    image_size: int = 224,
    test_center: int = 5,
    val_center: int = 4,
    max_train_samples_per_center: int | None = None,
    max_eval_samples: int | None = None,
    seed: int = 42,
) -> None:
    """Convert Fed-ISIC-2019 dataset into contiguous ArrayRecord and CSR NPZ files.

    Args:
        data_dir: Root directory or directory containing Fed-ISIC-2019 files.
        output_dir: Output directory for ArrayRecord and NPZ files.
        image_size: Short-side resolution; the centred square is stored (uint8 RGB, default: 224x224).
        test_center: Held-out center for testing (default: 5).
        val_center: Held-out center for validation / model selection (default: 4).
        max_train_samples_per_center: Optional cap on training samples per center.
        max_eval_samples: Optional cap on validation and test samples.
        seed: Random seed for deterministic sample shuffling.
    """
    try:
        test_center = int(test_center)
    except (ValueError, TypeError):
        pass
    try:
        val_center = int(val_center)
    except (ValueError, TypeError):
        pass

    if test_center not in FED_ISIC2019_CENTERS:
        raise ValueError(f"test_center {test_center} invalid. Must be in {FED_ISIC2019_CENTERS}")
    if val_center not in FED_ISIC2019_CENTERS or val_center == test_center:
        # Auto-adjust val_center if conflicting
        val_center = 4 if test_center != 4 else 5
        if val_center == test_center:
            val_center = 3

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

    # Download from Hugging Face flwrlabs/fed-isic2019 if not present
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

    out_dir = output_dir or resolved_src or target_search_dir
    os.makedirs(out_dir, exist_ok=True)

    train_centers = [c for c in FED_ISIC2019_CENTERS if c != test_center and c != val_center]

    print("=" * 80)
    print("  FED-ISIC-2019 -> ARRAYRECORD HIGH-PERFORMANCE REPACKER")
    print(f"  Source Directory : {target_search_dir}")
    print(f"  Output Directory : {out_dir}")
    print(f"  Test Center      : Center {test_center} (OOD test evaluation)")
    print(f"  Val Center       : Center {val_center} (OOD validation selection)")
    print(f"  Training Centers : Centers {train_centers} ({len(train_centers)} clients)")
    print(f"  Image Size       : {image_size}x{image_size} (uint8 RGB, short side resize + centre crop)")
    print("=" * 80)

    # Standard filenames
    train_ar_path = os.path.join(out_dir, "fed_isic2019_train.arrayrecord")
    train_csr_path = os.path.join(out_dir, "fed_isic2019_partition.npz")
    val_ar_path = os.path.join(out_dir, "fed_isic2019_val.arrayrecord")
    test_ar_path = os.path.join(out_dir, "fed_isic2019_test.arrayrecord")

    # Center-specific filenames
    c_train_ar_path = os.path.join(out_dir, f"fed_isic2019_center{test_center}_train.arrayrecord")
    c_train_csr_path = os.path.join(out_dir, f"fed_isic2019_center{test_center}_partition.npz")
    c_val_ar_path = os.path.join(out_dir, f"fed_isic2019_center{test_center}_val.arrayrecord")
    c_test_ar_path = os.path.join(out_dir, f"fed_isic2019_center{test_center}_test.arrayrecord")

    # 1. Training Shards (100% of samples for each training center)
    print(f"\n[1/3] Packing Training Centers {train_centers} ({len(train_centers)} clients) ...")
    t0 = time.perf_counter()
    writer_train = array_record_module.ArrayRecordWriter(train_ar_path, "group_size:1")
    client_offsets = [0]
    total_train_records = 0

    for c_idx, center_id in enumerate(train_centers):
        center_recs = records_by_center.get(center_id, [])
        n_c = len(center_recs)
        if max_train_samples_per_center is not None:
            n_c = min(n_c, max_train_samples_per_center)
            center_recs = center_recs[:n_c]

        print(f"  Writing Client {c_idx} (Center {center_id}): {n_c} records ...")
        t_c0 = time.perf_counter()
        for img_b, lbl in center_recs:
            img_arr = _process_image_to_uint8(img_b, image_size)
            writer_train.write(encode_image_record(img_arr, lbl))

        total_train_records += n_c
        client_offsets.append(total_train_records)
        elapsed_c = time.perf_counter() - t_c0
        print(f"    Completed Center {center_id} in {elapsed_c:.1f}s")

    writer_train.close()
    elapsed_train = time.perf_counter() - t0
    print(f"  Training set packed: {total_train_records} total records in {elapsed_train:.1f}s")

    # Save CSR partition metadata
    indices_flat = np.arange(total_train_records, dtype=np.int64)
    offsets_arr = np.array(client_offsets, dtype=np.int64)
    np.savez_compressed(
        train_csr_path,
        indices=indices_flat,
        offsets=offsets_arr,
        client_offsets=offsets_arr,
        num_clients=len(train_centers),
        total_samples=total_train_records,
        test_center=test_center,
        val_center=val_center,
        train_centers=np.array(train_centers, dtype=np.int32),
        image_size=image_size,
        preprocess=FED_ISIC2019_PREPROCESS,
    )
    print(f"  Saved partition offsets NPZ: {train_csr_path} -> offsets: {client_offsets}")

    # 2. Validation Split (Center val_center)
    print(f"\n[2/3] Packing Validation Split (Center {val_center}) ...")
    t_val0 = time.perf_counter()
    val_records = records_by_center.get(val_center, [])
    if max_eval_samples is not None:
        val_records = val_records[:max_eval_samples]
    writer_val = array_record_module.ArrayRecordWriter(val_ar_path, "group_size:1")
    for img_b, lbl in val_records:
        img_arr = _process_image_to_uint8(img_b, image_size)
        writer_val.write(encode_image_record(img_arr, lbl))
    writer_val.close()
    elapsed_val = time.perf_counter() - t_val0
    print(f"  Validation set packed: {len(val_records)} records in {elapsed_val:.1f}s")

    # 3. Test Split (Center test_center)
    print(f"\n[3/3] Packing Test Split (Center {test_center}) ...")
    t_test0 = time.perf_counter()
    test_records = records_by_center.get(test_center, [])
    if max_eval_samples is not None:
        test_records = test_records[:max_eval_samples]
    writer_test = array_record_module.ArrayRecordWriter(test_ar_path, "group_size:1")
    for img_b, lbl in test_records:
        img_arr = _process_image_to_uint8(img_b, image_size)
        writer_test.write(encode_image_record(img_arr, lbl))
    writer_test.close()
    elapsed_test = time.perf_counter() - t_test0
    print(f"  Test set packed: {len(test_records)} records in {elapsed_test:.1f}s")

    # Copy / hardlink to center-specific names if distinct
    for src_f, dst_f in [
        (train_ar_path, c_train_ar_path),
        (train_csr_path, c_train_csr_path),
        (val_ar_path, c_val_ar_path),
        (test_ar_path, c_test_ar_path),
    ]:
        if src_f != dst_f:
            try:
                if os.path.exists(dst_f):
                    os.remove(dst_f)
                os.link(src_f, dst_f)
            except OSError:
                import shutil

                shutil.copyfile(src_f, dst_f)

    print("\n" + "=" * 80)
    print("  CONVERSION COMPLETE")
    print(f"  Output Directory : {out_dir}")
    print(f"  Train ArrayRecord: {train_ar_path} ({total_train_records} samples across {len(train_centers)} clients)")
    print(f"  CSR Partition NPZ: {train_csr_path}")
    print(f"  Val ArrayRecord  : {val_ar_path} ({len(val_records)} samples from Center {val_center})")
    print(f"  Test ArrayRecord : {test_ar_path} ({len(test_records)} samples from Center {test_center})")
    print("=" * 80)


def main():
    parser = argparse.ArgumentParser(description="Convert Fed-ISIC-2019 to ArrayRecord format")
    parser.add_argument("--data-dir", type=str, default=None, help="Root directory for fed_isic2019 dataset")
    parser.add_argument("--output-dir", type=str, default=None, help="Output directory for ArrayRecord files")
    parser.add_argument(
        "--image-size", type=int, default=224, help="Spatial resolution for resized images (default: 224)"
    )
    parser.add_argument("--test-center", type=int, default=5, help="Held-out center for testing (default: 5)")
    parser.add_argument("--val-center", type=int, default=4, help="Held-out center for validation (default: 4)")
    parser.add_argument("--max-train-samples", type=int, default=None, help="Optional sample cap per training center")
    parser.add_argument("--max-eval-samples", type=int, default=None, help="Optional sample cap for eval splits")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")

    args = parser.parse_args()
    convert_fed_isic2019(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        image_size=args.image_size,
        test_center=args.test_center,
        val_center=args.val_center,
        max_train_samples_per_center=args.max_train_samples,
        max_eval_samples=args.max_eval_samples,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
