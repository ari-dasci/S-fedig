"""Convert PACS dataset into physically contiguous ArrayRecord files and CSR partitions.

Creates:
  - <output_dir>/pacs_train.arrayrecord (Training domains, e.g. art_painting, cartoon, photo)
  - <output_dir>/pacs_partition.npz    (CSR index with 3 clients)
  - <output_dir>/pacs_val.arrayrecord      (Pooled validation split from training domains)
  - <output_dir>/pacs_test.arrayrecord     (Held-out test domain, e.g. sketch)

This eliminates scattered disk reads and enables zero-copy out-of-core streaming
via Google Grain directly into H100 GPU HBM3 at thousands of communication rounds/sec.
"""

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

from fedig.data.fl_datasource import encode_image_record
from fedig.data.pacs import PACS_CLASSES, PACS_DOMAINS, resolve_pacs_dir

PACS_HF_PARQUET_URL = "https://huggingface.co/datasets/flwrlabs/pacs/resolve/main/data/train-00000-of-00001.parquet"


def _find_pacs_parquet(dir_path: str) -> str | None:
    """Find pacs parquet file in dir_path or immediate subdirectories."""
    candidates = [
        "pacs.parquet",
        "train-00000-of-00001.parquet",
        "PACS.parquet",
    ]
    for c in candidates:
        p = os.path.join(dir_path, c)
        if os.path.isfile(p):
            return p
    # Search one level deeper
    try:
        for entry in os.listdir(dir_path):
            sub_p = os.path.join(dir_path, entry)
            if os.path.isdir(sub_p):
                for c in candidates:
                    p = os.path.join(sub_p, c)
                    if os.path.isfile(p):
                        return p
    except OSError:
        pass
    return None


def _load_pacs_raw_from_parquet(
    parquet_path: str,
) -> dict[str, list[tuple[bytes, int]]]:
    """Load raw image bytes and labels grouped by domain from parquet."""
    import pyarrow.parquet as pq

    print(f"  Reading PACS records from Parquet: {parquet_path} ...")
    table = pq.read_table(parquet_path)
    domains_col = table["domain"].to_pylist()
    labels_col = table["label"].to_pylist()
    images_col = table["image"].to_pylist()

    records_by_domain: dict[str, list[tuple[bytes, int]]] = {d: [] for d in PACS_DOMAINS}
    for d, lbl, img_dict in zip(domains_col, labels_col, images_col):
        domain_key = d.lower()
        if domain_key in records_by_domain:
            img_bytes = img_dict["bytes"]
            records_by_domain[domain_key].append((img_bytes, int(lbl)))

    return records_by_domain


def _load_pacs_raw_from_folders(
    domain_root: str,
) -> dict[str, list[tuple[bytes, int]]]:
    """Load raw image bytes and labels grouped by domain from directory folders."""
    print(f"  Scanning PACS domain folders in: {domain_root} ...")
    records_by_domain: dict[str, list[tuple[bytes, int]]] = {d: [] for d in PACS_DOMAINS}

    try:
        subdirs_map = {d.lower(): d for d in os.listdir(domain_root) if os.path.isdir(os.path.join(domain_root, d))}
    except OSError:
        subdirs_map = {}

    class_to_idx = {c.lower(): i for i, c in enumerate(PACS_CLASSES)}

    for domain in PACS_DOMAINS:
        domain_actual = subdirs_map.get(domain.lower(), domain)
        domain_path = os.path.join(domain_root, domain_actual)
        if not os.path.isdir(domain_path):
            continue

        try:
            class_dirs = {c.lower(): c for c in os.listdir(domain_path) if os.path.isdir(os.path.join(domain_path, c))}
        except OSError:
            class_dirs = {}

        for cls_name, cls_idx in class_to_idx.items():
            cls_actual = class_dirs.get(cls_name)
            if not cls_actual:
                continue
            cdir = os.path.join(domain_path, cls_actual)
            try:
                fnames = sorted(os.listdir(cdir))
            except OSError:
                continue

            for fname in fnames:
                fpath = os.path.join(cdir, fname)
                try:
                    with open(fpath, "rb") as f:
                        b = f.read()
                    if len(b) > 0:
                        records_by_domain[domain].append((b, cls_idx))
                except OSError:
                    continue

    return records_by_domain


def _process_image_to_uint8(img_bytes: bytes, target_size: int) -> np.ndarray:
    """Decode image bytes and resize to (target_size, target_size, 3) uint8."""
    with Image.open(io.BytesIO(img_bytes)) as pil_img:
        resized = pil_img.convert("RGB").resize((target_size, target_size), Image.Resampling.BILINEAR)
        return np.asarray(resized, dtype=np.uint8)


def convert_pacs(
    data_dir: str | None = None,
    output_dir: str | None = None,
    image_size: int = 224,
    test_domain: str = "cartoon",
    val_fraction: float = 0.2,
    val_source: str = "target",
    max_train_samples_per_domain: int | None = None,
    max_eval_samples: int | None = None,
    seed: int = 42,
) -> None:
    """Convert PACS dataset into contiguous ArrayRecord and CSR files.

    Args:
        data_dir: Root directory or PACS directory.
        output_dir: Destination directory for ArrayRecord and NPZ files.
        image_size: Target spatial resolution for resized images (uint8 RGB).
        test_domain: Held-out domain for evaluation (default: 'cartoon').
        val_fraction: Fraction of records held out for validation (default: 0.2).
        val_source: Source of validation split ('target' for held-out from test domain,
            'train' for pooled from training domains).
        max_train_samples_per_domain: Optional sample cap per training domain.
        max_eval_samples: Optional cap on validation and test samples.
        seed: Random seed for deterministic splitting.
    """
    test_domain = test_domain.lower()
    val_source = val_source.lower()
    if test_domain not in PACS_DOMAINS:
        raise ValueError(f"test_domain '{test_domain}' is not valid. Choose from: {PACS_DOMAINS}")
    if val_source not in ("target", "train"):
        raise ValueError(f"val_source '{val_source}' is not valid. Choose from: ['target', 'train']")

    resolved_src = resolve_pacs_dir(data_dir)
    target_search_dir = resolved_src or (
        os.path.abspath(os.path.expanduser(data_dir)) if data_dir else os.path.abspath("./data/PACS")
    )

    parquet_file = _find_pacs_parquet(target_search_dir)
    records_by_domain = None

    if parquet_file and os.path.isfile(parquet_file):
        records_by_domain = _load_pacs_raw_from_parquet(parquet_file)
    elif resolved_src and os.path.isdir(resolved_src):
        records_by_domain = _load_pacs_raw_from_folders(resolved_src)

    # If neither found, attempt automatic download from Hugging Face flwrlabs/pacs
    if not records_by_domain or all(len(recs) == 0 for recs in records_by_domain.values()):
        print("  PACS source not found locally. Downloading from Hugging Face flwrlabs/pacs ...")
        from scripts.download_datasets import _download_file

        os.makedirs(target_search_dir, exist_ok=True)
        download_target = os.path.join(target_search_dir, "pacs.parquet")
        ok = _download_file(PACS_HF_PARQUET_URL, download_target)
        if not ok or not os.path.isfile(download_target):
            raise RuntimeError("Failed to download flwrlabs/pacs from Hugging Face.")
        records_by_domain = _load_pacs_raw_from_parquet(download_target)

    out_dir = output_dir or resolved_src or target_search_dir
    os.makedirs(out_dir, exist_ok=True)

    train_domains = [d for d in PACS_DOMAINS if d != test_domain]

    print("=" * 80)
    print("  PACS -> ARRAYRECORD HIGH-PERFORMANCE REPACKER")
    print(f"  Source Directory : {target_search_dir}")
    print(f"  Output Directory : {out_dir}")
    print(f"  Test Domain      : {test_domain}")
    print(f"  Training Domains : {train_domains} (3 clients)")
    print(f"  Image Size       : {image_size}x{image_size} (uint8 RGB)")
    print(f"  Validation Source: {val_source.upper()} ({val_fraction * 100:.1f}%)")
    print("=" * 80)

    # Output file paths
    train_ar_path = os.path.join(out_dir, "pacs_train.arrayrecord")
    train_csr_path = os.path.join(out_dir, "pacs_partition.npz")
    val_ar_path = os.path.join(out_dir, "pacs_val.arrayrecord")
    test_ar_path = os.path.join(out_dir, "pacs_test.arrayrecord")

    # Domain-specific filenames to allow multiple test domains to coexist
    domain_train_ar_path = os.path.join(out_dir, f"pacs_{test_domain}_train.arrayrecord")
    domain_train_csr_path = os.path.join(out_dir, f"pacs_{test_domain}_partition.npz")
    domain_val_ar_path = os.path.join(out_dir, f"pacs_{test_domain}_val.arrayrecord")
    domain_test_ar_path = os.path.join(out_dir, f"pacs_{test_domain}_test.arrayrecord")

    if val_source == "target":
        # 1. Split Validation & Test strictly from the Target Domain
        target_records = records_by_domain.get(test_domain, [])
        n_target = len(target_records)
        if max_eval_samples is not None:
            n_target = min(n_target, max_eval_samples)
            target_records = target_records[:n_target]

        rng_target = np.random.default_rng(seed + 9999)
        perm_target = rng_target.permutation(n_target)
        n_val = int(round(n_target * val_fraction)) if n_target > 1 and val_fraction > 0 else 0
        val_indices = perm_target[:n_val]
        clean_test_indices = perm_target[n_val:]

        val_records = [target_records[i] for i in val_indices]
        clean_test_records = [target_records[i] for i in clean_test_indices]

        # 2. Pack Training Shards (100% of data for each training client)
        print(f"\n[1/3] Packing Training Clients (Domains {train_domains}) ...")
        t0 = time.perf_counter()
        writer_train = array_record_module.ArrayRecordWriter(train_ar_path, "group_size:1")
        client_offsets = [0]
        total_train_records = 0

        for c_idx, d in enumerate(train_domains):
            domain_records = records_by_domain.get(d, [])
            n_domain = len(domain_records)
            if max_train_samples_per_domain is not None:
                n_domain = min(n_domain, max_train_samples_per_domain)
                domain_records = domain_records[:n_domain]

            print(f"  Writing Client {c_idx} (Domain '{d}'): {n_domain} train records (100% retained) ...")
            t_c0 = time.perf_counter()
            for img_b, lbl in domain_records:
                img_arr = _process_image_to_uint8(img_b, image_size)
                writer_train.write(encode_image_record(img_arr, lbl))

            total_train_records += n_domain
            client_offsets.append(total_train_records)
            elapsed_c = time.perf_counter() - t_c0
            print(f"    Completed Domain '{d}' in {elapsed_c:.1f}s")

        writer_train.close()
        elapsed_train = time.perf_counter() - t0

        # Save CSR Index
        indices_flat = np.arange(total_train_records, dtype=np.int64)
        offsets_arr = np.array(client_offsets, dtype=np.int64)
        np.savez(
            train_csr_path,
            indices=indices_flat,
            offsets=offsets_arr,
            test_domain=test_domain,
            train_domains=np.array(train_domains),
            val_source=val_source,
            image_size=image_size,
        )

        file_size_mb = os.path.getsize(train_ar_path) / (1024 * 1024)
        print(
            f"  -> Saved {train_ar_path} ({file_size_mb:.1f} MB, {total_train_records} records) in {elapsed_train:.1f}s"
        )
        print(f"  -> Saved {train_csr_path} (offsets: {client_offsets})")

        # 3. Pack Validation Shard (from held-out target domain)
        print(f"\n[2/3] Packing Target Domain Held-out Validation Split ({len(val_records)} samples) ...")
        t0_val = time.perf_counter()
        writer_val = array_record_module.ArrayRecordWriter(val_ar_path, "group_size:1")
        for img_b, lbl in val_records:
            img_arr = _process_image_to_uint8(img_b, image_size)
            writer_val.write(encode_image_record(img_arr, lbl))
        writer_val.close()
        val_size_mb = os.path.getsize(val_ar_path) / (1024 * 1024)
        print(
            f"  -> Saved {val_ar_path} ({val_size_mb:.1f} MB, {len(val_records)} records) in {time.perf_counter() - t0_val:.1f}s"
        )

        # 4. Pack Clean Test Shard (strictly disjoint from validation)
        print(f"\n[3/3] Packing Clean Test Split (Domain '{test_domain}': {len(clean_test_records)} samples) ...")
        t0_test = time.perf_counter()
        writer_test = array_record_module.ArrayRecordWriter(test_ar_path, "group_size:1")
        for img_b, lbl in clean_test_records:
            img_arr = _process_image_to_uint8(img_b, image_size)
            writer_test.write(encode_image_record(img_arr, lbl))
        writer_test.close()
        test_size_mb = os.path.getsize(test_ar_path) / (1024 * 1024)
        print(
            f"  -> Saved {test_ar_path} ({test_size_mb:.1f} MB, {len(clean_test_records)} records) in {time.perf_counter() - t0_test:.1f}s"
        )

    else:
        # Standard training-domain validation holdout
        print(f"\n[1/3] Packing Training Clients (Domains {train_domains}) ...")
        t0 = time.perf_counter()

        writer_train = array_record_module.ArrayRecordWriter(train_ar_path, "group_size:1")
        client_offsets = [0]
        total_train_records = 0
        all_val_records: list[tuple[np.ndarray, int]] = []

        for c_idx, d in enumerate(train_domains):
            domain_records = records_by_domain.get(d, [])
            n_domain = len(domain_records)
            if max_train_samples_per_domain is not None:
                n_domain = min(n_domain, max_train_samples_per_domain)
                domain_records = domain_records[:n_domain]

            rng = np.random.default_rng(seed + c_idx * 1000)
            perm = rng.permutation(n_domain)

            n_val = int(round(n_domain * val_fraction)) if n_domain > 1 and val_fraction > 0 else 0
            val_indices = perm[:n_val]
            train_indices = perm[n_val:]

            print(
                f"  Writing Client {c_idx} (Domain '{d}'): {len(train_indices)} train records, {len(val_indices)} val records ..."
            )
            t_c0 = time.perf_counter()

            for idx in train_indices:
                img_b, lbl = domain_records[idx]
                img_arr = _process_image_to_uint8(img_b, image_size)
                writer_train.write(encode_image_record(img_arr, lbl))

            total_train_records += len(train_indices)
            client_offsets.append(total_train_records)

            for idx in val_indices:
                img_b, lbl = domain_records[idx]
                img_arr = _process_image_to_uint8(img_b, image_size)
                all_val_records.append((img_arr, lbl))

            elapsed_c = time.perf_counter() - t_c0
            print(f"    Completed Domain '{d}' in {elapsed_c:.1f}s")

        writer_train.close()
        elapsed_train = time.perf_counter() - t0

        # Save CSR Index
        indices_flat = np.arange(total_train_records, dtype=np.int64)
        offsets_arr = np.array(client_offsets, dtype=np.int64)
        np.savez(
            train_csr_path,
            indices=indices_flat,
            offsets=offsets_arr,
            test_domain=test_domain,
            train_domains=np.array(train_domains),
            val_source=val_source,
            image_size=image_size,
        )

        file_size_mb = os.path.getsize(train_ar_path) / (1024 * 1024)
        print(
            f"  -> Saved {train_ar_path} ({file_size_mb:.1f} MB, {total_train_records} records) in {elapsed_train:.1f}s"
        )
        print(f"  -> Saved {train_csr_path} (offsets: {client_offsets})")

        # 2. Convert Validation Shard
        print(f"\n[2/3] Packing Pooled Validation Split ({len(all_val_records)} samples) ...")
        t0_val = time.perf_counter()
        if max_eval_samples is not None and len(all_val_records) > max_eval_samples:
            all_val_records = all_val_records[:max_eval_samples]

        writer_val = array_record_module.ArrayRecordWriter(val_ar_path, "group_size:1")
        for img_arr, lbl in all_val_records:
            writer_val.write(encode_image_record(img_arr, lbl))
        writer_val.close()
        val_size_mb = os.path.getsize(val_ar_path) / (1024 * 1024)
        print(
            f"  -> Saved {val_ar_path} ({val_size_mb:.1f} MB, {len(all_val_records)} records) in {time.perf_counter() - t0_val:.1f}s"
        )

        # 3. Convert Test Shard
        test_records = records_by_domain.get(test_domain, [])
        if max_eval_samples is not None:
            test_records = test_records[:max_eval_samples]
        n_test = len(test_records)
        print(f"\n[3/3] Packing Test Split (Domain '{test_domain}': {n_test} samples) ...")
        t0_test = time.perf_counter()

        writer_test = array_record_module.ArrayRecordWriter(test_ar_path, "group_size:1")
        for img_b, lbl in test_records:
            img_arr = _process_image_to_uint8(img_b, image_size)
            writer_test.write(encode_image_record(img_arr, lbl))
        writer_test.close()
        test_size_mb = os.path.getsize(test_ar_path) / (1024 * 1024)
        print(
            f"  -> Saved {test_ar_path} ({test_size_mb:.1f} MB, {n_test} records) in {time.perf_counter() - t0_test:.1f}s"
        )

    # If domain-specific files are different names, create copies or hardlinks
    if domain_train_ar_path != train_ar_path:
        import shutil

        shutil.copyfile(train_ar_path, domain_train_ar_path)
        shutil.copyfile(train_csr_path, domain_train_csr_path)
        shutil.copyfile(val_ar_path, domain_val_ar_path)
        shutil.copyfile(test_ar_path, domain_test_ar_path)

    print("\n" + "=" * 80)
    print("  PACS REPACKING COMPLETE!")
    print(f"  All sweeps and runs using --dataset pacs --data-dir {out_dir}")
    print("  will automatically utilize the zero-copy Grain out-of-core H100 pipeline.")
    print("=" * 80)


def main() -> None:
    parser = argparse.ArgumentParser(description="Repack PACS dataset into ArrayRecord format.")
    parser.add_argument(
        "--data-dir",
        type=str,
        default=None,
        help="Directory containing PACS parquet or domain folders (default: auto-discover).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Output directory for ArrayRecord files (defaults to data-dir).",
    )
    parser.add_argument(
        "--image-size",
        type=int,
        default=224,
        help="Spatial resolution for images (default: 224).",
    )
    parser.add_argument(
        "--test-domain",
        type=str,
        default="cartoon",
        choices=["art_painting", "cartoon", "photo", "sketch"],
        help="Held-out domain for testing (default: cartoon).",
    )
    parser.add_argument(
        "--val-fraction",
        type=float,
        default=0.2,
        help="Fraction held out for validation (default: 0.2).",
    )
    parser.add_argument(
        "--val-source",
        type=str,
        default="target",
        choices=["target", "train"],
        help="Validation split source ('target' held-out from test domain, 'train' from training domains) (default: target).",
    )
    parser.add_argument(
        "--max-train-samples",
        type=int,
        default=None,
        help="Optional sample cap per training domain.",
    )
    parser.add_argument(
        "--max-eval-samples",
        type=int,
        default=None,
        help="Optional sample cap for val and test splits.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for train/val split (default: 42).",
    )
    args = parser.parse_args()

    convert_pacs(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        image_size=args.image_size,
        test_domain=args.test_domain,
        val_fraction=args.val_fraction,
        val_source=args.val_source,
        max_train_samples_per_domain=args.max_train_samples,
        max_eval_samples=args.max_eval_samples,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
