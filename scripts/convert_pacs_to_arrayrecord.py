"""Convert PACS dataset into physically contiguous ArrayRecord files and CSR partitions.

Creates, per held-out test domain (DomainBed leave-one-domain-out, training-domain validation):
  - <output_dir>/pacs_<test>_train.arrayrecord  (3 training domains minus their validation holdout)
  - <output_dir>/pacs_<test>_partition.npz      (CSR client offsets + protocol metadata)
  - <output_dir>/pacs_<test>_val.arrayrecord    (pooled holdout of the training domains)
  - <output_dir>/pacs_<test>_test.arrayrecord   (the full held-out domain)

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
from fedig.data.pacs import (
    PACS_CLASSES,
    PACS_DOMAINS,
    PACS_PROTOCOL,
    PACS_SPLIT_SEED,
    PACS_VAL_FRACTION,
    domainbed_holdout,
    resolve_pacs_dir,
)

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


def _write_records(path: str, records: list[tuple[bytes, int]], image_size: int) -> None:
    writer = array_record_module.ArrayRecordWriter(path, "group_size:1")
    for img_b, lbl in records:
        writer.write(encode_image_record(_process_image_to_uint8(img_b, image_size), lbl))
    writer.close()
    print(f"  -> {path} ({os.path.getsize(path) / 2**20:.1f} MB, {len(records)} records)")


def convert_pacs(
    data_dir: str | None = None,
    output_dir: str | None = None,
    image_size: int = 224,
    test_domain: str = "cartoon",
    val_fraction: float = PACS_VAL_FRACTION,
    split_seed: int = PACS_SPLIT_SEED,
    max_train_samples_per_domain: int | None = None,
    max_eval_samples: int | None = None,
) -> None:
    """Pack PACS for one held-out test domain following the DomainBed protocol.

    Writes ``pacs_<test_domain>_{train,val,test}.arrayrecord`` and ``pacs_<test_domain>_partition.npz``:
      * train: the three training domains (one client each) minus their validation holdout
      * val:   pooled ``val_fraction`` holdout of every training domain (model selection)
      * test:  the full held-out domain
    The holdout is :func:`fedig.data.pacs.domainbed_holdout`, identical to the in-memory loader.
    """
    test_domain = test_domain.lower()
    if test_domain not in PACS_DOMAINS:
        raise ValueError(f"test_domain '{test_domain}' is not valid. Choose from: {PACS_DOMAINS}")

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

    if not records_by_domain or all(len(recs) == 0 for recs in records_by_domain.values()):
        print("  PACS source not found locally. Downloading from Hugging Face flwrlabs/pacs ...")
        from scripts.download_datasets import _download_file

        os.makedirs(target_search_dir, exist_ok=True)
        download_target = os.path.join(target_search_dir, "pacs.parquet")
        if not _download_file(PACS_HF_PARQUET_URL, download_target) or not os.path.isfile(download_target):
            raise RuntimeError("Failed to download flwrlabs/pacs from Hugging Face.")
        records_by_domain = _load_pacs_raw_from_parquet(download_target)

    out_dir = output_dir or resolved_src or target_search_dir
    os.makedirs(out_dir, exist_ok=True)
    prefix = os.path.join(out_dir, f"pacs_{test_domain}")
    train_domains = [d for d in PACS_DOMAINS if d != test_domain]

    print("=" * 80)
    print(f"  PACS -> ArrayRecord ({PACS_PROTOCOL})")
    print(f"  Output         : {prefix}_*")
    print(f"  Test domain    : {test_domain} (100%)")
    print(f"  Train domains  : {train_domains} ({val_fraction:.0%} of each held out for validation)")
    print(f"  Image size     : {image_size}x{image_size} uint8, split_seed={split_seed}")
    print("=" * 80)

    t0 = time.perf_counter()
    train_records: list[tuple[bytes, int]] = []
    val_records: list[tuple[bytes, int]] = []
    offsets = [0]
    for d in train_domains:
        recs = records_by_domain.get(d, [])[:max_train_samples_per_domain]
        tr_idx, va_idx = domainbed_holdout(len(recs), d, val_fraction, split_seed)
        train_records += [recs[i] for i in tr_idx]
        val_records += [recs[i] for i in va_idx]
        offsets.append(len(train_records))
        print(f"  Client '{d}': {len(tr_idx)} train / {len(va_idx)} val")

    _write_records(f"{prefix}_train.arrayrecord", train_records, image_size)
    _write_records(f"{prefix}_val.arrayrecord", val_records[:max_eval_samples], image_size)
    _write_records(f"{prefix}_test.arrayrecord", records_by_domain.get(test_domain, [])[:max_eval_samples], image_size)
    np.savez(
        f"{prefix}_partition.npz",
        indices=np.arange(len(train_records), dtype=np.int64),
        offsets=np.array(offsets, dtype=np.int64),
        protocol=PACS_PROTOCOL,
        test_domain=test_domain,
        train_domains=np.array(train_domains),
        image_size=image_size,
        val_fraction=val_fraction,
        split_seed=split_seed,
    )
    print(f"  Done in {time.perf_counter() - t0:.1f}s. Runs with --dataset pacs --test-domain {test_domain}")
    print(f"  --data-dir {out_dir} will use this bundle automatically.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Repack PACS into ArrayRecord files (DomainBed protocol).")
    parser.add_argument("--data-dir", type=str, default=None, help="PACS parquet or domain folders (auto-discover).")
    parser.add_argument("--output-dir", type=str, default=None, help="Output directory (defaults to data-dir).")
    parser.add_argument("--image-size", type=int, default=224, help="Spatial resolution (default: 224).")
    parser.add_argument(
        "--test-domain",
        type=str,
        default="all",
        choices=["all", *PACS_DOMAINS],
        help="Held-out domain, or 'all' to write one bundle per domain (default: all).",
    )
    parser.add_argument("--val-fraction", type=float, default=PACS_VAL_FRACTION, help="Per-domain holdout.")
    parser.add_argument("--split-seed", type=int, default=PACS_SPLIT_SEED, help="Seed of the holdout split.")
    parser.add_argument("--max-train-samples", type=int, default=None, help="Optional cap per training domain.")
    parser.add_argument("--max-eval-samples", type=int, default=None, help="Optional cap for val and test.")
    args = parser.parse_args()

    for test_domain in PACS_DOMAINS if args.test_domain == "all" else [args.test_domain]:
        convert_pacs(
            data_dir=args.data_dir,
            output_dir=args.output_dir,
            image_size=args.image_size,
            test_domain=test_domain,
            val_fraction=args.val_fraction,
            split_seed=args.split_seed,
            max_train_samples_per_domain=args.max_train_samples,
            max_eval_samples=args.max_eval_samples,
        )


if __name__ == "__main__":
    main()
