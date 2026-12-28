"""Convert VLCS into physically contiguous ArrayRecord files and CSR partitions.

Creates, per held-out test domain (DomainBed leave-one-domain-out, training-domain validation):
  - <output_dir>/vlcs_<test>_train.arrayrecord  (3 training domains minus their validation holdout)
  - <output_dir>/vlcs_<test>_partition.npz      (CSR client offsets + protocol metadata)
  - <output_dir>/vlcs_<test>_val.arrayrecord    (pooled holdout of the training domains)
  - <output_dir>/vlcs_<test>_test.arrayrecord   (the full held-out domain)
where <test> is the lowercased domain name (e.g. ``vlcs_voc2007_train.arrayrecord``).
"""

import argparse
import os
import sys
from pathlib import Path

# Ensure repo root is on sys.path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from fedig.data.domainbed import (
    DOMAINBED_SPLIT_SEED,
    DOMAINBED_VAL_FRACTION,
    convert_domainbed_to_arrayrecord,
    read_domain_records,
)
from fedig.data.vlcs import VLCS_DOMAIN_SIZES, VLCS_DOMAINS, VLCS_SPEC, resolve_vlcs_dir


def convert_vlcs(
    data_dir: str | None = None,
    output_dir: str | None = None,
    image_size: int = 224,
    test_domain: str = "VOC2007",
    val_fraction: float = DOMAINBED_VAL_FRACTION,
    split_seed: int = DOMAINBED_SPLIT_SEED,
    max_train_samples_per_domain: int | None = None,
    max_eval_samples: int | None = None,
) -> None:
    """Pack VLCS for one held-out test domain following the DomainBed protocol.

    Reads the ``<domain>/<class>/*.jpg`` folders (downloading the DomainBed release when none are found) and
    writes the bundle with :func:`fedig.data.domainbed.convert_domainbed_to_arrayrecord`.
    """
    test_domain = VLCS_SPEC.canonical_domain(test_domain)
    resolved_src = resolve_vlcs_dir(data_dir)
    if resolved_src is None:
        from scripts.data.download_datasets import download_vlcs, get_default_data_dir

        print("  VLCS source not found locally. Downloading the DomainBed release ...")
        root = os.path.abspath(os.path.expanduser(data_dir)) if data_dir else get_default_data_dir()
        resolved_src = resolve_vlcs_dir(download_vlcs(root))
        if resolved_src is None:
            raise RuntimeError(f"VLCS domain folders not found after downloading into {root}.")

    records_by_domain = read_domain_records(VLCS_SPEC, resolved_src)
    for d, expected in VLCS_DOMAIN_SIZES.items():
        n = len(records_by_domain[d])
        if abs(n - expected) > 0.05 * expected:
            print(f"  [WARNING] {d}: {n} images, the DomainBed release has {expected}.")
    if all(len(recs) == 0 for recs in records_by_domain.values()):
        raise RuntimeError(f"No VLCS images found in {resolved_src}.")

    convert_domainbed_to_arrayrecord(
        VLCS_SPEC,
        records_by_domain,
        output_dir or resolved_src,
        test_domain,
        image_size=image_size,
        val_fraction=val_fraction,
        split_seed=split_seed,
        max_train_samples_per_domain=max_train_samples_per_domain,
        max_eval_samples=max_eval_samples,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Repack VLCS into ArrayRecord files (DomainBed protocol).")
    parser.add_argument("--data-dir", type=str, default=None, help="VLCS domain folders (auto-discover).")
    parser.add_argument("--output-dir", type=str, default=None, help="Output directory (defaults to data-dir).")
    parser.add_argument("--image-size", type=int, default=224, help="Spatial resolution (default: 224).")
    parser.add_argument(
        "--test-domain",
        type=str,
        default="all",
        help=f"Held-out domain ({', '.join(VLCS_DOMAINS)}, case-insensitive), or 'all' (default: all).",
    )
    parser.add_argument("--val-fraction", type=float, default=DOMAINBED_VAL_FRACTION, help="Per-domain holdout.")
    parser.add_argument("--split-seed", type=int, default=DOMAINBED_SPLIT_SEED, help="Seed of the holdout split.")
    parser.add_argument("--max-train-samples", type=int, default=None, help="Optional cap per training domain.")
    parser.add_argument("--max-eval-samples", type=int, default=None, help="Optional cap for val and test.")
    args = parser.parse_args()

    for test_domain in VLCS_DOMAINS if args.test_domain.lower() == "all" else [args.test_domain]:
        convert_vlcs(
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
