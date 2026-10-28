"""Convert prepared Covid-CXR folders into physically contiguous ArrayRecord files and CSR partitions.

Run ``scripts/prepare_covid_cxr.py`` first (it builds ``<root>/<domain>/<negative|positive>/*.png`` from the raw
downloads). Creates, per held-out test domain (DomainBed leave-one-domain-out, training-domain validation):
  - <output_dir>/covid_cxr_<test>_train.arrayrecord  (4 training sources minus their validation holdout)
  - <output_dir>/covid_cxr_<test>_partition.npz      (CSR client offsets + protocol metadata)
  - <output_dir>/covid_cxr_<test>_val.arrayrecord    (pooled holdout of the training sources)
  - <output_dir>/covid_cxr_<test>_test.arrayrecord   (the full held-out source)
"""

import argparse
import sys
from pathlib import Path

# Ensure repo root is on sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fedig.data.covid_cxr import COVID_CXR_DOMAINS, COVID_CXR_PAPER_SIZES, COVID_CXR_SPEC, resolve_covid_cxr_dir
from fedig.data.domainbed import (
    DOMAINBED_SPLIT_SEED,
    DOMAINBED_VAL_FRACTION,
    convert_domainbed_to_arrayrecord,
    read_domain_records,
)


def read_covid_cxr_records(data_dir: str | None = None) -> tuple[str, dict[str, list[tuple[bytes, int]]]]:
    """Encoded images and labels of every prepared source: ``(resolved_dir, records_by_domain)``."""
    resolved_src = resolve_covid_cxr_dir(data_dir)
    if resolved_src is None:
        raise RuntimeError(
            "Covid-CXR domain folders not found. Download the five sources and run scripts/prepare_covid_cxr.py first."
        )
    records_by_domain = read_domain_records(COVID_CXR_SPEC, resolved_src)
    for d, recs in records_by_domain.items():
        print(f"  {d}: {len(recs)} images (Salaudeen et al.: {COVID_CXR_PAPER_SIZES[d]})")
    if all(len(recs) == 0 for recs in records_by_domain.values()):
        raise RuntimeError(f"No Covid-CXR images found in {resolved_src}.")
    return resolved_src, records_by_domain


def convert_covid_cxr_bundles(
    data_dir: str | None,
    test_domains: list[str],
    output_dir: str | None = None,
    image_size: int = 224,
    val_fraction: float = DOMAINBED_VAL_FRACTION,
    split_seed: int = DOMAINBED_SPLIT_SEED,
    max_train_samples_per_domain: int | None = None,
    max_eval_samples: int | None = None,
) -> None:
    """Write one bundle per held-out source, reading the prepared images once."""
    resolved_src, records_by_domain = read_covid_cxr_records(data_dir)
    for test_domain in test_domains:
        convert_domainbed_to_arrayrecord(
            COVID_CXR_SPEC,
            records_by_domain,
            output_dir or resolved_src,
            test_domain.strip(),
            image_size=image_size,
            val_fraction=val_fraction,
            split_seed=split_seed,
            max_train_samples_per_domain=max_train_samples_per_domain,
            max_eval_samples=max_eval_samples,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Repack Covid-CXR into ArrayRecord files (DomainBed protocol).")
    parser.add_argument("--data-dir", type=str, default=None, help="Prepared domain folders (auto-discover).")
    parser.add_argument("--output-dir", type=str, default=None, help="Output directory (defaults to data-dir).")
    parser.add_argument("--image-size", type=int, default=224, help="Spatial resolution (default: 224).")
    parser.add_argument(
        "--test-domain",
        type=str,
        default="all",
        help=f"Held-out source ({', '.join(COVID_CXR_DOMAINS)}), comma-separated list, or 'all' (default: all).",
    )
    parser.add_argument("--val-fraction", type=float, default=DOMAINBED_VAL_FRACTION, help="Per-domain holdout.")
    parser.add_argument("--split-seed", type=int, default=DOMAINBED_SPLIT_SEED, help="Seed of the holdout split.")
    parser.add_argument("--max-train-samples", type=int, default=None, help="Optional cap per training domain.")
    parser.add_argument("--max-eval-samples", type=int, default=None, help="Optional cap for val and test.")
    args = parser.parse_args()

    test_domains = COVID_CXR_DOMAINS if args.test_domain.lower() == "all" else args.test_domain.split(",")
    convert_covid_cxr_bundles(
        args.data_dir,
        test_domains,
        output_dir=args.output_dir,
        image_size=args.image_size,
        val_fraction=args.val_fraction,
        split_seed=args.split_seed,
        max_train_samples_per_domain=args.max_train_samples,
        max_eval_samples=args.max_eval_samples,
    )


if __name__ == "__main__":
    main()
