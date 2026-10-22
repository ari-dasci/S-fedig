"""Batch runner executing Optuna sweeps for several methods x datasets (options as in ``sweeps.sweep``)."""

import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sweeps.sweep import build_parser, run_from_args  # noqa: E402


def main() -> None:
    args = build_parser(multi=True).parse_args()
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    datasets = [d.strip() for d in args.datasets.split(",") if d.strip()]
    print(f"Sweeping methods={methods} on datasets={datasets}")
    for dataset in datasets:
        for method in methods:
            print(f"\n>>> Sweep method={method} dataset={dataset}")
            try:
                run_from_args(args, method, dataset)
            except Exception:
                traceback.print_exc()
    print("\nAll requested sweeps have finished.")


if __name__ == "__main__":
    main()
