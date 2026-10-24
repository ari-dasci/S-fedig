"""Export the best trial of each method's single-stage sweep (e.g. PACS) to ``configs/best_<dataset>.json``.

Pass the same study-defining options as the sweep (dataset, test domain, rounds, clients, batch size):

    uv run python scripts/export_best_configs.py --datasets pacs --test-domain cartoon --rounds 5120 --metric val_acc
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sweeps.sweep import build_parser, export_best_configs, fixed_params_of  # noqa: E402


def main() -> None:
    args = build_parser(multi=True).parse_args()
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    for dataset in (d.strip() for d in args.datasets.split(",") if d.strip()):
        export_best_configs(
            methods,
            dataset,
            storage=args.storage,
            output_config_file=args.output_config_file,
            fixed_params=fixed_params_of(args),
            model=args.model or "simple_cnn",
            clients=args.clients,
            rounds=args.epochs or args.rounds,
            metric=args.metric,
            batch_size=args.batch_size,
            eval_every=args.eval_every,
            rounds_per_step=args.rounds_per_step,
            skew_mode=args.skew_mode,
            input_mode=args.input_mode,
            env_partition=args.env_partition,
            val_source=args.val_source,
            test_holdout_fraction=args.test_holdout_fraction,
            test_domain=args.test_domain,
        )


if __name__ == "__main__":
    main()
