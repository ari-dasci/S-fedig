"""Colored MNIST pilot: does a penalty strength / CNN / batch size reach shape accuracy, before committing to a sweep?

FedAvg should stay on colour (train envs ~85%, test ~10%). A method that learned shape scores near 75% on every
environment. Inverted-colour models score high on test but fail the training environments, so test accuracy alone is
not evidence of shape.

Selection does not affect training, so every selection metric replays from one run's per-environment history (see
``SELECTIONS``): test-free mean accuracy and worst training environment, then the worst of (env 0, env 1, test holdout).
Comparing hyperparameters under one metric takes its own sweep. Loss-based selection also needs a sweep, because the
validation loss logged here includes the test holdout.

``--strengths`` are V-REx weights ``w``; FedIG runs the same strength as ``mu = 1 / (8 w)``, which gives both methods the
same client weights at K = 2. Results append to ``--out`` (JSONL) and finished runs are skipped on restart.

    uv run python scripts/pilot_cmnist.py --models simple_cnn,flat_cnn --batch-sizes 64,1024,4096 --rounds 5000
    uv run python scripts/pilot_cmnist.py ... --shard 0/4   # one of 4 parallel jobs sharing --out
    uv run python scripts/pilot_cmnist.py ... --summary     # print the table without training
"""

import argparse
import itertools
import json
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fedig.config import ExperimentConfig  # noqa: E402
from fedig.training.runner import run_training  # noqa: E402


class HistoryLogger:
    """Minimal logger for ``run_training``: keeps per-environment accuracy at every evaluation."""

    def __init__(self) -> None:
        self.rows: list[dict[str, float]] = []

    def log(self, payload: dict[str, Any], step: int | None = None) -> None:
        if "val/group_2_acc" in payload:
            self.rows.append(
                {
                    "step": int(step or 0),
                    "env0": float(payload["val/group_0_acc"]),
                    "env1": float(payload["val/group_1_acc"]),
                    "holdout": float(payload["val/group_2_acc"]),
                    "wga": float(payload["val/wga"]),
                    "test": float(payload["test/acc"]),
                    "val_loss_with_holdout": float(payload["val_loss"]),
                }
            )

    def log_summary(self, _: dict[str, Any]) -> None:
        pass


def method_grid(strengths: list[float], lambda_mins: list[float], betas: list[float]) -> list[dict[str, Any]]:
    """FedAvg plus FedIG and V-REx at every penalty strength."""
    grid: list[dict[str, Any]] = [{"name": "fedavg", "method": "fedavg", "params": {}}]
    for w in strengths:
        grid.append({"name": f"vrex_w{w:g}", "method": "vrex", "params": {"variance_weight": w}})
        for lambda_min, beta in itertools.product(lambda_mins, betas):
            params = {"mu": 1.0 / (8.0 * w), "lambda_min": lambda_min, "beta": beta}
            grid.append({"name": f"fedig_w{w:g}_lm{lambda_min:g}_b{beta:g}", "method": "fedig", "params": params})
    return grid


def run_key(run: dict[str, Any]) -> str:
    return "|".join(str(run[k]) for k in ("name", "model", "batch_size", "learning_rate", "rounds", "seed"))


def build_runs(args: argparse.Namespace) -> list[dict[str, Any]]:
    grid = method_grid(_floats(args.strengths), _floats(args.lambda_mins), _floats(args.betas))
    return [
        {**m, "model": model, "batch_size": bs, "learning_rate": lr, "rounds": args.rounds, "seed": seed}
        for m, model, bs, lr, seed in itertools.product(
            grid, args.models.split(","), _ints(args.batch_sizes), _floats(args.lrs), _ints(args.seeds)
        )
    ]


def _floats(text: str) -> list[float]:
    return [float(v) for v in text.split(",")]


def _ints(text: str) -> list[int]:
    return [int(v) for v in text.split(",")]


def train(run: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    steps = {"epochs": run["rounds"]} if run["method"] == "vrex" else {"rounds": run["rounds"]}
    config = ExperimentConfig(
        method=run["method"],
        dataset="irm_prob_colored_mnist",
        model=run["model"],
        batch_size=run["batch_size"],
        learning_rate=run["learning_rate"],
        weight_decay=args.weight_decay,
        seed=run["seed"],
        eval_every=args.eval_every,
        val_source="test_holdout",
        test_holdout_fraction=args.test_holdout_fraction,
        precision=args.precision,
        eval_test_always=True,
        no_log=True,
        data_dir=args.data_dir,
        **steps,
        **run["params"],
    )
    history = HistoryLogger()
    start = time.time()
    results = run_training(config, logger=history)
    return {
        **run,
        "seconds": round(time.time() - start, 1),
        "best_round": results["best_round"],
        "history": history.rows,
    }


# Checkpoint score under each selection metric; the first two never read the test environment.
SELECTIONS: dict[str, Callable[[dict[str, float]], float]] = {
    "mean acc": lambda h: (h["env0"] + h["env1"]) / 2,
    "worst train env": lambda h: min(h["env0"], h["env1"]),
    "test holdout wga": lambda h: h["wga"],
}


def summarize(rows: list[dict[str, Any]]) -> None:
    """One line per finished run: the score, test accuracy and round selected by each metric, then the last test."""
    print(f"{'run':<34}{'model':<12}{'bs':>6}{'lr':>8}{'seed':>5} | " + " | ".join(SELECTIONS) + " | last test")
    for r in sorted(rows, key=lambda r: (r["model"], r["batch_size"], r["name"], r["learning_rate"], r["seed"])):
        selected = []
        for score in SELECTIONS.values():
            best = max(r["history"], key=score)  # the first of ties, as EvalTracker
            selected.append(f"{score(best):.3f} test {best['test']:.3f} @{best['step']}")
        print(
            f"{r['name']:<34}{r['model']:<12}{r['batch_size']:>6}{r['learning_rate']:>8.0e}{r['seed']:>5} | "
            + " | ".join(selected)
            + f" | {r['history'][-1]['test']:.3f}"
        )


def read_rows(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines()] if path.is_file() else []


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--models", default="simple_cnn,flat_cnn")
    p.add_argument("--batch-sizes", default="64,1024,4096", help="Per client")
    p.add_argument("--strengths", default="100,1000", help="V-REx weights w; FedIG uses mu = 1 / (8 w)")
    p.add_argument("--lambda-mins", default="-20", help="FedIG lambda_min")
    p.add_argument("--betas", default="0.9", help="FedIG lambda momentum")
    p.add_argument("--lrs", default="1e-3")
    p.add_argument("--seeds", default="0")
    p.add_argument("--rounds", type=int, default=5000)
    p.add_argument("--eval-every", type=int, default=100)
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--test-holdout-fraction", type=float, default=0.05)
    p.add_argument("--precision", default="float32", choices=["bfloat16", "float32"])
    p.add_argument("--data-dir", default=None)
    p.add_argument("--out", default="results/pilot_cmnist.jsonl")
    p.add_argument("--shard", default="0/1", help="i/n: run every n-th grid entry, for parallel jobs")
    p.add_argument("--summary", action="store_true", help="Only print the table of finished runs")
    args = p.parse_args()

    out = Path(args.out)
    if args.summary:
        summarize(read_rows(out))
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    index, count = (int(v) for v in args.shard.split("/"))
    runs = build_runs(args)[index::count]
    for run in runs:
        if run_key(run) in {run_key(r) for r in read_rows(out)}:
            continue
        print(f"[pilot] {run_key(run)}", flush=True)
        row = train(run, args)
        with out.open("a") as f:  # one short append per finished run, safe for parallel shards
            f.write(json.dumps(row) + "\n")
        summarize([row])
    summarize(read_rows(out))


if __name__ == "__main__":
    main()
