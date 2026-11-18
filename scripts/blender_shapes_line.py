"""Accuracy on the line for the Blender shapes dataset: a model zoo of short runs, then probit ID-vs-OOD fits.

``run`` trains a fixed grid (FedAvg over model x learning rate x training-set size, plus a few penalty strengths of
FedIG / V-REx / FedIIR / FedSR) with W&B off and the test environments evaluated at every checkpoint, appending one
row per checkpoint to ``<out>/points.csv`` (rerunning resumes; unfinished runs are restarted). ``plot`` draws one
panel per test environment (x = probit ID accuracy, the mean over the training-environment holdouts; y = probit OOD
accuracy) and writes the least-squares probit fits to ``<out>/fits.csv``.

Usage::

    uv run python scripts/blender_shapes_line.py run [--variant occ_partial] [--quick]
    uv run python scripts/blender_shapes_line.py plot [--variant occ_partial]

``--variant`` reads ``data/blender_shapes_<variant>`` and writes ``results/blender_shapes_line/<variant>``; the base
dataset keeps ``data/blender_shapes`` and ``results/blender_shapes_line``.

``--quick`` is the CPU grid (simple_cnn only: on CPU, ResNet evaluation hits an XLA miscompile).
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fedig.config import ExperimentConfig  # noqa: E402
from fedig.data.blender_shapes import blender_shapes_test_envs, load_blender_shapes  # noqa: E402

METHODS = ("fedavg", "fedig", "vrex", "fediir", "fedsr")
DEGENERATE_MARGIN = 0.05  # ID macro accuracy below 0.5 + margin: a near-constant predictor, left out of the fits


@dataclass(frozen=True)
class Run:
    method: str
    model: str
    lr: float
    n: int | None  # training images per client (None: all)
    pretrained: bool = False
    params: tuple[tuple[str, float], ...] = field(default_factory=tuple)  # method hyperparameters

    @property
    def run_id(self) -> str:
        model = self.model + ("_pt" if self.pretrained else "")
        extra = "".join(f"-{k}{v:g}" for k, v in self.params)
        return f"{self.method}-{model}-lr{self.lr:g}-n{self.n or 'all'}{extra}"


def penalty_runs(model: str, lr: float, pretrained: bool = False) -> list[Run]:
    """Penalty strengths around the CMNIST winners (FedIG mu ~ V-REx weight 1 / (8 w) at K = 2)."""
    grid = {
        "fedig": [("mu", v) for v in (1.25e-2, 1.25e-3, 1.25e-4)],
        "vrex": [("variance_weight", v) for v in (10.0, 100.0, 1000.0)],
        "fediir": [("gamma", v) for v in (10.0, 1e3, 1e5)],
        "fedsr": [("l2r_coeff", v) for v in (1e-2, 1e-1)],
    }
    return [Run(m, model, lr, None, pretrained, (p,)) for m, ps in grid.items() for p in ps]


def build_grid(quick: bool) -> list[Run]:
    if quick:
        runs = [Run("fedavg", "simple_cnn", lr, n) for lr in (3e-4, 1e-3, 3e-3) for n in (250, 1000, None)]
        return runs + penalty_runs("simple_cnn", 1e-3)
    runs = []
    for model, pretrained in (("simple_cnn", False), ("resnet18", False), ("resnet18", True)):
        runs += [Run("fedavg", model, lr, n, pretrained) for lr in (1e-4, 3e-4, 1e-3, 3e-3) for n in (250, 1000, None)]
    return runs + penalty_runs("simple_cnn", 1e-3) + penalty_runs("resnet18", 3e-4, pretrained=True)


def make_config(run: Run, args: argparse.Namespace) -> ExperimentConfig:
    params: dict[str, Any] = dict(run.params)
    if run.method in ("fedig", "vrex", "fediir"):
        params["penalty_anneal_rounds"] = args.rounds // 4  # train without the penalty first, as IRM / V-REx
    if run.method == "fedig":
        params.update(beta=0.0, lambda_min=-500.0, use_projection=True)  # V-REx's update (the CMNIST setting)
    return ExperimentConfig(
        method=run.method,  # type: ignore[arg-type]
        model=run.model,  # type: ignore[arg-type]
        pretrained=run.pretrained,
        dataset="blender_shapes",
        samples_per_client=run.n,
        learning_rate=run.lr,
        weight_decay=args.weight_decay,
        rounds=args.rounds,
        epochs=args.rounds,
        eval_every=args.eval_every,
        batch_size=args.batch_size,
        precision=args.precision,
        seed=args.seed,
        data_dir=args.data_dir,
        eval_test_always=True,
        no_log=True,
        **params,
    )


def columns(train_envs: list[str], test_envs: list[str]) -> list[str]:
    cols = ["run_id", "method", "model", "pretrained", "lr", "n", "params", "seed", "round", "val_acc"]
    return cols + [f"id_{e}" for e in train_envs] + ["id_macro"] + [f"ood_{e}" for e in test_envs] + ["seconds"]


def read_points(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def cmd_run(args: argparse.Namespace) -> None:
    from fedig.training.runner import run_training

    data = load_blender_shapes(args.data_dir)
    train_envs = [str(e) for e in data["env_names"] if str(e).startswith("train_")]
    test_envs = blender_shapes_test_envs(data)
    del data
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "points.csv"
    cols = columns(train_envs, test_envs)

    # Keep finished runs only (a run is finished when its last round is in the file).
    rows = read_points(path)
    finished = {r["run_id"] for r in rows if int(r["round"]) == args.rounds and int(r["seed"]) == args.seed}
    rows = [r for r in rows if r["run_id"] in finished or int(r["seed"]) != args.seed]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)

    grid = [r for r in build_grid(args.quick) if r.method in args.methods]
    todo = [r for r in grid if r.run_id not in finished]
    print(f"{len(grid)} runs in the grid, {len(grid) - len(todo)} finished, {len(todo)} to go -> {path}")
    todo = todo[: args.max_runs]
    for i, run in enumerate(todo):
        print(f"\n=== [{i + 1}/{len(todo)}] {run.run_id}", flush=True)
        config = make_config(run, args)
        t0 = time.perf_counter()
        buf: list[dict[str, Any]] = []

        def on_eval(step: int, m: dict[str, Any], run: Run = run, t0: float = t0, buf: list = buf) -> None:
            id_accs = [m["val_group_accs"][g] for g in range(len(train_envs))]
            test = m["test_group_accs"]
            row = dict(
                run_id=run.run_id,
                method=run.method,
                model=run.model,
                pretrained=int(run.pretrained),
                lr=run.lr,
                n=run.n or "all",
                params=";".join(f"{k}={v:g}" for k, v in run.params),
                seed=args.seed,
                round=step,
                val_acc=m["val_acc"],
                id_macro=float(np.mean(id_accs)),
                seconds=round(time.perf_counter() - t0, 1),
            )
            row |= {f"id_{e}": a for e, a in zip(train_envs, id_accs, strict=True)}
            row |= {f"ood_{e}": test[g] for g, e in enumerate(test_envs)}
            buf.append(row)

        try:
            run_training(config, eval_callback=on_eval)
        except Exception as exc:  # a diverged run should not stop the zoo; it is retried on the next call
            print(f"[blender_shapes_line] {run.run_id} failed: {exc!r}")
            continue
        with open(path, "a", newline="") as f:  # whole runs only, so the file never holds a partial run
            csv.DictWriter(f, fieldnames=cols).writerows(buf)


# ---------------------------------------------------------------- plot
def probit(p: np.ndarray) -> np.ndarray:
    from scipy import special

    return special.ndtri(np.clip(p, 1e-3, 1 - 1e-3))


def fit(x: np.ndarray, y: np.ndarray) -> dict[str, float]:
    px, py = probit(x), probit(y)
    if len(px) < 3 or np.std(px) == 0 or np.std(py) == 0:
        return dict(n=len(px), r=float("nan"), slope=float("nan"), intercept=float("nan"))
    slope, intercept = np.polyfit(px, py, 1)
    return dict(n=len(px), r=float(np.corrcoef(px, py)[0, 1]), slope=float(slope), intercept=float(intercept))


def cmd_plot(args: argparse.Namespace) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = Path(args.out)
    rows = read_points(out / "points.csv")
    if not rows:
        raise SystemExit(f"No points in {out / 'points.csv'}; run the `run` subcommand first")
    data = load_blender_shapes(args.data_dir)
    names = [str(e) for e in data["env_names"]]
    rho = dict(zip(names, data["rho"].tolist(), strict=True))
    if "shape_ceiling" in data:
        ceil = dict(zip(names, data["shape_ceiling"].tolist(), strict=True))
    else:  # packed before the variants: full occlusion
        ceil = {e: 1 - p / 2 for e, p in zip(names, data["p_occ"].tolist(), strict=True)}
    train_envs = [e for e in names if e.startswith("train_")]
    test_envs = blender_shapes_test_envs(data)
    del data

    f64 = lambda k: np.asarray([float(r[k]) for r in rows])  # noqa: E731
    method = np.asarray([r["method"] for r in rows])
    run_id = np.asarray([r["run_id"] for r in rows])
    x = f64("id_macro")
    keep = x >= 0.5 + DEGENERATE_MARGIN
    # Each run's selected checkpoint: best pooled validation accuracy (the usual training-domain selection).
    val = f64("val_acc")
    selected = np.zeros(len(rows), bool)
    for rid in np.unique(run_id):
        idx = np.flatnonzero(run_id == rid)
        selected[idx[np.argmax(val[idx])]] = True

    colors = {"fedavg": "#7A7A7A", "fedig": "#D55E00", "fediir": "#0072B2", "fedsr": "#009E73", "vrex": "#E69F00"}
    fig, axes = plt.subplots(1, len(test_envs), figsize=(4.2 * len(test_envs), 4.2), squeeze=False)
    fits = []
    ticks = np.array([0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99])
    for ax, env in zip(axes[0], test_envs, strict=True):
        y = f64(f"ood_{env}")
        for unit, mask in (("checkpoint", keep), ("selected", keep & selected)):
            for subset, m2 in (("all", mask), ("fedavg", mask & (method == "fedavg"))):
                fits.append(dict(env=env, unit=unit, methods=subset, **fit(x[m2], y[m2])))
        for m in METHODS:
            mm = keep & (method == m)
            ax.scatter(probit(x[mm & ~selected]), probit(y[mm & ~selected]), s=6, alpha=0.25, color=colors[m])
            ax.scatter(probit(x[mm & selected]), probit(y[mm & selected]), s=28, color=colors[m], label=m,
                       edgecolor="black", linewidth=0.4)  # fmt: skip
        f = next(d for d in fits if d["env"] == env and d["unit"] == "checkpoint" and d["methods"] == "all")
        lo, hi = probit(np.array([0.5 + DEGENERATE_MARGIN, 0.99]))
        if np.isfinite(f["slope"]):
            xs = np.linspace(lo, hi, 50)
            ax.plot(xs, f["intercept"] + f["slope"] * xs, color="black", lw=1)
        # Reference predictors: shape only (its Bayes accuracy, when known in closed form) and background only.
        spur_id = np.mean([rho[e] for e in train_envs])
        if np.isfinite(ceil[env]):
            shape_id = np.mean([ceil[e] for e in train_envs])
            ax.scatter(probit(shape_id), probit(ceil[env]), marker="*", s=140, color="#222222", label="shape only")
        ax.scatter(probit(spur_id), probit(rho[env]), marker="X", s=90, color="#CC79A7", label="background only")
        ax.set_xticks(probit(ticks), [f"{t:g}" for t in ticks])
        yticks = np.array([0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 0.99])
        ax.set_yticks(probit(yticks), [f"{t:g}" for t in yticks])
        ax.set_xlabel("ID accuracy (mean of train-env holdouts)")
        ax.set_title(f"{env} (rho={rho[env]:g}): R={f['r']:.2f}, slope={f['slope']:.2f}", fontsize=10)
        ax.grid(alpha=0.3)
    axes[0][0].set_ylabel("OOD accuracy")
    axes[0][-1].legend(fontsize=7, loc="best")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out / f"line.{ext}", dpi=150)
    with open(out / "fits.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(fits[0]))
        w.writeheader()
        w.writerows(fits)
    n_runs, n_deg = len(np.unique(run_id)), len(np.unique(run_id[selected & ~keep]))
    print(f"{len(rows)} checkpoints from {n_runs} runs ({n_deg} runs degenerate at their selected checkpoint)")
    print(f"{'env':<14}{'unit':<12}{'methods':<9}{'n':>5}{'R':>8}{'slope':>8}")
    for d in fits:
        print(f"{d['env']:<14}{d['unit']:<12}{d['methods']:<9}{d['n']:>5}{d['r']:>8.2f}{d['slope']:>8.2f}")
    print(f"-> {out / 'line.png'}, {out / 'fits.csv'}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["run", "plot"])
    p.add_argument("--variant", default="base", help="dataset variant (sets the default --data-dir and --out)")
    p.add_argument("--out", default=None, help="default: results/blender_shapes_line[/<variant>]")
    p.add_argument("--data-dir", default=None, help="default: data/blender_shapes[_<variant>]")
    p.add_argument("--quick", action="store_true", help="CPU grid: simple_cnn only")
    p.add_argument("--methods", default=",".join(METHODS), help="comma-separated subset of the grid's methods")
    p.add_argument("--rounds", type=int, default=1000)
    p.add_argument("--eval-every", type=int, default=50)
    p.add_argument("--batch-size", type=int, default=64, help="per client")
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--precision", default="bfloat16", choices=["float32", "bfloat16"])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-runs", type=int, default=None, help="stop after this many runs (smoke tests)")
    args = p.parse_args()
    if args.variant != "base":
        args.data_dir = args.data_dir or (
            "data/synth01" if args.variant == "synth01" else f"data/blender_shapes_{args.variant}"
        )
    args.out = args.out or "results/blender_shapes_line" + ("" if args.variant == "base" else f"/{args.variant}")
    args.methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    cmd_run(args) if args.command == "run" else cmd_plot(args)


if __name__ == "__main__":
    main()
