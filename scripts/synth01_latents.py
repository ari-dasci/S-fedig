"""Which latents does a synth01 model use? Logits on images with known latents, compared with theory.

synth01 images are rendered from known latents (shape, background, camera, light, position), so a trained model's
decision can be attributed to them directly:

* ``pack`` (local): pack the counterfactual probe render (``render_blender_shapes.py --variant synth01 --probe 1000``:
  every probe scene rendered four times, shape x background, all other latents fixed) into
  ``data/synth01_probe/probe.npz``.
* ``run`` (GPU server): train each method's tuned synth01 config (the seeds' protocol, but to the full 1000-round
  schedule so the whole trajectory is kept; the tuned round is one of the evaluations) and, at every evaluation,
  store the logit margin ``logit(sphere) - logit(cube)`` on all 25k synth01 images and the probe images in
  ``<out>/<method>_seed<s>.npz``. W&B off; rerunning skips finished runs.
* ``analyze`` (local): counterfactual effects of shape and background, conflict decisions, regression of the margin
  on every latent, risks per environment and label memorisation, against the invariant (shape-only) and ERM (Bayes,
  shape + background) predictors. Writes ``<out>/latents_summary.csv``, ``latents_trajectory.png``,
  ``latents_flip_plane.{pdf,png}`` (paper style) and prints a table.

Usage::

    uv run python scripts/synth01_latents.py pack
    uv run python scripts/synth01_latents.py run --seeds 0,1,2,3,4          # server
    uv run --with pandas --with matplotlib python scripts/synth01_latents.py analyze
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

BEST = "configs/best_{dataset}_testenv-cos-wu50-anneal250-adam.json"
NUISANCES = ["cam_az", "cam_el", "cam_dist", "obj_x", "obj_y", "obj_rot", "light_energy", "light_az", "bg_jitter"]
N_VAL = 1000  # 20% holdout of 5000 per training environment (fedig.data.blender_shapes)

# Theory (logit units; margin = logit(y=1) - logit(y=0), shape 1 = sphere, background 1 = cool, P(s = y) = rho).
# Shape and background are independent given y, so the Bayes log-odds add: shape contributes +-log(0.8/0.2) and the
# background +-log(rho/(1-rho)). Invariant predictor: shape only. ERM on the pooled clients: rho = 0.85.
LOGIT = lambda p: float(np.log(p / (1 - p)))  # noqa: E731
THEORY = {
    "invariant": {"shape": 2 * LOGIT(0.8), "bg": 0.0},
    "erm_pooled": {"shape": 2 * LOGIT(0.8), "bg": 2 * LOGIT(0.85)},
}


# ---------------------------------------------------------------------------------------------------------------- pack
def pack(args: argparse.Namespace) -> None:
    from PIL import Image

    with open(os.path.join(args.raw_dir, "latents.csv"), newline="") as f:
        rows = list(csv.DictReader(f))
    envs = sorted({r["env"] for r in rows})
    x = np.empty((len(rows), 64, 64, 3), np.uint8)
    for i, r in enumerate(rows):
        with Image.open(os.path.join(args.raw_dir, r["file"])) as img:
            x[i] = np.asarray(img.convert("RGB"), np.uint8)
    cols = {k: np.asarray([float(r[k]) for r in rows], np.float32) for k in NUISANCES}
    os.makedirs(os.path.dirname(args.probe), exist_ok=True)
    np.savez(
        args.probe,
        x=x,
        shape=np.asarray([int(r["shape"]) for r in rows], np.int32),
        s=np.asarray([int(r["s"]) for r in rows], np.int32),
        pair=np.asarray([int(r["pair"]) for r in rows], np.int32),
        env=np.asarray([envs.index(r["env"]) for r in rows], np.int32),
        env_names=np.asarray(envs),
        **cols,
    )
    print(f"-> {args.probe}: {len(rows)} images, envs {envs}")


# ----------------------------------------------------------------------------------------------------------------- run
def make_forward(config, method):
    import jax
    import jax.numpy as jnp
    from flax import nnx

    from fedig.methods.base import preprocess_model_input
    from fedig.training.common import compute_dtype_of, normalization_stats

    mean, std = normalization_stats(config, True)
    mean = None if mean is None else jnp.asarray(mean, jnp.float32)
    std = None if std is None else jnp.asarray(std, jnp.float32)
    dtype = compute_dtype_of(config)
    graphdef = method.eval_graphdef

    @jax.jit
    def margins(params, model_state, xb):
        model = nnx.merge(graphdef, params, model_state)
        logits = model(preprocess_model_input(xb, dtype, mean, std)).astype(jnp.float32)
        return logits[:, 1] - logits[:, 0]

    return margins


def run(args: argparse.Namespace) -> None:
    import jax

    from fedig.config import ExperimentConfig
    from fedig.data.blender_shapes import load_blender_shapes
    from fedig.training.runner import run_training

    best = json.loads(Path(args.config_file).read_text())
    data = load_blender_shapes(args.data_dir, args.dataset)
    with np.load(args.probe) as p:
        x_all = np.concatenate([data["x"], p["x"]])
    n_data = len(data["x"])
    print(f"{n_data} dataset + {len(x_all) - n_data} probe images")
    os.makedirs(args.out, exist_ok=True)
    bs = args.batch

    for method in args.methods.split(","):
        for seed in (int(s) for s in args.seeds.split(",")):
            path = os.path.join(args.out, f"{method}_seed{seed}.npz")
            if os.path.isfile(path):
                print(f"skip {path}")
                continue
            params = dict(best[method])
            tuned_round = int(params.pop("epochs" if method == "vrex" else "rounds"))
            config = ExperimentConfig(
                method=method,
                dataset="blender_shapes" if args.smoke else args.dataset,
                data_dir=args.data_dir,
                seed=seed,
                rounds=args.rounds,
                epochs=args.rounds,
                eval_every=args.eval_every,
                val_source="train_domain" if args.smoke else "test_env",
                model_selection_metric="val_acc" if args.smoke else "val_wga",
                warmup_rounds=50,
                penalty_anneal_rounds=250,
                no_log=True,
                **({"model": "simple_cnn"} if args.smoke else {}),
                **params,
            )
            steps, rows = [], []
            fwd = {}

            def on_state(step, m, state, config=config, steps=steps, rows=rows, fwd=fwd):
                if "f" not in fwd:
                    fwd["f"] = make_forward(config, m)
                out = []
                for i in range(0, len(x_all), bs):
                    xb = x_all[i : i + bs]
                    pad = bs - len(xb)
                    if pad:
                        xb = np.concatenate([xb, np.zeros((pad, *xb.shape[1:]), xb.dtype)])
                    out.append(np.asarray(jax.device_get(fwd["f"](state.params, state.model_state, xb)))[: bs - pad])
                steps.append(step)
                rows.append(np.concatenate(out).astype(np.float32))

            t0 = time.perf_counter()
            results = run_training(config, state_callback=on_state)
            np.savez(
                path,
                steps=np.asarray(steps),
                margins=np.stack(rows),
                n_data=n_data,
                tuned_round=tuned_round,
                results=json.dumps({k: v for k, v in results.items() if isinstance(v, (int, float, str))}),
            )
            print(f"-> {path} ({len(steps)} evaluations, {time.perf_counter() - t0:.0f}s, tuned round {tuned_round})")


# ------------------------------------------------------------------------------------------------------------- analyze
def dataset_latents(data_npz: str, latents_csv: str) -> dict[str, np.ndarray]:
    with np.load(data_npz) as z:
        d = {k: z[k] for k in ("y", "shape", "s", "env", "env_names")}
    with open(latents_csv, newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == len(d["y"]) and all(int(r["y"]) == y for r, y in zip(rows, d["y"], strict=True))
    for k in NUISANCES:
        d[k] = np.asarray([float(r[k]) for r in rows], np.float32)
    # the loader's fixed split (fedig.data.blender_shapes, SPLIT_SEED 0): 1000 holdout images per training env
    names = [str(e) for e in d["env_names"]]
    rng = np.random.default_rng(0)
    split = np.full(len(d["y"]), "test", dtype=object)
    for e in (n for n in names if n.startswith("train_")):
        idx = rng.permutation(np.flatnonzero(d["env"] == names.index(e)))
        split[idx[:N_VAL]] = "holdout"
        split[idx[N_VAL:]] = "train"
    d["split"] = split
    return d


def ce(margin: np.ndarray, y: np.ndarray) -> float:
    z = np.where(y == 1, margin, -margin)
    return float(np.mean(np.logaddexp(0.0, -z)))


def regress(margin: np.ndarray, cols: dict[str, np.ndarray]) -> dict[str, float]:
    """Least squares of the margin on +-1 shape / background (/ label) and standardised nuisances; R^2 shares."""
    names = list(cols)
    X = np.column_stack([np.ones(len(margin)), *[cols[k] for k in names]])
    coef, *_ = np.linalg.lstsq(X, margin, rcond=None)
    resid = margin - X @ coef
    r2 = 1 - resid.var() / margin.var()
    return {"r2": float(r2), **{k: float(c) for k, c in zip(names, coef[1:], strict=True)}}


def analyze_run(m: np.ndarray, d: dict, p: dict, n_data: int) -> dict[str, float]:
    md, mp = m[:n_data], m[n_data:]
    if len(mp) < len(p["shape"]):  # runs made before the probe set grew: its first rows, same order
        p = {k: (v[: len(mp)] if k != "env_names" else v) for k, v in p.items()}
    names = [str(e) for e in d["env_names"]]
    out: dict[str, float] = {}
    # accuracy and risk per environment (train envs on their holdouts)
    for e in names:
        sel = d["env"] == names.index(e)
        if e.startswith("train_"):
            sel &= d["split"] == "holdout"
        out[f"acc_{e}"] = float(np.mean((md[sel] > 0) == (d["y"][sel] == 1)))
        out[f"risk_{e}"] = ce(md[sel], d["y"][sel])
    out["id"] = float(np.mean([out[f"acc_{e}"] for e in names if e.startswith("train_")]))
    # counterfactual probes: effects with every other latent fixed (probe_id = training nuisance range)
    penv = [str(e) for e in p["env_names"]]
    for e in penv:
        sel = p["env"] == penv.index(e)
        key = {(int(a), int(b), int(c)): v for a, b, c, v in zip(p["pair"][sel], p["shape"][sel], p["s"][sel], mp[sel])}
        pairs = sorted({k[0] for k in key})
        g = np.array([[[key[(i, sh, s)] for s in (0, 1)] for sh in (0, 1)] for i in pairs])  # (pair, shape, s)
        tag = e.removeprefix("probe_")
        out[f"shape_effect_{tag}"] = float(np.mean(g[:, 1, :] - g[:, 0, :]))
        out[f"bg_effect_{tag}"] = float(np.mean(g[:, :, 1] - g[:, :, 0]))
        out[f"interaction_{tag}"] = float(np.mean(g[:, 1, 1] - g[:, 1, 0] - g[:, 0, 1] + g[:, 0, 0]))
        # decision flip rates: does the predicted class change when only the shape (only the background) changes?
        # Scale-free: invariant (1, 0), ERM Bayes (0, 1), constant predictor (0, 0).
        pred = g > 0
        out[f"shape_flip_{tag}"] = float(np.mean(pred[:, 1, :] != pred[:, 0, :]))
        out[f"bg_flip_{tag}"] = float(np.mean(pred[:, :, 1] != pred[:, :, 0]))
        # conflicting cues (sphere on warm, cube on cool): share of decisions that follow the shape
        out[f"follows_shape_{tag}"] = float(np.mean(np.concatenate([g[:, 1, 0] > 0, g[:, 0, 1] < 0])))
        # agreeing cues: accuracy w.r.t. the shape (should be ~1 for any sensible model)
        out[f"agree_acc_{tag}"] = float(np.mean(np.concatenate([g[:, 1, 1] > 0, g[:, 0, 0] < 0])))
        out[f"bg_share_{tag}"] = abs(out[f"bg_effect_{tag}"]) / (
            abs(out[f"bg_effect_{tag}"]) + abs(out[f"shape_effect_{tag}"]) + 1e-9
        )
    # observational regression on the held-out / test images (never trained on): what explains the margin
    ev = d["split"] != "train"
    pm = lambda v: 2.0 * v - 1.0  # noqa: E731
    cols = {"shape": pm(d["shape"][ev]), "bg": pm(d["s"][ev])}
    for k in NUISANCES:
        v = d[k][ev]
        cols[k] = (v - v.mean()) / (v.std() + 1e-9)
    reg = regress(md[ev], cols)
    reg_sb = regress(md[ev], {"shape": cols["shape"], "bg": cols["bg"]})
    out["reg_shape"], out["reg_bg"] = reg["shape"], reg["bg"]
    out["r2_shape_bg"], out["r2_all"] = reg_sb["r2"], reg["r2"]
    out["max_nuisance_coef"] = max(abs(reg[k]) for k in NUISANCES)
    # memorisation of the noisy labels: on training images, does the margin follow y beyond shape and background?
    for part in ("train", "holdout"):
        sel = d["split"] == part
        r = regress(md[sel], {"shape": pm(d["shape"][sel]), "bg": pm(d["s"][sel]), "label": pm(d["y"][sel])})
        out[f"label_coef_{part}"] = r["label"]
        noisy = sel & (d["y"] != d["shape"])
        out[f"fits_noisy_{part}"] = float(np.mean((md[noisy] > 0) == (d["y"][noisy] == 1)))
    return out


def analyze(args: argparse.Namespace) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd

    d = dataset_latents(os.path.join(args.data_dir, "blender_shapes.npz"), args.latents)
    with np.load(args.probe) as z:
        p = {k: z[k] for k in ("shape", "s", "pair", "env", "env_names")}
    records = []
    for f in sorted(Path(args.out).glob("*_seed*.npz")):
        method, seed = f.stem.rsplit("_seed", 1)
        with np.load(f) as z:
            steps, margins, n_data, tuned = z["steps"], z["margins"], int(z["n_data"]), int(z["tuned_round"])
        for step, m in zip(steps, margins, strict=True):
            records.append(
                {
                    "method": method,
                    "seed": int(seed),
                    "round": int(step),
                    "tuned": int(step) == tuned,
                    **analyze_run(m, d, p, n_data),
                }
            )
    if not records:
        sys.exit(f"no runs in {args.out}")
    df = pd.DataFrame(records)
    df.to_csv(os.path.join(args.out, "latents_summary.csv"), index=False)

    print(
        "theory (margin differences, logit units):",
        {k: {a: round(b, 2) for a, b in v.items()} for k, v in THEORY.items()},
    )
    print("  invariant: follows shape on conflicts 1.00, bg share 0;  ERM pooled: follows shape 0.00, bg share 0.56")
    cols = ["shape_flip_id", "bg_flip_id", "shape_flip_shift", "bg_flip_shift"] + [
        "acc_test_flip",
        "id",
        "shape_effect_id",
        "bg_effect_id",
        "bg_share_id",
        "follows_shape_id",
        "follows_shape_shift",
        "agree_acc_shift",
        "interaction_id",
        "risk_train_a",
        "risk_train_b",
        "risk_train_c",
        "acc_test_shift",
        "acc_test_light",
        "shape_flip_light",
        "bg_flip_light",
        "shape_flip_side",
        "bg_flip_side",
        "r2_shape_bg",
        "r2_all",
        "max_nuisance_coef",
        "label_coef_train",
        "label_coef_holdout",
        "fits_noisy_train",
        "fits_noisy_holdout",
    ]
    cols = [c for c in cols if c in df]
    tuned = df[df.tuned].groupby("method")[cols]
    with pd.option_context("display.width", 250, "display.max_columns", 50):
        print("\nAt the tuned round (mean over seeds):")
        print(tuned.mean().round(3).T)
        print("\nstd over seeds:")
        print(tuned.std().round(3).T)

    fig, axs = plt.subplots(1, 4, figsize=(17, 3.8))
    colours = {"fedavg": "#777", "fedig": "#d55e00", "vrex": "#e69f00", "fediir": "#0072b2", "fedsr": "#009e73"}
    for (method, g), c in ((x, colours.get(x[0], "k")) for x in df.groupby("method")):
        mean = g.groupby("round").mean(numeric_only=True)
        for ax, key in zip(axs, ["shape_effect_id", "bg_effect_id", "follows_shape_id", "acc_test_flip"], strict=True):
            ax.plot(mean.index, mean[key], color=c, label=method)
    for ax, (key, title) in zip(
        axs,
        [
            ("shape", "shape effect (counterfactual, logits)"),
            ("bg", "background effect (counterfactual, logits)"),
            (None, "conflicts decided by shape"),
            (None, "test_flip accuracy"),
        ],
        strict=True,
    ):
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("round")
        ax.axvline(250, color="k", lw=0.5, ls=":")
        ax.grid(alpha=0.3)
        if key:
            for name, ls in (("invariant", "--"), ("erm_pooled", ":")):
                ax.axhline(THEORY[name][key], color="k", ls=ls, lw=0.8, label=name)
    axs[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "latents_trajectory.png"), dpi=130)

    flip_plane(df, os.path.join(args.out, "latents_flip_plane"))
    print(f"\n-> {args.out}/latents_summary.csv, latents_trajectory.png, latents_flip_plane.{{pdf,png}}")


def flip_plane(df, path: str) -> None:
    """Decision plane (paper figure): shape flip rate vs background flip rate on the ID probe.

    One marker per run at its tuned (selected) round, as in the accuracy-on-the-line figures, and the
    invariant / ERM (Bayes) / constant predictors as references. Text is a step larger than ``style()``. Styled like the accuracy-on-the-line figures
    (``scripts/paper_report/plot_line.py``); writes ``<path>.pdf`` and ``<path>.png``.
    """
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    sys.path.insert(0, str(Path(__file__).resolve().parent / "paper_report"))
    from plot_line import COLOR, INK, LABEL, LEGEND_ORDER, MARKER, METHODS, style

    style()
    plt.rcParams.update(
        {"font.size": 9.5, "axes.labelsize": 9.5, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "legend.fontsize": 9}
    )
    fig, ax = plt.subplots(figsize=(3.25, 3.35), layout="constrained")
    methods = [m for m in METHODS if m in set(df.method)]
    for m in methods:
        t = df[(df.method == m) & df.tuned]
        ax.scatter(
            t["bg_flip_id"],
            t["shape_flip_id"],
            s=30,
            marker=MARKER[m],
            color=COLOR[m],
            alpha=0.9,
            edgecolor="white",
            lw=0.4,
            zorder=3,
        )
    refs = (((0, 1), "invariant", (6, 0), "left", "center"), ((1, 0), "ERM (Bayes)", (0, -6), "right", "top"))
    refs += (((0, 0), "constant", (0, -6), "left", "top"),)
    for (x, y), name, off, ha, va in refs:
        ax.scatter([x], [y], marker="*", s=90, color=INK, edgecolor="white", lw=0.4, zorder=2, clip_on=False)
        ax.annotate(
            name,
            (x, y),
            textcoords="offset points",
            xytext=off,
            ha=ha,
            va=va,
            fontsize=8.5,
            color=INK,
            zorder=5,
            bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none", alpha=0.85),
        )
    ticks = [0, 0.25, 0.5, 0.75, 1]
    ax.set_xticks(ticks, [f"{100 * v:g}" for v in ticks])
    ax.set_yticks(ticks, [f"{100 * v:g}" for v in ticks])
    ax.set_xlim(-0.04, 1.04)
    ax.set_ylim(-0.14, 1.04)  # room for the reference labels under the bottom stars
    ax.grid(True, lw=0.4, color="#E4E4E4", zorder=0)
    ax.set_axisbelow(True)
    ax.set_xlabel("Background flip rate (%)")
    ax.set_ylabel("Shape flip rate (%)")
    handles = [
        Line2D([], [], ls="", marker=MARKER[m], color=COLOR[m], markeredgecolor="white", markersize=6.5, label=LABEL[m])
        for m in LEGEND_ORDER
        if m in methods
    ]
    fig.legend(handles=handles, loc="outside lower center", ncol=3, frameon=False, handletextpad=0.3, columnspacing=1.0)
    for ext in ("pdf", "png"):
        fig.savefig(f"{path}.{ext}", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("pack", "run", "analyze"):
        q = sub.add_parser(name)
        q.add_argument("--dataset", default="synth01", choices=["synth01", "synth01_l"])
        q.add_argument("--probe", default="data/synth01_probe/probe.npz")
        q.add_argument("--out", default=None, help="default: results/<dataset>/latents")
        q.add_argument("--data-dir", default=None, help="default: data/<dataset>")
        if name == "pack":
            q.add_argument("--raw-dir", default="data/synth01_probe_raw")
        if name == "run":
            q.add_argument("--config-file", default=None, help=f"default: {BEST}")
            q.add_argument("--methods", default="fedig,vrex,fedavg,fediir,fedsr")
            q.add_argument("--seeds", default="0,1,2,3,4")
            q.add_argument("--rounds", type=int, default=1000)
            q.add_argument("--eval-every", type=int, default=50)
            q.add_argument("--batch", type=int, default=512)
            q.add_argument(
                "--smoke", action="store_true", help="CPU code-path check: same images as blender_shapes, small CNN"
            )
        if name == "analyze":
            q.add_argument("--latents", default=None, help="default: data/<dataset>_raw/latents.csv")
    args = ap.parse_args()
    args.out = args.out or f"results/{args.dataset}/latents"
    args.data_dir = args.data_dir or f"data/{args.dataset}"
    if getattr(args, "config_file", "") is None:
        args.config_file = BEST.format(dataset=args.dataset)
    if getattr(args, "latents", "") is None:
        args.latents = f"data/{args.dataset}_raw/latents.csv"
    {"pack": pack, "run": run, "analyze": analyze}[args.cmd](args)


if __name__ == "__main__":
    main()
