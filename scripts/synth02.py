"""synth02: which latents a method drops is decided by how the clients are formed. Train, probe and compare to theory.

synth02 is one rendered image pool with a causal latent (shape, 20% label noise) and two spurious ones, background
colour ``s`` and object colour ``c`` (each agrees with the label 85% of the time, independent given it). The four
datasets ``synth02_{a,b,c,d}`` only change how the same pool is split into two clients
(``fedig.data.blender_shapes.SYNTH02_CONDITIONS``):

    condition  P(s = y) per client  P(c = y) per client  invariant predictor uses
    a          0.95 / 0.75          0.85 / 0.85          shape + object colour (drops the background)
    b          0.85 / 0.85          0.95 / 0.75          shape + background    (drops the object colour)
    c          0.95 / 0.75          0.95 / 0.75          shape only
    d          0.85 / 0.85          0.85 / 0.85          shape + both (= pooled ERM)

The pooled training images are identical in every condition, so pooled ERM (FedAvg) has the same target everywhere;
any change in what an invariance method uses comes from the client split alone. Hyperparameters are tuned once (on
condition c, the IRM / V-REx test-env protocol on ``test_flip_both``) and reused unchanged for every condition.

* ``pack`` (local): pack the probe render (``render_blender_shapes.py --variant synth02 --probe 1000``: every probe
  scene rendered eight times, shape x background x object colour, all else fixed) into ``data/synth02_probe/probe.npz``.
* ``run`` (GPU server): for each condition, method and seed, train the tuned config over the full schedule and store
  the logit margin ``logit(sphere) - logit(cube)`` on every synth02 image and every probe image at each evaluation in
  ``<out>/<condition>/<method>_seed<s>.npz``. W&B off; rerunning skips finished runs.
* ``analyze`` (local): counterfactual effects and decision flip rates of each latent, accuracies per test env, against
  the Bayes predictors of the invariant representation and of pooled ERM. Writes ``<out>/synth02_summary.csv`` and
  ``synth02_flips.png``.

Usage::

    uv run python scripts/synth02.py pack
    uv run python scripts/synth02.py run --seeds 0,1,2,3,4                       # server
    uv run --with pandas --with matplotlib python scripts/synth02.py analyze

    # round chosen on disjoint selection seeds (condition c) instead of the single-seed sweep's tie-break
    uv run python scripts/synth02.py run --conditions c --seeds 100,101,102 --out results/synth02_select   # server
    uv run --with pandas --with matplotlib python scripts/synth02.py analyze --select-dir results/synth02_select
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from synth01_latents import ce, make_forward  # noqa: E402

BEST = "configs/best_synth02_c_testenv-cos-wu50-anneal250-adam.json"
CONDITIONS = ("a", "b", "c", "d")
LATENTS = ("shape", "bg", "col")
LOGIT = lambda p: float(np.log(p / (1 - p)))  # noqa: E731
# Latents each predictor keeps (bg, col): the invariant representation drops what varies across clients.
KEEPS = {"a": (False, True), "b": (True, False), "c": (False, False), "d": (True, True)}
P_SHAPE, RHO_POOL = 0.8, 0.85


# -------------------------------------------------------------------------------------------------------------- theory
def theory_effects(keep_bg: bool, keep_col: bool) -> dict[str, float]:
    """Bayes margin differences (logit units) of the predictor on (shape, kept latents); log-odds add (independent
    given y in the pool), each kept spurious latent at its pooled reliability 0.85."""
    return {"shape": 2 * LOGIT(P_SHAPE), "bg": 2 * LOGIT(RHO_POOL) * keep_bg, "col": 2 * LOGIT(RHO_POOL) * keep_col}


def theory_metrics(eff: dict[str, float], test_rhos: dict[str, tuple[float, float]]) -> dict[str, float]:
    """Flip rates on the probes and accuracies on the test envs of the predictor ``margin = sum_k eff_k * (+-1) / 2``
    (ties count half)."""
    w = np.array([eff[k] / 2 for k in LATENTS])
    out = {}
    for i, k in enumerate(LATENTS):
        flips = []
        for signs in itertools.product((-1, 1), repeat=2):
            v = np.insert(np.array(signs, float), i, 1.0)
            m1, m0 = w @ v, w @ (v * np.where(np.arange(3) == i, -1, 1))
            flips.append(float((m1 > 0) != (m0 > 0)))
        out[f"{k}_flip"] = float(np.mean(flips))
    for env, (rb, rc) in test_rhos.items():
        acc = 0.0
        for agree in itertools.product((1, -1), repeat=3):  # label y = 1: latent agrees -> +1
            p = np.prod([q if a == 1 else 1 - q for q, a in zip((P_SHAPE, rb, rc), agree, strict=True)])
            m = w @ np.array(agree, float)
            acc += p * (1.0 if m > 0 else 0.5 if m == 0 else 0.0)
        out[f"acc_{env}"] = float(acc)
    for k in ("bg", "col"):
        out[f"{k}_rel"] = eff[k] / eff["shape"]
    return out


# ---------------------------------------------------------------------------------------------------------------- pack
def pack(args: argparse.Namespace) -> None:
    from PIL import Image

    with open(os.path.join(args.raw_dir, "latents.csv"), newline="") as f:
        rows = list(csv.DictReader(f))
    x = np.empty((len(rows), 64, 64, 3), np.uint8)
    for i, r in enumerate(rows):
        with Image.open(os.path.join(args.raw_dir, r["file"])) as img:
            x[i] = np.asarray(img.convert("RGB"), np.uint8)
    os.makedirs(os.path.dirname(args.probe), exist_ok=True)
    np.savez(
        args.probe, x=x, **{k: np.asarray([int(r[k]) for r in rows], np.int32) for k in ("shape", "s", "c", "pair")}
    )
    print(f"-> {args.probe}: {len(rows)} images")


# ----------------------------------------------------------------------------------------------------------------- run
def run(args: argparse.Namespace) -> None:
    import jax

    from fedig.config import ExperimentConfig
    from fedig.data.blender_shapes import load_blender_shapes
    from fedig.training.runner import run_training

    best = json.loads(Path(args.config_file).read_text())
    data = load_blender_shapes(args.data_dir, "synth02")
    with np.load(args.probe) as p:
        x_all = np.concatenate([data["x"], p["x"]])
    n_data = len(data["x"])
    print(f"{n_data} dataset + {len(x_all) - n_data} probe images; config {args.config_file}")
    bs = args.batch

    for cond in args.conditions.split(","):
        os.makedirs(os.path.join(args.out, cond), exist_ok=True)
        for method in args.methods.split(","):
            for seed in (int(s) for s in args.seeds.split(",")):
                path = os.path.join(args.out, cond, f"{method}_seed{seed}.npz")
                if os.path.isfile(path):
                    print(f"skip {path}")
                    continue
                params = dict(best[method])
                tuned_round = int(params.pop("epochs" if method == "vrex" else "rounds"))
                config = ExperimentConfig(
                    method=method,
                    dataset=f"synth02_{cond}",
                    data_dir=args.data_dir,
                    seed=seed,
                    rounds=args.rounds,
                    epochs=args.rounds,
                    eval_every=args.eval_every,
                    val_source="test_env",
                    model_selection_metric="val_wga",
                    warmup_rounds=50,
                    penalty_anneal_rounds=250,
                    no_log=True,
                    **params,
                )
                steps, rows, fwd = [], [], {}

                def on_state(step, m, state, config=config, steps=steps, rows=rows, fwd=fwd):
                    if "f" not in fwd:
                        fwd["f"] = make_forward(config, m)
                    out = []
                    for i in range(0, len(x_all), bs):
                        xb = x_all[i : i + bs]
                        pad = bs - len(xb)
                        if pad:
                            xb = np.concatenate([xb, np.zeros((pad, *xb.shape[1:]), xb.dtype)])
                        out.append(
                            np.asarray(jax.device_get(fwd["f"](state.params, state.model_state, xb)))[: bs - pad]
                        )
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
                print(
                    f"-> {path} ({len(steps)} evaluations, {time.perf_counter() - t0:.0f}s, tuned round {tuned_round})"
                )


# ------------------------------------------------------------------------------------------------------------- analyze
def analyze_run(m: np.ndarray, d: dict, p: dict, holdouts: list[np.ndarray]) -> dict[str, float]:
    n_data = len(d["y"])
    md, mp = m[:n_data], m[n_data:]
    names = [str(e) for e in d["env_names"]]
    out: dict[str, float] = {}
    for e in names[1:]:  # test envs
        sel = d["env"] == names.index(e)
        out[f"acc_{e}"] = float(np.mean((md[sel] > 0) == (d["y"][sel] == 1)))
        out[f"risk_{e}"] = ce(md[sel], d["y"][sel])
    for k, h in enumerate(holdouts):
        out[f"acc_client{k}"] = float(np.mean((md[h] > 0) == (d["y"][h] == 1)))
        out[f"risk_client{k}"] = ce(md[h], d["y"][h])
    out["id"] = float(np.mean([out[f"acc_client{k}"] for k in range(len(holdouts))]))
    # counterfactual probes: g[pair, shape, s, c]
    key = {(int(i), int(a), int(b), int(c)): v for i, a, b, c, v in zip(p["pair"], p["shape"], p["s"], p["c"], mp)}
    pairs = sorted({k[0] for k in key})
    g = np.array([[[[key[(i, a, b, c)] for c in (0, 1)] for b in (0, 1)] for a in (0, 1)] for i in pairs])
    pred = g > 0
    for ax, k in enumerate(LATENTS, start=1):
        hi, lo = np.take(g, 1, axis=ax), np.take(g, 0, axis=ax)
        out[f"{k}_effect"] = float(np.mean(hi - lo))
        out[f"{k}_flip"] = float(np.mean(np.take(pred, 1, axis=ax) != np.take(pred, 0, axis=ax)))
    for k in ("bg", "col"):  # scale-free: effect relative to the shape's (V-REx shrinks every logit)
        out[f"{k}_rel"] = out[f"{k}_effect"] / (abs(out["shape_effect"]) + 1e-9)
    return out


def select_rounds(select_dir: str, d: dict, pool: np.ndarray) -> dict[str, int]:
    """Round per method from disjoint selection seeds on condition c: argmax over evaluated rounds of the seed-mean
    val_wga = min(client-0 holdout, client-1 holdout, test_flip_both) accuracy, the sweep's criterion (ties -> earliest
    round). Replaces the single-seed sweep's tie-break between near-equal rounds."""
    from fedig.data.blender_shapes import synth02_partition

    _, va = synth02_partition(d["y"][pool], d["s"][pool], d["c"][pool], "c")
    groups = [pool[v] for v in va] + [
        np.flatnonzero(d["env"] == [str(e) for e in d["env_names"]].index("test_flip_both"))
    ]
    n_data = len(d["y"])
    curves: dict[str, list[np.ndarray]] = {}
    steps_of: dict[str, np.ndarray] = {}
    for f in sorted(Path(select_dir, "c").glob("*_seed*.npz")):
        method, _ = f.stem.rsplit("_seed", 1)
        with np.load(f) as z:
            steps, margins = z["steps"], z["margins"][:, :n_data]
        if method in steps_of and not np.array_equal(steps_of[method], steps):
            raise ValueError(f"{f}: evaluation rounds differ from the other selection seeds")
        steps_of[method] = steps
        accs = [np.mean((margins[:, g] > 0) == (d["y"][g] == 1), axis=1) for g in groups]
        curves.setdefault(method, []).append(np.min(accs, axis=0))
    if not curves:
        sys.exit(f"no selection runs in {select_dir}/c/")
    chosen = {}
    print(f"Round selection on {select_dir}/c (seed-mean val_wga):")
    for method, cs in sorted(curves.items()):
        mean = np.mean(cs, axis=0)
        k = int(np.argmax(mean))
        chosen[method] = int(steps_of[method][k])
        print(f"  {method:7s} round {chosen[method]:4d}  val_wga {mean[k]:.4f}  ({len(cs)} seeds)")
    return chosen


def analyze(args: argparse.Namespace) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd

    from fedig.data.blender_shapes import SYNTH02_TEST_ENVS, synth02_partition

    with np.load(os.path.join(args.data_dir, "blender_shapes.npz")) as z:
        d = {k: z[k] for k in ("y", "s", "c", "env", "env_names", "rho", "rho_col")}
    names = [str(e) for e in d["env_names"]]
    assert names[0] == "pool" and names[1:] == sorted(names[1:], key=SYNTH02_TEST_ENVS.index)
    test_rhos = {e: (float(d["rho"][i]), float(d["rho_col"][i])) for i, e in enumerate(names) if e != "pool"}
    pool = np.flatnonzero(d["env"] == 0)
    with np.load(args.probe) as z:
        p = {k: z[k] for k in ("shape", "s", "c", "pair")}

    chosen = select_rounds(args.select_dir, d, pool) if args.select_dir else {}
    records = []
    for cond in CONDITIONS:
        _, va = synth02_partition(d["y"][pool], d["s"][pool], d["c"][pool], cond)
        holdouts = [pool[v] for v in va]
        for f in sorted(Path(args.out, cond).glob("*_seed*.npz")):
            method, seed = f.stem.rsplit("_seed", 1)
            with np.load(f) as z:
                steps, margins, tuned = z["steps"], z["margins"], int(z["tuned_round"])
            tuned = chosen.get(method, tuned)
            for step, m in zip(steps, margins, strict=True):
                rec = {"condition": cond, "method": method, "seed": int(seed), "round": int(step)}
                records.append({**rec, "tuned": int(step) == tuned, **analyze_run(m, d, p, holdouts)})
    if not records:
        sys.exit(f"no runs in {args.out}/<condition>/")
    df = pd.DataFrame(records)
    df.to_csv(os.path.join(args.out, "synth02_summary.csv"), index=False)

    theory = []
    for cond in CONDITIONS:
        for name, keep in (("theory_invariant", KEEPS[cond]), ("theory_erm", (True, True))):
            theory.append({"condition": cond, "method": name, **theory_metrics(theory_effects(*keep), test_rhos)})
    th = pd.DataFrame(theory).set_index(["condition", "method"])
    cols = ["shape_flip", "bg_flip", "col_flip", "bg_rel", "col_rel", "id"] + [f"acc_{e}" for e in test_rhos]
    t = df[df.tuned].groupby(["condition", "method"])[cols]
    table = pd.concat([t.mean(), th.reindex(columns=cols)]).sort_index()
    with pd.option_context("display.width", 250, "display.max_columns", 50, "display.max_rows", 200):
        print("At the tuned round (mean over seeds), with the Bayes predictors of the invariant representation and of")
        print("pooled ERM (rel = effect / shape effect, logit ratio):\n")
        print(table.round(3))
        print("\nstd over seeds:")
        print(t.std().round(3))
        last = df[(df.method == "fedavg") & (df["round"] == df["round"].max())]
        if len(last):
            print(f"\nFedAvg at round {int(last['round'].iloc[0])} (converged pooled-ERM control; theory_erm above):")
            print(last.groupby("condition")[cols].mean().round(3))

    methods = [m for m in ("fedavg", "fedig", "vrex", "fediir", "fedsr") if m in set(df.method)]
    colours = {"fedavg": "#777", "fedig": "#d55e00", "vrex": "#e69f00", "fediir": "#0072b2", "fedsr": "#009e73"}
    titles = {
        "bg_flip": "background flip rate",
        "col_flip": "object-colour flip rate",
        "shape_flip": "shape flip rate",
        "bg_rel": "background effect / shape effect",
        "col_rel": "object-colour effect / shape effect",
        "acc_test_flip_both": "test_flip_both accuracy",
    }
    fig, axs = plt.subplots(2, 3, figsize=(15, 7.5))
    width = 0.8 / len(methods)
    x = np.arange(len(CONDITIONS))
    for ax, key in zip(axs.flat, titles, strict=True):
        for j, method in enumerate(methods):
            sub = df[df.tuned & (df.method == method)].groupby("condition")[key]
            mu, sd = sub.mean().reindex(CONDITIONS), sub.std().reindex(CONDITIONS)
            ax.bar(x + (j - (len(methods) - 1) / 2) * width, mu, width, yerr=sd, color=colours[method], label=method)
        for name, marker in (("theory_invariant", "*"), ("theory_erm", "_")):
            ax.scatter(
                x,
                [th.loc[(c, name), key] for c in CONDITIONS],
                marker=marker,
                s=160,
                color="k",
                zorder=5,
                label=name.replace("theory_", "theory: "),
            )
        ax.set_xticks(
            x, [f"{c}\n{['drop bg', 'drop col', 'drop both', 'drop none'][i]}" for i, c in enumerate(CONDITIONS)]
        )
        ax.set_title(titles[key], fontsize=9)
        ax.grid(alpha=0.3, axis="y")
        if key.endswith("_rel"):  # FedSR outliers (|ratio| > 10) would hide the others
            ax.set_ylim(-0.5, 3)
    axs[0, 0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "synth02_flips.png"), dpi=130)
    print(f"\n-> {args.out}/synth02_summary.csv, synth02_flips.png")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("pack", "run", "analyze"):
        q = sub.add_parser(name)
        q.add_argument("--probe", default="data/synth02_probe/probe.npz")
        q.add_argument("--out", default="results/synth02")
        q.add_argument("--data-dir", default="data/synth02")
        if name == "pack":
            q.add_argument("--raw-dir", default="data/synth02_probe_raw")
        if name == "analyze":
            q.add_argument(
                "--select-dir",
                default=None,
                help="selection runs (<dir>/c/<method>_seed*.npz, disjoint seeds): pick each method's round there "
                "instead of the sweep's tuned round",
            )
        if name == "run":
            q.add_argument("--config-file", default=BEST, help="tuned on condition c, reused for every condition")
            q.add_argument("--conditions", default=",".join(CONDITIONS))
            q.add_argument("--methods", default="fedavg,fedig,vrex,fediir,fedsr")
            q.add_argument("--seeds", default="0,1,2,3,4")
            q.add_argument("--rounds", type=int, default=1000)
            q.add_argument("--eval-every", type=int, default=50)
            q.add_argument("--batch", type=int, default=512)
    args = ap.parse_args()
    {"pack": pack, "run": run, "analyze": analyze}[args.cmd](args)


if __name__ == "__main__":
    main()
