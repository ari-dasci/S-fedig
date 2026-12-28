"""Accuracy-on-the-line figures for the paper (step 3 of the paper report).

Reads ``<out>/paper.duckdb`` (built by ``build.py``) and plots, per dataset / held-out domain, one point per run at its
selected checkpoint, excluding degenerate models (class-balanced ID score below 1/K + margin) and points at or below the
dataset's ID cutoff (``dataset_info.id_min``; synth01 only), i.e. the ``excluded`` flag of ``line.sql``. Sweep trials and seed runs are drawn alike; Waterbirds and CivilComments use seed runs only
(``SEED_ONLY``). Axes are probit-scaled; the black line is the least-squares fit
in probit space over the plotted points of all methods.

- Waterbirds: y = test worst-group accuracy, x = validation accuracy reweighted to the training group mix.
- Other datasets: y = OOD (test) accuracy, x = ID macro accuracy (mean of training-domain validation groups; pooled
  validation accuracy for PACS / VLCS, whose validation split has no groups).

Writes PDF + PNG figures and the plotted points / fits as CSV to ``<out>/figures``.

Usage::

    uv run --extra report python scripts/analysis/paper_report/plot_line.py [--out results/paper]
"""

from __future__ import annotations

import argparse
import csv
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from scipy import special  # noqa: E402

METHODS = ("fedavg", "fediir", "fedsr", "vrex", "fedig")  # draw order: FedIG on top
LEGEND_ORDER = ("fedavg", "fedig", "fediir", "fedsr", "vrex")
LABEL = {"fedavg": "FedAvg", "fedig": "FedIG", "fediir": "FedIIR", "fedsr": "FedSR", "vrex": "V-REx"}
# Okabe-Ito; FedAvg as the neutral grey baseline. Marker shapes double-encode the method (print / CVD).
COLOR = {"fedavg": "#7A7A7A", "fedig": "#D55E00", "fediir": "#0072B2", "fedsr": "#009E73", "vrex": "#E69F00"}
MARKER = {"fedavg": "o", "fedig": "D", "fediir": "s", "fedsr": "^", "vrex": "v"}
INK, MUTED = "#222222", "#8A8A8A"

PANELS_MAIN = [
    ("irm_prob_colored_mnist", "-"),
    ("synth01", "-"),
    ("civil_comments", "male_toxic"),
    ("waterbirds", "-"),
]
DOMAINS = {
    "pacs": ["art_painting", "cartoon", "photo", "sketch"],
    "vlcs": ["Caltech101", "LabelMe", "SUN09", "VOC2007"],
}
TITLE = {
    "irm_prob_colored_mnist": "Colored MNIST",
    "civil_comments": "CivilComments",
    "waterbirds": "Waterbirds",
    "pacs": "PACS",
    "vlcs": "VLCS",
    "synth01": "synth01",
}
DOMAIN_TITLE = {"art_painting": "Art", "cartoon": "Cartoon", "photo": "Photo", "sketch": "Sketch"}
DOMAIN_TITLE |= {"male_toxic": "male toxic", "Caltech101": "Caltech101", "LabelMe": "LabelMe"}
DOMAIN_TITLE |= {"SUN09": "SUN09", "VOC2007": "VOC2007"}
TICKS = np.array([1, 2, 5, 10, 20, 30, 40, 50, 60, 70, 80, 90, 95, 98, 99, 99.5, 99.8, 99.9]) / 100

# Datasets whose panels use seed runs only (their sweeps differ from the seed protocol: Waterbirds sweeps ran on
# simple_cnn, the seeds on resnet18).
SEED_ONLY = ("waterbirds", "civil_comments")

TEXT_WIDTH = 6.75  # in, two-column / full text width

QUERY = """
SELECT dataset, domain, method, kind, run_id, seed, trial_number, "round",
       CASE WHEN dataset = 'waterbirds' THEN id_train ELSE id_macro END AS id_acc,
       CASE WHEN dataset = 'waterbirds' THEN ood_wga ELSE ood_acc END AS ood,
       CASE WHEN dataset = 'waterbirds' THEN 'train' ELSE 'macro' END AS id_axis,
       CASE WHEN dataset = 'waterbirds' THEN 'wga' ELSE 'acc' END AS ood_metric
FROM line_points
WHERE is_selected AND NOT excluded
  AND (kind = 'seed' OR dataset NOT IN ({seed_only}))
""".format(seed_only=", ".join(f"'{d}'" for d in SEED_ONLY))


def probit(p: np.ndarray) -> np.ndarray:
    return special.ndtri(np.clip(p, 1e-4, 1 - 1e-4))


def style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["STIXGeneral", "Times New Roman", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "font.size": 8,
            "axes.titlesize": 8.5,
            "axes.labelsize": 8,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "legend.fontsize": 7.5,
            "axes.edgecolor": INK,
            "axes.labelcolor": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "axes.linewidth": 0.6,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "xtick.major.size": 2.5,
            "ytick.major.size": 2.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.dpi": 300,
        }
    )


def probit_ticks(lo: float, hi: float, max_ticks: int = 5) -> np.ndarray:
    """Round accuracies inside [lo, hi] (probit units), thinned to at most ``max_ticks``.

    Narrow ranges (fewer than 3 of the standard ticks) fall back to an evenly spaced 1 / 2 / 5 % grid.
    """
    t = TICKS[(probit(TICKS) >= lo) & (probit(TICKS) <= hi)]
    while len(t) > max_ticks:
        t = t[::2]
    if len(t) >= 3:
        return t
    a, b = special.ndtr(lo), special.ndtr(hi)
    for step in (0.01, 0.02, 0.05, 0.1):
        g = np.arange(np.ceil(a / step) * step, b, step)
        if len(g) <= max_ticks:
            return np.round(g, 4)
    return t


def pct(v: float) -> str:
    return f"{100 * v:g}"


def draw_panel(ax: plt.Axes, rows: list[dict], title: str, ylabel: str, xlabel: str) -> dict:
    x = probit(np.array([r["id_acc"] for r in rows]))
    y = probit(np.array([r["ood"] for r in rows]))
    slope, intercept = np.polyfit(x, y, 1)
    r = float(np.corrcoef(x, y)[0, 1])

    pad_x, pad_y = 0.08 * (x.max() - x.min()) + 0.05, 0.08 * (y.max() - y.min()) + 0.05
    xlim = (x.min() - pad_x, x.max() + pad_x)
    ylim = (y.min() - pad_y, y.max() + pad_y)

    # y = x reference and the fitted line (drawn under the points).
    d = np.linspace(min(xlim[0], ylim[0]), max(xlim[1], ylim[1]), 2)
    ax.plot(d, d, ls=(0, (3, 2)), lw=0.7, color=MUTED, zorder=1)
    fx = np.linspace(*xlim, 2)
    ax.plot(fx, intercept + slope * fx, lw=1.1, color=INK, zorder=2)

    for m in METHODS:
        sel = [i for i, row in enumerate(rows) if row["method"] == m]
        if sel:
            ax.scatter(
                x[sel], y[sel], s=16, marker=MARKER[m], color=COLOR[m], alpha=0.85, edgecolor="white", lw=0.4, zorder=3
            )

    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    xt, yt = probit_ticks(*xlim), probit_ticks(*ylim)
    ax.set_xticks(probit(xt), [pct(v) for v in xt])
    ax.set_yticks(probit(yt), [pct(v) for v in yt])
    ax.grid(True, lw=0.4, color="#E4E4E4", zorder=0)
    ax.set_axisbelow(True)
    ax.set_title(title, color=INK, pad=4)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    # Positive lines leave the lower-right corner empty, inverse lines the upper-right one.
    ax.text(
        0.97,
        0.04 if slope >= 0 else 0.96,
        f"$R = {r:.2f}$\nslope {slope:.2f}".replace("-", "\u2212"),
        transform=ax.transAxes,
        ha="right",
        va="bottom" if slope >= 0 else "top",
        fontsize=6.5,
        color=INK,
        linespacing=1.15,
        bbox=dict(boxstyle="square,pad=0.15", fc="white", ec="none", alpha=0.8),
        zorder=5,
    )
    return {
        "n": len(rows),
        "n_runs": len({row["run_id"] for row in rows}),
        "r": r,
        "slope": slope,
        "intercept": intercept,
    }


def legend(fig: plt.Figure) -> None:
    handles = [
        Line2D([], [], ls="", marker=MARKER[m], color=COLOR[m], markeredgecolor="white", markersize=5.5, label=LABEL[m])
        for m in LEGEND_ORDER
    ]
    handles += [
        Line2D([], [], color=INK, lw=1.1, label="linear fit (probit)"),
        Line2D([], [], color=MUTED, lw=0.7, ls=(0, (3, 2)), label="$y = x$"),
    ]
    fig.legend(
        handles=handles,
        loc="outside lower center",
        ncol=len(handles),
        frameon=False,
        handletextpad=0.3,
        columnspacing=1.0,
    )


def labels(dataset: str) -> tuple[str, str]:
    """(y label, x label)."""
    if dataset == "waterbirds":
        return "Test worst-group acc. (%)", "Train-mix val. acc. (%)"
    if dataset in ("irm_prob_colored_mnist", "synth01"):
        return "Test-env. acc. (%)", "Train-env. acc. (%)"
    if dataset == "civil_comments":
        return "Held-out group acc. (%)", "Train-group acc. (%)"
    return "Held-out domain acc. (%)", "Train-domain acc. (%)"


def panel_title(dataset: str, domain: str, with_dataset: bool = True) -> str:
    if domain == "-" or dataset == "civil_comments":  # Civil: the held-out group goes in the caption
        return TITLE[dataset]
    dom = DOMAIN_TITLE.get(domain, domain)
    return f"{TITLE[dataset]}: {dom}" if with_dataset else dom


def figure(path: pathlib.Path, grid: list[list[tuple[str, str]]], data: dict, fits: list[dict], suptitle=None) -> None:
    nrows, ncols = len(grid), max(len(r) for r in grid)
    panel_h = 1.55 if ncols >= 4 else 2.05
    height = panel_h * nrows + 0.3 + (0.2 if suptitle else 0.0)
    fig, axes = plt.subplots(nrows, ncols, figsize=(TEXT_WIDTH, height), squeeze=False, layout="constrained")
    fig.get_layout_engine().set(w_pad=0.03, h_pad=0.04, wspace=0.04, hspace=0.06)
    for i, row in enumerate(grid):
        for j in range(ncols):
            ax = axes[i][j]
            if j >= len(row):
                ax.axis("off")
                continue
            dataset, domain = row[j]
            ylabel, xlabel = labels(dataset)
            fit = draw_panel(
                ax, data[(dataset, domain)], panel_title(dataset, domain, suptitle is None), ylabel, xlabel
            )
            if j > 0 and all(r[0] == dataset for r in row):
                ax.set_ylabel("")
            fits.append({"figure": path.stem, "dataset": dataset, "domain": domain, **fit})
    if suptitle:
        fig.suptitle(suptitle, fontsize=9, color=INK)
    legend(fig)
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.02)
    fig.savefig(path.with_suffix(".png"), bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=pathlib.Path, default=pathlib.Path("results/paper"))
    args = p.parse_args()
    import duckdb

    con = duckdb.connect(str(args.out / "paper.duckdb"), read_only=True)
    cur = con.execute(QUERY)
    cols = [c[0] for c in cur.description]
    rows = [dict(zip(cols, r)) for r in cur.fetchall()]
    rows = [r for r in rows if r["id_acc"] is not None and r["ood"] is not None]
    data: dict[tuple[str, str], list[dict]] = {}
    for r in rows:
        data.setdefault((r["dataset"], r["domain"]), []).append(r)

    figdir = args.out / "figures"
    figdir.mkdir(parents=True, exist_ok=True)
    style()
    fits: list[dict] = []
    pacs = [("pacs", d) for d in DOMAINS["pacs"]]
    vlcs = [("vlcs", d) for d in DOMAINS["vlcs"]]
    figure(figdir / "line_main", [PANELS_MAIN], data, fits)
    figure(figdir / "line_pacs", [pacs], data, fits, suptitle="PACS, held-out domain")
    figure(figdir / "line_vlcs", [vlcs], data, fits, suptitle="VLCS, held-out domain")
    figure(figdir / "line_all", [PANELS_MAIN, pacs, vlcs], data, fits)

    # Cross-check against the same fit computed in DuckDB (line_long, probit UDF values stored in the table).
    for f in fits:
        ref = con.execute(
            "SELECT count(*), corr(y, x), regr_slope(y, x) FROM line_long WHERE dataset = ? AND domain = ? "
            "AND unit = 'run' AND NOT excluded AND id_axis = ? AND ood_metric = ? AND x IS NOT NULL "
            "AND y IS NOT NULL AND (kind = 'seed' OR NOT ?)",
            [
                f["dataset"],
                f["domain"],
                *(("train", "wga") if f["dataset"] == "waterbirds" else ("macro", "acc")),
                f["dataset"] in SEED_ONLY,
            ],
        ).fetchone()
        ok = ref is not None and ref[0] == f["n"] and abs(ref[1] - f["r"]) < 1e-6 and abs(ref[2] - f["slope"]) < 1e-6
        f["matches_duckdb"] = ok
        if not ok:
            print("WARNING: fit differs from DuckDB:", f, ref)

    with open(figdir / "line_fits_plotted.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(fits[0]))
        w.writeheader()
        w.writerows(fits)
    with open(figdir / "line_points_plotted.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    for f in fits:
        if f["figure"] == "line_all":
            print(f"{f['dataset']:24s} {f['domain']:14s} n={f['n']:4d} R={f['r']:+.2f} slope={f['slope']:+.2f}")
    print("figures in", figdir)


if __name__ == "__main__":
    main()
