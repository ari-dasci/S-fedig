"""Build the paper report from the W&B dump (step 2 of the paper report).

Loads ``runs`` / ``evals`` / ``group_accs`` Parquet files written by ``dump_wandb.py`` into ``<out>/paper.duckdb``, runs
``schema.sql`` (canonical run selection), ``tables.sql`` (headline accuracy) and ``line.sql`` (accuracy on the line),
exports every result table to ``<out>/tables/*.csv`` and writes ``<out>/REPORT.md``.

Usage::

    uv run --extra report python scripts/analysis/paper_report/build.py [--out results/paper] [--degenerate-margin 0.05]

Explore afterwards with ``duckdb results/paper/paper.duckdb`` (or ``duckdb.connect`` in Python).
"""

from __future__ import annotations

import argparse
import datetime
import math
import pathlib

import duckdb
from scipy import special, stats

HERE = pathlib.Path(__file__).parent
SQL_FILES = ("schema.sql", "tables.sql", "line.sql", "fedig.sql")
EXPORT = (
    "per_seed",
    "acc_by_domain",
    "acc_avg_domains",
    "paper_table_long",
    "paired_vs_fedavg",
    "line_points",
    "run_quality",
    "line_fits",
    "line_residuals",
    "fedig_lambda_runs",
    "fedig_lambda_summary",
    "civil_fairness_seed",
    "civil_fairness",
)
METHODS = ("fedavg", "fedig", "fediir", "fedsr", "vrex")
METHOD_LABEL = {"fedavg": "FedAvg", "fedig": "FedIG", "fediir": "FedIIR", "fedsr": "FedSR", "vrex": "V-REx"}
# Seed runs expected per (dataset, domain, method) after deduplication.
EXPECTED_SEEDS = {
    "irm_prob_colored_mnist": 10,
    "civil_comments": 10,
    "waterbirds": 5,
    "vlcs": 10,
    "pacs": 10,
    "synth01": 10,
}
PROBIT_EPS = 1e-4


def probit(p: float | None) -> float | None:
    if p is None or not math.isfinite(p):
        return None
    return float(special.ndtri(min(max(p, PROBIT_EPS), 1.0 - PROBIT_EPS)))


def t_ppf(q: float, df: int) -> float | None:
    return float(stats.t.ppf(q, df)) if df and df > 0 else None


def connect(out: pathlib.Path, margin: float) -> duckdb.DuckDBPyConnection:
    db = out / "paper.duckdb"
    db.unlink(missing_ok=True)
    con = duckdb.connect(str(db))
    double, bigint = duckdb.sqltype("DOUBLE"), duckdb.sqltype("BIGINT")
    con.create_function("probit", probit, [double], double, null_handling="special")
    con.create_function("t_ppf", t_ppf, [double, bigint], double)
    con.execute(f"SET VARIABLE degenerate_margin = {float(margin)}")
    for name in ("runs", "evals", "group_accs", "fedig_lambdas"):
        con.execute(f"CREATE TABLE {name} AS SELECT * FROM read_parquet('{out / name}.parquet')")
    for f in SQL_FILES:
        con.execute((HERE / f).read_text())
    return con


def check(con: duckdb.DuckDBPyConnection) -> list[str]:
    """Seed-count sanity checks; returns warnings (also printed)."""
    warnings = []
    rows = con.execute("SELECT dataset, domain, method, count(*) FROM seed_runs GROUP BY ALL ORDER BY ALL").fetchall()
    seen = {(d, m) for d, _, m, _ in rows}
    for dataset, n_exp in EXPECTED_SEEDS.items():
        for m in METHODS:
            if (dataset, m) not in seen:
                warnings.append(f"{dataset}/{m}: no seed runs")
    for d, dom, m, n in rows:
        if n != EXPECTED_SEEDS[d]:
            warnings.append(f"{d}/{dom}/{m}: {n} seed runs, expected {EXPECTED_SEEDS[d]}")
    missing = con.execute("SELECT count(*) FROM per_seed WHERE score IS NULL").fetchone()[0]
    if missing:
        warnings.append(f"{missing} seed runs without a headline score")
    for w in warnings:
        print("WARNING:", w)
    return warnings


# ----------------------------------------------------------------------------------------------------------- report
def fmt(v: object, nd: int = 1) -> str:
    if v is None:
        return ""
    if isinstance(v, float):
        return f"{v:.{nd}f}" if math.isfinite(v) else ""
    return str(v)


def md_table(header: list[str], rows: list[list[object]], align: str | None = None) -> str:
    align = align or "l" + "r" * (len(header) - 1)
    sep = ["---:" if a == "r" else "---" for a in align]
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join(sep) + " |"]
    lines += ["| " + " | ".join(fmt(c) if not isinstance(c, str) else c for c in r) + " |" for r in rows]
    return "\n".join(lines)


def pm(mean: float | None, std: float | None) -> str:
    if mean is None:
        return ""
    return f"{mean:.1f} ± {std:.1f}" if std is not None and math.isfinite(std) else f"{mean:.1f}"


def bold_best(cells: dict[str, tuple[float | None, str]]) -> dict[str, str]:
    best = max((v for v, _ in cells.values() if v is not None), default=None)
    return {m: (f"**{s}**" if v is not None and v == best else s) for m, (v, s) in cells.items()}


def report(con: duckdb.DuckDBPyConnection, out: pathlib.Path, margin: float, warnings: list[str]) -> str:
    q = lambda sql: con.execute(sql).fetchall()  # noqa: E731
    parts = [
        "# FedIG paper results",
        "",
        f"Generated {datetime.date.today().isoformat()} by `scripts/paper_report/build.py` from the W&B dump in "
        f"`{out}` (`dump_wandb.py`). All numbers in %, mean ± std over seeds. Database: `{out / 'paper.duckdb'}`.",
        "",
    ]
    if warnings:
        parts += ["**Checks failed:**", "", *[f"- {w}" for w in warnings], ""]

    # Headline table.
    ds = q("SELECT DISTINCT dataset, label, ord FROM paper_table_long ORDER BY ord")
    vals = {
        (d, m): (mean, std, n) for d, m, mean, std, n in q("SELECT dataset, method, mean, std, n FROM paper_table_long")
    }
    col_names = {
        "irm_prob_colored_mnist": "CMNIST acc",
        "civil_comments": "Civil `male_toxic` acc",
        "waterbirds": "Waterbirds WGA",
        "vlcs": "VLCS avg",
        "pacs": "PACS avg",
        "synth01": "synth01 acc",
    }
    per_col = {}
    for d, _, _ in ds:
        per_col[d] = bold_best(
            {m: (vals.get((d, m), (None,))[0], pm(*vals.get((d, m), (None, None))[:2])) for m in METHODS}
        )
    rows = [[METHOD_LABEL[m], *[per_col[d][m] for d, _, _ in ds]] for m in METHODS]
    n_row = ["seeds", *[str(vals.get((d, "fedig"), (None, None, ""))[2]) for d, _, _ in ds]]
    parts += ["## 1. Headline", "", md_table(["Method", *[col_names.get(d, d) for d, _, _ in ds]], rows + [n_row]), ""]

    # Per-domain tables.
    for d, label, _ in q("SELECT DISTINCT dataset, label, ord FROM acc_avg_domains ORDER BY ord"):
        doms = [r[0] for r in q(f"SELECT DISTINCT domain FROM acc_by_domain WHERE dataset = '{d}' ORDER BY domain")]
        cell = {
            (dom, m): (mean, std)
            for dom, m, mean, std in q(
                f"SELECT domain, method, mean, std FROM acc_by_domain WHERE dataset = '{d}' UNION ALL "
                f"SELECT 'avg', method, mean, std FROM acc_avg_domains WHERE dataset = '{d}'"
            )
        }
        cols = {
            dom: bold_best(
                {m: (cell.get((dom, m), (None,))[0], pm(*cell.get((dom, m), (None, None)))) for m in METHODS}
            )
            for dom in [*doms, "avg"]
        }
        rows = [[METHOD_LABEL[m], *[cols[dom][m] for dom in [*doms, "avg"]]] for m in METHODS]
        parts += [f"## {label}: per test domain", "", md_table(["Method", *doms, "Avg"], rows), ""]

    # Paired vs FedAvg.
    rows = [
        [label_dom, METHOD_LABEL[m], f"{md:+.1f}", f"[{lo:+.1f}, {hi:+.1f}]", f"{w}/{n}"]
        for label_dom, m, md, lo, hi, w, n in q(
            "SELECT i.label || CASE WHEN p.domain = '-' THEN '' ELSE ' ' || p.domain END, p.method, p.mean_diff, "
            "p.ci_lo, p.ci_hi, p.wins, p.n FROM paired_vs_fedavg p JOIN dataset_info i USING (dataset) "
            "WHERE p.domain = 'avg' OR p.dataset NOT IN ('pacs', 'vlcs') ORDER BY i.ord, p.method"
        )
        if lo is not None
    ]
    parts += [
        "## 2. Seed-paired difference vs FedAvg",
        "",
        "Same seed, headline metric; 95% t interval; wins = seeds where the method beats FedAvg.",
        "",
        md_table(["Dataset", "Method", "Δ", "95% CI", "Wins"], rows, "llrrr"),
        "",
    ]

    # Accuracy on the line.
    parts += [
        "## 3. Accuracy on the line",
        "",
        "Points: every evaluation with an OOD value, from the seed runs and the sweep trials (`line_points`). "
        "x = probit(ID acc), y = probit(OOD acc). ID axis `macro` = unweighted mean of the training-domain validation "
        "groups (Salaudeen et al.; CMNIST / synth01 env 0/1 holdouts, CivilComments the 15 training groups, Waterbirds the 4 "
        "groups; DomainBed has no validation groups, so it is pooled val acc). `train` reweights Waterbirds validation to "
        "the training group mix. A point is degenerate when its class-balanced ID score is below "
        f"1/K + {margin:g} (near-constant predictor). *Filtered* fits drop degenerate points and points at or below "
        "the dataset's ID cutoff (`dataset_info.id_min`; synth01 0.78: undertrained checkpoints below the shape-only "
        "ID accuracy 0.80, minus 2 holdout standard errors).",
        "",
        "Except for CMNIST / synth01 (test env logged every evaluation), test is only evaluated when validation improves or at "
        "the last round, so checkpoint points are a selection-biased subset of each run.",
        "",
    ]
    rows = q(
        """
        SELECT label || CASE WHEN domain = '-' THEN '' ELSE ' ' || domain END, ood_metric, id_axis, unit,
               max(CASE WHEN subset = 'all' THEN n END), max(CASE WHEN subset = 'all' THEN r END),
               max(CASE WHEN subset = 'filtered' THEN n END), max(CASE WHEN subset = 'filtered' THEN r END),
               max(CASE WHEN subset = 'filtered' THEN slope END)
        FROM line_fits
        WHERE methods = 'all'
          AND (id_axis = 'macro' OR (dataset = 'waterbirds' AND id_axis = 'train'))
          AND (ood_metric = 'acc' OR dataset = 'waterbirds')
        GROUP BY ALL ORDER BY any_value(ord), 1, 2, 3, 4 DESC
        """
    )
    rows = [[a, b, c, u, n1, fmt(r1, 2), n2, fmt(r2, 2), fmt(s2, 2)] for a, b, c, u, n1, r1, n2, r2, s2 in rows]
    parts += [
        "### Fits (all methods)",
        "",
        md_table(["Dataset", "OOD", "ID axis", "Unit", "n", "R", "n (filtered)", "R", "Slope"], rows, "lllrrrrrr"),
        "",
    ]
    rows = q(
        """
        SELECT label || CASE WHEN domain = '-' THEN '' ELSE ' ' || domain END, method, mean_residual, sd_residual, n
        FROM line_residuals
        WHERE id_axis = 'macro' AND (ood_metric = 'acc')
        ORDER BY ord, domain, method
        """
    )
    rows = [[a, METHOD_LABEL[m], f"{mr:+.3f}", fmt(sd, 3), n] for a, m, mr, sd, n in rows]
    parts += [
        "### Effective robustness (probit residual)",
        "",
        "Seed runs at their selected checkpoint against the line fitted on the other methods' filtered "
        "checkpoints (seeds + sweeps), macro ID axis, OOD accuracy. Positive = above the line.",
        "",
        md_table(["Dataset", "Method", "Mean residual", "SD", "n"], rows, "llrrr"),
        "",
    ]

    # Sources.
    rows = q(
        """
        SELECT i.label, r.kind, regexp_replace(r."group", '^(fedavg|fedig|fediir|fedsr|vrex)', '<m>') AS grp,
               count(*), min(r.created_day)::VARCHAR, max(r.created_day)::VARCHAR
        FROM report_runs r JOIN dataset_info i USING (dataset)
        GROUP BY ALL ORDER BY any_value(i.ord), 2, 3
        """
    )
    # CivilComments gender fairness.
    cols = ("male_tox", "female_tox", "gap_tox", "male_non", "female_non", "gap_non", "worst", "avg")
    stats = {
        m: dict(zip(cols, zip(v[0::2], v[1::2], strict=True), strict=True))
        for m, *v in q(
            "SELECT method, " + ", ".join(f"{c}_mean, {c}_std" for c in cols) + " FROM civil_fairness ORDER BY method"
        )
    }
    rows = [[METHOD_LABEL[m], *[pm(*stats[m][c]) for c in cols]] for m in METHODS if m in stats]
    parts += [
        "## 3b. CivilComments: gender fairness",
        "",
        "Seed runs at the selected checkpoint (best validation WGA). Per-group accuracy = recall of the group's class. "
        "Male toxic is the unseen test group; male non-toxic and the female groups are validation holdouts of training "
        "clients. Gaps: male − female (0 = parity; negative = male comments served worse). Worst / avg over the 16 groups.",
        "",
        md_table(
            [
                "Method",
                "Toxic recall, male (test)",
                "Toxic recall, female",
                "Gap toxic (M−F)",
                "Non-toxic recall, male",
                "Non-toxic recall, female",
                "Gap non-toxic (M−F)",
                "Worst group",
                "Avg group",
            ],
            rows,
        ),
        "",
    ]
    parts += [
        "## 4. FedIG client weights (extrapolation)",
        "",
        "FedIG seed runs, rounds with the penalty on. λ_k < 0 means the server extrapolates beyond the client mixture; "
        "the bound is the `lambda_min` hyperparameter, uniform weights are 1/K. *Selected* = the reported checkpoint "
        "(mean ± std over seeds); *mean min λ* averages each round's smallest weight; *rounds < 0* is the share of "
        "rounds with at least one negative weight.",
        "",
        md_table(
            [
                "Dataset",
                "K",
                "Bound",
                "Min λ (selected)",
                "Max λ (selected)",
                "Mean min λ",
                "Min λ ever",
                "Rounds < 0",
                "Rounds at bound",
            ],
            [
                [
                    lab,
                    str(k),
                    f"{b:.2f}",
                    f"{ms:.3f} ± {ss:.3f}" if ms is not None and ss is not None else fmt(ms, 3),
                    fmt(mx, 2),
                    fmt(mm, 3),
                    fmt(mo, 2),
                    f"{100 * fe:.0f}%",
                    f"{100 * fb:.0f}%",
                ]
                for lab, k, b, ms, ss, mx, mm, mo, fe, fb in q(
                    "SELECT label || CASE WHEN domain = '-' THEN '' ELSE ' ' || domain END, num_clients, lambda_bound, "
                    "lambda_min_selected_mean, lambda_min_selected_std, lambda_max_selected_mean, lambda_min_mean, "
                    "lambda_min_overall, frac_rounds_extrapolating, frac_rounds_at_bound "
                    "FROM fedig_lambda_summary ORDER BY ord, domain"
                )
            ],
            "lrrrrrrrr",
        ),
        "",
        "## 5. Sources",
        "",
        md_table(["Dataset", "Kind", "W&B group", "Runs", "From", "To"], [list(r) for r in rows], "lllrll"),
        "",
        "## 6. Caveats to disclose",
        "",
        "- **CMNIST**: IRM / V-REx selection rule, min(env 0, env 1, test) picks hyperparameters and the round once in "
        "the sweep; seeds report the last evaluation (`final_test_acc`).",
        "- **CivilComments**: `male_toxic` held out (the off-the-line group in our runs, R < 0; `male_nontoxic` is flat); "
        "each group is single-class, so test accuracy is toxic recall on male comments. Selection on validation WGA. "
        "In the fairness table the female groups are validation holdouts of training clients, the male toxic group is "
        "unseen.",
        "- **Waterbirds**: 5 seeds (9 Oct 2026, `resnet18` groups); tuned on `simple_cnn` sweeps, which are the sweep "
        "points on its line. Metric: test WGA at the best validation WGA checkpoint.",
        "- **PACS / VLCS**: leave one domain out, 20% train-domain holdouts pooled for validation; the average is over "
        "domains within each seed.",
        "- **synth01**: rendered cube / sphere vs background colour, 20% label noise, 2 clients (rho 0.9 / 0.8), test "
        "`test_flip` (rho 0.1); ResNet-18 from scratch, 1000 rounds, penalty anneal 250. Same test-env selection as "
        "CMNIST (disclosed oracle); with ID-only selection every method sits at the background end (docs/synth01.md).",
        "",
    ]
    return "\n".join(parts)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=pathlib.Path, default=pathlib.Path("results/paper"))
    p.add_argument("--degenerate-margin", type=float, default=0.05)
    args = p.parse_args()
    con = connect(args.out, args.degenerate_margin)
    warnings = check(con)
    tables = args.out / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    for t in EXPORT:
        con.execute(f"COPY (SELECT * FROM {t}) TO '{tables / t}.csv' (HEADER)")
    text = report(con, args.out, args.degenerate_margin, warnings)
    (args.out / "REPORT.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
