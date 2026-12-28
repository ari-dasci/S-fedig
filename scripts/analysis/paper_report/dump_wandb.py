"""Dump the W&B runs used in the paper to Parquet (step 1 of the paper report).

Fetches every run of the paper datasets from the seed project (``fedig-best-configs``) and the sweep project
(``fedig``), caches each run as ``<out>/raw/<project>/<run_id>.json.gz`` (finished runs are never fetched twice) and
flattens the cache into three Parquet files:

- ``runs.parquet``: one row per run (identity, protocol fields, key hyperparameters, summary scalars, full config).
- ``evals.parquet``: one row per evaluation (scalar val / test metrics; test columns are NULL when test was not run).
- ``group_accs.parquet``: one row per (evaluation, split, group) with that group's accuracy.
- ``fedig_lambdas.parquet``: per-round FedIG client weights of every FedIG seed run (min / max / std of lambda and the
  number of negative weights, i.e. how far the server extrapolates beyond the client mixture). Cached separately in
  ``<out>/raw_lambdas``.

Which runs are canonical is decided later in DuckDB (``scripts/analysis/paper_report/schema.sql``), not here.

Usage::

    uv run python scripts/analysis/paper_report/dump_wandb.py [--out results/paper] [--workers 16] [--flatten-only]
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import pathlib
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

PROJECTS = {"fedig-best-configs": "seed", "fedig": "sweep"}
# Datasets of the paper and the earliest creation date considered (older runs predate the current protocols).
DATASETS = {
    "irm_prob_colored_mnist": "2026-11-08",
    "civil_comments": "2026-10-25",
    "waterbirds": "2026-10-01",
    "vlcs": "2026-10-15",
    "pacs": "2026-10-15",
    "synth01": "2026-11-18",
}
SCALAR_KEYS = {
    "round": "round",
    "_step": "step",
    "val_acc": "val_acc",
    "val/wga": "val_wga",
    "val/bal_acc": "val_bal_acc",
    "val_loss": "val_loss",
    "val_loss_ema": "val_loss_ema",
    "test/acc": "test_acc_cur",
    "test/wga": "test_wga",
    "test/bal_acc": "test_bal_acc_cur",
    "test/loss": "test_loss_cur",
    "train/loss": "train_loss",
}
GROUP_RE = re.compile(r"^(val|test)/group_(\d+)_acc$")
HP_KEYS = [
    "learning_rate",
    "optimizer",
    "weight_decay",
    "batch_size",
    "rounds",
    "eval_every",
    "num_clients",
    "model_selection_metric",
    "val_source",
    "mu",
    "lambda_min",
    "beta",
    "gamma",
    "variance_weight",
    "l2r_coeff",
    "cmi_coeff",
    "z_dim",
    "penalty_anneal_rounds",
    "selection_start_fraction",
]
# Per-round FedIG weights, logged by the runner as f"{method}/Train/{metric}" (fedig/methods/fedig.py).
LAMBDA_KEYS = {
    "fedig/Train/lambda_min_val": "lambda_min",
    "fedig/Train/lambda_max_val": "lambda_max",
    "fedig/Train/lambda_std": "lambda_std",
    "fedig/Train/lambda_extrapolation": "n_negative",
}
SUMMARY_KEYS = [
    "best_round",
    "best_val_acc",
    "best_val_wga",
    "best_val_bal_acc",
    "best_val_loss",
    "test_acc",
    "best_test_acc",
    "test_wga_at_best_val",
    "test_bal_acc_at_best_val",
    "final_val_acc",
    "final_val_wga",
    "final_test_acc",
    "final_test_wga",
    "final_test_bal_acc",
    "trial/number",
    "trial/state",
]


def _finite(v: Any) -> float | None:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    return float(v) if math.isfinite(v) else None


def _keep_history_row(row: dict[str, Any]) -> dict[str, Any] | None:
    """Evaluation rows only (``scan_history`` fills every key, with None where the row did not log it)."""
    if row.get("val_acc") is None and row.get("test/acc") is None:
        return None
    return {k: v for k, v in row.items() if v is not None and (k in SCALAR_KEYS or GROUP_RE.match(k))}


def tested_flags(history: list[dict[str, Any]], config: dict[str, Any]) -> tuple[list[bool], list[bool]]:
    """Replay ``ModelSelector.update``: test runs when validation improves (after the selection start) or at the end.

    ``test/acc`` is carried forward between test evaluations, so the history alone does not say when test ran.
    Returns (tested, improved) per history row; the last improved row is the selected checkpoint.
    """
    metric = config.get("model_selection_metric") or "val_acc"
    frac = config.get("selection_start_fraction") or 0.0
    total = (config.get("epochs") if config.get("method") == "vrex" else config.get("rounds")) or 0
    best = {"val_acc": -1.0, "val_wga": -1.0, "val_bal_acc": -1.0, "val_loss": math.inf, "val_loss_ema": math.inf}
    flags, improved = [], []
    val_rows = [i for i, h in enumerate(history) if "val_acc" in h]
    last = val_rows[-1] if val_rows else -1
    for i, h in enumerate(history):
        if "val_acc" not in h:
            flags.append(True)  # no validation split: test every eval
            improved.append(False)
            continue
        step = h.get("round", h.get("_step", 0))
        eligible = step >= frac * total
        wga = h.get("val/wga")
        if metric in ("val_loss", "val_loss_ema"):
            key, v, better = metric, h.get(metric), lambda a, b: a < b
        elif metric == "val_bal_acc":
            key, v, better = "val_bal_acc", h.get("val/bal_acc"), lambda a, b: a > b
        elif wga is not None:
            key, v, better = "val_wga", wga, lambda a, b: a > b
        else:
            key, v, better = "val_acc", h.get("val_acc"), lambda a, b: a > b
        is_better = eligible and v is not None and better(v, best[key])
        if is_better:
            best[key] = v
        flags.append(bool(is_better or i == last or config.get("eval_test_always")))
        improved.append(bool(is_better))
    return flags, improved


def fetch_run(run: Any, project: str, raw_dir: pathlib.Path) -> str:
    path = raw_dir / project / f"{run.id}.json.gz"
    if path.exists():
        cached = json.loads(gzip.decompress(path.read_bytes()))
        if cached["state"] not in ("running", "pending") and cached["state"] == run.state:
            return "cached"
    history = [h for row in run.scan_history(page_size=2000) if (h := _keep_history_row(row)) is not None]
    summary = {k: v for k, v in run.summary._json_dict.items() if not k.startswith(("fedig/", "_"))}
    record = dict(
        project=project,
        id=run.id,
        name=run.name,
        group=run.group,
        state=run.state,
        created=str(run.created_at),
        config=dict(run.config),
        summary=summary,
        history=history,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(gzip.compress(json.dumps(record, default=str).encode()))
    return "fetched"


def fetch_all(raw_dir: pathlib.Path, workers: int) -> None:
    import wandb

    api = wandb.Api(timeout=180)
    entity = api.default_entity
    for project in PROJECTS:
        for dataset, since in DATASETS.items():
            filters = {"$and": [{"config.dataset": dataset}, {"created_at": {"$gt": since}}]}
            runs = list(api.runs(f"{entity}/{project}", filters=filters, per_page=500))
            counts: dict[str, int] = {}
            with ThreadPoolExecutor(workers) as ex:
                futures = [ex.submit(fetch_run, r, project, raw_dir) for r in runs]
                for f in as_completed(futures):
                    try:
                        status = f.result()
                    except Exception as e:  # noqa: BLE001 - report and keep going; a re-run retries the run
                        status = f"error: {type(e).__name__}"
                        print("   ", status, e, flush=True)
                    counts[status] = counts.get(status, 0) + 1
            print(f"{project:20s} {dataset:24s} {len(runs):5d} runs {counts}", flush=True)


def fetch_lambda_run(run: Any, lambda_dir: pathlib.Path) -> str:
    path = lambda_dir / f"{run.id}.json.gz"
    if path.exists():
        return "cached"
    keys = ["round", *LAMBDA_KEYS]
    rows = [
        {"round": int(h["round"]), **{dst: _finite(h.get(src)) for src, dst in LAMBDA_KEYS.items()}}
        for h in run.scan_history(keys=keys, page_size=5000)
        if h.get("round") is not None
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(gzip.compress(json.dumps({"id": run.id, "rows": rows}).encode()))
    return "fetched"


def fetch_fedig_lambdas(raw_dir: pathlib.Path, lambda_dir: pathlib.Path, workers: int) -> None:
    """Per-round lambda traces of the finished FedIG seed runs already in the cache."""
    import wandb

    ids = []
    for path in sorted((raw_dir / "fedig-best-configs").glob("*.json.gz")):
        r = json.loads(gzip.decompress(path.read_bytes()))
        if r["config"].get("method") == "fedig" and r["state"] == "finished":
            ids.append(r["id"])
    api = wandb.Api(timeout=180)
    entity = api.default_entity
    counts: dict[str, int] = {}
    with ThreadPoolExecutor(workers) as ex:
        futures = [
            ex.submit(lambda i: fetch_lambda_run(api.run(f"{entity}/fedig-best-configs/{i}"), lambda_dir), i)
            for i in ids
        ]
        for f in as_completed(futures):
            try:
                status = f.result()
            except Exception as e:  # noqa: BLE001
                status = f"error: {type(e).__name__}"
                print("   ", status, e, flush=True)
            counts[status] = counts.get(status, 0) + 1
    print(f"fedig lambdas: {len(ids)} FedIG seed runs {counts}", flush=True)


def flatten_lambdas(lambda_dir: pathlib.Path, out: pathlib.Path) -> None:
    rows = []
    for path in sorted(lambda_dir.glob("*.json.gz")):
        r = json.loads(gzip.decompress(path.read_bytes()))
        rows += [{"run_id": r["id"], **row} for row in r["rows"]]
    pq.write_table(pa.Table.from_pylist(rows), out / "fedig_lambdas.parquet")
    print(f"fedig_lambdas.parquet: {len(rows)} rows")


def flatten(raw_dir: pathlib.Path, out: pathlib.Path) -> None:
    runs, evals, groups = [], [], []
    for path in sorted(raw_dir.glob("*/*.json.gz")):
        r = json.loads(gzip.decompress(path.read_bytes()))
        c, s = r["config"], r["summary"]
        group = r["group"] or ""
        role = PROJECTS[r["project"]]
        if role == "sweep" and "-stage2-" in group:
            role = "stage2"
        row: dict[str, Any] = dict(
            project=r["project"],
            run_id=r["id"],
            name=r["name"],
            group=group,
            state=r["state"],
            created=r["created"],
            role=role,
            dataset=c.get("dataset"),
            test_domain=None if c.get("test_domain") is None else str(c.get("test_domain")),
            method=c.get("method"),
            seed=c.get("seed"),
            model=c.get("model"),
        )
        for k in HP_KEYS:
            v = c.get(k)
            row[f"hp_{k}"] = None if v is None else str(v)
        for k in SUMMARY_KEYS:
            v = s.get(k)
            row[k.replace("/", "_")] = str(v) if k == "trial/state" and v is not None else _finite(v)
        row["config_json"] = json.dumps(c, default=str, sort_keys=True)
        runs.append(row)

        r["history"] = [h for row in r["history"] if (h := _keep_history_row(row)) is not None]
        flags, improved = tested_flags(r["history"], c)
        for i, h in enumerate(r["history"]):
            rnd = h.get("round", h.get("_step"))
            e: dict[str, Any] = {"run_id": r["id"], "eval_idx": i, "round": None if rnd is None else int(rnd)}
            for src, dst in SCALAR_KEYS.items():
                if dst not in ("round",):
                    e[dst] = _finite(h.get(src))
            e["tested"] = flags[i]
            e["improved"] = improved[i]
            evals.append(e)
            for k, v in h.items():
                m = GROUP_RE.match(k)
                if m and _finite(v) is not None:
                    groups.append(
                        {"run_id": r["id"], "eval_idx": i, "split": m.group(1), "grp": int(m.group(2)), "acc": float(v)}
                    )
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in (("runs", runs), ("evals", evals), ("group_accs", groups)):
        pq.write_table(pa.Table.from_pylist(rows), out / f"{name}.parquet")
        print(f"{name}.parquet: {len(rows)} rows")
    inventory: dict[tuple, int] = {}
    for r in runs:
        k = (r["dataset"], r["project"], r["group"], r["method"], r["state"], r["created"][:10])
        inventory[k] = inventory.get(k, 0) + 1
    lines = ["\t".join(map(str, (*k, n))) for k, n in sorted(inventory.items(), key=lambda x: tuple(map(str, x[0])))]
    (out / "inventory.tsv").write_text("dataset\tproject\tgroup\tmethod\tstate\tcreated\tn\n" + "\n".join(lines) + "\n")
    print(f"inventory.tsv: {len(lines)} groups")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=pathlib.Path, default=pathlib.Path("results/paper"))
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--flatten-only", action="store_true", help="Rebuild the Parquet files from the cache only")
    args = p.parse_args()
    raw_dir, lambda_dir = args.out / "raw", args.out / "raw_lambdas"
    if not args.flatten_only:
        fetch_all(raw_dir, args.workers)
        fetch_fedig_lambdas(raw_dir, lambda_dir, args.workers)
    flatten(raw_dir, args.out)
    flatten_lambdas(lambda_dir, args.out)


if __name__ == "__main__":
    main()
