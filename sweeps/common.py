import logging
import sqlite3
import time
from typing import Any

import optuna

LOGGER = logging.getLogger(__name__)


DEFAULT_STORAGE = "sqlite:///optuna.db"


def get_metric_direction(metric: str) -> str:
    """Return Optuna study direction ('minimize' or 'maximize') based on the metric name."""
    metric_lower = metric.lower()
    if "loss" in metric_lower or "err" in metric_lower:
        return "minimize"
    return "maximize"


def extract_objective_value(results: dict[str, Any], metric: str = "val_loss_ema") -> float:
    """Extract the appropriate objective value from training results based on metric name."""
    candidates = [
        f"best_{metric}",
        metric,
        f"final_{metric}",
    ]
    for key in candidates:
        val = results.get(key)
        if val is not None:
            return float(val)
    if "loss" in metric.lower():
        fallback = (
            results.get("best_val_loss_ema") or results.get("final_val_loss_ema") or results.get("final_test_loss")
        )
        return float(fallback) if fallback is not None else float("inf")
    fallback = results.get("best_val_wga") or results.get("best_val_acc") or results.get("final_val_acc")
    return float(fallback) if fallback is not None else 0.0


def get_optuna_storage(storage: str | None = None) -> str | None:
    """Resolve storage URI, defaulting to SQLite optuna.db unless memory requested."""
    if storage is None:
        return DEFAULT_STORAGE
    if storage in ("memory", ":memory:"):
        return None
    return storage


def configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )


def build_study_name(
    method_name: str,
    dataset: str,
    clients: int,
    rounds: int,
    skew_mode: str = "unidirectional",
    batch_size: int = 64,
) -> str:
    """Standardized Optuna study naming convention."""
    base = f"{method_name}-sweep-{dataset}"
    if skew_mode and skew_mode != "unidirectional":
        base = f"{base}-{skew_mode}"
    base = f"{base}-c{clients}-r{rounds}"
    if batch_size != 64:
        base = f"{base}-b{batch_size}"
    return base


def create_study_with_retry(
    study_name: str,
    storage: str | None = None,
    direction: str = "minimize",
    pruner: optuna.pruners.BasePruner | None = None,
    max_attempts: int = 8,
    sleep_seconds: float = 1.0,
) -> optuna.study.Study:
    """Create or load Optuna study, handling SQLite concurrency locks on cluster nodes."""
    resolved_storage = get_optuna_storage(storage)
    for attempt in range(1, max_attempts + 1):
        try:
            return optuna.create_study(
                study_name=study_name,
                storage=resolved_storage,
                direction=direction,
                pruner=pruner,
                load_if_exists=True,
            )

        except sqlite3.OperationalError as error:
            message = str(error).lower()
            if "locked" not in message or attempt == max_attempts:
                raise
            wait_seconds = sleep_seconds * attempt
            LOGGER.warning(
                "SQLite locked during study creation, retrying in %.1fs (%d/%d)",
                wait_seconds,
                attempt,
                max_attempts,
            )
            time.sleep(wait_seconds)
    raise RuntimeError("Failed to create Optuna study due to persistent SQLite locks.")
