"""Unit tests for Optuna sweep storage defaults and logging."""

import os
from unittest.mock import MagicMock

from fedig.config import ExperimentConfig
from fedig.logging import WandbLogger
from sweeps.common import (
    DEFAULT_STORAGE,
    build_study_name,
    create_study_with_retry,
    get_optuna_storage,
)
from sweeps.fedavg_sweep import make_objective as make_fedavg_objective


def test_optuna_storage_resolution():
    """Verify default storage is sqlite:///optuna.db and memory overrides work."""
    assert DEFAULT_STORAGE == "sqlite:///optuna.db"
    assert get_optuna_storage(None) == "sqlite:///optuna.db"
    assert get_optuna_storage("sqlite:///custom.db") == "sqlite:///custom.db"
    assert get_optuna_storage("memory") is None
    assert get_optuna_storage(":memory:") is None


def test_wandb_logger_log_summary():
    """Verify WandbLogger.log_summary writes to run.summary safely without crashing on None or scalars."""
    config = ExperimentConfig(
        method="fedavg",
        dataset="irm_prob_colored_mnist",
        no_log=False,
    )
    logger = WandbLogger.__new__(WandbLogger)
    logger.config = config
    logger.enabled = True
    mock_run = MagicMock()
    mock_run.summary = {}
    logger.run = mock_run

    summary_payload = {
        "best_val_acc": 0.85,
        "best_round": 10,
        "none_val": None,
        "text": "complete",
    }
    logger.log_summary(summary_payload)

    assert mock_run.summary["best_val_acc"] == 0.85
    assert mock_run.summary["best_round"] == 10
    assert mock_run.summary["text"] == "complete"
    assert "none_val" not in mock_run.summary


def test_sweep_creates_sqlite_db(tmp_path):
    """Verify that create_study_with_retry creates SQLite database file and executes study."""
    db_file = tmp_path / "optuna.db"
    storage_uri = f"sqlite:///{db_file}"

    study_name = build_study_name("fedavg", "synthetic", 2, 1)
    study = create_study_with_retry(study_name=study_name, storage=storage_uri, direction="maximize")

    objective = make_fedavg_objective(
        dataset="synthetic",
        model="simple_cnn",
        clients=2,
        rounds=1,
        seed=42,
        no_log=True,
    )
    study.optimize(objective, n_trials=1)

    assert os.path.exists(db_file)
    assert len(study.trials) == 1
    assert study.best_trial.value is not None
    assert "trial/value" not in study.best_trial.params  # params are suggested params


def test_build_study_name_skew_mode():
    """Verify build_study_name handles default and custom skew_modes."""
    assert build_study_name("fedig", "waterbirds", 15, 300) == "fedig-sweep-waterbirds-c15-r300"
    assert (
        build_study_name("fedig", "waterbirds", 15, 300, skew_mode="unidirectional")
        == "fedig-sweep-waterbirds-c15-r300"
    )
    assert (
        build_study_name("fedig", "waterbirds", 15, 300, skew_mode="extreme")
        == "fedig-sweep-waterbirds-extreme-c15-r300"
    )
    assert (
        build_study_name("fedig", "waterbirds", 15, 300, skew_mode="bidirectional")
        == "fedig-sweep-waterbirds-bidirectional-c15-r300"
    )
