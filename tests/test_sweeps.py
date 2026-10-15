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
    """Verify that create_study_with_retry creates SQLite database file and executes study with minimization."""
    import optuna

    db_file = tmp_path / "optuna.db"
    storage_uri = f"sqlite:///{db_file}"

    study_name = build_study_name("fedavg", "synthetic", 2, 1)
    pruner = optuna.pruners.HyperbandPruner(min_resource=1, max_resource=1, reduction_factor=3)
    study = create_study_with_retry(study_name=study_name, storage=storage_uri, pruner=pruner, direction="minimize")

    objective = make_fedavg_objective(
        dataset="synthetic",
        model="simple_cnn",
        clients=2,
        rounds=1,
        eval_every=1,
        seed=42,
        no_log=True,
    )
    study.optimize(objective, n_trials=1)

    assert os.path.exists(db_file)
    assert len(study.trials) == 1
    assert study.best_trial.value is not None
    assert "best_val_loss_ema" in study.best_trial.user_attrs
    assert study.direction == optuna.study.StudyDirection.MINIMIZE
    assert isinstance(study.pruner, optuna.pruners.HyperbandPruner)


def test_eval_callback_and_trial_pruning():
    """Verify that eval_callback reports to trial and raises optuna.TrialPruned when should_prune is True."""
    import optuna

    mock_trial = MagicMock(spec=optuna.Trial)
    mock_trial.number = 0
    mock_trial.params = {"learning_rate": 0.01}
    mock_trial.should_prune.return_value = True

    eval_callback_called = False

    def eval_callback(step: int, metrics: dict) -> None:
        nonlocal eval_callback_called
        eval_callback_called = True
        val_loss_ema = metrics.get("val_loss_ema", metrics.get("val_loss", float("inf")))
        mock_trial.report(val_loss_ema, step=step)
        if mock_trial.should_prune():
            raise optuna.TrialPruned()

    config = ExperimentConfig(
        method="fedavg",
        dataset="synthetic",
        num_clients=2,
        rounds=2,
        eval_every=1,
        model_selection_metric="val_loss_ema",
        val_loss_ema_alpha=0.2,
        no_log=True,
    )

    import pytest

    from fedig.training.federated_runner import run_federated_training

    with pytest.raises(optuna.TrialPruned):
        run_federated_training(config, eval_callback=eval_callback)

    assert eval_callback_called
    assert mock_trial.report.called
    assert mock_trial.should_prune.called


def test_metric_direction_and_extraction():
    """Verify get_metric_direction and extract_objective_value correctly map metrics."""
    from sweeps.common import extract_objective_value, get_metric_direction

    assert get_metric_direction("val_loss_ema") == "minimize"
    assert get_metric_direction("val_loss") == "minimize"
    assert get_metric_direction("final_test_loss") == "minimize"
    assert get_metric_direction("val_acc") == "maximize"
    assert get_metric_direction("val_wga") == "maximize"
    assert get_metric_direction("accuracy") == "maximize"

    results = {
        "best_val_loss_ema": 0.42,
        "best_val_loss": 0.40,
        "best_val_acc": 0.88,
        "best_val_wga": 0.85,
    }
    assert extract_objective_value(results, "val_loss_ema") == 0.42
    assert extract_objective_value(results, "val_loss") == 0.40
    assert extract_objective_value(results, "val_acc") == 0.88
    assert extract_objective_value(results, "val_wga") == 0.85


def test_sweep_custom_metric_and_direction(tmp_path):
    """Verify that run_sweep correctly accepts metric='val_acc' and auto-infers direction='maximize'."""
    import optuna

    from sweeps.fedavg_sweep import run_sweep

    db_file = tmp_path / "optuna_acc.db"
    storage_uri = f"sqlite:///{db_file}"

    study = run_sweep(
        dataset="synthetic",
        model="simple_cnn",
        clients=2,
        rounds=1,
        eval_every=1,
        n_trials=1,
        seed=42,
        storage=storage_uri,
        no_log=True,
        metric="val_acc",
    )
    assert study.direction == optuna.study.StudyDirection.MAXIMIZE
    assert len(study.trials) == 1
    assert study.best_trial.value is not None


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
