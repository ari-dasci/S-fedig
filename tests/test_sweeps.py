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

    from fedig.training.runner import run_federated_training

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


def test_camelyon_pruner_and_sampler():
    """Verify get_camelyon_pruner defaults to NopPruner (anti-deadlock) or MedianPruner with 40% grace period."""
    import optuna

    from sweeps.common import get_camelyon_pruner, get_camelyon_sampler

    # Default should be NopPruner to avoid frozen-median pruning deadlock on noisy OOD metrics
    nop_pruner = get_camelyon_pruner(rounds=100)
    assert isinstance(nop_pruner, optuna.pruners.NopPruner)

    # Explicit median pruner should enforce 40% grace period
    median_pruner = get_camelyon_pruner(rounds=100, pruner_type="median")
    assert isinstance(median_pruner, optuna.pruners.MedianPruner)
    assert median_pruner._n_warmup_steps == 40
    assert median_pruner._n_startup_trials == 5

    sampler = get_camelyon_sampler(d=4, seed=123)
    assert isinstance(sampler, optuna.samplers.TPESampler)
    assert sampler._n_startup_trials == 20
    assert sampler._multivariate is True


def test_tpe_sampler_isic_and_pacs():
    """Verify get_tpe_sampler configures multivariate, constant_liar, group, and 10 startup trials."""
    import optuna

    from sweeps.common import get_tpe_sampler

    sampler = get_tpe_sampler(d=4, seed=42)
    assert isinstance(sampler, optuna.samplers.TPESampler)
    assert sampler._n_startup_trials == 10
    assert sampler._multivariate is True
    assert sampler._group is True
    assert sampler._constant_liar is True


def test_stage2_verification_ranking(tmp_path):
    """Verify Stage 2 racing prevents seed-hacking by ranking candidates with mu + 0.5*sigma."""
    import optuna

    from sweeps.common import run_stage2_verification, update_best_config_file

    study = optuna.create_study(direction="minimize")

    # Candidate A had a lucky low loss in Stage 1, but unstable across seeds
    trial_a = optuna.trial.create_trial(
        params={"lr": 0.001},
        distributions={"lr": optuna.distributions.FloatDistribution(1e-4, 1e-1)},
        value=0.40,
        user_attrs={"best_val_acc": 0.85, "test_acc_at_best_val": 0.60},
    )
    study.add_trial(trial_a)

    # Candidate B had higher loss in Stage 1, but highly stable across seeds
    trial_b = optuna.trial.create_trial(
        params={"lr": 0.01},
        distributions={"lr": optuna.distributions.FloatDistribution(1e-4, 1e-1)},
        value=0.50,
        user_attrs={"best_val_acc": 0.80, "test_acc_at_best_val": 0.75},
    )
    study.add_trial(trial_b)

    def make_config_fn(params, seed):
        return {"params": params, "seed": seed}

    def train_fn(cfg):
        # Candidate A collapses on subsequent seeds
        if cfg["params"]["lr"] == 0.001:
            val_loss = 0.90 if cfg["seed"] == 43 else 0.85
            return {"best_val_loss_ema": val_loss, "best_val_acc": 0.55, "test_acc": 0.50}
        # Candidate B remains rock solid
        val_loss = 0.51 if cfg["seed"] == 43 else 0.49
        return {"best_val_loss_ema": val_loss, "best_val_acc": 0.81, "test_acc": 0.76}

    results = run_stage2_verification(
        study=study,
        make_config_fn=make_config_fn,
        train_fn=train_fn,
        base_seed=42,
        top_k=2,
        n_seeds=3,
        metric="val_loss_ema",
        direction="minimize",
    )

    # Candidate B (lr=0.01) should win the verification race!
    assert results["best_params"]["lr"] == 0.01
    assert len(results["all_candidates"]) == 2

    # Verify config updating
    cfg_file = tmp_path / "best_test.json"
    update_best_config_file(cfg_file, "fedavg", results["best_params"])
    assert cfg_file.is_file()

    import json

    with open(cfg_file) as f:
        saved = json.load(f)
    assert saved["fedavg"]["lr"] == 0.01


def test_two_stage_sweep_execution(tmp_path):
    """Test full execution of two-stage sweep on synthetic dataset with SQLite DB file persistence."""
    import optuna

    from sweeps.fedavg_sweep import run_sweep

    cfg_file = tmp_path / "best_synthetic.json"
    db_file = tmp_path / "custom_optuna.db"

    # Test that passing a plain path without sqlite:/// works via get_optuna_storage
    study = run_sweep(
        dataset="synthetic",
        model="simple_cnn",
        clients=2,
        rounds=2,
        eval_every=1,
        n_trials=2,
        seed=42,
        storage=str(db_file),
        no_log=True,
        two_stage=True,
        stage2_seeds=2,
        stage2_top_k=2,
        output_config_file=str(cfg_file),
    )

    assert len(study.trials) == 2
    assert study.user_attrs.get("stage2_verified_best_params") is not None
    assert cfg_file.is_file()
    assert db_file.is_file()

    # Verify both Stage 1 and Stage 2 companion studies exist in SQLite DB
    studies = optuna.get_all_study_names(storage=f"sqlite:///{db_file}")
    assert study.study_name in studies
    assert f"{study.study_name}-stage2" in studies

    stage2_study = optuna.load_study(study_name=f"{study.study_name}-stage2", storage=f"sqlite:///{db_file}")
    assert len(stage2_study.trials) > 0
    assert stage2_study.trials[0].user_attrs.get("stage") == 2


def test_single_stage_sweep_respects_pruner(tmp_path, monkeypatch):
    """--pruner nop disables Hyperband for single-stage sweeps; the default keeps Hyperband."""
    import optuna

    import sweeps.sweep as sweep_mod

    seen = []
    real = sweep_mod.create_study_with_retry

    def spy(**kwargs):
        seen.append(type(kwargs["pruner"]))
        return real(**kwargs)

    monkeypatch.setattr(sweep_mod, "create_study_with_retry", spy)
    for i, pruner in enumerate((None, "nop")):
        sweep_mod.run_sweep(
            method="fedavg", dataset="synthetic", model="simple_cnn", clients=2, rounds=1, eval_every=1, n_trials=1,
            storage=f"sqlite:///{tmp_path}/p{i}.db", no_log=True, metric="val_acc", pruner=pruner,
        )  # fmt: skip
    assert seen == [optuna.pruners.HyperbandPruner, optuna.pruners.NopPruner]


def test_config_variant_names_selection_start():
    from fedig.config import ExperimentConfig
    from sweeps.common import config_variant

    const = dict(lr_schedule="constant")
    assert config_variant(ExperimentConfig(dataset="celeba", **const)) == "embeddings-sel50"
    spawrious = ExperimentConfig(dataset="spawrious", env_partition="beta_skew", **const)
    assert config_variant(spawrious) == "embeddings-beta_skew-sel50"
    assert config_variant(ExperimentConfig(dataset="waterbirds", **const)) == ""


def test_fixed_lr_and_optimizer_are_not_sampled(tmp_path):
    import json

    import optuna

    from fedig.config import ExperimentConfig
    from sweeps.common import config_variant
    from sweeps.sweep import build_parser, export_best_configs, fixed_params_of, run_sweep, suggest_params

    fixed = fixed_params_of(
        build_parser().parse_args(["--method", "fedig", "--fixed-lr", "5e-5", "--fixed-optimizer", "adam"])
    )
    assert fixed == {"optimizer": "adam", "learning_rate": 5e-5}
    assert fixed_params_of(build_parser().parse_args(["--method", "fedig"])) == {}

    trial = optuna.trial.FixedTrial({"weight_decay": 1e-4, "mu": 0.1, "lambda_min": -1.0, "beta": 0.5})
    params = suggest_params("fedig", trial, two_stage=False, fixed=fixed)
    assert params["learning_rate"] == 5e-5 and params["optimizer"] == "adam"

    # Fixed values name the study / config for every dataset; nothing fixed keeps existing names.
    const = dict(lr_schedule="constant")
    assert config_variant(ExperimentConfig(dataset="waterbirds", **const), fixed) == "adam-lr5e-05"
    celeba = ExperimentConfig(dataset="celeba", **const)
    assert config_variant(celeba, {"learning_rate": 5e-5}) == "embeddings-sel50-lr5e-05"
    assert config_variant(celeba, {}) == "embeddings-sel50"
    assert config_variant(ExperimentConfig(dataset="waterbirds"), fixed) == "cos-adam-lr5e-05"

    storage = f"sqlite:///{tmp_path}/fixed.db"
    kw = dict(dataset="synthetic", model="simple_cnn", clients=2, rounds=1, eval_every=1, no_log=True, metric="val_acc")
    study = run_sweep(method="fedavg", n_trials=2, storage=storage, pruner="nop", fixed_params=fixed, **kw)
    assert all("learning_rate" not in t.params and "optimizer" not in t.params for t in study.trials)
    out = tmp_path / "best.json"
    export_best_configs(["fedavg"], storage=storage, output_config_file=str(out), fixed_params=fixed, **kw)
    best = json.loads(out.read_text())["fedavg"]
    assert best["learning_rate"] == 5e-5 and best["optimizer"] == "adam"


def test_sobol_trials_explore_before_tpe_and_are_not_repeated_on_resume(monkeypatch, tmp_path):
    import numpy as np

    from sweeps import sweep as sweep_mod

    samplers = []

    def fake_make_objective(method, dataset, two_stage=False, fixed_params=None, **kw):
        def objective(trial):
            samplers.append(type(trial.study.sampler).__name__)
            return sum(sweep_mod.suggest_params(method, trial, two_stage).get(k, 0.0) for k in ("lambda_min", "mu"))

        return objective

    monkeypatch.setattr(sweep_mod, "make_objective", fake_make_objective)
    kw = dict(dataset="pacs", rounds=1, eval_every=1, no_log=True, metric="val_acc", pruner="nop")
    storage = f"sqlite:///{tmp_path}/sobol.db"

    study = sweep_mod.run_sweep(method="fedig", n_trials=36, sobol_trials=33, storage=storage, **kw)
    assert samplers == ["QMCSampler"] * 33 + ["TPESampler"] * 3
    # All dimensions are explored, including the categorical ones.
    params = [t.params for t in study.trials[:33]]
    assert {p["optimizer"] for p in params} == {"adam", "sgd"}
    assert {p["beta"] for p in params} == {0.0, 0.5, 0.9, 0.99}
    # The 32 points after the first form one balanced Sobol block: each half of a range holds exactly half of them.
    mu = np.log10([p["mu"] for p in params[1:]])
    assert np.sum(mu < (np.log10(1e-3) + np.log10(10.0)) / 2) == 16

    samplers.clear()
    assert len(sweep_mod.run_sweep(method="fedig", n_trials=2, sobol_trials=33, storage=storage, **kw).trials) == 38
    assert samplers == ["TPESampler"] * 2

    samplers.clear()
    sweep_mod.run_sweep(method="fedig", n_trials=2, storage=storage, **dict(kw, rounds=2))  # default: TPE only
    assert samplers == ["TPESampler"] * 2


def test_benchmark_args_shared_by_entry_points():
    import argparse

    from fedig.cli import BENCHMARK_FIELDS, add_benchmark_args, benchmark_kwargs
    from fedig.cli import build_parser as cli_parser
    from fedig.config import ExperimentConfig
    from sweeps.sweep import build_parser

    argv = ["--input-mode", "images", "--val-source", "test_holdout", "--label-noise", "0.25", "--remat"]
    # Runner CLI, sweep / export parser, and a bare parser as run_best_configs uses.
    for parser, extra in [
        (cli_parser(), []),
        (build_parser(), ["--method", "fedig"]),
        (add_benchmark_args(argparse.ArgumentParser()), []),
    ]:
        kwargs = benchmark_kwargs(parser.parse_args(argv + extra))
        assert set(kwargs) == set(BENCHMARK_FIELDS)
        cfg = ExperimentConfig(dataset="spawrious", **kwargs)
        assert (cfg.input_mode, cfg.val_source, cfg.label_noise, cfg.remat) == ("images", "test_holdout", 0.25, True)


def test_schedule_options_name_studies_and_reach_every_entry_point():
    import argparse

    import pytest

    from fedig.cli import add_benchmark_args, benchmark_kwargs
    from fedig.config import ExperimentConfig
    from sweeps.common import config_variant

    argv = ["--warmup-rounds", "10", "--grad-clip-norm", "0.5", "--penalty-anneal-rounds", "100"]
    kwargs = benchmark_kwargs(add_benchmark_args(argparse.ArgumentParser()).parse_args(argv))
    assert kwargs["lr_schedule"] == "cosine" and kwargs["penalty_anneal_rounds"] == 100
    cfg = ExperimentConfig(dataset="waterbirds", rounds=500, eval_every=50, **kwargs)
    assert config_variant(cfg) == "cos-wu10-clip0.5-anneal100"
    assert config_variant(ExperimentConfig(dataset="waterbirds", lr_schedule="constant")) == ""
    with pytest.raises(ValueError, match="warmup"):
        ExperimentConfig(rounds=10, eval_every=5, warmup_rounds=10)
    with pytest.raises(ValueError, match="grad_clip_norm"):
        ExperimentConfig(grad_clip_norm=0.0)


def test_resume_tops_up_to_n_trials_and_retries_failures(monkeypatch, tmp_path):
    import optuna

    from sweeps import sweep as sweep_mod

    calls = []

    def fake_make_objective(method, dataset, two_stage=False, fixed_params=None, wandb_group=None, **kw):
        def objective(trial):
            calls.append(trial.number)
            if trial.number == 1:
                raise RuntimeError("crash")  # FAIL trials do not count towards the budget
            return float(trial.number)

        return objective

    monkeypatch.setattr(sweep_mod, "make_objective", fake_make_objective)
    kw = dict(dataset="pacs", rounds=1, eval_every=1, no_log=True, metric="val_acc", pruner="nop", resume=True)
    storage = f"sqlite:///{tmp_path}/resume.db"

    study = optuna.create_study(
        study_name=sweep_mod.study_name_of("fedavg", sweep_mod.base_config("fedavg", "pacs", rounds=1, eval_every=1)),
        storage=storage,
        direction="maximize",
    )
    study.add_trial(optuna.trial.create_trial(params={}, distributions={}, value=0.0))  # one finished trial
    study.add_trial(optuna.trial.create_trial(state=optuna.trial.TrialState.FAIL))

    study = sweep_mod.run_sweep(method="fedavg", n_trials=3, storage=storage, **kw)
    finished = (optuna.trial.TrialState.COMPLETE, optuna.trial.TrialState.PRUNED)
    assert len(calls) == 2 and len(study.get_trials(states=finished)) == 3

    calls.clear()
    sweep_mod.run_sweep(method="fedavg", n_trials=3, storage=storage, **kw)  # already complete: nothing runs
    assert calls == []


def test_campaign_wandb_group_override():
    import sys

    from sweeps.sweep import base_config, build_parser, sweep_wandb_ids

    base = base_config("fedig", "civil_comments", rounds=1, eval_every=1, test_domain="female_toxic", model="mlp")
    default = sweep_wandb_ids("fedig", base, 3, 1e-3)
    assert default["wandb_group"].startswith("fedig-sweep-civil_comments-female_toxic")
    assert default["wandb_name"].startswith("trial_3_")
    ids = sweep_wandb_ids("fedig", base, 3, 1e-3, wandb_group="civil_loo")
    assert ids["wandb_group"] == "civil_loo"
    assert ids["wandb_name"] == "sweep_fedig_female_toxic_trial_3"
    assert "test_female_toxic" in ids["wandb_tags"] and "sweep" in ids["wandb_tags"]

    args = build_parser(multi=True).parse_args(
        ["--datasets", "civil_comments", "--wandb-group", "g", "--wandb-project", "p", "--resume"]
    )
    assert (args.wandb_group, args.wandb_project, args.resume) == ("g", "p", True)

    sys.path.insert(0, "scripts")
    from run_best_configs import seed_wandb_ids

    assert seed_wandb_ids("vrex", "civil_comments", "male_toxic", "mlp", "", 4, None)["wandb_group"] == (
        "vrex_civil_comments_male_toxic_mlp"
    )
    seed = seed_wandb_ids("vrex", "civil_comments", "male_toxic", "mlp", "", 4, "civil_loo")
    assert seed["wandb_group"] == "civil_loo" and seed["wandb_name"] == "seed_vrex_male_toxic_seed_4"
    assert seed["wandb_tags"][0] == "seed" and "test_male_toxic" in seed["wandb_tags"]


def test_synth01_sweeps_like_colored_mnist():
    from sweeps.common import config_variant
    from sweeps.sweep import search_space

    for m in ("fedig", "fediir", "vrex"):
        for d in ("synth01", "synth01_l", "synth02_c"):
            assert search_space(m, d) is search_space(m, "irm_prob_colored_mnist")
    cfg = ExperimentConfig(dataset="synth01", val_source="test_env", rounds=1000, warmup_rounds=50)
    assert config_variant(cfg).startswith("testenv")
