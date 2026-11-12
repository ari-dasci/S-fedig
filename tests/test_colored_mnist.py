"""Colored MNIST: the IRM / V-REx selection rule min(env 0, env 1, test) through sweep, export and seed runs."""

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import optuna
import pytest

from fedig.config import ExperimentConfig
from fedig.data import get_federated_data
from fedig.data.base import DatasetSplit
from fedig.data.colored_mnist import create_irm_prob_colored_mnist, load_mnist_raw
from fedig.training.evaluation import EvalResult
from fedig.training.runner import EvalTracker, run_training
from sweeps.common import config_variant
from sweeps.sweep import base_config, export_best_configs, make_objective, study_name_of

CMNIST = "irm_prob_colored_mnist"
SWEEP_KWARGS = dict(rounds=20, eval_every=10, batch_size=8, val_source="test_env", metric="val_wga")


def _split(**kw):
    return create_irm_prob_colored_mnist(batch_size=4, samples_per_client=100, seed=1, **kw)


def test_images_stay_uint8_on_the_host():
    train, val, test = _split()
    assert val.x.dtype == np.uint8 and test.x.dtype == np.uint8
    assert next(iter(train))["x"].dtype == np.uint8


def test_test_env_adds_the_whole_test_environment_as_a_group_and_keeps_test():
    _, plain_val, plain_test = _split()
    assert np.bincount(plain_val.groups).tolist() == [20, 20]
    _, val, test = _split(val_source="test_env")
    assert np.bincount(val.groups).tolist() == [20, 20, len(plain_test.y)]
    assert np.array_equal(val.x[:40], plain_val.x)  # the env holdouts are unchanged
    assert np.array_equal(val.x[40:], test.x) and np.array_equal(val.y[40:], test.y)
    assert np.array_equal(test.x, plain_test.x) and np.array_equal(test.y, plain_test.y)


def test_rule_rejects_colour_and_inverted_colour():
    _, val, _ = create_irm_prob_colored_mnist(batch_size=4, samples_per_client=500, seed=0, val_source="test_env")
    red = (val.x[..., 0].sum((1, 2)) > 0).astype(int)

    def worst_env(pred):
        return min(np.mean(pred[val.groups == g] == val.y[val.groups == g]) for g in range(3))

    assert worst_env(red) < 0.25  # colour fails the test environment
    assert worst_env(1 - red) < 0.25  # inverted colour fails the training environments


def test_config_selects_on_the_rule_and_only_for_colored_mnist():
    assert ExperimentConfig(dataset=CMNIST, val_source="test_env").model_selection_metric == "val_wga"
    with pytest.raises(ValueError, match="val_wga"):
        ExperimentConfig(dataset=CMNIST, val_source="test_env", model_selection_metric="val_loss_ema")
    with pytest.raises(ValueError, match="test_env"):
        ExperimentConfig(dataset="pacs", val_source="test_env")
    with pytest.raises(ValueError, match="test_holdout"):
        ExperimentConfig(dataset=CMNIST, val_source="test_holdout")


def test_selection_uses_the_worst_group_as_on_other_grouped_datasets():
    """Round 1 has the higher pooled accuracy, round 2 the higher worst group."""
    tracker = EvalTracker(ExperimentConfig(dataset=CMNIST), "fedavg")
    checkpoints = [
        EvalResult(0.4, 0.85, 0.10, {0: 0.80, 1: 0.90, 2: 0.10}, 0.85),
        EvalResult(0.6, 0.70, 0.65, {0: 0.70, 1: 0.72, 2: 0.65}, 0.70),
    ]
    for step, val in enumerate(checkpoints, 1):
        tracker.update(step, False, val, True, lambda: EvalResult(0.5, 0.5, None, {}, 0.5))
    assert tracker.best_round == 2


@pytest.mark.parametrize("metric", ["val_wga", "val_loss"])
def test_train_domain_validation_ignores_the_test_environment(monkeypatch, metric):
    """Same seed with inverted test labels: the objective is unchanged, while the reported test accuracy flips."""

    def run(invert_test_labels):
        def data(config):
            train, val, test = get_federated_data(config)
            assert set(np.unique(val.groups)) == {0, 1}
            return train, val, DatasetSplit(x=test.x, y=1 - test.y if invert_test_labels else test.y)

        monkeypatch.setattr("fedig.training.runner.get_federated_data", data)
        objective = make_objective(
            "fedavg", CMNIST, rounds=4, no_log=True, metric=metric, batch_size=8, eval_every=2, samples_per_client=50
        )
        trial = optuna.trial.FixedTrial({"optimizer": "adam", "learning_rate": 1e-3, "weight_decay": 1e-4})
        return objective(trial), trial.user_attrs

    value, attrs = run(False)
    inverted_value, inverted_attrs = run(True)
    assert value == inverted_value
    assert attrs["test_acc_at_best_val"] == pytest.approx(1 - inverted_attrs["test_acc_at_best_val"], abs=1e-6)


class _History:
    """Minimal ``run_training`` logger keeping the per-evaluation payloads."""

    def __init__(self):
        self.rows = []

    def log(self, payload, step=None):
        if "val/group_2_acc" in payload:
            self.rows.append(payload)

    def log_summary(self, _):
        pass


@pytest.mark.parametrize("method", ["fedig", "fedavg", "fedsr", "fediir", "vrex"])
def test_every_method_scores_the_rule_on_the_test_environment(method):
    steps = {"epochs": 2} if method == "vrex" else {"rounds": 2}
    config = ExperimentConfig(
        method=method,
        dataset=CMNIST,
        val_source="test_env",
        batch_size=4,
        eval_every=1,
        samples_per_client=20,
        eval_batch_size=11000,
        eval_test_always=True,
        no_log=True,
        **steps,
    )
    history = _History()
    results = run_training(config, logger=history)
    assert set(results["final_group_accs"]) == {0, 1, 2}
    assert results["final_group_accs"][2] == pytest.approx(results["final_test_acc"])
    last = history.rows[-1]
    assert last["val/group_2_acc"] == pytest.approx(last["test/acc"])
    assert last["val/wga"] == min(last[f"val/group_{g}_acc"] for g in range(3))


def test_trial_objective_is_the_rule():
    objective = make_objective(
        "fedavg", CMNIST, no_log=True, samples_per_client=50, eval_batch_size=11000, **{**SWEEP_KWARGS, "rounds": 2}
    )
    trial = optuna.trial.FixedTrial({"optimizer": "adam", "learning_rate": 1e-3, "weight_decay": 1e-4})
    assert objective(trial) == pytest.approx(trial.user_attrs["best_val_wga"])


def test_study_names_separate_the_protocol():
    name = lambda **kw: config_variant(ExperimentConfig(dataset=CMNIST, **kw))  # noqa: E731
    assert name(lr_schedule="constant") == ""
    assert name(lr_schedule="constant", model_selection_metric="val_loss") == "val_loss"
    assert name(lr_schedule="constant", val_source="test_env") == "testenv"
    assert name(val_source="test_env") == "testenv-cos"


def _stored_study(method: str, storage: str, best_round: int) -> None:
    study_name = study_name_of(method, base_config(method, CMNIST, **SWEEP_KWARGS))
    study = optuna.create_study(study_name=study_name, storage=storage, direction="maximize")
    distribution = optuna.distributions.FloatDistribution(1e-5, 1e-2, log=True)
    study.add_trial(
        optuna.trial.create_trial(
            params={"learning_rate": 1e-3},
            distributions={"learning_rate": distribution},
            value=0.6,
            user_attrs={"best_round": best_round},
        )
    )


def _run_best_configs():
    path = Path(__file__).resolve().parent.parent / "scripts" / "run_best_configs.py"
    spec = importlib.util.spec_from_file_location("run_best_configs", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(("method", "steps_key"), [("fedavg", "rounds"), ("vrex", "epochs")])
def test_seeds_stop_at_the_exported_round_and_report_the_last_evaluation(
    tmp_path, monkeypatch, capsys, method, steps_key
):
    storage = f"sqlite:///{tmp_path / 'optuna.db'}"
    best = tmp_path / "best.json"
    _stored_study(method, storage, best_round=10)
    export_best_configs([method], CMNIST, storage, output_config_file=str(best), **SWEEP_KWARGS)
    exported = json.loads(best.read_text())[method]
    assert exported[steps_key] == 10 and exported["lr_decay_rounds"] == 20  # the sweep run's horizon

    module = _run_best_configs()
    configs = []

    def fake_run_training(config, logger=None):
        configs.append(config)
        return {
            "test_acc": 0.9,  # the checkpoint chosen by this seed: must not be what is reported
            "test_bal_acc": 0.9,
            "best_val_acc": 0.5,
            "final_test_acc": 0.61,
            "final_test_bal_acc": 0.62,
            "final_group_accs": {0: 0.71, 1: 0.72, 2: 0.61},
        }

    monkeypatch.setattr(module, "run_training", fake_run_training)
    argv = ["run_best_configs", "--datasets", CMNIST, "--methods", method, "--seeds", "0"]
    argv += ["--config-file", str(best), "--no-log", "--rounds", "20", "--eval-every", "10"]
    argv += ["--val-source", "test_env", "--metric", "val_wga"]
    monkeypatch.setattr(sys, "argv", argv)
    module.main()
    assert configs[0].total_steps == 10 and configs[0].lr_horizon == 20
    summary = capsys.readouterr().out.split("Evaluation Summary")[1]
    assert "Test Acc: 0.6100" in summary and "Test Bal Acc: 0.6200" in summary
    assert "Env Accs: 0.7100, 0.7200" in summary


def test_other_protocols_keep_the_selected_checkpoint():
    module = _run_best_configs()
    results = {"test_acc": 0.9, "test_bal_acc": 0.8, "final_test_acc": 0.1, "final_test_bal_acc": 0.1}
    reported = module._reported_metrics(ExperimentConfig(dataset=CMNIST), results)
    assert reported == {"test_acc": 0.9, "test_bal_acc": 0.8, "test_wga": None}


def test_missing_test_digits_are_an_error_not_training_digits(tmp_path):
    for name in ("train-images-idx3-ubyte", "train-labels-idx1-ubyte"):
        (tmp_path / name).write_bytes(b"")
    with pytest.raises(FileNotFoundError, match="t10k"):
        load_mnist_raw(data_dir=str(tmp_path))


def test_missing_mnist_warns_and_uses_a_stand_in(monkeypatch, capsys):
    monkeypatch.setattr("fedig.data.colored_mnist.resolve_mnist_dir", lambda _=None: None)
    assert load_mnist_raw()[0].shape == (1000, 28, 28)
    assert "WARNING" in capsys.readouterr().out


def test_config_name_probe_uses_the_run_length():
    """The probe naming the best-config file validates schedule options against --rounds, not the default 100."""
    import argparse

    from fedig.cli import add_benchmark_args

    args = add_benchmark_args(argparse.ArgumentParser()).parse_args(
        ["--val-source", "test_env", "--warmup-rounds", "100", "--penalty-anneal-rounds", "500"]
    )
    args.model, args.metric, args.rounds = "simple_cnn", "val_wga", 2000
    probe = _run_best_configs()._variant_probe(args, CMNIST, None)
    assert probe.total_steps == 2000 and config_variant(probe) == "testenv-cos-wu100-anneal500"


def test_cmnist_search_spaces():
    """CMNIST overrides the penalty ranges (FedIG mu = V-REx w in [10, 1e4] via w = 1/(8 mu)) and fixes FedIG's
    momentum and bound; other datasets keep the shared spaces, and CMNIST names carry no range tag."""
    from sweeps.sweep import complete_params, suggest_params

    cmnist = "irm_prob_colored_mnist"
    trial = optuna.create_study().ask()
    params = suggest_params("fedig", trial, False, {"optimizer": "adam"}, dataset=cmnist)
    assert set(trial.distributions) == {"learning_rate", "weight_decay", "mu"}
    mu = trial.distributions["mu"]
    assert 1 / (8 * mu.high) == pytest.approx(10) and 1 / (8 * mu.low) == pytest.approx(1e4)
    assert params["beta"] == 0.0 and params["lambda_min"] == -500.0
    exported = complete_params("fedig", {"mu": 1e-4, "learning_rate": 1e-3, "weight_decay": 1e-5}, dataset=cmnist)
    assert exported["beta"] == 0.0 and exported["lambda_min"] == -500.0

    trial = optuna.create_study().ask()
    suggest_params("vrex", trial, False, dataset=cmnist)
    assert (trial.distributions["variance_weight"].low, trial.distributions["variance_weight"].high) == (10.0, 1e4)

    trial = optuna.create_study().ask()
    suggest_params("fediir", trial, False, dataset=cmnist)
    assert (trial.distributions["gamma"].low, trial.distributions["gamma"].high) == (1.0, 1e6)

    trial = optuna.create_study().ask()
    suggest_params("fedig", trial, False, dataset="pacs")
    assert {"mu", "lambda_min", "beta"} <= set(trial.distributions) and trial.distributions["mu"].low == 1e-3

    cfg = ExperimentConfig(dataset=cmnist, val_source="test_env", rounds=2000, penalty_anneal_rounds=500)
    assert config_variant(cfg) == "testenv-cos-anneal500"
