"""Colored MNIST protocol: worst-environment test-holdout selection, FlatCNN, and the penalty search space."""

import jax.numpy as jnp
import numpy as np
import optuna
import pytest
from flax import nnx

from fedig.config import ExperimentConfig
from fedig.data import get_federated_data
from fedig.data.base import DatasetSplit
from fedig.data.colored_mnist import create_irm_prob_colored_mnist, load_mnist_raw
from fedig.models import create_model
from fedig.optim.simplex import compute_kkt_lambdas
from fedig.training.evaluation import EvalResult
from fedig.training.runner import EvalTracker, run_training
from scripts.pilot_cmnist import summarize
from sweeps.common import config_variant
from sweeps.sweep import CMNIST, make_objective, suggest_params


def _split(**kw):
    return create_irm_prob_colored_mnist(batch_size=4, samples_per_client=100, seed=1, **kw)


def test_test_holdout_adds_a_third_group_and_shrinks_test():
    _, plain_val, plain_test = _split()
    assert np.bincount(plain_val.groups).tolist() == [20, 20]
    _, val, test = _split(val_source="test_holdout", test_holdout_fraction=0.05)
    n_holdout = int(round(0.05 * len(plain_test.y)))
    assert len(test.y) == len(plain_test.y) - n_holdout
    assert np.bincount(val.groups).tolist() == [20, 20, n_holdout]
    # The train-environment part of validation is unchanged, in order.
    assert np.array_equal(val.x[:40], plain_val.x)
    # Holdout and reported test are disjoint and together make up the test environment.
    both = np.concatenate([val.x[40:], test.x]).reshape(len(plain_test.y), -1)
    assert np.unique(both, axis=0).shape[0] == np.unique(plain_test.x.reshape(len(plain_test.y), -1), axis=0).shape[0]


def test_holdout_is_independent_of_the_training_seed():
    pick = lambda s: create_irm_prob_colored_mnist(  # noqa: E731
        batch_size=4, samples_per_client=100, seed=s, val_source="test_holdout"
    )[1]
    a, b = pick(1), pick(2)
    # Colours are redrawn per seed, but the same digits are held out: compare the digit intensity.
    assert np.array_equal(a.x[40:].sum(-1) > 0, b.x[40:].sum(-1) > 0)


def test_worst_group_rejects_colour_and_inverted_colour():
    """min(env 0, env 1, holdout) must only reward predictors that work in every environment."""
    _, val, _ = create_irm_prob_colored_mnist(
        batch_size=4, seed=0, val_source="test_holdout", test_holdout_fraction=0.2
    )
    red = val.x[..., 0].sum((1, 2)) > 0

    def wga(pred):
        return min(np.mean(pred[val.groups == g] == val.y[val.groups == g]) for g in range(3))

    assert wga(red.astype(int)) < 0.2  # colour fails the test holdout
    assert wga(1 - red.astype(int)) < 0.25  # inverted colour fails the training environments


def test_selection_metric_follows_the_holdout():
    kw = dict(dataset=CMNIST, val_source="test_holdout")
    assert ExperimentConfig(**kw).model_selection_metric == "val_wga"
    with pytest.raises(ValueError, match="val_wga"):
        ExperimentConfig(**kw, model_selection_metric="val_loss_ema")
    assert ExperimentConfig(dataset=CMNIST).model_selection_metric == "val_acc"
    with pytest.raises(ValueError):
        ExperimentConfig(dataset="pacs", val_source="test_holdout")


def test_mean_accuracy_and_worst_environment_select_different_checkpoints():
    """The unbalanced round 1 wins on mean accuracy, the balanced round 2 on the worst environment."""
    checkpoints = [
        EvalResult(0.4, 0.85, 0.75, {0: 0.75, 1: 0.95}, 0.85),
        EvalResult(0.6, 0.78, 0.77, {0: 0.77, 1: 0.79}, 0.78),
    ]
    selected = {}
    for metric in ("val_acc", "val_wga"):
        tracker = EvalTracker(ExperimentConfig(dataset=CMNIST, model_selection_metric=metric), "fedavg")
        for step, val in enumerate(checkpoints, 1):
            tracker.update(step, False, val, True, lambda: EvalResult(0.5, 0.5, None, {}, 0.5))
        selected[metric] = tracker.best_round
    assert selected == {"val_acc": 1, "val_wga": 2}


@pytest.mark.parametrize(
    ("metric", "attr"),
    [
        ("val_acc", "best_val_acc"),
        ("val_wga", "best_val_wga"),
        ("val_bal_acc", "best_val_bal_acc"),
        ("val_loss_ema", "best_val_loss_ema"),
        ("val_loss", None),
    ],
)
def test_train_only_metrics_ignore_the_test_environment(monkeypatch, metric, attr):
    """Same seed with inverted test labels: the objective is unchanged, while the reported test accuracy flips."""

    def run(invert_test_labels):
        def data(config):
            train, val, test = get_federated_data(config)
            assert set(np.unique(val.groups)) == {0, 1}
            return train, val, DatasetSplit(x=test.x, y=1 - test.y if invert_test_labels else test.y)

        monkeypatch.setattr("fedig.training.runner.get_federated_data", data)
        objective = make_objective(
            "fedavg",
            CMNIST,
            model="flat_cnn",
            rounds=4,
            no_log=True,
            metric=metric,
            batch_size=8,
            eval_every=2,
            samples_per_client=50,
        )
        trial = optuna.trial.FixedTrial({"learning_rate": 1e-3, "weight_decay": 1e-4})
        return objective(trial), trial.user_attrs

    value, attrs = run(False)
    inverted_value, inverted_attrs = run(True)
    assert value == inverted_value
    assert attrs["test_acc_at_best_val"] == pytest.approx(1 - inverted_attrs["test_acc_at_best_val"], abs=1e-6)
    if attr is not None:
        assert value == pytest.approx(attrs[attr])


def test_trial_objective_is_the_worst_environment_accuracy():
    objective = make_objective(
        "fedavg",
        CMNIST,
        model="flat_cnn",
        rounds=2,
        no_log=True,
        metric="val_wga",
        batch_size=4,
        eval_every=1,
        samples_per_client=50,
        val_source="test_holdout",
    )
    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=1)
    trial = study.best_trial
    assert trial.value == pytest.approx(trial.user_attrs["best_val_wga"])


def test_flat_cnn_runs_every_method():
    x = jnp.zeros((2, 28, 28, 3))
    assert create_model("flat_cnn", rngs=nnx.Rngs(0))(x).shape == (2, 2)
    fedsr = create_model("flat_cnn", is_fedsr=True, z_dim=8, rngs=nnx.Rngs(0))
    assert fedsr is not None
    for method in ("fedig", "fedsr", "fediir", "vrex"):
        steps = {"epochs": 1} if method == "vrex" else {"rounds": 1}
        cfg = ExperimentConfig(
            method=method,
            model="flat_cnn",
            dataset=CMNIST,
            batch_size=4,
            eval_every=1,
            samples_per_client=20,
            no_log=True,
            **steps,
        )
        assert run_training(cfg)["final_test_acc"] >= 0.0


def test_cmnist_space_cannot_reach_fedavg_land_and_other_datasets_are_unchanged():
    trial = optuna.trial.FixedTrial(
        {"learning_rate": 1e-3, "weight_decay": 1e-4, "mu": 1e-4, "lambda_min": -10.0, "beta": 0.9}
    )
    params = suggest_params("fedig", trial, False, dataset=CMNIST)
    assert params["optimizer"] == "adam" and params["use_projection"] is True
    study = optuna.create_study()
    for _ in range(30):
        t = study.ask()
        fedig = suggest_params("fedig", t, False, dataset=CMNIST)
        assert 1 / (8 * fedig["mu"]) >= 100 and fedig["lambda_min"] <= -5
        assert 100 <= suggest_params("vrex", study.ask(), False, dataset=CMNIST)["variance_weight"]
    other = optuna.create_study().ask()
    assert suggest_params("fedig", other, False, dataset="pacs")["mu"] <= 10.0
    assert other.distributions["mu"].high == 10.0


def test_mu_matches_the_vrex_weight():
    """mu = 1 / (8 w) reproduces the V-REx client weights at K = 2 with ddof = 1."""
    w, losses = 100.0, jnp.array([0.50, 0.49])
    lam = compute_kkt_lambdas(losses, 1.0 / (8.0 * w), -1000.0, True)
    assert lam[0] == pytest.approx(0.5 + w * 0.01, rel=1e-4) and lam[1] == pytest.approx(0.5 - w * 0.01, rel=1e-4)


def test_study_names_separate_models_and_protocols():
    name = lambda **kw: config_variant(ExperimentConfig(dataset=CMNIST, **kw))  # noqa: E731
    assert name() == "simple_cnn-val_acc"
    assert name(model="flat_cnn", model_selection_metric="val_wga") == "flat_cnn-val_wga"
    assert name(model="flat_cnn", model_selection_metric="val_loss") == "flat_cnn-val_loss"
    assert name(model="flat_cnn", val_source="test_holdout") == "flat_cnn-testhold5"


def test_pilot_summary_replays_every_selection_metric(capsys):
    colour = {"step": 100, "env0": 0.80, "env1": 0.90, "holdout": 0.10, "wga": 0.10, "test": 0.10}
    invariant = {"step": 200, "env0": 0.74, "env1": 0.76, "holdout": 0.75, "wga": 0.74, "test": 0.75}
    worst_env = {"step": 300, "env0": 0.82, "env1": 0.83, "holdout": 0.30, "wga": 0.30, "test": 0.30}
    run = dict(name="fedig", model="flat_cnn", batch_size=64, learning_rate=1e-3, seed=0)
    summarize([{**run, "history": [colour, invariant, worst_env]}])
    row = capsys.readouterr().out.splitlines()[1]
    assert "0.850 test 0.100 @100" in row  # mean accuracy picks colour
    assert "0.820 test 0.300 @300" in row  # worst training environment
    assert "0.740 test 0.750 @200" in row  # test-holdout worst group picks shape


def test_missing_test_digits_are_an_error_not_training_digits(tmp_path):
    for name in ("train-images-idx3-ubyte", "train-labels-idx1-ubyte"):
        (tmp_path / name).write_bytes(b"")
    with pytest.raises(FileNotFoundError, match="t10k"):
        load_mnist_raw(data_dir=str(tmp_path))


def test_missing_mnist_is_an_error_outside_tests(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("FEDIG_ALLOW_SYNTHETIC_MNIST")
    for var in ("DATA_DIR", "FEDIG_DATA_DIR", "FEDDACI_DATA_DIR"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr("fedig.data.colored_mnist.resolve_mnist_dir", lambda _=None: None)
    with pytest.raises(FileNotFoundError, match="MNIST"):
        load_mnist_raw()
    with pytest.raises(FileNotFoundError):
        get_federated_data(ExperimentConfig(dataset=CMNIST))
