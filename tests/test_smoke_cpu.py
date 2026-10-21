"""End-to-end smoke tests on CPU for all methods and pipelines."""

import optuna
import pytest

from fedig.config import ExperimentConfig
from fedig.training.centralized_runner import run_centralized_training
from fedig.training.federated_runner import run_federated_training
from sweeps.fedig_sweep import make_objective as make_fedig_objective


@pytest.mark.parametrize("method", ["fedig", "fedavg", "fedsr", "fediir"])
def test_federated_smoke_cpu(method):
    """Verify that every federated method runs multi-round training on CPU without error."""
    config = ExperimentConfig(
        method=method,
        model="simple_cnn",
        dataset="irm_prob_colored_mnist",
        num_clients=2,
        rounds=2,
        batch_size=16,
        eval_every=1,
        samples_per_client=50,
        no_log=True,
    )
    result = run_federated_training(config, logger=None)
    assert result["rounds"] == 2
    assert 0.0 <= result["final_test_acc"] <= 1.0
    assert result["final_test_loss"] >= 0.0


def test_vrex_smoke_cpu():
    """Verify that centralized V-REx runs multi-epoch training on CPU without error."""
    config = ExperimentConfig(
        method="vrex",
        model="simple_cnn",
        dataset="irm_prob_colored_mnist",
        num_clients=2,
        epochs=2,
        batch_size=16,
        eval_every=1,
        samples_per_client=50,
        no_log=True,
    )
    result = run_centralized_training(config, logger=None)
    assert result["epochs"] == 2
    assert 0.0 <= result["final_test_acc"] <= 1.0


def test_optuna_trial_smoke_cpu():
    """Verify that an Optuna study trial completes on CPU without error."""
    study = optuna.create_study(direction="maximize")
    objective = make_fedig_objective(
        dataset="synthetic",
        model="simple_cnn",
        clients=2,
        rounds=2,
        seed=42,
        no_log=True,
    )
    study.optimize(objective, n_trials=1)
    assert len(study.trials) == 1
    assert study.best_trial.value is not None


def test_resnet_smoke_cpu():
    """Verify that ResNet-18 runs federated rounds on CPU without error."""
    config = ExperimentConfig(
        method="fedig",
        model="resnet18",
        dataset="synthetic",
        num_clients=2,
        rounds=1,
        batch_size=2,
        image_shape=(32, 32, 3),
        eval_every=1,
        no_log=True,
    )
    result = run_federated_training(config, logger=None)
    assert result["rounds"] == 1
    assert 0.0 <= result["final_test_acc"] <= 1.0


def test_fed_isic2019_smoke_cpu():
    """Verify that fed_isic2019 runs federated training with EfficientNet-B0 and focal loss on CPU."""
    config = ExperimentConfig(
        method="fedig",
        model="efficientnet_b0",
        dataset="fed_isic2019",
        num_clients=4,
        rounds=1,
        batch_size=2,
        eval_batch_size=4,
        image_shape=(32, 32, 3),
        eval_every=1,
        no_log=True,
    )
    result = run_federated_training(config, logger=None)
    assert result["rounds"] == 1
    assert 0.0 <= result["final_test_acc"] <= 1.0
    assert result["final_test_loss"] >= 0.0


def test_fed_isic2019_resnet18_default_smoke_cpu():
    """Verify that fed_isic2019 defaults to ResNet-18 and runs training on CPU."""
    config = ExperimentConfig(
        method="fedig",
        dataset="fed_isic2019",
        num_clients=4,
        rounds=1,
        batch_size=2,
        eval_batch_size=4,
        image_shape=(32, 32, 3),
        eval_every=1,
        no_log=True,
    )
    assert config.model == "resnet18"
    result = run_federated_training(config, logger=None)
    assert result["rounds"] == 1
    assert 0.0 <= result["final_test_acc"] <= 1.0
