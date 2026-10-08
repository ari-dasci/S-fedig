"""Unit tests for federated optimization methods and V-REx baseline."""

import jax
import jax.numpy as jnp
from flax import nnx

from fedig.methods.fedavg import FedAvg
from fedig.methods.fedig import FedIG
from fedig.methods.fediir import FedIIR
from fedig.methods.fedsr import FedSR
from fedig.methods.vrex import CentralizedVReX
from fedig.models import create_model


def test_fedavg_step_round():
    rngs = nnx.Rngs(0)
    model = create_model("simple_cnn", num_classes=2, rngs=rngs)
    method = FedAvg(model=model, num_clients=2, num_classes=2, learning_rate=0.01)

    step_fn = jax.jit(method.step_round)
    x = jnp.ones((2, 4, 28, 28, 3), dtype=jnp.float32)
    y = jnp.array([[0, 1, 0, 1], [1, 0, 1, 0]], dtype=jnp.int32)
    rng = jax.random.PRNGKey(1)

    new_params, new_opt, state, metrics = step_fn(
        method.params, method.opt_state, method.init_method_state(), x, y, rng
    )

    assert "loss_mean" in metrics
    assert not jnp.isnan(metrics["loss_mean"])


def test_fedig_step_round_projected_and_unconstrained():
    rngs = nnx.Rngs(0)
    model = create_model("simple_cnn", num_classes=2, rngs=rngs)

    # 1. Projected mode
    fedig_proj = FedIG(
        model=model,
        num_clients=3,
        num_classes=2,
        mu=0.05,
        lambda_min=-1.0,
        beta=0.5,
        use_projection=True,
    )
    step_proj = jax.jit(fedig_proj.step_round)
    x = jnp.ones((3, 4, 28, 28, 3), dtype=jnp.float32)
    y = jnp.array([[0, 1, 0, 1], [1, 0, 1, 0], [0, 0, 1, 1]], dtype=jnp.int32)
    rng = jax.random.PRNGKey(2)

    _, _, new_state, metrics = step_proj(
        fedig_proj.params, fedig_proj.opt_state, fedig_proj.init_method_state(), x, y, rng
    )
    assert jnp.allclose(jnp.sum(new_state.lambdas), 1.0, atol=1e-5)
    assert jnp.all(new_state.lambdas >= -1.0 - 1e-6)
    assert not jnp.isnan(metrics["loss_mean"])

    # 2. Unconstrained mode
    fedig_unconstr = FedIG(
        model=model,
        num_clients=3,
        num_classes=2,
        mu=0.05,
        lambda_min=-50.0,
        beta=0.5,
        use_projection=False,
    )
    step_unconstr = jax.jit(fedig_unconstr.step_round)
    _, _, new_state_u, metrics_u = step_unconstr(
        fedig_unconstr.params, fedig_unconstr.opt_state, fedig_unconstr.init_method_state(), x, y, rng
    )
    assert jnp.allclose(jnp.sum(new_state_u.lambdas), 1.0, atol=1e-5)


def test_fedsr_step_round():
    rngs = nnx.Rngs(0)
    model = create_model("simple_cnn", num_classes=2, is_fedsr=True, z_dim=32, rngs=rngs)
    method = FedSR(
        model=model,  # type: ignore
        num_clients=2,
        num_classes=2,
        z_dim=32,
        l2r_coeff=1e-2,
        cmi_coeff=1e-3,
    )

    step_fn = jax.jit(method.step_round)
    x = jnp.ones((2, 4, 28, 28, 3), dtype=jnp.float32)
    y = jnp.array([[0, 1, 0, 1], [1, 0, 1, 0]], dtype=jnp.int32)
    rng = jax.random.PRNGKey(3)

    _, _, new_state, metrics = step_fn(method.params, method.opt_state, method.init_method_state(), x, y, rng)
    assert "loss_mean" in metrics
    assert "loss_cmi" in metrics
    assert not jnp.isnan(metrics["loss_mean"])
    # Running statistics should be updated
    assert new_state.class_mus.shape == (2, 2, 32)


def test_fediir_step_round():
    rngs = nnx.Rngs(0)
    model = create_model("simple_cnn", num_classes=2, rngs=rngs)
    method = FedIIR(model=model, num_clients=2, num_classes=2, gamma=1.0)

    step_fn = jax.jit(method.step_round)
    x = jnp.ones((2, 4, 28, 28, 3), dtype=jnp.float32)
    y = jnp.array([[0, 1, 0, 1], [1, 0, 1, 0]], dtype=jnp.int32)
    rng = jax.random.PRNGKey(4)

    _, _, new_state, metrics = step_fn(method.params, method.opt_state, method.init_method_state(), x, y, rng)
    assert "penalty_mean" in metrics
    assert not jnp.isnan(metrics["loss_mean"])
    assert not jnp.isnan(metrics["penalty_mean"])


def test_centralized_vrex_step():
    rngs = nnx.Rngs(0)
    model = create_model("simple_cnn", num_classes=2, rngs=rngs)
    vrex = CentralizedVReX(model=model, num_classes=2, num_envs=2, variance_weight=1.0)

    step_fn = jax.jit(vrex.train_step)
    x_envs = jnp.ones((2, 4, 28, 28, 3), dtype=jnp.float32)
    y_envs = jnp.array([[0, 1, 0, 1], [1, 0, 1, 0]], dtype=jnp.int32)

    _, _, metrics = step_fn(vrex.params, vrex.opt_state, x_envs, y_envs)
    assert "loss_vrex" in metrics
    assert "loss_variance" in metrics
    assert not jnp.isnan(metrics["loss_vrex"])
