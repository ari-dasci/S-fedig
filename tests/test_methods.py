"""Unit tests for federated optimization methods and V-REx baseline."""

import jax
import jax.numpy as jnp
from flax import nnx

from fedig.methods.base import ISIC2019_FLAMBY_ALPHA, compute_loss, weighted_focal_loss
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


def test_all_methods_uint8_and_bfloat16_h100():
    """Verify all 5 methods handle compact uint8 images with bfloat16 and buffer donation."""
    rng = jax.random.PRNGKey(42)
    x_uint8 = jnp.full((2, 4, 28, 28, 3), 128, dtype=jnp.uint8)
    y = jnp.array([[0, 1, 0, 1], [1, 0, 1, 0]], dtype=jnp.int32)

    # 1. FedAvg
    m_fedavg = create_model("simple_cnn", num_classes=2, dtype=jnp.bfloat16, rngs=nnx.Rngs(1))
    fedavg = FedAvg(m_fedavg, num_clients=2, num_classes=2, compute_dtype=jnp.bfloat16)
    step_fedavg = jax.jit(fedavg.step_round, donate_argnums=(0, 1))
    p1, o1, _, met1 = step_fedavg(fedavg.params, fedavg.opt_state, None, x_uint8, y, rng)
    assert not jnp.isnan(met1["loss_mean"])

    # 2. FedIG
    m_fedig = create_model("simple_cnn", num_classes=2, dtype=jnp.bfloat16, rngs=nnx.Rngs(2))
    fedig = FedIG(m_fedig, num_clients=2, num_classes=2, compute_dtype=jnp.bfloat16)
    step_fedig = jax.jit(fedig.step_round, donate_argnums=(0, 1))
    p2, o2, _, met2 = step_fedig(fedig.params, fedig.opt_state, fedig.init_method_state(), x_uint8, y, rng)
    assert not jnp.isnan(met2["loss_mean"])

    # 3. FedSR
    m_fedsr = create_model("simple_cnn", num_classes=2, is_fedsr=True, z_dim=32, dtype=jnp.bfloat16, rngs=nnx.Rngs(3))
    fedsr = FedSR(m_fedsr, num_clients=2, num_classes=2, z_dim=32, compute_dtype=jnp.bfloat16)
    step_fedsr = jax.jit(fedsr.step_round, donate_argnums=(0, 1))
    p3, o3, _, met3 = step_fedsr(fedsr.params, fedsr.opt_state, fedsr.init_method_state(), x_uint8, y, rng)
    assert not jnp.isnan(met3["loss_mean"])

    # 4. FedIIR
    m_fediir = create_model("simple_cnn", num_classes=2, dtype=jnp.bfloat16, rngs=nnx.Rngs(4))
    fediir = FedIIR(m_fediir, num_clients=2, num_classes=2, compute_dtype=jnp.bfloat16)
    step_fediir = jax.jit(fediir.step_round, donate_argnums=(0, 1))
    p4, o4, _, met4 = step_fediir(fediir.params, fediir.opt_state, fediir.init_method_state(), x_uint8, y, rng)
    assert not jnp.isnan(met4["loss_mean"])

    # 5. VReX
    m_vrex = create_model("simple_cnn", num_classes=2, dtype=jnp.bfloat16, rngs=nnx.Rngs(5))
    vrex = CentralizedVReX(m_vrex, num_classes=2, num_envs=2, compute_dtype=jnp.bfloat16)
    step_vrex = jax.jit(vrex.train_step, donate_argnums=(0, 1))
    p5, o5, met5 = step_vrex(vrex.params, vrex.opt_state, x_uint8, y)
    assert not jnp.isnan(met5["loss_vrex"])


def test_focal_loss_and_methods():
    """Verify FLamby weighted focal loss computation and integration with FedAvg and FedIG."""
    logits = jnp.zeros((4, 8), dtype=jnp.float32)
    y = jnp.array([0, 1, 5, 7], dtype=jnp.int32)

    loss_focal = weighted_focal_loss(logits, y, alpha=ISIC2019_FLAMBY_ALPHA, gamma=2.0)
    assert loss_focal.shape == ()
    assert loss_focal > 0.0

    # compute_loss with loss_type="focal"
    loss_val = compute_loss(logits, y, num_classes=8, loss_type="focal")
    assert not jnp.isnan(loss_val)

    # Test FedAvg with focal loss
    rng = jax.random.PRNGKey(42)
    m_fedavg = create_model("simple_cnn", num_classes=8, rngs=nnx.Rngs(1))
    fedavg = FedAvg(m_fedavg, num_clients=2, num_classes=8, loss_type="focal")
    step_fedavg = jax.jit(fedavg.step_round)
    x = jnp.ones((2, 4, 28, 28, 3), dtype=jnp.float32)
    y_cohort = jnp.array([[0, 1, 2, 3], [4, 5, 6, 7]], dtype=jnp.int32)
    _, _, _, met_avg = step_fedavg(fedavg.params, fedavg.opt_state, None, x, y_cohort, rng)
    assert not jnp.isnan(met_avg["loss_mean"])

    # Test FedIG with focal loss
    m_fedig = create_model("simple_cnn", num_classes=8, rngs=nnx.Rngs(2))
    fedig = FedIG(m_fedig, num_clients=2, num_classes=8, loss_type="focal")
    step_fedig = jax.jit(fedig.step_round)
    _, _, _, met_ig = step_fedig(fedig.params, fedig.opt_state, fedig.init_method_state(), x, y_cohort, rng)
    assert not jnp.isnan(met_ig["loss_mean"])
