"""Unit and equivalence tests for federated methods, the fused training step and evaluation."""

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from flax import nnx

from fedig.config import ExperimentConfig
from fedig.methods.base import ISIC2019_FLAMBY_ALPHA, compute_loss, preprocess_model_input, weighted_focal_loss
from fedig.methods.fedavg import FedAvg
from fedig.methods.fedig import FedIG
from fedig.methods.fediir import FedIIR
from fedig.methods.fedsr import FedSR
from fedig.methods.vrex import CentralizedVReX
from fedig.models import create_model
from fedig.optim.simplex import apply_lambda_momentum, compute_kkt_lambdas
from fedig.training.common import build_optimizer, make_train_step
from fedig.training.evaluation import EvalResult, balanced_accuracy, evaluate, prepare_eval_set
from fedig.training.runner import EvalTracker

RNG = jax.random.PRNGKey(0)


def _cohort(num_clients=3, batch=4, size=12, dtype=jnp.float32, seed=0):
    k1, k2 = jax.random.split(jax.random.PRNGKey(seed))
    if dtype == jnp.uint8:
        x = jax.random.randint(k1, (num_clients, batch, size, size, 3), 0, 256).astype(jnp.uint8)
    else:
        x = jax.random.normal(k1, (num_clients, batch, size, size, 3), dtype)
    y = jax.random.randint(k2, (num_clients, batch), 0, 2)
    return x, y


def _cnn(seed=0, **kw):
    return create_model("simple_cnn", num_classes=2, rngs=nnx.Rngs(seed), **kw)


def _tree_allclose(a, b, rtol=1e-5, atol=1e-6):
    return all(jax.tree.leaves(jax.tree.map(lambda u, v: bool(jnp.allclose(u, v, rtol=rtol, atol=atol)), a, b)))


@pytest.mark.parametrize(
    "build",
    [
        lambda: FedAvg(_cnn(), 3, num_classes=2),
        lambda: FedIG(_cnn(), 3, num_classes=2, lambda_min=-1.0),
        lambda: FedIIR(_cnn(), 3, num_classes=2),
        lambda: FedSR(create_model("simple_cnn", is_fedsr=True, z_dim=16, rngs=nnx.Rngs(0)), 3, z_dim=16),
        lambda: CentralizedVReX(_cnn(), num_envs=3, num_classes=2),
    ],
)
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.uint8])
def test_step_round_all_methods(build, dtype):
    method = build()
    x, y = _cohort(dtype=dtype)
    state, metrics = jax.jit(method.step_round, donate_argnums=(0,))(method.init_state(), x, y, RNG)
    assert "loss_mean" in metrics
    assert all(bool(jnp.isfinite(v)) for v in metrics.values())
    assert jax.tree.structure(state) == jax.tree.structure(method.init_state())


def test_fedig_lambdas_on_simplex():
    method = FedIG(_cnn(), 3, num_classes=2, mu=0.05, lambda_min=-1.0, beta=0.5, use_projection=True)
    state, _ = jax.jit(method.step_round)(method.init_state(), *_cohort(), RNG)
    assert jnp.allclose(jnp.sum(state.method_state.lambdas), 1.0, atol=1e-5)
    assert jnp.all(state.method_state.lambdas >= -1.0 - 1e-6)


def test_client_vjp_matches_per_client_gradients():
    """One VJP with cotangent w equals sum_k w_k * grad loss_k computed client by client."""
    method = FedAvg(_cnn(), 3, num_classes=2, compute_dtype=jnp.float32)
    state = method.init_state()
    x, y = _cohort()
    w = jnp.array([0.7, -0.2, 0.5])

    losses, _, weighted_grad = method.client_vjp(method.client_loss, state.params, state.model_state, x, y)
    vjp_grad = weighted_grad(w)

    def loss_k(p, xk, yk):
        return method.client_loss(p, state.model_state, xk, yk)[0]

    per_client = jax.vmap(jax.grad(loss_k), in_axes=(None, 0, 0))(state.params, x, y)
    reference = jax.tree.map(lambda g: jnp.tensordot(w, g, axes=(0, 0)), per_client)
    assert _tree_allclose(vjp_grad, reference)
    assert jnp.allclose(losses, jax.vmap(loss_k, in_axes=(None, 0, 0))(state.params, x, y))


def test_fedig_step_matches_reference_update():
    """FedIG via VJP == old algorithm (per-client grads, KKT + momentum lambdas, tensordot, optimizer)."""
    method = FedIG(
        _cnn(),
        3,
        num_classes=2,
        mu=0.05,
        lambda_min=-2.0,
        beta=0.5,
        compute_dtype=jnp.float32,
        optimizer=optax.sgd(0.1),
    )
    state = method.init_state()
    x, y = _cohort()

    def loss_k(p, xk, yk):
        return method.client_loss(p, state.model_state, xk, yk)[0]

    losses, grads = jax.vmap(jax.value_and_grad(loss_k), in_axes=(None, 0, 0))(state.params, x, y)
    lambdas = apply_lambda_momentum(
        state.method_state.lambdas, compute_kkt_lambdas(losses, 0.05, -2.0, True), 0.5, -2.0, True
    )
    agg = jax.tree.map(lambda g: jnp.tensordot(lambdas, g, axes=(0, 0)), grads)
    expected = jax.tree.map(lambda p, g: p - 0.1 * g, state.params, agg)

    new_state, _ = method.step_round(state, x, y, RNG)
    assert jnp.allclose(new_state.method_state.lambdas, lambdas, atol=1e-6)
    assert _tree_allclose(new_state.params, expected)


def test_fediir_fused_matches_two_phase_reference():
    """Single-pass FedIIR == original two-phase algorithm (3 backbone passes, consensus gradient as constant)."""
    method = FedIIR(_cnn(), 3, num_classes=2, gamma=2.0, compute_dtype=jnp.float32, optimizer=optax.sgd(0.1))
    state = method.init_state()
    x, y = _cohort()
    graphdef, ms = method.graphdef, state.model_state

    def risk(p, xk, yk):
        m = nnx.merge(graphdef, p, ms)
        return compute_loss(m(xk), yk, 2)

    def clf_grad(p, xk, yk):
        def loss_clf(clf_p):
            full = nnx.State({"backbone": p["backbone"], "classifier": clf_p})
            return risk(full, xk, yk)

        return jax.grad(loss_clf)(p["classifier"])

    g_bar = jax.tree.map(lambda g: g.mean(0), jax.vmap(clf_grad, in_axes=(None, 0, 0))(state.params, x, y))

    def objective(p, xk, yk):
        local = clf_grad(p, xk, yk)
        pen = sum(jnp.sum(jnp.square(a - b)) for a, b in zip(jax.tree.leaves(local), jax.tree.leaves(g_bar)))
        return risk(p, xk, yk) + 0.5 * 2.0 * pen

    grads = jax.vmap(jax.grad(objective), in_axes=(None, 0, 0))(state.params, x, y)
    expected = jax.tree.map(lambda p, g: p - 0.1 * g.mean(0), state.params, grads)

    new_state, _ = method.step_round(state, x, y, RNG)
    assert _tree_allclose(new_state.params, expected, rtol=1e-4, atol=1e-6)


def test_fediir_annealing_is_fedavg_then_rescaled_penalty():
    """With annealing FedIIR takes FedAvg's step before the switch and the unannealed step divided by gamma after it;
    without annealing the step is the plain penalized one at every round."""
    x, y = _cohort()
    gamma = 50.0

    def delta(method, step):
        state = method.init_state()._replace(step=jnp.asarray(step, jnp.int32))
        new, _ = jax.jit(method.step_round)(state, x, y, RNG)
        return jax.tree.map(lambda p, q: p - q, state.params, new.params)

    def fediir(anneal):
        return FedIIR(_cnn(), 3, gamma=gamma, optimizer=optax.sgd(1.0), penalty_anneal_rounds=anneal)

    fedavg = FedAvg(_cnn(), 3, optimizer=optax.sgd(1.0))
    assert _tree_allclose(delta(fediir(5), 4), delta(fedavg, 4))
    plain = delta(fediir(0), 5)
    assert _tree_allclose(delta(fediir(0), 4), delta(fediir(0), 0))
    assert _tree_allclose(delta(fediir(5), 5), jax.tree.map(lambda g: g / gamma, plain), rtol=1e-4, atol=1e-7)


def test_fused_rounds_match_sequential_rounds():
    """k rounds in one lax.scan call == k single-round calls (FedIG is deterministic given the data)."""
    k = 3
    xs, ys = zip(*[_cohort(seed=s) for s in range(k)])
    xs, ys = jnp.stack(xs), jnp.stack(ys)

    def build():
        return FedIG(_cnn(), 3, num_classes=2, compute_dtype=jnp.float32)

    fused = build()
    state, metrics = make_train_step(fused)(fused.init_state(), xs, ys, RNG)
    assert metrics["loss_mean"].shape == (k,)

    seq = build()
    s = seq.init_state()
    step = jax.jit(seq.step_round)
    for i in range(k):
        s, _ = step(s, xs[i], ys[i], RNG)
    assert _tree_allclose(state.params, s.params, rtol=1e-4)
    assert jnp.allclose(state.method_state.lambdas, s.method_state.lambdas, atol=1e-6)


def test_weight_decay_optimizer_equals_manual_l2():
    """build_optimizer's coupled decay == the old manual ``grad + 2 * wd * params`` before Adam."""
    cfg = ExperimentConfig(optimizer="adam", learning_rate=1e-2, weight_decay=0.1)
    params = {"w": jnp.array([1.0, -2.0, 3.0])}
    grad = {"w": jnp.array([0.5, 0.5, -0.5])}
    opt = build_optimizer(cfg)
    upd, _ = opt.update(grad, opt.init(params), params)
    ref_opt = optax.adam(1e-2)
    ref_upd, _ = ref_opt.update({"w": grad["w"] + 0.2 * params["w"]}, ref_opt.init(params), params)
    assert jnp.allclose(upd["w"], ref_upd["w"])


def test_batchnorm_stats_averaged_over_clients_and_eval_uses_running_stats():
    model = create_model("resnet18", num_classes=2, image_size=16, rngs=nnx.Rngs(0))
    method = FedAvg(model, 2, num_classes=2, compute_dtype=jnp.float32)
    state = method.init_state()
    x, y = _cohort(num_clients=2, size=16)

    _, client_states, _ = method.client_vjp(method.client_loss, state.params, state.model_state, x, y)
    new_state, _ = method.step_round(state, x, y, RNG)
    mean_k = jax.tree.map(lambda v: v.mean(0), client_states)
    assert _tree_allclose(new_state.model_state, mean_k)
    stem_mean = new_state.model_state["backbone"]["norm1"]["mean"][...]
    assert not jnp.allclose(stem_mean, 0.0)

    # Eval graph: per-sample predictions do not depend on the rest of the batch (running statistics).
    eval_model = nnx.merge(method.eval_graphdef, new_state.params, new_state.model_state)
    full = eval_model(x[0])
    single = eval_model(x[0][:1])
    assert jnp.allclose(full[:1], single, atol=1e-4)


def test_freeze_bn_keeps_running_stats():
    model = create_model("resnet18", num_classes=2, image_size=16, rngs=nnx.Rngs(0))
    method = FedAvg(model, 2, num_classes=2, freeze_bn=True)
    state = method.init_state()
    new_state, _ = method.step_round(state, *_cohort(num_clients=2, size=16), RNG)
    assert _tree_allclose(new_state.model_state, state.model_state)


@pytest.mark.parametrize("n", [10, 16, 3])
def test_device_evaluation_matches_reference(n):
    method = FedAvg(_cnn(), 2, num_classes=2, compute_dtype=jnp.float32)
    state = method.init_state()
    rng = np.random.default_rng(0)
    x = rng.integers(0, 256, size=(n, 12, 12, 3), dtype=np.uint8)
    y = rng.integers(0, 2, size=(n,)).astype(np.int32)
    groups = np.arange(n) % 2

    es = prepare_eval_set(x, y, groups, batch_size=4)
    assert es.full_x is None or es.full_x.dtype == jnp.uint8
    res = evaluate(method.eval_graphdef, state.params, state.model_state, es, 2, compute_dtype=jnp.float32)

    model = nnx.merge(method.eval_graphdef, state.params, state.model_state)
    logits = model(preprocess_model_input(jnp.asarray(x), jnp.float32))
    preds = np.asarray(jnp.argmax(logits, -1))
    assert np.isclose(res.loss, float(compute_loss(logits, jnp.asarray(y), 2)), atol=1e-5)
    assert np.isclose(res.acc, np.mean(preds == y))
    assert res.wga == min(np.mean((preds == y)[groups == g]) for g in (0, 1))
    assert np.isclose(res.bal_acc, np.mean([np.mean(preds[y == c] == c) for c in np.unique(y)]))


def test_balanced_accuracy_ignores_absent_classes_and_majority():
    y = np.array([0] * 8 + [1, 1])
    assert balanced_accuracy(y, np.zeros(10, np.int64)) == 0.5  # always-majority: 80% acc, 50% balanced
    assert balanced_accuracy(y, y) == 1.0
    assert balanced_accuracy(y, np.array([0] * 8 + [1, 3])) == 0.75  # class 3 is absent from y


def test_tracker_selects_on_balanced_accuracy():
    config = ExperimentConfig(method="fedavg", dataset="synthetic", model_selection_metric="val_bal_acc")
    tracker = EvalTracker(config, "fedavg")
    test = EvalResult(1.0, 0.3, None, {}, bal_acc=0.6)
    for step, (acc, bal) in enumerate([(0.9, 0.5), (0.6, 0.7), (0.95, 0.4)], start=1):
        tracker.update(step, step == 3, EvalResult(1.0, acc, None, {}, bal_acc=bal), True, lambda: test)
    results = tracker.results(3)
    assert results["best_round"] == 2 and results["best_val_bal_acc"] == 0.7 and results["test_bal_acc"] == 0.6


def test_focal_loss_and_methods():
    logits = jnp.zeros((4, 8), dtype=jnp.float32)
    y = jnp.array([0, 1, 5, 7], dtype=jnp.int32)
    loss_focal = weighted_focal_loss(logits, y, alpha=ISIC2019_FLAMBY_ALPHA, gamma=2.0)
    assert loss_focal.shape == ()
    assert loss_focal > 0.0
    assert not jnp.isnan(compute_loss(logits, y, num_classes=8, loss_type="focal"))

    m = create_model("simple_cnn", num_classes=8, rngs=nnx.Rngs(2))
    fedig = FedIG(m, 2, num_classes=8, loss_type="focal")
    x = jnp.ones((2, 4, 28, 28, 3), dtype=jnp.float32)
    y_cohort = jnp.array([[0, 1, 2, 3], [4, 5, 6, 7]], dtype=jnp.int32)
    _, met = jax.jit(fedig.step_round)(fedig.init_state(), x, y_cohort, RNG)
    assert not jnp.isnan(met["loss_mean"])


def test_tracker_ignores_checkpoints_before_selection_start():
    # With selection_start_fraction=0.5, an early near-chance model with a high WGA is not selected.
    config = ExperimentConfig(
        method="fedavg", dataset="waterbirds", rounds=4, eval_every=1, rounds_per_step=1, selection_start_fraction=0.5
    )
    assert config.selection_start_fraction == 0.5
    tracker = EvalTracker(config, "fedavg")
    test = EvalResult(1.0, 0.9, 0.4, {})
    for step, wga in enumerate([0.5, 0.2, 0.3, 0.25], start=1):
        tracker.update(step, step == 4, EvalResult(1.0, 0.9, wga, {}), True, lambda: test)
    results = tracker.results(4)
    assert results["best_round"] == 3 and results["best_val_wga"] == 0.3
    assert ExperimentConfig(dataset="waterbirds").selection_start_fraction == 0.0


def _sgd_lrs(cfg, steps):
    """Learning rate of each update: SGD's update on a unit gradient of a zero parameter is -lr."""
    opt = build_optimizer(cfg)
    params, grad = {"w": jnp.zeros(())}, {"w": jnp.ones(())}
    opt_state, lrs = opt.init(params), []
    for _ in range(steps):
        upd, opt_state = opt.update(grad, opt_state, params)
        lrs.append(-float(upd["w"]))
    return np.array(lrs)


def test_cosine_schedule_warms_up_and_decays_to_zero():
    cfg = ExperimentConfig(optimizer="sgd", learning_rate=0.1, rounds=20, eval_every=5, warmup_rounds=4)
    lrs = _sgd_lrs(cfg, 21)
    assert lrs[0] == 0.0 and np.isclose(lrs[4], 0.1)  # linear warmup from 0
    assert np.all(np.diff(lrs[4:]) <= 1e-9) and np.isclose(lrs[20], 0.0, atol=1e-8)
    # An explicit horizon keeps the sweep's schedule when a run stops early (Colored MNIST seeds).
    stop = ExperimentConfig(optimizer="sgd", learning_rate=0.1, rounds=10, eval_every=5, lr_decay_rounds=20)
    full = ExperimentConfig(optimizer="sgd", learning_rate=0.1, rounds=20, eval_every=5)
    assert np.allclose(_sgd_lrs(stop, 10), _sgd_lrs(full, 10))


def test_constant_schedule_matches_plain_adam_and_warms_up():
    cfg = ExperimentConfig(lr_schedule="constant", learning_rate=1e-2)
    params = {"w": jnp.array([1.0, -2.0])}
    opt, ref = build_optimizer(cfg), optax.adam(1e-2)
    s, rs = opt.init(params), ref.init(params)
    for g in ([0.5, -0.1], [0.2, 0.3]):
        upd, s = opt.update({"w": jnp.array(g)}, s, params)
        ref_upd, rs = ref.update({"w": jnp.array(g)}, rs, params)
        assert jnp.array_equal(upd["w"], ref_upd["w"])
    warm = ExperimentConfig(optimizer="sgd", lr_schedule="constant", learning_rate=0.1, warmup_rounds=2)
    assert np.allclose(_sgd_lrs(warm, 4), [0.0, 0.05, 0.1, 0.1])


def test_gradient_clipping_caps_the_aggregated_norm_before_weight_decay():
    cfg = ExperimentConfig(optimizer="sgd", lr_schedule="constant", learning_rate=1.0, grad_clip_norm=1.0)
    params = {"a": jnp.zeros(3), "b": jnp.zeros(4)}
    grad = {"a": jnp.full(3, 10.0), "b": jnp.full(4, -10.0)}
    opt = build_optimizer(cfg)
    upd, _ = opt.update(grad, opt.init(params), params)
    assert np.isclose(float(optax.tree.norm(upd)), 1.0, atol=1e-6)
    decayed = ExperimentConfig(**{**cfg.__dict__, "weight_decay": 0.5})
    ones = {"a": jnp.ones(3), "b": jnp.ones(4)}
    opt = build_optimizer(decayed)
    upd, _ = opt.update(grad, opt.init(ones), ones)
    clipped, _ = build_optimizer(cfg).update(grad, build_optimizer(cfg).init(ones), ones)
    assert _tree_allclose(upd, jax.tree.map(lambda c, p: c - p, clipped, ones))  # L2 term (2 * 0.5 * p) not clipped


def test_step_counts_rounds():
    method = FedAvg(_cnn(), 3, num_classes=2)
    x, y = _cohort()
    state = method.init_state()
    for i in range(3):
        assert int(state.step) == i
        state, _ = jax.jit(method.step_round)(state, x, y, RNG)


def test_fedig_penalty_annealing_uses_uniform_weights_then_kkt():
    method = FedIG(_cnn(), 3, num_classes=2, mu=1e-3, lambda_min=-5.0, beta=0.0, penalty_anneal_rounds=2)
    step = jax.jit(method.step_round)
    state = method.init_state()
    for i in range(3):
        state, metrics = step(state, *_cohort(seed=i), RNG)
        uniform = jnp.allclose(state.method_state.lambdas, 1.0 / 3)
        assert bool(uniform) == (i < 2) and float(metrics["penalty_active"]) == float(i >= 2)

    # During annealing FedIG is exactly FedAvg.
    fedig = FedIG(_cnn(), 3, num_classes=2, mu=1e-3, lambda_min=-5.0, penalty_anneal_rounds=5)
    fedavg = FedAvg(_cnn(), 3, num_classes=2)
    x, y = _cohort()
    a, _ = jax.jit(fedig.step_round)(fedig.init_state(), x, y, RNG)
    b, _ = jax.jit(fedavg.step_round)(fedavg.init_state(), x, y, RNG)
    assert _tree_allclose(a.params, b.params)


def test_vrex_penalty_annealing_follows_irm_rule():
    """Weight 1 during annealing, then the full weight with the objective divided by it (IRM / V-REx code)."""
    x, y = _cohort()
    opt = optax.sgd(1.0)

    def grads_at(method, step):
        state = method.init_state()._replace(step=jnp.asarray(step, jnp.int32))
        new, metrics = jax.jit(method.step_round)(state, x, y, RNG)
        return jax.tree.map(lambda p, q: p - q, state.params, new.params), metrics

    annealed = CentralizedVReX(_cnn(), 3, variance_weight=100.0, optimizer=opt, penalty_anneal_rounds=5)
    weight_one = CentralizedVReX(_cnn(), 3, variance_weight=1.0, optimizer=opt)
    g, metrics = grads_at(annealed, 0)
    assert _tree_allclose(g, grads_at(weight_one, 0)[0]) and float(metrics["penalty_active"]) == 0.0

    full = CentralizedVReX(_cnn(), 3, variance_weight=100.0, optimizer=opt)
    g_on, _ = grads_at(annealed, 5)
    assert _tree_allclose(g_on, jax.tree.map(lambda v: v / 100.0, grads_at(full, 5)[0]), rtol=1e-4)


def test_fedig_matches_vrex_step_with_and_without_annealing():
    """Without momentum or a binding bound FedIG takes exactly V-REx's step (w = (K-1) / (4 mu K)): with annealing both
    divide by w once the penalty is on, without it neither does."""
    x, y = _cohort()
    opt = optax.sgd(1.0)
    mu, k = 1e-3, 3
    w = (k - 1) / (4 * mu * k)

    def grads_at(method, step):
        state = method.init_state()._replace(step=jnp.asarray(step, jnp.int32))
        new, _ = jax.jit(method.step_round)(state, x, y, RNG)
        return jax.tree.map(lambda p, q: p - q, state.params, new.params)

    for anneal in (5, 0):
        fedig = FedIG(_cnn(), k, mu=mu, beta=0.0, use_projection=False, optimizer=opt, penalty_anneal_rounds=anneal)
        vrex = CentralizedVReX(_cnn(), k, variance_weight=w, optimizer=opt, penalty_anneal_rounds=anneal)
        assert _tree_allclose(grads_at(fedig, 5), grads_at(vrex, 5), rtol=1e-3, atol=1e-6 * (1 if anneal else w))
