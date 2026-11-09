"""Losses, preprocessing and the base class shared by all federated / multi-environment methods."""

from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import optax
from flax import nnx

ISIC2019_FLAMBY_ALPHA = jnp.array(
    [5.5813, 2.0472, 7.0204, 26.1194, 9.5369, 101.0707, 92.5224, 38.3443],
    dtype=jnp.float32,
)

IMAGENET_MEAN = jnp.array([0.485, 0.456, 0.406], dtype=jnp.float32)
IMAGENET_STD = jnp.array([0.229, 0.224, 0.225], dtype=jnp.float32)


def cross_entropy_loss(
    logits: jnp.ndarray,
    labels: jnp.ndarray,
    num_classes: int | None = None,
    reduction: str = "mean",
) -> jnp.ndarray:
    """Standard multi-class cross-entropy loss."""
    sample_losses = optax.softmax_cross_entropy_with_integer_labels(logits, labels)
    if reduction == "none":
        return sample_losses
    return jnp.mean(sample_losses)


def weighted_focal_loss(
    logits: jnp.ndarray,
    labels: jnp.ndarray,
    alpha: jnp.ndarray | None = None,
    gamma: float = 2.0,
    reduction: str = "mean",
) -> jnp.ndarray:
    """Weighted Focal Loss as formulated in FLamby for ISIC-2019."""
    if alpha is None:
        alpha = ISIC2019_FLAMBY_ALPHA
    log_probs = jax.nn.log_softmax(logits, axis=-1)
    logpt = jnp.take_along_axis(log_probs, labels[..., None], axis=-1)[..., 0]
    pt = jnp.exp(logpt)
    sample_losses = -alpha[labels] * ((1.0 - pt) ** gamma) * logpt
    if reduction == "none":
        return sample_losses
    return jnp.mean(sample_losses)


def compute_loss(
    logits: jnp.ndarray,
    labels: jnp.ndarray,
    num_classes: int,
    loss_type: str = "cross_entropy",
    alpha: jnp.ndarray | None = None,
    gamma: float = 2.0,
    reduction: str = "mean",
) -> jnp.ndarray:
    """Unified loss dispatcher supporting cross-entropy and weighted focal loss."""
    if loss_type in ("focal", "weighted_focal"):
        return weighted_focal_loss(logits, labels, alpha=alpha, gamma=gamma, reduction=reduction)
    return cross_entropy_loss(logits, labels, num_classes, reduction=reduction)


def compute_accuracy(logits: jnp.ndarray, labels: jnp.ndarray) -> jnp.ndarray:
    """Compute classification accuracy."""
    return jnp.mean(jnp.argmax(logits, axis=-1) == labels)


def preprocess_model_input(
    x: jnp.ndarray,
    target_dtype: jnp.dtype = jnp.bfloat16,
    mean: jnp.ndarray | None = None,
    std: jnp.ndarray | None = None,
) -> jnp.ndarray:
    """Cast inputs to ``target_dtype`` and normalize on-device.

    Integer (uint8) inputs are raw pixels and are scaled by 1/255. Floating inputs are assumed to be
    already scaled (embeddings or synthetic data) and are only cast.
    """
    is_int = jnp.issubdtype(x.dtype, jnp.integer)
    x = x.astype(target_dtype)
    if is_int:
        x = x / 255.0
    if mean is not None:
        x = x - mean.astype(target_dtype)
    if std is not None:
        x = x / std.astype(target_dtype)
    return x


class TrainState(NamedTuple):
    """Complete training state carried across rounds (and through ``lax.scan``)."""

    params: Any
    model_state: Any  # Non-Param model variables (BatchNorm running stats); empty for stateless models.
    opt_state: Any
    method_state: Any
    step: Any  # Rounds applied so far (int32 scalar); drives penalty annealing.


def split_model_state(module: nnx.Module) -> Any:
    """Return every non-Param variable of ``module`` with the same structure as ``nnx.split(m, nnx.Param, ...)``."""
    return nnx.split(module, nnx.Param, ...)[2]


def mean_over_clients(tree: Any) -> Any:
    """Uniform average over the leading (client) axis."""
    return jax.tree.map(lambda v: jnp.mean(v, axis=0), tree)


class BaseFederatedMethod(ABC):
    """Base class for methods that train one global model from a cohort of clients / environments.

    Subclasses implement ``step_round(state, x, y, rng) -> (state, metrics)`` where ``x`` has shape
    ``(num_clients, batch, ...)``. The step is a pure function and can be jitted / scanned.
    """

    def __init__(
        self,
        model: nnx.Module,
        num_clients: int,
        num_classes: int = 2,
        learning_rate: float = 0.01,
        optimizer: optax.GradientTransformation | None = None,
        compute_dtype: jnp.dtype = jnp.bfloat16,
        loss_type: str = "cross_entropy",
        normalize_mean: jnp.ndarray | None = None,
        normalize_std: jnp.ndarray | None = None,
        freeze_bn: bool = False,
        penalty_anneal_rounds: int = 0,
    ):
        self.num_clients = num_clients
        self.penalty_anneal_rounds = penalty_anneal_rounds
        self.num_classes = num_classes
        self.compute_dtype = compute_dtype
        self.loss_type = loss_type
        self.normalize_mean = normalize_mean
        self.normalize_std = normalize_std
        self.optimizer = optimizer if optimizer is not None else optax.adam(learning_rate)

        # Training graph: BatchNorm uses batch statistics (or running stats when frozen, DomainBed-style).
        if freeze_bn:
            model.eval()
        else:
            model.train()
        self.graphdef, self._init_params, self._init_model_state = nnx.split(model, nnx.Param, ...)
        # Evaluation graph: BatchNorm always uses running statistics.
        model.eval()
        self.eval_graphdef = nnx.graphdef(model)

    def init_method_state(self) -> Any:
        """Initialize method-specific server state (``None`` when stateless)."""
        return None

    def init_state(self) -> TrainState:
        params = self._init_params
        return TrainState(
            params,
            self._init_model_state,
            self.optimizer.init(params),
            self.init_method_state(),
            jnp.zeros((), dtype=jnp.int32),
        )

    def penalty_on(self, state: TrainState) -> jnp.ndarray:
        """Whether the invariance penalty is active this round (False during ``penalty_anneal_rounds``)."""
        return jnp.asarray(state.step) >= self.penalty_anneal_rounds

    def preprocess(self, x: jnp.ndarray) -> jnp.ndarray:
        return preprocess_model_input(x, self.compute_dtype, self.normalize_mean, self.normalize_std)

    def loss(self, logits: jnp.ndarray, labels: jnp.ndarray) -> jnp.ndarray:
        return compute_loss(logits, labels, self.num_classes, loss_type=self.loss_type)

    def apply(self, params: Any, model_state: Any, x: jnp.ndarray, **kwargs: Any) -> tuple[Any, Any]:
        """Training-mode forward pass. Returns (model output, updated model_state)."""
        m = nnx.merge(self.graphdef, params, model_state)
        out = m(self.preprocess(x), **kwargs)
        return out, split_model_state(m)

    def client_loss(self, params: Any, model_state: Any, x: jnp.ndarray, y: jnp.ndarray) -> tuple[Any, Any]:
        """Empirical risk of one client. Returns (loss, updated model_state)."""
        logits, new_model_state = self.apply(params, model_state, x)
        return self.loss(logits, y), new_model_state

    @staticmethod
    def client_vjp(
        client_fn: Callable[..., tuple[jnp.ndarray, Any]],
        params: Any,
        model_state: Any,
        *client_args: Any,
    ) -> tuple[jnp.ndarray, Any, Callable[[jnp.ndarray], Any]]:
        """Vectorize ``client_fn(params, model_state, *args_k) -> (loss_k, aux_k)`` over clients via one VJP.

        Returns ``(losses, aux, weighted_grad)`` where ``weighted_grad(w)`` gives ``sum_k w_k * grad loss_k``.
        This performs a single forward/backward pass and never materializes per-client gradients,
        and the weights may depend on the losses themselves (FedIG, V-REx). ``model_state`` is passed
        to vmap as a broadcast argument (not a closure) so BatchNorm can update it inside the trace.
        """
        in_axes = (None, None) + (0,) * len(client_args)

        def batched(p: Any) -> tuple[jnp.ndarray, Any]:
            return jax.vmap(client_fn, in_axes=in_axes)(p, model_state, *client_args)

        losses, vjp_fn, aux = jax.vjp(batched, params, has_aux=True)

        def weighted_grad(weights: jnp.ndarray) -> Any:
            return vjp_fn(weights.astype(losses.dtype))[0]

        return losses, aux, weighted_grad

    def server_update(self, state: TrainState, grad: Any, client_model_states: Any, method_state: Any) -> TrainState:
        """Apply the aggregated gradient and average the clients' model state (BN running stats)."""
        updates, opt_state = self.optimizer.update(grad, state.opt_state, state.params)
        params = optax.apply_updates(state.params, updates)
        return TrainState(params, mean_over_clients(client_model_states), opt_state, method_state, state.step + 1)

    @abstractmethod
    def step_round(
        self,
        state: TrainState,
        x_clients: jnp.ndarray,
        y_clients: jnp.ndarray,
        rng: jax.Array,
    ) -> tuple[TrainState, dict[str, jnp.ndarray]]:
        """Execute one synchronized communication round."""
