"""Shared builders (model, optimizer, method) and the fused multi-round training step."""

from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
import optax
from flax import nnx

from fedig.config import DOMAINBED_DATASETS, ExperimentConfig
from fedig.data.augment import Augmentation, get_augmentation
from fedig.methods.base import IMAGENET_MEAN, IMAGENET_STD, BaseFederatedMethod, TrainState
from fedig.methods.fedavg import FedAvg
from fedig.methods.fedig import FedIG
from fedig.methods.fediir import FedIIR
from fedig.methods.fedsr import FedSR
from fedig.methods.vrex import CentralizedVReX
from fedig.models import create_model

IMAGENET_NORMALIZED_DATASETS = (*DOMAINBED_DATASETS, "fed_isic2019", "camelyon17", "waterbirds", "celeba", "spawrious")
IMAGENET_NORMALIZED_MODELS = ("resnet18", "resnet50", "resnet50_v1", "efficientnet_b0")


def compute_dtype_of(config: ExperimentConfig) -> Any:
    return jnp.bfloat16 if config.precision == "bfloat16" else jnp.float32


def normalization_stats(
    config: ExperimentConfig, image_input: bool = True
) -> tuple[jnp.ndarray | None, jnp.ndarray | None]:
    """ImageNet channel statistics applied on-device to image inputs, or (None, None)."""
    if (
        image_input
        and config.normalize_imagenet
        and (config.dataset in IMAGENET_NORMALIZED_DATASETS or config.model in IMAGENET_NORMALIZED_MODELS)
    ):
        return IMAGENET_MEAN, IMAGENET_STD
    return None, None


def build_model(config: ExperimentConfig, sample_x: Any, rng: jax.Array) -> nnx.Module:
    """Create the model; 2-D inputs (pre-extracted embeddings) get an MLP over the feature dimension."""
    is_feature_input = sample_x.ndim == 2
    return create_model(
        model_name="mlp" if is_feature_input else config.model,
        num_classes=config.num_classes,
        in_channels=sample_x.shape[-1] if is_feature_input else config.image_shape[-1],
        is_fedsr=config.method == "fedsr",
        z_dim=config.z_dim,
        dtype=compute_dtype_of(config),
        param_dtype=jnp.float32,
        pretrained=config.pretrained,
        image_size=config.image_shape[0],
        norm_type=config.norm_type,
        remat=config.remat,
        rngs=nnx.Rngs(params=int(rng[0])),
    )


def learning_rate_schedule(config: ExperimentConfig) -> float | optax.Schedule:
    """Per-round learning rate: linear warmup from 0, then constant or cosine decay to 0 at ``lr_horizon``.

    A constant schedule without warmup is the plain float, so it reproduces the earlier constant-LR runs exactly.
    """
    lr, warmup = config.learning_rate, config.warmup_rounds
    if config.lr_schedule == "cosine":
        return optax.warmup_cosine_decay_schedule(0.0, lr, warmup, config.lr_horizon, end_value=0.0)
    if warmup == 0:
        return lr
    return optax.join_schedules([optax.linear_schedule(0.0, lr, warmup), optax.constant_schedule(lr)], [warmup])


def build_optimizer(config: ExperimentConfig) -> optax.GradientTransformation:
    """Server optimizer applied to the aggregated gradient (one update per round).

    Order: global-norm clipping (``grad_clip_norm``), coupled L2 weight decay (``2 * wd * params`` added to the
    gradient, after clipping so the decay term is not clipped), then Adam / SGD on :func:`learning_rate_schedule`.
    """
    lr = learning_rate_schedule(config)
    transforms = []
    if config.grad_clip_norm is not None:
        transforms.append(optax.clip_by_global_norm(config.grad_clip_norm))
    if config.weight_decay > 0.0:
        transforms.append(optax.add_decayed_weights(2.0 * config.weight_decay))
    transforms.append(optax.sgd(lr) if config.optimizer == "sgd" else optax.adam(lr))
    return transforms[0] if len(transforms) == 1 else optax.chain(*transforms)


def build_method(
    config: ExperimentConfig, model: nnx.Module, num_clients: int, image_input: bool = True
) -> BaseFederatedMethod:
    mean, std = normalization_stats(config, image_input)
    common: dict[str, Any] = dict(
        num_classes=config.num_classes,
        optimizer=build_optimizer(config),
        compute_dtype=compute_dtype_of(config),
        loss_type=config.loss_type,
        normalize_mean=mean,
        normalize_std=std,
        freeze_bn=config.freeze_bn,
    )
    if config.method in ("fedig", "vrex"):
        common["penalty_anneal_rounds"] = config.penalty_anneal_rounds
    if config.method == "fedig":
        return FedIG(
            model,
            num_clients,
            mu=config.mu,
            lambda_min=config.lambda_min,
            beta=config.beta,
            use_projection=config.use_projection,
            penalty_rescale=config.penalty_rescale,
            **common,
        )
    if config.method == "fedavg":
        return FedAvg(model, num_clients, **common)
    if config.method == "fedsr":
        return FedSR(
            model,  # ty: ignore[invalid-argument-type]
            num_clients,
            z_dim=config.z_dim,
            l2r_coeff=config.l2r_coeff,
            cmi_coeff=config.cmi_coeff,
            stats_momentum=config.stats_momentum,
            **common,
        )
    if config.method == "fediir":
        return FedIIR(model, num_clients, gamma=config.gamma, **common)  # ty: ignore[invalid-argument-type]
    if config.method == "vrex":
        return CentralizedVReX(model, num_envs=num_clients, variance_weight=config.variance_weight, **common)
    raise ValueError(f"Unknown method: {config.method}")


def augmentation_of(config: ExperimentConfig, image_input: bool = True) -> Augmentation | None:
    """Resolved on-device augmentation pipeline (never applied to embedding inputs)."""
    if not image_input:
        return None
    return get_augmentation(config.augmentation, config.image_shape[0])


def make_train_step(
    method: BaseFederatedMethod,
    augmentation: Augmentation | None = None,
) -> Callable[[TrainState, jax.Array, jax.Array, jax.Array], tuple[TrainState, dict[str, jax.Array]]]:
    """Jitted step running ``n`` rounds with ``lax.scan`` over inputs of shape ``(n, clients, batch, ...)``.

    The whole TrainState is donated so parameters / optimizer moments are updated in place in HBM.
    Returned metrics are stacked per round with leading dimension ``n``. When ``augmentation`` is set,
    each round's uint8 cohort is augmented on-device before the method step.
    """

    def multi_round(state: TrainState, xs: jax.Array, ys: jax.Array, rng: jax.Array):
        rngs = jax.random.split(rng, xs.shape[0])

        def body(carry: TrainState, inputs: tuple[jax.Array, jax.Array, jax.Array]):
            x, y, r = inputs
            if augmentation is not None:
                r, aug_rng = jax.random.split(r)
                x = augmentation.train(aug_rng, x)
            return method.step_round(carry, x, y, r)

        return jax.lax.scan(body, state, (xs, ys, rngs))

    return jax.jit(multi_round, donate_argnums=(0,))
