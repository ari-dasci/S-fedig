"""Model architectures and factories in Flax NNX."""

from typing import Any

import jax.numpy as jnp
from flax import nnx

from fedig.models.efficientnet import EfficientNetB0Backbone, load_pretrained_efficientnet_weights
from fedig.models.fedsr_model import FedSRModel
from fedig.models.mlp import MLPBackbone
from fedig.models.resnet import (
    ResNet18Backbone,
    ResNet50Backbone,
    load_pretrained_resnet18_weights,
    load_pretrained_resnet50_weights,
)
from fedig.models.simple_cnn import FlatCNNBackbone, SimpleCNNBackbone, StandardClassifier


def create_model(
    model_name: str = "simple_cnn",
    num_classes: int = 2,
    in_channels: int = 3,
    is_fedsr: bool = False,
    z_dim: int = 128,
    dtype: jnp.dtype = jnp.float32,
    param_dtype: jnp.dtype = jnp.float32,
    pretrained: bool = False,
    image_size: int | None = None,
    norm_type: str = "batch_norm",
    remat: bool = False,
    *,
    rngs: nnx.Rngs,
) -> StandardClassifier | FedSRModel:
    """Instantiate a complete classification model (Standard or FedSR).

    ``norm_type`` and ``remat`` apply to ResNet-18 / ResNet-50 (always the ImageNet 7x7 stem); EfficientNet-B0
    keeps GroupNorm.
    For ``mlp``, ``in_channels`` is the input feature dimensionality.
    """
    dt: dict[str, Any] = dict(dtype=dtype, param_dtype=param_dtype, rngs=rngs)
    if model_name == "simple_cnn":
        backbone = SimpleCNNBackbone(in_channels=in_channels, hidden_dim=32, emb_dim=64, **dt)
    elif model_name == "flat_cnn":
        backbone = FlatCNNBackbone(
            in_channels=in_channels, hidden_dim=32, emb_dim=64, image_size=image_size or 28, **dt
        )
    elif model_name == "resnet18":
        backbone = ResNet18Backbone(
            in_channels=in_channels,
            norm_type=norm_type,
            pretrained=pretrained,
            image_size=image_size,
            remat=remat,
            **dt,
        )
    elif model_name in ("resnet50", "resnet50_v1"):
        backbone = ResNet50Backbone(
            in_channels=in_channels,
            norm_type=norm_type,
            pretrained=pretrained,
            remat=remat,
            weights="v1" if model_name == "resnet50_v1" else "v2",
            **dt,
        )
    elif model_name in ("efficientnet_b0", "efficientnet"):
        backbone = EfficientNetB0Backbone(in_channels=in_channels, pretrained=pretrained, **dt)
    elif model_name == "mlp":
        backbone = MLPBackbone(in_features=in_channels, hidden_dim=512, **dt)
    else:
        raise ValueError(
            f"Unknown model architecture: '{model_name}'. Choose 'simple_cnn', 'flat_cnn', 'resnet18','resnet50', 'resnet50_v1', 'efficientnet_b0', or 'mlp'."
        )

    if is_fedsr:
        return FedSRModel(backbone=backbone, emb_dim=backbone.emb_dim, z_dim=z_dim, num_classes=num_classes, **dt)
    return StandardClassifier(backbone=backbone, emb_dim=backbone.emb_dim, num_classes=num_classes, **dt)


__all__ = [
    "EfficientNetB0Backbone",
    "FedSRModel",
    "FlatCNNBackbone",
    "MLPBackbone",
    "ResNet18Backbone",
    "ResNet50Backbone",
    "SimpleCNNBackbone",
    "StandardClassifier",
    "create_model",
    "load_pretrained_efficientnet_weights",
    "load_pretrained_resnet18_weights",
    "load_pretrained_resnet50_weights",
]
