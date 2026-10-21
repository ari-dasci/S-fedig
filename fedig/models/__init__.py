"""Model architectures and factories in Flax NNX."""

from typing import Any

import jax.numpy as jnp
from flax import nnx

from fedig.models.efficientnet import EfficientNetB0Backbone
from fedig.models.fedsr_model import FedSRModel
from fedig.models.mlp import MLPBackbone
from fedig.models.resnet import ResNet18Backbone, load_pretrained_resnet18_weights
from fedig.models.simple_cnn import SimpleCNNBackbone, StandardClassifier


def create_model(
    model_name: str = "simple_cnn",
    num_classes: int = 2,
    in_channels: int = 3,
    is_fedsr: bool = False,
    z_dim: int = 128,
    dtype: jnp.dtype | str = jnp.float32,
    param_dtype: jnp.dtype | str = jnp.float32,
    pretrained: bool = False,
    *,
    rngs: nnx.Rngs,
    **kwargs: Any,
) -> StandardClassifier | FedSRModel:
    """Instantiate a complete classification model (Standard or FedSR)."""
    if isinstance(dtype, str):
        dtype = jnp.bfloat16 if dtype == "bfloat16" else jnp.float32
    if isinstance(param_dtype, str):
        param_dtype = jnp.bfloat16 if param_dtype == "bfloat16" else jnp.float32

    if model_name == "simple_cnn":
        backbone = SimpleCNNBackbone(
            in_channels=in_channels,
            hidden_dim=32,
            emb_dim=64,
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )
        emb_dim = 64
    elif model_name == "resnet18":
        backbone = ResNet18Backbone(
            in_channels=in_channels,
            pretrained=pretrained,
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )
        emb_dim = 512
    elif model_name in ("efficientnet_b0", "efficientnet"):
        backbone = EfficientNetB0Backbone(
            in_channels=in_channels,
            pretrained=pretrained,
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )
        emb_dim = 1280
    elif model_name in ("mlp", "resnet50_mlp"):
        # For pre-extracted embeddings, in_channels represents feature dimensionality (default 2048)
        feat_dim = in_channels if in_channels > 3 else 2048
        backbone = MLPBackbone(
            in_features=feat_dim,
            hidden_dim=512,
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )
        emb_dim = 512
    else:
        raise ValueError(
            f"Unknown model architecture: '{model_name}'. Choose 'simple_cnn', 'resnet18', 'efficientnet_b0', or 'mlp'."
        )

    if is_fedsr:
        return FedSRModel(
            backbone=backbone,
            emb_dim=emb_dim,
            z_dim=z_dim,
            num_classes=num_classes,
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )
    else:
        return StandardClassifier(
            backbone=backbone,
            emb_dim=emb_dim,
            num_classes=num_classes,
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )


__all__ = [
    "EfficientNetB0Backbone",
    "FedSRModel",
    "MLPBackbone",
    "ResNet18Backbone",
    "SimpleCNNBackbone",
    "StandardClassifier",
    "create_model",
    "load_pretrained_efficientnet_weights",
    "load_pretrained_resnet18_weights",
]
