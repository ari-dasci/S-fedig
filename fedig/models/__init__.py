"""Model architectures and factories in Flax NNX."""

from flax import nnx

from fedig.models.fedsr_model import FedSRModel
from fedig.models.mlp import MLPBackbone
from fedig.models.resnet import ResNet18Backbone
from fedig.models.simple_cnn import SimpleCNNBackbone, StandardClassifier


def create_model(
    model_name: str = "simple_cnn",
    num_classes: int = 2,
    in_channels: int = 3,
    is_fedsr: bool = False,
    z_dim: int = 128,
    *,
    rngs: nnx.Rngs,
) -> StandardClassifier | FedSRModel:
    """Instantiate a complete classification model (Standard or FedSR)."""
    if model_name == "simple_cnn":
        backbone = SimpleCNNBackbone(in_channels=in_channels, hidden_dim=32, emb_dim=64, rngs=rngs)
        emb_dim = 64
    elif model_name == "resnet18":
        backbone = ResNet18Backbone(in_channels=in_channels, rngs=rngs)
        emb_dim = 512
    elif model_name in ("mlp", "resnet50_mlp"):
        # For pre-extracted embeddings, in_channels represents feature dimensionality (default 2048)
        feat_dim = in_channels if in_channels > 3 else 2048
        backbone = MLPBackbone(in_features=feat_dim, hidden_dim=512, rngs=rngs)
        emb_dim = 512
    else:
        raise ValueError(f"Unknown model architecture: '{model_name}'. Choose 'simple_cnn', 'resnet18', or 'mlp'.")

    if is_fedsr:
        return FedSRModel(backbone=backbone, emb_dim=emb_dim, z_dim=z_dim, num_classes=num_classes, rngs=rngs)
    else:
        return StandardClassifier(backbone=backbone, emb_dim=emb_dim, num_classes=num_classes, rngs=rngs)


__all__ = [
    "FedSRModel",
    "MLPBackbone",
    "ResNet18Backbone",
    "SimpleCNNBackbone",
    "StandardClassifier",
    "create_model",
]
