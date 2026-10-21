"""ResNet-18 Backbone in Flax NNX with GroupNorm for Domain Generalization."""

import os
import urllib.request

import jax.numpy as jnp
import numpy as np
from flax import nnx

from fedig.models.safetensors import read_safetensors

RESNET18_SAFETENSORS_URL = "https://huggingface.co/timm/resnet18.a1_in1k/resolve/main/model.safetensors"


def get_norm_layer(
    features: int,
    norm_type: str = "group_norm",
    dtype: jnp.dtype = jnp.float32,
    param_dtype: jnp.dtype = jnp.float32,
    rngs: nnx.Rngs | None = None,
) -> nnx.Module:
    """Create normalization layer (GroupNorm or LayerNorm) compatible with DG."""
    if norm_type == "group_norm":
        num_groups = min(32, features)
        while features % num_groups != 0 and num_groups > 1:
            num_groups //= 2
        return nnx.GroupNorm(
            num_features=features,
            num_groups=num_groups,
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )
    elif norm_type == "layer_norm":
        return nnx.LayerNorm(
            num_features=features,
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )
    else:
        raise ValueError(f"Unsupported norm_type: {norm_type}")


class BasicBlock(nnx.Module):
    """ResNet BasicBlock with two 3x3 convolutions and skip connection in Flax NNX."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        stride: int = 1,
        norm_type: str = "group_norm",
        *,
        dtype: jnp.dtype = jnp.float32,
        param_dtype: jnp.dtype = jnp.float32,
        rngs: nnx.Rngs,
    ):
        self.conv1 = nnx.Conv(
            in_features,
            out_features,
            kernel_size=(3, 3),
            strides=(stride, stride),
            padding=1,
            use_bias=False,
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )
        self.norm1 = get_norm_layer(out_features, norm_type, dtype=dtype, param_dtype=param_dtype, rngs=rngs)
        self.conv2 = nnx.Conv(
            out_features,
            out_features,
            kernel_size=(3, 3),
            strides=(1, 1),
            padding=1,
            use_bias=False,
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )
        self.norm2 = get_norm_layer(out_features, norm_type, dtype=dtype, param_dtype=param_dtype, rngs=rngs)

        if stride != 1 or in_features != out_features:
            self.shortcut = nnx.Sequential(
                nnx.Conv(
                    in_features,
                    out_features,
                    kernel_size=(1, 1),
                    strides=(stride, stride),
                    use_bias=False,
                    dtype=dtype,
                    param_dtype=param_dtype,
                    rngs=rngs,
                ),
                get_norm_layer(out_features, norm_type, dtype=dtype, param_dtype=param_dtype, rngs=rngs),
            )
        else:
            self.shortcut = None

    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        residual = self.shortcut(x) if self.shortcut is not None else x
        out = nnx.relu(self.norm1(self.conv1(x)))
        out = self.norm2(self.conv2(out))
        return nnx.relu(out + residual)


class ResNet18Backbone(nnx.Module):
    """ResNet-18 feature extractor in Flax NNX.

    Uses GroupNorm for domain generalization stability and pure functional execution.
    Outputs a 512-dimensional embedding after global average pooling.
    Input layout: (B, H, W, C).
    """

    def __init__(
        self,
        in_channels: int = 3,
        first_conv_stride: int = 1,
        norm_type: str = "group_norm",
        pretrained: bool = False,
        stem_type: str = "auto",
        *,
        dtype: jnp.dtype = jnp.float32,
        param_dtype: jnp.dtype = jnp.float32,
        rngs: nnx.Rngs,
    ):
        self.emb_dim = 512
        if stem_type == "auto":
            self.stem_type = "7x7" if pretrained else "3x3"
        else:
            self.stem_type = stem_type

        if self.stem_type == "7x7":
            self.conv1 = nnx.Conv(
                in_channels,
                64,
                kernel_size=(7, 7),
                strides=(2, 2),
                padding=((3, 3), (3, 3)),
                use_bias=False,
                dtype=dtype,
                param_dtype=param_dtype,
                rngs=rngs,
            )
        else:
            self.conv1 = nnx.Conv(
                in_channels,
                64,
                kernel_size=(3, 3),
                strides=(first_conv_stride, first_conv_stride),
                padding=1,
                use_bias=False,
                dtype=dtype,
                param_dtype=param_dtype,
                rngs=rngs,
            )
        self.norm1 = get_norm_layer(64, norm_type, dtype=dtype, param_dtype=param_dtype, rngs=rngs)

        self.layer1 = nnx.Sequential(
            BasicBlock(64, 64, stride=1, norm_type=norm_type, dtype=dtype, param_dtype=param_dtype, rngs=rngs),
            BasicBlock(64, 64, stride=1, norm_type=norm_type, dtype=dtype, param_dtype=param_dtype, rngs=rngs),
        )
        self.layer2 = nnx.Sequential(
            BasicBlock(64, 128, stride=2, norm_type=norm_type, dtype=dtype, param_dtype=param_dtype, rngs=rngs),
            BasicBlock(128, 128, stride=1, norm_type=norm_type, dtype=dtype, param_dtype=param_dtype, rngs=rngs),
        )
        self.layer3 = nnx.Sequential(
            BasicBlock(128, 256, stride=2, norm_type=norm_type, dtype=dtype, param_dtype=param_dtype, rngs=rngs),
            BasicBlock(256, 256, stride=1, norm_type=norm_type, dtype=dtype, param_dtype=param_dtype, rngs=rngs),
        )
        self.layer4 = nnx.Sequential(
            BasicBlock(256, 512, stride=2, norm_type=norm_type, dtype=dtype, param_dtype=param_dtype, rngs=rngs),
            BasicBlock(512, 512, stride=1, norm_type=norm_type, dtype=dtype, param_dtype=param_dtype, rngs=rngs),
        )

        if pretrained:
            load_pretrained_resnet18_weights(self)

    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        # Input format: (B, H, W, C)
        x = nnx.relu(self.norm1(self.conv1(x)))
        if self.stem_type == "7x7":
            x = nnx.max_pool(x, window_shape=(3, 3), strides=(2, 2), padding=((1, 1), (1, 1)))

        def _run_stage(layer: nnx.Module, inp: jnp.ndarray) -> jnp.ndarray:
            return layer(inp)

        _stage_fn = nnx.remat(_run_stage)
        x = _stage_fn(self.layer1, x)
        x = _stage_fn(self.layer2, x)
        x = _stage_fn(self.layer3, x)
        x = _stage_fn(self.layer4, x)
        # Global Average Pooling -> (B, 512)
        emb = jnp.mean(x, axis=(1, 2))
        return emb


def load_pretrained_resnet18_weights(
    backbone: ResNet18Backbone,
    cache_dir: str | None = None,
) -> bool:
    """Download and load ImageNet pre-trained weights into ResNet18Backbone.

    Args:
        backbone: ResNet18Backbone instance.
        cache_dir: Directory to cache weights (default: FEDIG_MODELS_DIR or ~/.cache/fedig/models).

    Returns:
        True if weights were loaded successfully, False on fallback.
    """
    resolved_dir = cache_dir or os.environ.get("FEDIG_MODELS_DIR") or os.path.expanduser("~/.cache/fedig/models")
    os.makedirs(resolved_dir, exist_ok=True)
    weights_path = os.path.join(resolved_dir, "resnet18.safetensors")

    if not os.path.isfile(weights_path):
        print(f"Downloading ResNet-18 pretrained weights from {RESNET18_SAFETENSORS_URL} ...")
        try:
            req = urllib.request.Request(
                RESNET18_SAFETENSORS_URL,
                headers={"User-Agent": "fedig/1.0"},
            )
            with urllib.request.urlopen(req, timeout=15) as response, open(weights_path, "wb") as out_f:
                out_f.write(response.read())
            print(f"Saved pretrained weights to {weights_path}")
        except Exception as e:
            print(f"Warning: Failed to download pretrained ResNet-18 weights ({e}). Initializing from scratch.")
            if os.path.exists(weights_path):
                try:
                    os.remove(weights_path)
                except OSError:
                    pass
            return False

    try:
        raw_weights = read_safetensors(weights_path)
    except Exception as e:
        print(f"Warning: Failed to read safetensors file ({e}). Initializing from scratch.")
        return False

    assigned = 0
    try:
        # Stem
        if "conv1.weight" in raw_weights and hasattr(backbone.conv1, "kernel"):
            w = np.transpose(raw_weights["conv1.weight"], (2, 3, 1, 0))
            if backbone.conv1.kernel.shape == w.shape:
                backbone.conv1.kernel[...] = jnp.asarray(w, dtype=backbone.conv1.kernel.dtype)
                assigned += 1
        if "bn1.weight" in raw_weights and hasattr(backbone.norm1, "scale"):
            backbone.norm1.scale[...] = jnp.asarray(raw_weights["bn1.weight"], dtype=backbone.norm1.scale.dtype)
            assigned += 1
        if "bn1.bias" in raw_weights and hasattr(backbone.norm1, "bias"):
            backbone.norm1.bias[...] = jnp.asarray(raw_weights["bn1.bias"], dtype=backbone.norm1.bias.dtype)
            assigned += 1

        # Blocks in layer1, layer2, layer3, layer4
        layers = [backbone.layer1, backbone.layer2, backbone.layer3, backbone.layer4]
        for s_idx, layer_module in enumerate(layers, start=1):
            for b_idx, blk in enumerate(layer_module.layers):
                p = f"layer{s_idx}.{b_idx}"
                # conv1
                k1 = f"{p}.conv1.weight"
                if k1 in raw_weights and hasattr(blk.conv1, "kernel"):
                    w = np.transpose(raw_weights[k1], (2, 3, 1, 0))
                    if blk.conv1.kernel.shape == w.shape:
                        blk.conv1.kernel[...] = jnp.asarray(w, dtype=blk.conv1.kernel.dtype)
                        assigned += 1
                if f"{p}.bn1.weight" in raw_weights and hasattr(blk.norm1, "scale"):
                    blk.norm1.scale[...] = jnp.asarray(raw_weights[f"{p}.bn1.weight"], dtype=blk.norm1.scale.dtype)
                    assigned += 1
                if f"{p}.bn1.bias" in raw_weights and hasattr(blk.norm1, "bias"):
                    blk.norm1.bias[...] = jnp.asarray(raw_weights[f"{p}.bn1.bias"], dtype=blk.norm1.bias.dtype)
                    assigned += 1
                # conv2
                k2 = f"{p}.conv2.weight"
                if k2 in raw_weights and hasattr(blk.conv2, "kernel"):
                    w = np.transpose(raw_weights[k2], (2, 3, 1, 0))
                    if blk.conv2.kernel.shape == w.shape:
                        blk.conv2.kernel[...] = jnp.asarray(w, dtype=blk.conv2.kernel.dtype)
                        assigned += 1
                if f"{p}.bn2.weight" in raw_weights and hasattr(blk.norm2, "scale"):
                    blk.norm2.scale[...] = jnp.asarray(raw_weights[f"{p}.bn2.weight"], dtype=blk.norm2.scale.dtype)
                    assigned += 1
                if f"{p}.bn2.bias" in raw_weights and hasattr(blk.norm2, "bias"):
                    blk.norm2.bias[...] = jnp.asarray(raw_weights[f"{p}.bn2.bias"], dtype=blk.norm2.bias.dtype)
                    assigned += 1
                # shortcut
                ds_w = f"{p}.downsample.0.weight"
                if ds_w in raw_weights and blk.shortcut is not None:
                    w = np.transpose(raw_weights[ds_w], (2, 3, 1, 0))
                    if blk.shortcut.layers[0].kernel.shape == w.shape:
                        blk.shortcut.layers[0].kernel[...] = jnp.asarray(w, dtype=blk.shortcut.layers[0].kernel.dtype)
                        assigned += 1
                if (
                    f"{p}.downsample.1.weight" in raw_weights
                    and blk.shortcut is not None
                    and hasattr(blk.shortcut.layers[1], "scale")
                ):
                    blk.shortcut.layers[1].scale[...] = jnp.asarray(
                        raw_weights[f"{p}.downsample.1.weight"], dtype=blk.shortcut.layers[1].scale.dtype
                    )
                    assigned += 1
                if (
                    f"{p}.downsample.1.bias" in raw_weights
                    and blk.shortcut is not None
                    and hasattr(blk.shortcut.layers[1], "bias")
                ):
                    blk.shortcut.layers[1].bias[...] = jnp.asarray(
                        raw_weights[f"{p}.downsample.1.bias"], dtype=blk.shortcut.layers[1].bias.dtype
                    )
                    assigned += 1

        print(f"Successfully loaded {assigned} pre-trained tensor parameter groups into ResNet-18.")
        return True
    except Exception as e:
        print(f"Warning: Exception while mapping pretrained ResNet-18 weights ({e}).")
        return False
