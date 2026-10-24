"""ResNet-18 / ResNet-50 backbones in Flax NNX (BatchNorm by default, GroupNorm optional)."""

import os
import urllib.request
from typing import Any

import jax.numpy as jnp
import numpy as np
from flax import nnx

from fedig.models.safetensors import read_safetensors

RESNET18_SAFETENSORS_URL = "https://huggingface.co/timm/resnet18.a1_in1k/resolve/main/model.safetensors"
# timm port of torchvision IMAGENET1K_V2 (``ResNet50_Weights.DEFAULT``), the weights of the Waterbirds embeddings.
RESNET50_SAFETENSORS_URL = "https://huggingface.co/timm/resnet50.tv2_in1k/resolve/main/model.safetensors"
# timm port of torchvision IMAGENET1K_V1 (the original weights, used by DomainBed and the Spawrious paper).
RESNET50_V1_SAFETENSORS_URL = "https://huggingface.co/timm/resnet50.tv_in1k/resolve/main/model.safetensors"
RESNET50_WEIGHTS = {
    "v2": (RESNET50_SAFETENSORS_URL, "resnet50_tv2.safetensors"),
    "v1": (RESNET50_V1_SAFETENSORS_URL, "resnet50_tv1.safetensors"),
}

# Inputs at or above this resolution use the ImageNet 7x7/s2 + maxpool stem; smaller ones keep full resolution.
LARGE_IMAGE_STEM_THRESHOLD = 128


def get_norm_layer(
    features: int,
    norm_type: str = "group_norm",
    dtype: jnp.dtype = jnp.float32,
    param_dtype: jnp.dtype = jnp.float32,
    rngs: nnx.Rngs | None = None,
) -> nnx.Module:
    """Create a normalization layer (BatchNorm, GroupNorm or LayerNorm)."""
    if norm_type == "batch_norm":
        # PyTorch momentum 0.1 == Flax momentum 0.9; running stats stay in param_dtype (float32).
        return nnx.BatchNorm(
            num_features=features,
            momentum=0.9,
            epsilon=1e-5,
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )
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
    if norm_type == "layer_norm":
        return nnx.LayerNorm(
            num_features=features,
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )
    raise ValueError(f"Unsupported norm_type: {norm_type}")


class BasicBlock(nnx.Module):
    """ResNet BasicBlock with two 3x3 convolutions and skip connection in Flax NNX."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        stride: int = 1,
        norm_type: str = "batch_norm",
        *,
        dtype: jnp.dtype = jnp.float32,
        param_dtype: jnp.dtype = jnp.float32,
        rngs: nnx.Rngs,
    ):
        conv_kw: dict[str, Any] = dict(use_bias=False, dtype=dtype, param_dtype=param_dtype, rngs=rngs)
        norm_kw: dict[str, Any] = dict(dtype=dtype, param_dtype=param_dtype, rngs=rngs)
        self.conv1 = nnx.Conv(in_features, out_features, (3, 3), strides=(stride, stride), padding=1, **conv_kw)
        self.norm1 = get_norm_layer(out_features, norm_type, **norm_kw)
        self.conv2 = nnx.Conv(out_features, out_features, (3, 3), strides=(1, 1), padding=1, **conv_kw)
        self.norm2 = get_norm_layer(out_features, norm_type, **norm_kw)

        if stride != 1 or in_features != out_features:
            self.shortcut = nnx.Sequential(
                nnx.Conv(in_features, out_features, (1, 1), strides=(stride, stride), **conv_kw),
                get_norm_layer(out_features, norm_type, **norm_kw),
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

    Stem selection (``stem_type="auto"``): the ImageNet 7x7/s2 conv + 3x3/s2 maxpool stem is used
    when loading pretrained weights or when ``image_size >= 128``; small inputs (28-96px) use a
    3x3/s1 stem without pooling so the spatial resolution is not collapsed.
    Outputs a 512-dimensional embedding after global average pooling. Input layout: (B, H, W, C).
    """

    def __init__(
        self,
        in_channels: int = 3,
        norm_type: str = "batch_norm",
        pretrained: bool = False,
        stem_type: str = "auto",
        image_size: int | None = None,
        remat: bool = False,
        *,
        dtype: jnp.dtype = jnp.float32,
        param_dtype: jnp.dtype = jnp.float32,
        rngs: nnx.Rngs,
    ):
        self.emb_dim = 512
        self.remat = remat
        if stem_type == "auto":
            large_input = image_size is not None and image_size >= LARGE_IMAGE_STEM_THRESHOLD
            stem_type = "7x7" if (pretrained or large_input) else "3x3"
        self.stem_type = stem_type

        conv_kw: dict[str, Any] = dict(use_bias=False, dtype=dtype, param_dtype=param_dtype, rngs=rngs)
        if self.stem_type == "7x7":
            self.conv1 = nnx.Conv(in_channels, 64, (7, 7), strides=(2, 2), padding=((3, 3), (3, 3)), **conv_kw)
        else:
            self.conv1 = nnx.Conv(in_channels, 64, (3, 3), strides=(1, 1), padding=1, **conv_kw)
        self.norm1 = get_norm_layer(64, norm_type, dtype=dtype, param_dtype=param_dtype, rngs=rngs)

        def stage(c_in: int, c_out: int, stride: int) -> nnx.Sequential:
            blk_kw: dict[str, Any] = dict(norm_type=norm_type, dtype=dtype, param_dtype=param_dtype, rngs=rngs)
            return nnx.Sequential(BasicBlock(c_in, c_out, stride, **blk_kw), BasicBlock(c_out, c_out, 1, **blk_kw))

        self.layer1 = stage(64, 64, 1)
        self.layer2 = stage(64, 128, 2)
        self.layer3 = stage(128, 256, 2)
        self.layer4 = stage(256, 512, 2)

        if pretrained:
            load_pretrained_resnet18_weights(self)

    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        x = nnx.relu(self.norm1(self.conv1(x)))
        if self.stem_type == "7x7":
            x = nnx.max_pool(x, window_shape=(3, 3), strides=(2, 2), padding=((1, 1), (1, 1)))

        def run_stage(layer: nnx.Module, inp: jnp.ndarray) -> jnp.ndarray:
            return layer(inp)

        stage_fn = nnx.remat(run_stage) if self.remat else run_stage
        for layer in (self.layer1, self.layer2, self.layer3, self.layer4):
            x = stage_fn(layer, x)
        return jnp.mean(x, axis=(1, 2))


class Bottleneck(nnx.Module):
    """torchvision ResNet v1.5 bottleneck (1x1 -> 3x3 with stride -> 1x1, expansion 4) in Flax NNX."""

    expansion = 4

    def __init__(
        self,
        in_features: int,
        width: int,
        stride: int = 1,
        norm_type: str = "batch_norm",
        *,
        dtype: jnp.dtype = jnp.float32,
        param_dtype: jnp.dtype = jnp.float32,
        rngs: nnx.Rngs,
    ):
        out_features = width * self.expansion
        conv_kw: dict[str, Any] = dict(use_bias=False, dtype=dtype, param_dtype=param_dtype, rngs=rngs)
        norm_kw: dict[str, Any] = dict(dtype=dtype, param_dtype=param_dtype, rngs=rngs)
        self.conv1 = nnx.Conv(in_features, width, (1, 1), **conv_kw)
        self.norm1 = get_norm_layer(width, norm_type, **norm_kw)
        self.conv2 = nnx.Conv(width, width, (3, 3), strides=(stride, stride), padding=1, **conv_kw)
        self.norm2 = get_norm_layer(width, norm_type, **norm_kw)
        self.conv3 = nnx.Conv(width, out_features, (1, 1), **conv_kw)
        self.norm3 = get_norm_layer(out_features, norm_type, **norm_kw)

        if stride != 1 or in_features != out_features:
            self.shortcut = nnx.Sequential(
                nnx.Conv(in_features, out_features, (1, 1), strides=(stride, stride), **conv_kw),
                get_norm_layer(out_features, norm_type, **norm_kw),
            )
        else:
            self.shortcut = None

    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        residual = self.shortcut(x) if self.shortcut is not None else x
        out = nnx.relu(self.norm1(self.conv1(x)))
        out = nnx.relu(self.norm2(self.conv2(out)))
        out = self.norm3(self.conv3(out))
        return nnx.relu(out + residual)


class ResNet50Backbone(nnx.Module):
    """ImageNet ResNet-50 feature extractor (7x7/s2 stem + maxpool, [3, 4, 6, 3] bottlenecks).

    Outputs the 2048-dimensional global-average-pooled embedding (torchvision ``fc = Identity``).
    Input layout: (B, H, W, C). Used to extract frozen embeddings (``scripts/extract_embeddings.py``) and, as
    ``model="resnet50"`` with a linear head, for end-to-end fine-tuning. ``weights`` picks the pretrained torchvision
    weights: ``v2`` (IMAGENET1K_V2, default) or ``v1`` (IMAGENET1K_V1, ``model="resnet50_v1"``).
    """

    def __init__(
        self,
        in_channels: int = 3,
        norm_type: str = "batch_norm",
        pretrained: bool = False,
        remat: bool = False,
        weights: str = "v2",
        *,
        dtype: jnp.dtype = jnp.float32,
        param_dtype: jnp.dtype = jnp.float32,
        rngs: nnx.Rngs,
    ):
        if weights not in RESNET50_WEIGHTS:
            raise ValueError(f"ResNet-50 weights must be one of {sorted(RESNET50_WEIGHTS)}, got {weights!r}")
        self.emb_dim = 2048
        self.remat = remat
        conv_kw: dict[str, Any] = dict(use_bias=False, dtype=dtype, param_dtype=param_dtype, rngs=rngs)
        self.conv1 = nnx.Conv(in_channels, 64, (7, 7), strides=(2, 2), padding=((3, 3), (3, 3)), **conv_kw)
        self.norm1 = get_norm_layer(64, norm_type, dtype=dtype, param_dtype=param_dtype, rngs=rngs)

        blk_kw: dict[str, Any] = dict(norm_type=norm_type, dtype=dtype, param_dtype=param_dtype, rngs=rngs)

        def stage(c_in: int, width: int, blocks: int, stride: int) -> nnx.Sequential:
            layers = [Bottleneck(c_in, width, stride, **blk_kw)]
            layers += [Bottleneck(width * Bottleneck.expansion, width, 1, **blk_kw) for _ in range(blocks - 1)]
            return nnx.Sequential(*layers)

        self.layer1 = stage(64, 64, 3, 1)
        self.layer2 = stage(256, 128, 4, 2)
        self.layer3 = stage(512, 256, 6, 2)
        self.layer4 = stage(1024, 512, 3, 2)

        if pretrained:
            load_pretrained_resnet50_weights(self, weights=weights)

    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        x = nnx.relu(self.norm1(self.conv1(x)))
        x = nnx.max_pool(x, window_shape=(3, 3), strides=(2, 2), padding=((1, 1), (1, 1)))

        def run_stage(layer: nnx.Module, inp: jnp.ndarray) -> jnp.ndarray:
            return layer(inp)

        stage_fn = nnx.remat(run_stage) if self.remat else run_stage
        for layer in (self.layer1, self.layer2, self.layer3, self.layer4):
            x = stage_fn(layer, x)
        return jnp.mean(x, axis=(1, 2))


def _download_weights(url: str, filename: str, cache_dir: str | None) -> str | None:
    resolved_dir = cache_dir or os.environ.get("FEDIG_MODELS_DIR") or os.path.expanduser("~/.cache/fedig/models")
    os.makedirs(resolved_dir, exist_ok=True)
    weights_path = os.path.join(resolved_dir, filename)
    if os.path.isfile(weights_path):
        return weights_path
    print(f"Downloading pretrained weights from {url} ...")
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "fedig/1.0"})
        with urllib.request.urlopen(req, timeout=15) as response, open(weights_path, "wb") as out_f:
            out_f.write(response.read())
        return weights_path
    except Exception as e:
        print(f"Warning: Failed to download pretrained weights ({e}). Initializing from scratch.")
        if os.path.exists(weights_path):
            os.remove(weights_path)
        return None


def assign_torchvision_resnet_weights(backbone: nnx.Module, raw: dict[str, np.ndarray]) -> int:
    """Copy torchvision-named ResNet tensors (conv kernels, BN affine and running stats) into an NNX backbone.

    Works for :class:`ResNet18Backbone` (BasicBlock) and :class:`ResNet50Backbone` (Bottleneck): block convolutions
    ``conv1..3`` / ``norm1..3`` map to ``layerX.Y.conv1..3`` / ``bn1..3``. Returns the number of tensors assigned.
    """
    assigned = 0

    def set_var(var: nnx.Variable, key: str, transpose: tuple[int, ...] | None = None) -> None:
        nonlocal assigned
        if key not in raw:
            return
        w = np.asarray(raw[key], dtype=np.float32)
        if transpose is not None:
            w = np.transpose(w, transpose)
        if var.shape != w.shape:
            raise ValueError(f"Shape mismatch for {key}: expected {var.shape}, got {w.shape}")
        var[...] = jnp.asarray(w, dtype=var.dtype)
        assigned += 1

    def load_conv(conv: nnx.Conv, key: str) -> None:
        # PyTorch (out, in, H, W) -> Flax (H, W, in, out)
        set_var(conv.kernel, f"{key}.weight", (2, 3, 1, 0))

    def load_norm(norm: nnx.Module, key: str) -> None:
        if hasattr(norm, "scale"):
            set_var(norm.scale, f"{key}.weight")
            set_var(norm.bias, f"{key}.bias")
        if isinstance(norm, nnx.BatchNorm):
            set_var(norm.mean, f"{key}.running_mean")
            set_var(norm.var, f"{key}.running_var")

    load_conv(backbone.conv1, "conv1")
    load_norm(backbone.norm1, "bn1")
    for s_idx, layer in enumerate((backbone.layer1, backbone.layer2, backbone.layer3, backbone.layer4), start=1):
        for b_idx, blk in enumerate(layer.layers):
            p = f"layer{s_idx}.{b_idx}"
            for i in (1, 2, 3):
                if hasattr(blk, f"conv{i}"):
                    load_conv(getattr(blk, f"conv{i}"), f"{p}.conv{i}")
                    load_norm(getattr(blk, f"norm{i}"), f"{p}.bn{i}")
            if blk.shortcut is not None:
                load_conv(blk.shortcut.layers[0], f"{p}.downsample.0")
                load_norm(blk.shortcut.layers[1], f"{p}.downsample.1")
    return assigned


def _load_pretrained(backbone: nnx.Module, url: str, filename: str, name: str, cache_dir: str | None) -> bool:
    weights_path = _download_weights(url, filename, cache_dir)
    if weights_path is None:
        return False
    try:
        raw = read_safetensors(weights_path)
    except Exception as e:
        print(f"Warning: Failed to read safetensors file ({e}). Initializing from scratch.")
        return False
    print(f"Loaded {assign_torchvision_resnet_weights(backbone, raw)} pretrained {name} tensors.")
    return True


def load_pretrained_resnet18_weights(backbone: ResNet18Backbone, cache_dir: str | None = None) -> bool:
    """Load timm/torchvision ImageNet ResNet-18 weights (conv kernels + BN affine and running stats)."""
    return _load_pretrained(backbone, RESNET18_SAFETENSORS_URL, "resnet18.safetensors", "ResNet-18", cache_dir)


def load_pretrained_resnet50_weights(
    backbone: ResNet50Backbone, cache_dir: str | None = None, weights: str = "v2"
) -> bool:
    """Load torchvision IMAGENET1K_V2 (``timm/resnet50.tv2_in1k``) or V1 (``timm/resnet50.tv_in1k``) weights."""
    url, filename = RESNET50_WEIGHTS[weights]
    return _load_pretrained(backbone, url, filename, f"ResNet-50 ({weights})", cache_dir)
