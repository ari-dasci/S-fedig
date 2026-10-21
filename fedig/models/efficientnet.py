"""EfficientNet-B0 Backbone in Flax NNX with GroupNorm for Domain Generalization."""

import json
import os
import urllib.request

import jax.numpy as jnp
import numpy as np
from flax import nnx

from fedig.models.resnet import get_norm_layer

EFFICIENTNET_B0_SAFETENSORS_URL = "https://huggingface.co/timm/efficientnet_b0.ra_in1k/resolve/main/model.safetensors"


class SqueezeExcitation(nnx.Module):
    """Squeeze-and-Excitation block in Flax NNX."""

    def __init__(
        self,
        in_channels: int,
        squeeze_channels: int,
        *,
        dtype: jnp.dtype = jnp.float32,
        param_dtype: jnp.dtype = jnp.float32,
        rngs: nnx.Rngs,
    ):
        self.reduce = nnx.Conv(
            in_channels,
            squeeze_channels,
            kernel_size=(1, 1),
            use_bias=True,
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )
        self.expand = nnx.Conv(
            squeeze_channels,
            in_channels,
            kernel_size=(1, 1),
            use_bias=True,
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )

    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        s = jnp.mean(x, axis=(1, 2), keepdims=True)
        s = nnx.silu(self.reduce(s))
        s = nnx.sigmoid(self.expand(s))
        return x * s


class MBConvBlock(nnx.Module):
    """Mobile Inverted Bottleneck Convolution Block (MBConv) in Flax NNX."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        expand_ratio: int = 1,
        se_ratio: float = 0.25,
        norm_type: str = "group_norm",
        *,
        dtype: jnp.dtype = jnp.float32,
        param_dtype: jnp.dtype = jnp.float32,
        rngs: nnx.Rngs,
    ):
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.stride = stride
        self.has_residual = stride == 1 and in_channels == out_channels
        expanded_dim = in_channels * expand_ratio

        # 1. Pointwise expansion
        if expand_ratio != 1:
            self.expand_conv = nnx.Conv(
                in_channels,
                expanded_dim,
                kernel_size=(1, 1),
                strides=(1, 1),
                padding=0,
                use_bias=False,
                dtype=dtype,
                param_dtype=param_dtype,
                rngs=rngs,
            )
            self.expand_norm = get_norm_layer(expanded_dim, norm_type, dtype=dtype, param_dtype=param_dtype, rngs=rngs)
        else:
            self.expand_conv = None
            self.expand_norm = None

        # 2. Depthwise convolution
        pad = kernel_size // 2
        self.dw_conv = nnx.Conv(
            expanded_dim,
            expanded_dim,
            kernel_size=(kernel_size, kernel_size),
            strides=(stride, stride),
            padding=pad,
            feature_group_count=expanded_dim,
            use_bias=False,
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )
        self.dw_norm = get_norm_layer(expanded_dim, norm_type, dtype=dtype, param_dtype=param_dtype, rngs=rngs)

        # 3. Squeeze-and-Excitation
        if se_ratio > 0:
            se_dim = max(1, int(in_channels * se_ratio))
            self.se = SqueezeExcitation(expanded_dim, se_dim, dtype=dtype, param_dtype=param_dtype, rngs=rngs)
        else:
            self.se = None

        # 4. Pointwise linear projection
        self.project_conv = nnx.Conv(
            expanded_dim,
            out_channels,
            kernel_size=(1, 1),
            strides=(1, 1),
            padding=0,
            use_bias=False,
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )
        self.project_norm = get_norm_layer(out_channels, norm_type, dtype=dtype, param_dtype=param_dtype, rngs=rngs)

    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        res = x
        if self.expand_conv is not None and self.expand_norm is not None:
            x = nnx.silu(self.expand_norm(self.expand_conv(x)))
        x = nnx.silu(self.dw_norm(self.dw_conv(x)))
        if self.se is not None:
            x = self.se(x)
        x = self.project_norm(self.project_conv(x))
        if self.has_residual:
            x = x + res
        return x


class EfficientNetB0Backbone(nnx.Module):
    """EfficientNet-B0 feature extractor in Flax NNX.

    Uses GroupNorm for domain generalization stability and pure functional execution.
    Outputs a 1280-dimensional embedding after global average pooling.
    Input layout: (B, H, W, C).
    """

    def __init__(
        self,
        in_channels: int = 3,
        norm_type: str = "group_norm",
        pretrained: bool = False,
        *,
        dtype: jnp.dtype = jnp.float32,
        param_dtype: jnp.dtype = jnp.float32,
        rngs: nnx.Rngs,
    ):
        self.emb_dim = 1280

        # Stem: Conv 3x3, stride 2, out 32
        self.stem_conv = nnx.Conv(
            in_channels,
            32,
            kernel_size=(3, 3),
            strides=(2, 2),
            padding=1,
            use_bias=False,
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )
        self.stem_norm = get_norm_layer(32, norm_type, dtype=dtype, param_dtype=param_dtype, rngs=rngs)

        # Stage specifications for EfficientNet-B0:
        # (kernel, stride, in_c, out_c, num_layers, expand_ratio)
        stage_configs = [
            (3, 1, 32, 16, 1, 1),
            (3, 2, 16, 24, 2, 6),
            (5, 2, 24, 40, 2, 6),
            (3, 2, 40, 80, 3, 6),
            (5, 1, 80, 112, 3, 6),
            (5, 2, 112, 192, 4, 6),
            (3, 1, 192, 320, 1, 6),
        ]

        blocks = []
        for k, s, c_in, c_out, n_layers, exp_r in stage_configs:
            for l_idx in range(n_layers):
                stride = s if l_idx == 0 else 1
                curr_in = c_in if l_idx == 0 else c_out
                blocks.append(
                    MBConvBlock(
                        curr_in,
                        c_out,
                        kernel_size=k,
                        stride=stride,
                        expand_ratio=exp_r,
                        se_ratio=0.25,
                        norm_type=norm_type,
                        dtype=dtype,
                        param_dtype=param_dtype,
                        rngs=rngs,
                    )
                )
        self.blocks = nnx.Sequential(*blocks)

        # Head conv: 1x1 conv 320 -> 1280
        self.head_conv = nnx.Conv(
            320,
            1280,
            kernel_size=(1, 1),
            strides=(1, 1),
            padding=0,
            use_bias=False,
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )
        self.head_norm = get_norm_layer(1280, norm_type, dtype=dtype, param_dtype=param_dtype, rngs=rngs)

        if pretrained:
            load_pretrained_efficientnet_weights(self)

    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        # Input: (B, H, W, C)
        x = nnx.silu(self.stem_norm(self.stem_conv(x)))
        x = self.blocks(x)
        x = nnx.silu(self.head_norm(self.head_conv(x)))
        # Global Average Pooling -> (B, 1280)
        emb = jnp.mean(x, axis=(1, 2))
        return emb


def _read_safetensors(file_path: str) -> dict[str, np.ndarray]:
    """Parse a .safetensors file into numpy arrays with zero external dependencies."""
    safetensors_dt = {
        "F32": np.float32,
        "F16": np.float16,
        "BF16": np.uint16,
        "F64": np.float64,
        "I64": np.int64,
        "I32": np.int32,
        "I16": np.int16,
        "I8": np.int8,
        "U8": np.uint8,
        "BOOL": np.bool_,
    }
    with open(file_path, "rb") as f:
        header_len = int.from_bytes(f.read(8), byteorder="little")
        header_json = f.read(header_len).decode("utf-8")
        header = json.loads(header_json)
        base_offset = 8 + header_len
        tensors = {}
        for k, v in header.items():
            if k == "__metadata__":
                continue
            start, end = v["data_offsets"]
            f.seek(base_offset + start)
            raw = f.read(end - start)
            dtype_str = v.get("dtype", "F32")
            dt = safetensors_dt.get(dtype_str, np.float32)
            shape = tuple(v.get("shape", ()))
            arr = np.frombuffer(raw, dtype=dt).reshape(shape)
            tensors[k] = arr
        return tensors


def load_pretrained_efficientnet_weights(
    backbone: EfficientNetB0Backbone,
    cache_dir: str | None = None,
) -> bool:
    """Download and load ImageNet pre-trained weights into EfficientNetB0Backbone.

    Args:
        backbone: EfficientNetB0Backbone instance.
        cache_dir: Directory to cache weights (default: FEDIG_MODELS_DIR or ~/.cache/fedig/models).

    Returns:
        True if weights were loaded successfully, False on fallback.
    """
    resolved_dir = cache_dir or os.environ.get("FEDIG_MODELS_DIR") or os.path.expanduser("~/.cache/fedig/models")
    os.makedirs(resolved_dir, exist_ok=True)
    weights_path = os.path.join(resolved_dir, "efficientnet_b0.safetensors")

    if not os.path.isfile(weights_path):
        print(f"Downloading EfficientNet-B0 pretrained weights from {EFFICIENTNET_B0_SAFETENSORS_URL} ...")
        try:
            req = urllib.request.Request(
                EFFICIENTNET_B0_SAFETENSORS_URL,
                headers={"User-Agent": "fedig/1.0"},
            )
            with urllib.request.urlopen(req, timeout=15) as response, open(weights_path, "wb") as out_f:
                out_f.write(response.read())
            print(f"Saved pretrained weights to {weights_path}")
        except Exception as e:
            print(f"Warning: Failed to download pretrained EfficientNet-B0 weights ({e}). Initializing from scratch.")
            if os.path.exists(weights_path):
                try:
                    os.remove(weights_path)
                except OSError:
                    pass
            return False

    try:
        raw_weights = _read_safetensors(weights_path)
    except Exception as e:
        print(f"Warning: Failed to read safetensors file ({e}). Initializing from scratch.")
        return False

    # Map PyTorch Conv/Norm layout into Flax NNX
    # PyTorch Conv: (out_c, in_c, H, W) -> Flax NNX Conv: (H, W, in_c, out_c) transpose (2, 3, 1, 0)
    # PyTorch Depthwise: (channels, 1, H, W) -> Flax NNX Depthwise: (H, W, 1, channels) transpose (2, 3, 1, 0)
    # PyTorch Norm weight/bias -> Flax GroupNorm scale/bias
    assigned = 0
    try:
        # Stem
        if "conv_stem.weight" in raw_weights:
            w = np.transpose(raw_weights["conv_stem.weight"], (2, 3, 1, 0))
            if hasattr(backbone.stem_conv, "kernel") and backbone.stem_conv.kernel.shape == w.shape:
                backbone.stem_conv.kernel[...] = jnp.asarray(w, dtype=backbone.stem_conv.kernel.dtype)
                assigned += 1
        if "bn1.weight" in raw_weights and hasattr(backbone.stem_norm, "scale"):
            backbone.stem_norm.scale[...] = jnp.asarray(raw_weights["bn1.weight"], dtype=backbone.stem_norm.scale.dtype)
            assigned += 1
        if "bn1.bias" in raw_weights and hasattr(backbone.stem_norm, "bias"):
            backbone.stem_norm.bias[...] = jnp.asarray(raw_weights["bn1.bias"], dtype=backbone.stem_norm.bias.dtype)
            assigned += 1

        # MBConv blocks
        # timm block naming: blocks.<stage>.<sub_block>
        timm_blocks: list[str] = []
        for i in range(7):
            j = 0
            while f"blocks.{i}.{j}.conv_dw.weight" in raw_weights:
                timm_blocks.append(f"blocks.{i}.{j}")
                j += 1

        for idx, prefix in enumerate(timm_blocks):
            if idx >= len(backbone.blocks.layers):
                break
            blk = backbone.blocks.layers[idx]

            # Determine BN prefixes based on whether expansion exists
            if blk.expand_conv is not None:
                exp_bn_prefix = f"{prefix}.bn1"
                dw_bn_prefix = f"{prefix}.bn2"
                proj_bn_prefix = f"{prefix}.bn3"
            else:
                exp_bn_prefix = None
                dw_bn_prefix = f"{prefix}.bn1"
                proj_bn_prefix = f"{prefix}.bn2"

            # Expansion
            exp_w_key = f"{prefix}.conv_exp.weight"
            if exp_w_key in raw_weights and blk.expand_conv is not None:
                w = np.transpose(raw_weights[exp_w_key], (2, 3, 1, 0))
                if blk.expand_conv.kernel.shape == w.shape:
                    blk.expand_conv.kernel[...] = jnp.asarray(w, dtype=blk.expand_conv.kernel.dtype)
                    assigned += 1
            if (
                exp_bn_prefix is not None
                and f"{exp_bn_prefix}.weight" in raw_weights
                and blk.expand_norm is not None
                and hasattr(blk.expand_norm, "scale")
            ):
                blk.expand_norm.scale[...] = jnp.asarray(
                    raw_weights[f"{exp_bn_prefix}.weight"], dtype=blk.expand_norm.scale.dtype
                )
                assigned += 1
            if (
                exp_bn_prefix is not None
                and f"{exp_bn_prefix}.bias" in raw_weights
                and blk.expand_norm is not None
                and hasattr(blk.expand_norm, "bias")
            ):
                blk.expand_norm.bias[...] = jnp.asarray(
                    raw_weights[f"{exp_bn_prefix}.bias"], dtype=blk.expand_norm.bias.dtype
                )
                assigned += 1

            # Depthwise
            dw_w_key = f"{prefix}.conv_dw.weight"
            if dw_w_key in raw_weights:
                w = np.transpose(raw_weights[dw_w_key], (2, 3, 1, 0))
                if blk.dw_conv.kernel.shape == w.shape:
                    blk.dw_conv.kernel[...] = jnp.asarray(w, dtype=blk.dw_conv.kernel.dtype)
                    assigned += 1
            dw_bn_w = f"{dw_bn_prefix}.weight"
            if dw_bn_w in raw_weights and hasattr(blk.dw_norm, "scale"):
                blk.dw_norm.scale[...] = jnp.asarray(raw_weights[dw_bn_w], dtype=blk.dw_norm.scale.dtype)
                assigned += 1
            dw_bn_b = f"{dw_bn_prefix}.bias"
            if dw_bn_b in raw_weights and hasattr(blk.dw_norm, "bias"):
                blk.dw_norm.bias[...] = jnp.asarray(raw_weights[dw_bn_b], dtype=blk.dw_norm.bias.dtype)
                assigned += 1

            # Squeeze-and-Excitation
            se_r_w = f"{prefix}.se.conv_reduce.weight"
            if se_r_w in raw_weights and blk.se is not None:
                w = np.transpose(raw_weights[se_r_w], (2, 3, 1, 0))
                if blk.se.reduce.kernel.shape == w.shape:
                    blk.se.reduce.kernel[...] = jnp.asarray(w, dtype=blk.se.reduce.kernel.dtype)
                    assigned += 1
            se_r_b = f"{prefix}.se.conv_reduce.bias"
            if se_r_b in raw_weights and blk.se is not None:
                blk.se.reduce.bias[...] = jnp.asarray(raw_weights[se_r_b], dtype=blk.se.reduce.bias.dtype)
                assigned += 1
            se_e_w = f"{prefix}.se.conv_expand.weight"
            if se_e_w in raw_weights and blk.se is not None:
                w = np.transpose(raw_weights[se_e_w], (2, 3, 1, 0))
                if blk.se.expand.kernel.shape == w.shape:
                    blk.se.expand.kernel[...] = jnp.asarray(w, dtype=blk.se.expand.kernel.dtype)
                    assigned += 1
            se_e_b = f"{prefix}.se.conv_expand.bias"
            if se_e_b in raw_weights and blk.se is not None:
                blk.se.expand.bias[...] = jnp.asarray(raw_weights[se_e_b], dtype=blk.se.expand.bias.dtype)
                assigned += 1

            # Projection
            proj_w_key = f"{prefix}.conv_pw.weight"
            if proj_w_key in raw_weights:
                w = np.transpose(raw_weights[proj_w_key], (2, 3, 1, 0))
                if blk.project_conv.kernel.shape == w.shape:
                    blk.project_conv.kernel[...] = jnp.asarray(w, dtype=blk.project_conv.kernel.dtype)
                    assigned += 1
            proj_bn_w = f"{proj_bn_prefix}.weight"
            if proj_bn_w in raw_weights and hasattr(blk.project_norm, "scale"):
                blk.project_norm.scale[...] = jnp.asarray(raw_weights[proj_bn_w], dtype=blk.project_norm.scale.dtype)
                assigned += 1
            proj_bn_b = f"{proj_bn_prefix}.bias"
            if proj_bn_b in raw_weights and hasattr(blk.project_norm, "bias"):
                blk.project_norm.bias[...] = jnp.asarray(raw_weights[proj_bn_b], dtype=blk.project_norm.bias.dtype)
                assigned += 1

        # Head
        if "conv_head.weight" in raw_weights:
            w = np.transpose(raw_weights["conv_head.weight"], (2, 3, 1, 0))
            if backbone.head_conv.kernel.shape == w.shape:
                backbone.head_conv.kernel[...] = jnp.asarray(w, dtype=backbone.head_conv.kernel.dtype)
                assigned += 1
        if "bn2.weight" in raw_weights and hasattr(backbone.head_norm, "scale"):
            backbone.head_norm.scale[...] = jnp.asarray(raw_weights["bn2.weight"], dtype=backbone.head_norm.scale.dtype)
            assigned += 1
        if "bn2.bias" in raw_weights and hasattr(backbone.head_norm, "bias"):
            backbone.head_norm.bias[...] = jnp.asarray(raw_weights["bn2.bias"], dtype=backbone.head_norm.bias.dtype)
            assigned += 1

        print(f"Successfully loaded {assigned} pre-trained tensor parameter groups into EfficientNet-B0.")
        return True
    except Exception as e:
        print(f"Warning: Exception while mapping pretrained weights ({e}).")
        return False


__all__ = [
    "EfficientNetB0Backbone",
    "MBConvBlock",
    "SqueezeExcitation",
    "load_pretrained_efficientnet_weights",
]
