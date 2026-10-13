"""ResNet-18 Backbone in Flax NNX with GroupNorm for Domain Generalization."""

import jax.numpy as jnp
from flax import nnx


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
        *,
        dtype: jnp.dtype = jnp.float32,
        param_dtype: jnp.dtype = jnp.float32,
        rngs: nnx.Rngs,
    ):
        self.emb_dim = 512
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

    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        # Input format: (B, H, W, C)
        x = nnx.relu(self.norm1(self.conv1(x)))
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        # Global Average Pooling -> (B, 512)
        emb = jnp.mean(x, axis=(1, 2))
        return emb
