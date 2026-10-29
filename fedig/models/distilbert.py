"""DistilBERT text encoder in Flax NNX (frozen [CLS] embeddings, as Salaudeen et al. use for CivilComments).

Mirrors Hugging Face ``DistilBertModel`` (``distilbert-base-uncased``) in eval mode: word + learned position
embeddings, then 6 post-LayerNorm transformer blocks; the output is the last hidden state of the [CLS] token.
Weights come from the HF ``model.safetensors`` (parity with transformers is checked in ``tests/test_distilbert.py``).
"""

import math
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx

from fedig.models.resnet import _download_weights
from fedig.models.safetensors import read_safetensors

DISTILBERT_REPO = "distilbert/distilbert-base-uncased"
DISTILBERT_SAFETENSORS_URL = f"https://huggingface.co/{DISTILBERT_REPO}/resolve/main/model.safetensors"
LAYER_NORM_EPS = 1e-12


class TransformerBlock(nnx.Module):
    def __init__(self, dim: int, n_heads: int, hidden_dim: int, *, dtype: Any, param_dtype: Any, rngs: nnx.Rngs):
        self.n_heads = n_heads
        lin: dict[str, Any] = dict(dtype=dtype, param_dtype=param_dtype, rngs=rngs)
        norm: dict[str, Any] = dict(epsilon=LAYER_NORM_EPS, dtype=dtype, param_dtype=param_dtype, rngs=rngs)
        self.q_lin = nnx.Linear(dim, dim, **lin)
        self.k_lin = nnx.Linear(dim, dim, **lin)
        self.v_lin = nnx.Linear(dim, dim, **lin)
        self.out_lin = nnx.Linear(dim, dim, **lin)
        self.sa_layer_norm = nnx.LayerNorm(dim, **norm)
        self.lin1 = nnx.Linear(dim, hidden_dim, **lin)
        self.lin2 = nnx.Linear(hidden_dim, dim, **lin)
        self.output_layer_norm = nnx.LayerNorm(dim, **norm)

    def __call__(self, x: jnp.ndarray, mask: jnp.ndarray) -> jnp.ndarray:
        b, t, d = x.shape
        heads = lambda h: h.reshape(b, t, self.n_heads, d // self.n_heads)  # noqa: E731
        q = heads(self.q_lin(x)) / math.sqrt(d // self.n_heads)
        scores = jnp.einsum("bqhd,bkhd->bhqk", q, heads(self.k_lin(x)))
        # Padding keys get the most negative value, as transformers does (masked_fill with finfo.min).
        scores = jnp.where(mask[:, None, None, :], scores, jnp.finfo(scores.dtype).min)
        attn = jax.nn.softmax(scores, axis=-1)
        context = jnp.einsum("bhqk,bkhd->bqhd", attn, heads(self.v_lin(x))).reshape(b, t, d)
        x = self.sa_layer_norm(self.out_lin(context) + x)
        return self.output_layer_norm(self.lin2(jax.nn.gelu(self.lin1(x), approximate=False)) + x)


class DistilBertEncoder(nnx.Module):
    """``(input_ids, attention_mask)`` of shape (B, T) -> (B, dim) [CLS] embeddings (eval mode, no dropout)."""

    def __init__(
        self,
        vocab_size: int = 30522,
        max_positions: int = 512,
        dim: int = 768,
        n_layers: int = 6,
        n_heads: int = 12,
        hidden_dim: int = 3072,
        *,
        dtype: Any = jnp.float32,
        param_dtype: Any = jnp.float32,
        rngs: nnx.Rngs,
    ):
        self.emb_dim = dim
        self.word_embeddings = nnx.Embed(vocab_size, dim, dtype=dtype, param_dtype=param_dtype, rngs=rngs)
        self.position_embeddings = nnx.Embed(max_positions, dim, dtype=dtype, param_dtype=param_dtype, rngs=rngs)
        self.embed_layer_norm = nnx.LayerNorm(
            dim, epsilon=LAYER_NORM_EPS, dtype=dtype, param_dtype=param_dtype, rngs=rngs
        )
        self.layers = nnx.List(
            [
                TransformerBlock(dim, n_heads, hidden_dim, dtype=dtype, param_dtype=param_dtype, rngs=rngs)
                for _ in range(n_layers)
            ]
        )

    def __call__(self, input_ids: jnp.ndarray, attention_mask: jnp.ndarray) -> jnp.ndarray:
        positions = jnp.arange(input_ids.shape[1])[None, :]
        x = self.embed_layer_norm(self.word_embeddings(input_ids) + self.position_embeddings(positions))
        mask = attention_mask.astype(bool)
        for layer in self.layers:
            x = layer(x, mask)
        return x[:, 0]


def assign_hf_distilbert_weights(model: DistilBertEncoder, raw: dict[str, np.ndarray]) -> int:
    """Copy Hugging Face ``DistilBertModel`` tensors (``distilbert.`` prefix optional) into the encoder.

    Linear weights are transposed (torch stores (out, in)). Returns the number of tensors assigned; the masked-LM head
    (``vocab_*``) of the pretrained checkpoint is ignored.
    """
    raw = {k.removeprefix("distilbert."): v for k, v in raw.items()}
    assigned = 0

    def put(var: nnx.Variable, key: str, transpose: bool = False) -> None:
        nonlocal assigned
        value = np.asarray(raw[key], np.float32)
        value = value.T if transpose else value
        if value.shape != var.shape:
            raise ValueError(f"{key}: checkpoint shape {value.shape} != model shape {var.shape}")
        var[...] = jnp.asarray(value, var.dtype)
        assigned += 1

    def linear(mod: nnx.Linear, key: str) -> None:
        put(mod.kernel, f"{key}.weight", transpose=True)
        put(mod.bias, f"{key}.bias")

    def layer_norm(mod: nnx.LayerNorm, key: str) -> None:
        put(mod.scale, f"{key}.weight")
        put(mod.bias, f"{key}.bias")

    put(model.word_embeddings.embedding, "embeddings.word_embeddings.weight")
    put(model.position_embeddings.embedding, "embeddings.position_embeddings.weight")
    layer_norm(model.embed_layer_norm, "embeddings.LayerNorm")
    for i, layer in enumerate(model.layers):
        p = f"transformer.layer.{i}"
        for name in ("q_lin", "k_lin", "v_lin", "out_lin"):
            linear(getattr(layer, name), f"{p}.attention.{name}")
        linear(layer.lin1, f"{p}.ffn.lin1")
        linear(layer.lin2, f"{p}.ffn.lin2")
        layer_norm(layer.sa_layer_norm, f"{p}.sa_layer_norm")
        layer_norm(layer.output_layer_norm, f"{p}.output_layer_norm")
    return assigned


def load_pretrained_distilbert_weights(model: DistilBertEncoder, cache_dir: str | None = None) -> None:
    """Load ``distilbert-base-uncased`` from the Hugging Face Hub (raises if the download fails: no silent fallback)."""
    path = _download_weights(DISTILBERT_SAFETENSORS_URL, "distilbert-base-uncased.safetensors", cache_dir)
    if path is None:
        raise RuntimeError(f"Could not download {DISTILBERT_SAFETENSORS_URL}")
    print(f"Loaded {assign_hf_distilbert_weights(model, read_safetensors(path))} pretrained DistilBERT tensors.")


def load_distilbert_tokenizer(max_length: int = 512) -> Any:
    """``distilbert-base-uncased`` WordPiece tokenizer (``tokenizers`` package, ``uv run --extra text``).

    Truncates to ``max_length`` tokens including [CLS] / [SEP] and pads nothing (padding is done per length bucket).
    """
    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(hf_hub_download(DISTILBERT_REPO, "tokenizer.json"))
    tok.enable_truncation(max_length)
    tok.no_padding()
    return tok


__all__ = [
    "DISTILBERT_REPO",
    "DistilBertEncoder",
    "assign_hf_distilbert_weights",
    "load_distilbert_tokenizer",
    "load_pretrained_distilbert_weights",
]
