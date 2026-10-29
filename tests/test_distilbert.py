"""The JAX DistilBERT encoder: padding-invariant [CLS], HF weight mapping, parity with transformers when installed."""

import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx

from fedig.models.distilbert import DistilBertEncoder, assign_hf_distilbert_weights

TINY = dict(vocab_size=50, max_positions=32, dim=16, n_layers=2, n_heads=4, hidden_dim=24)


def _inputs(width: int):
    ids = np.zeros((2, width), np.int32)
    mask = np.zeros_like(ids)
    for i, n in enumerate((5, 9)):
        ids[i, :n] = np.random.default_rng(i).integers(1, TINY["vocab_size"], n)
        mask[i, :n] = 1
    return jnp.asarray(ids), jnp.asarray(mask)


def _hf_state(model: DistilBertEncoder) -> dict[str, np.ndarray]:
    """The encoder's parameters under Hugging Face names (torch Linear layout)."""
    raw = {
        "distilbert.embeddings.word_embeddings.weight": model.word_embeddings.embedding[...],
        "distilbert.embeddings.position_embeddings.weight": model.position_embeddings.embedding[...],
        "distilbert.embeddings.LayerNorm.weight": model.embed_layer_norm.scale[...],
        "distilbert.embeddings.LayerNorm.bias": model.embed_layer_norm.bias[...],
    }
    for i, layer in enumerate(model.layers):
        p = f"distilbert.transformer.layer.{i}"
        lins = {f"attention.{n}": getattr(layer, n) for n in ("q_lin", "k_lin", "v_lin", "out_lin")}
        lins.update({"ffn.lin1": layer.lin1, "ffn.lin2": layer.lin2})
        for name, lin in lins.items():
            raw[f"{p}.{name}.weight"] = np.asarray(lin.kernel[...]).T
            raw[f"{p}.{name}.bias"] = lin.bias[...]
        for name in ("sa_layer_norm", "output_layer_norm"):
            raw[f"{p}.{name}.weight"] = getattr(layer, name).scale[...]
            raw[f"{p}.{name}.bias"] = getattr(layer, name).bias[...]
    return {k: np.asarray(v) for k, v in raw.items()}


def test_cls_ignores_padding_length():
    model = DistilBertEncoder(**TINY, rngs=nnx.Rngs(0))
    short, long = model(*_inputs(12)), model(*_inputs(32))
    assert short.shape == (2, TINY["dim"])
    np.testing.assert_allclose(np.asarray(short), np.asarray(long), atol=1e-5)


def test_hf_weight_mapping_round_trip():
    src, dst = DistilBertEncoder(**TINY, rngs=nnx.Rngs(0)), DistilBertEncoder(**TINY, rngs=nnx.Rngs(1))
    raw = _hf_state(src)
    raw["vocab_projector.bias"] = np.zeros(TINY["vocab_size"])  # masked-LM head of the checkpoint: ignored
    assert assign_hf_distilbert_weights(dst, raw) == len(raw) - 1
    np.testing.assert_allclose(np.asarray(dst(*_inputs(12))), np.asarray(src(*_inputs(12))), atol=1e-6)


def test_matches_transformers():
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")

    cfg = transformers.DistilBertConfig(
        vocab_size=TINY["vocab_size"],
        max_position_embeddings=TINY["max_positions"],
        dim=TINY["dim"],
        n_layers=TINY["n_layers"],
        n_heads=TINY["n_heads"],
        hidden_dim=TINY["hidden_dim"],
    )
    torch.manual_seed(0)
    ref = transformers.DistilBertModel(cfg).eval()
    model = DistilBertEncoder(**TINY, rngs=nnx.Rngs(0))
    assign_hf_distilbert_weights(model, {k: v.numpy() for k, v in ref.state_dict().items()})
    ids, mask = _inputs(12)
    with torch.no_grad():
        want = ref(torch.tensor(np.asarray(ids)), attention_mask=torch.tensor(np.asarray(mask))).last_hidden_state
    np.testing.assert_allclose(np.asarray(model(ids, mask)), want[:, 0].numpy(), atol=1e-5)
