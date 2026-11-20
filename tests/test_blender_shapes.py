"""Blender shapes: loader splits from a packed npz, and the renderer's latent sampling (no Blender needed)."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from fedig.config import ExperimentConfig
from fedig.data import get_federated_data
from fedig.data.blender_shapes import BLENDER_SHAPES_FILE, blender_shapes_test_envs, load_blender_shapes

ENVS = ["train_a", "train_b", "test_flip", "test_neutral", "test_shift"]
N = 50  # images per environment


def _render_module():
    path = Path(__file__).resolve().parent.parent / "scripts" / "render_blender_shapes.py"
    spec = importlib.util.spec_from_file_location("render_blender_shapes", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def data_dir(tmp_path):
    rng = np.random.default_rng(0)
    env = np.repeat(np.arange(len(ENVS)), N).astype(np.int32)
    # Encode (env, index) in the pixels so tests can tell records apart.
    x = np.zeros((len(env), 8, 8, 3), np.uint8)
    x[:, 0, 0, 0] = env
    x[:, 0, 0, 1] = np.tile(np.arange(N), len(ENVS))
    np.savez(
        tmp_path / BLENDER_SHAPES_FILE,
        x=x,
        y=rng.integers(0, 2, len(env)).astype(np.int32),
        s=rng.integers(0, 2, len(env)).astype(np.int32),
        occluded=np.zeros(len(env), np.int8),
        env=env,
        env_names=np.asarray(ENVS),
        rho=np.asarray([0.9, 0.8, 0.1, 0.5, 0.9], np.float32),
        p_occ=np.full(len(ENVS), 0.4, np.float32),
        meta=np.asarray(json.dumps({})),
    )
    return str(tmp_path)


def _load(data_dir, **kw):
    kw = {"dataset": "blender_shapes", **kw}
    cfg = ExperimentConfig(data_dir=data_dir, batch_size=4, no_log=True, **kw)
    return cfg, get_federated_data(cfg)


def test_clients_are_train_envs_and_test_groups_are_test_envs(data_dir):
    cfg, (train, val, test) = _load(data_dir)
    assert cfg.image_shape == (64, 64, 3) and cfg.num_clients == 2 and cfg.augmentation == "none"
    assert train.num_clients == 2
    assert np.bincount(val.groups).tolist() == [10, 10]
    assert np.array_equal(val.x[:, 0, 0, 0], val.groups)  # each val group is its own train env
    assert np.bincount(test.groups).tolist() == [N, N, N]
    assert np.array_equal(test.x[:, 0, 0, 0], test.groups + 2)
    assert blender_shapes_test_envs(load_blender_shapes(data_dir)) == ENVS[2:]
    batch = next(iter(train))
    assert batch["x"].dtype == np.uint8 and batch["x"].shape[:2] == (2, 4)


def test_split_is_fixed_and_size_caps_are_nested(data_dir):
    _, (_, val_a, _) = _load(data_dir, seed=1)
    _, (_, val_b, _) = _load(data_dir, seed=2, samples_per_client=10)
    assert np.array_equal(val_a.x, val_b.x)  # holdout depends on neither training seed nor cap
    small = _load(data_dir, samples_per_client=10)[1][0].source.client_sources
    big = _load(data_dir, samples_per_client=20)[1][0].source.client_sources
    for (xs, _), (xb, _) in zip(small, big, strict=True):
        assert len(xs) == 10 and np.array_equal(xs, xb[:10])
    held_out = set(val_a.x[:, 0, 0, 1][val_a.groups == 0].tolist())
    assert held_out.isdisjoint(big[0][0][:, 0, 0, 1].tolist())


def test_synth01_is_cmnist_like(data_dir):
    cfg, (_, val, test) = _load(data_dir, dataset="synth01")
    assert cfg.model == "resnet18" and cfg.num_clients == 2
    assert np.array_equal(test.x[:, 0, 0, 0], np.full(N, 2))  # test = test_flip only
    cfg, (_, val, test) = _load(data_dir, dataset="synth01", val_source="test_env", model_selection_metric="val_wga")
    assert cfg.model_selection_metric == "val_wga"
    assert np.bincount(val.groups).tolist() == [10, 10, N]  # min(train_a, train_b, whole test_flip)
    assert np.array_equal(val.x[val.groups == 2], test.x)


def test_missing_data_is_a_clear_error(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # no ./data fallback
    for var in ("DATA_DIR", "FEDIG_DATA_DIR"):
        monkeypatch.delenv(var, raising=False)
    with pytest.raises(FileNotFoundError, match="render_blender_shapes"):
        load_blender_shapes(str(tmp_path / "nowhere"))


def test_render_latents_are_deterministic_and_follow_rho():
    mod = _render_module()
    rows = mod.sample_rows(2000, seed=0)
    assert rows == mod.sample_rows(2000, seed=0)
    assert [r["file"] for r in rows[:2]] == ["images/train_a/00000.png", "images/train_a/00001.png"]
    for env, (rho, p_occ, _) in mod.ENVS.items():
        r = [z for z in rows if z["env"] == env]
        assert abs(np.mean([z["s"] == z["y"] for z in r]) - rho) < 0.04
        assert abs(np.mean([z["occluded"] for z in r]) - p_occ) < 0.04


@pytest.mark.parametrize("variant", ["occ_partial", "synth01", "rounded_partial", "small_objects"])
def test_render_variants(variant):
    mod = _render_module()
    v = mod.VARIANTS[variant]
    rows = mod.sample_rows(2000, seed=0, variant=variant)
    noise = np.mean([z["shape"] != z["y"] for z in rows])
    assert abs(noise - v["label_noise"]) < 0.02
    for env, (rho, _) in mod.ENV_RHO.items():  # the background follows the observed label
        r = [z for z in rows if z["env"] == env]
        assert abs(np.mean([z["s"] == z["y"] for z in r]) - rho) < 0.04
    fracs = np.array([z["occ_frac"] for z in rows])
    if v["occlusion"] == "partial":
        assert all(z["occluded"] == 1 for z in rows) and 0.45 < fracs.mean() < 0.55
    else:
        assert not fracs.any()
    scales = np.array([z["scale"] for z in rows])
    assert (scales.min() < 0.3 and scales.max() > 0.95) if v["scale"] else (scales == 1).all()


def test_synth02_sampling_has_exact_pool_cells():
    rows = _render_module().sample_rows(50, 0, "synth02")
    pool = [z for z in rows if z["env"] == "pool"]
    assert len(pool) == 400 and len(rows) == 400 + 4 * 50
    y = np.array([z["y"] for z in pool])
    agree_bg = np.array([z["s"] == z["y"] for z in pool])
    agree_col = np.array([z["c"] == z["y"] for z in pool])
    assert y.mean() == 0.5
    assert np.sum(agree_bg & agree_col & (y == 1)) == round(0.85 * 0.85 * 200)


def test_synth02_partition_keeps_the_pool_and_sets_client_rhos():
    from fedig.data.blender_shapes import SYNTH02_CONDITIONS, synth02_partition

    rows = [z for z in _render_module().sample_rows(5000, 0, "synth02") if z["env"] == "pool"]
    y, s, c = (np.array([z[k] for z in rows]) for k in ("y", "s", "c"))
    holdouts = []
    for cond, (rho_bg, rho_col) in SYNTH02_CONDITIONS.items():
        train, val = synth02_partition(y, s, c, cond)
        holdouts.append(np.sort(np.concatenate(val)))
        assert sorted(np.concatenate(train + val).tolist()) == list(range(len(y)))
        t0, t1 = train
        assert abs(np.mean(s[t0] == y[t0]) - rho_bg) < 0.01 and abs(np.mean(c[t0] == y[t0]) - rho_col) < 0.01
        assert abs(np.mean(s[t1] == y[t1]) - (1.7 - rho_bg)) < 0.01
        assert len(t0) == len(t1) and y[t0].mean() == 0.5
    assert all(np.array_equal(h, holdouts[0]) for h in holdouts)  # same pooled training images in every condition
