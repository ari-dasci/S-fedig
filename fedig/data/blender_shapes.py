"""Blender shapes: a rendered multi-environment benchmark for accuracy on the (inverse) line.

Y = object shape (cube / sphere), S = background colour with P(S = Y) = rho_env, a grey box hides the object with
probability p_occ (shape-only Bayes ceiling 1 - p_occ / 2), plus camera / light nuisances. Rendered once by
``scripts/render_blender_shapes.py`` and packed by ``scripts/convert_blender_shapes.py`` into ``blender_shapes.npz``.

Clients are the ``train_*`` environments; each contributes a fixed 20% holdout to validation (group = client). The
test split holds every ``test_*`` environment, with group = its index in :func:`blender_shapes_test_envs`, so each
evaluation reports per-environment OOD accuracy.
"""

import os

import numpy as np

from fedig.data.base import DatasetSplit, VectorizedClientDataLoader

BLENDER_SHAPES_FILE = "blender_shapes.npz"
SPLIT_SEED = 0  # holdouts and size caps are fixed, independent of the training seed
# synth01 / synth01_l (``--variant synth01[_l]`` render, data/synth01[_l]): the reported test environment is the flipped one, as Colored
# MNIST's test environment (test_neutral / test_shift stay in the npz for the line script).
SYNTH01_TEST_ENVS = ["test_flip"]

# synth02: one image pool (``pool`` env) with two spurious latents, background colour ``s`` and object colour ``c``,
# each agreeing with the label with probability 0.85 and independent given it. Conditions only change how the pool is
# split into two clients: client 0 gets (rho_bg, rho_col), each latent independent given the label, and client 1 the
# rest of the pool (0.95 in client 0 -> 0.75 in client 1). The 20% validation holdout is drawn per cell before the
# split, so the pooled training images are the same in every condition (FedAvg's objective does not change).
SYNTH02_CONDITIONS = {"a": (0.95, 0.85), "b": (0.85, 0.95), "c": (0.95, 0.95), "d": (0.85, 0.85)}
# reported / selection environment first (both latents reversed), then each latent reversed alone, then neutral
SYNTH02_TEST_ENVS = ["test_flip_both", "test_flip_bg", "test_flip_col", "test_neutral"]


def resolve_blender_shapes_dir(custom_path: str | None = None, subdir: str = "blender_shapes") -> str | None:
    """Directory holding ``blender_shapes.npz`` (``custom_path``, ``$DATA_DIR`` or ``./data``, each with or without
    the ``subdir`` subdirectory, e.g. ``synth01``)."""
    bases = [custom_path, os.environ.get("DATA_DIR"), os.environ.get("FEDIG_DATA_DIR"), "./data"]
    for base in bases:
        if not base:
            continue
        base = os.path.abspath(os.path.expanduser(base))
        for d in (base, os.path.join(base, subdir)):
            if os.path.isfile(os.path.join(d, BLENDER_SHAPES_FILE)):
                return d
    return None


def load_blender_shapes(data_dir: str | None = None, subdir: str = "blender_shapes") -> dict[str, np.ndarray]:
    d = resolve_blender_shapes_dir(data_dir, subdir)
    if d is None:
        raise FileNotFoundError(
            f"{BLENDER_SHAPES_FILE} not found (data_dir={data_dir!r}, DATA_DIR, ./data): render it with "
            "scripts/render_blender_shapes.py and pack it with scripts/convert_blender_shapes.py"
        )
    with np.load(os.path.join(d, BLENDER_SHAPES_FILE)) as z:
        return {k: z[k] for k in z.files}


def blender_shapes_test_envs(data: dict[str, np.ndarray]) -> list[str]:
    """Test environment names in test-group order."""
    return [str(e) for e in data["env_names"] if str(e).startswith("test_")]


def synth02_partition(
    y: np.ndarray, s: np.ndarray, c: np.ndarray, condition: str, val_fraction: float = 0.2
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Split the synth02 pool (indices into ``y`` / ``s`` / ``c``) into two clients -> (train indices, holdout indices)
    per client. Deterministic; the holdout does not depend on ``condition``."""
    rho_bg, rho_col = SYNTH02_CONDITIONS[condition]
    rng = np.random.default_rng(SPLIT_SEED)
    agree_bg, agree_col = s == y, c == y
    train: list[list[np.ndarray]] = [[], []]
    val: list[list[np.ndarray]] = [[], []]
    for label in (0, 1):
        n_half = int(np.sum(y == label)) // 2  # each client holds half of each class
        for a_bg in (True, False):
            for a_col in (True, False):
                idx = rng.permutation(np.flatnonzero((y == label) & (agree_bg == a_bg) & (agree_col == a_col)))
                p0 = (rho_bg if a_bg else 1 - rho_bg) * (rho_col if a_col else 1 - rho_col)
                k0 = int(round(p0 * n_half))
                if k0 > len(idx):
                    raise ValueError(f"synth02 condition {condition!r} needs {k0} images of a cell that has {len(idx)}")
                share = k0 / max(len(idx), 1)
                n_val = int(round(len(idx) * val_fraction))
                for part, out in ((idx[:n_val], val), (idx[n_val:], train)):
                    k = int(round(share * len(part)))
                    out[0].append(part[:k])
                    out[1].append(part[k:])
    return [np.sort(np.concatenate(t)) for t in train], [np.sort(np.concatenate(v)) for v in val]


def create_synth02_federated(
    condition: str,
    batch_size: int = 64,
    data_dir: str | None = None,
    seed: int = 42,
    val_fraction: float = 0.2,
    val_source: str = "train_domain",
    worker_count: int = 0,
    num_threads: int = 0,
    prefetch_buffer_size: int = 2,
) -> tuple[VectorizedClientDataLoader, DatasetSplit, DatasetSplit]:
    """synth02 under one client split (``SYNTH02_CONDITIONS``); validation groups 0 / 1 are the client holdouts (plus
    the whole ``test_flip_both`` as group 2 with ``val_source="test_env"``), test groups follow ``SYNTH02_TEST_ENVS``."""
    if val_source not in ("train_domain", "test_env"):
        raise ValueError(f"val_source must be 'train_domain' or 'test_env', got {val_source!r}")
    data = load_blender_shapes(data_dir, "synth02")
    names = [str(e) for e in data["env_names"]]
    x, y, env = data["x"], data["y"].astype(np.int32), data["env"]
    pool = np.flatnonzero(env == names.index("pool"))
    tr, va = synth02_partition(y[pool], data["s"][pool], data["c"][pool], condition, val_fraction)
    val_idx = [pool[v] for v in va]
    val_groups = [np.full(len(v), g, dtype=np.int32) for g, v in enumerate(va)]
    test_idx = [np.flatnonzero(env == names.index(n)) for n in SYNTH02_TEST_ENVS]
    if val_source == "test_env":
        val_idx.append(test_idx[0])
        val_groups.append(np.full(len(test_idx[0]), len(val_groups), dtype=np.int32))
    vi, ti = np.concatenate(val_idx), np.concatenate(test_idx)
    val = DatasetSplit(x=x[vi], y=y[vi], groups=np.concatenate(val_groups))
    test = DatasetSplit(
        x=x[ti], y=y[ti], groups=np.repeat(np.arange(len(test_idx), dtype=np.int32), [len(t) for t in test_idx])
    )
    train = VectorizedClientDataLoader(
        client_data=[(x[pool[t]], y[pool[t]]) for t in tr],
        batch_size=batch_size,
        seed=seed,
        worker_count=worker_count,
        num_threads=num_threads,
        prefetch_buffer_size=prefetch_buffer_size,
    )
    return train, val, test


def create_blender_shapes_federated(
    batch_size: int = 64,
    samples_per_client: int | None = None,
    data_dir: str | None = None,
    seed: int = 42,
    val_fraction: float = 0.2,
    val_source: str = "train_domain",
    test_envs: list[str] | None = None,
    subdir: str = "blender_shapes",
    worker_count: int = 0,
    num_threads: int = 0,
    prefetch_buffer_size: int = 2,
) -> tuple[VectorizedClientDataLoader, DatasetSplit, DatasetSplit]:
    """One client per ``train_*`` environment; ``samples_per_client`` caps each client's training set (nested caps:
    a smaller cap is a subset of a larger one, and the validation holdout does not depend on it).

    ``test_envs`` restricts the test split to those environments (default: every ``test_*``). ``val_source="test_env"``
    is the Colored MNIST (IRM / V-REx) protocol: the whole first test environment joins validation as the last group,
    so selection is on min(train envs, test env); the test split stays complete.
    """
    if val_source not in ("train_domain", "test_env"):
        raise ValueError(f"val_source must be 'train_domain' or 'test_env', got {val_source!r}")
    data = load_blender_shapes(data_dir, subdir)
    names = [str(e) for e in data["env_names"]]
    x, y, env = data["x"], data["y"].astype(np.int32), data["env"]
    rng = np.random.default_rng(SPLIT_SEED)

    client_data, val_idx, val_groups = [], [], []
    for g, e in enumerate(i for i, n in enumerate(names) if n.startswith("train_")):
        idx = rng.permutation(np.flatnonzero(env == e))
        n_val = int(round(len(idx) * val_fraction))
        tr = idx[n_val:] if samples_per_client is None else idx[n_val : n_val + samples_per_client]
        client_data.append((x[tr], y[tr]))
        val_idx.append(idx[:n_val])
        val_groups.append(np.full(n_val, g, dtype=np.int32))
    if not client_data:
        raise ValueError(f"No train_* environments in {names}")

    test_names = test_envs or blender_shapes_test_envs(data)
    missing = [n for n in test_names if n not in names]
    if missing:
        raise ValueError(f"Unknown test environments {missing}; have {names}")
    test_idx = [np.flatnonzero(env == names.index(n)) for n in test_names]
    if val_source == "test_env":
        val_idx.append(test_idx[0])
        val_groups.append(np.full(len(test_idx[0]), len(val_groups), dtype=np.int32))
    vi, ti = np.concatenate(val_idx), np.concatenate(test_idx)
    val = DatasetSplit(x=x[vi], y=y[vi], groups=np.concatenate(val_groups))
    test = DatasetSplit(
        x=x[ti], y=y[ti], groups=np.repeat(np.arange(len(test_idx), dtype=np.int32), [len(t) for t in test_idx])
    )
    train = VectorizedClientDataLoader(
        client_data=client_data,
        batch_size=batch_size,
        seed=seed,
        worker_count=worker_count,
        num_threads=num_threads,
        prefetch_buffer_size=prefetch_buffer_size,
    )
    return train, val, test


__all__ = [
    "BLENDER_SHAPES_FILE",
    "SYNTH01_TEST_ENVS",
    "SYNTH02_CONDITIONS",
    "SYNTH02_TEST_ENVS",
    "blender_shapes_test_envs",
    "create_blender_shapes_federated",
    "create_synth02_federated",
    "load_blender_shapes",
    "resolve_blender_shapes_dir",
    "synth02_partition",
]
