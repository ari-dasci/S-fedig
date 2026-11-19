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
    "blender_shapes_test_envs",
    "create_blender_shapes_federated",
    "load_blender_shapes",
    "resolve_blender_shapes_dir",
]
