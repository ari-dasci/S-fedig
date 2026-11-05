"""Probabilistic Colored MNIST and IRM Benchmark with JAX vectorization."""

import gzip
import os

import numpy as np

from fedig.data.base import DatasetSplit, VectorizedClientDataLoader, holdout_validation

_DEFAULT_SEARCH_PATHS = [
    "./data/MNIST/raw",
    "./data/MNIST",
    "./data",
    os.path.expanduser("~/data/MNIST/raw"),
    os.path.expanduser("~/data/MNIST"),
    os.path.expanduser("~/Documentos/data/MNIST/raw"),
    os.path.expanduser("~/Documentos/data/MNIST"),
    os.path.expanduser("~/Documentos/fed-causal-reweighting/data/MNIST/raw"),
    os.path.expanduser("~/Documentos/fed-causal-reweighting/data/MNIST"),
]


def _find_idx_file(base_dir: str, prefix: str) -> str | None:
    """Find MNIST idx file in base_dir with or without .gz extension."""
    for candidate in [
        os.path.join(base_dir, prefix),
        os.path.join(base_dir, f"{prefix}.gz"),
    ]:
        if os.path.isfile(candidate):
            return candidate
    return None


def resolve_mnist_dir(custom_path: str | None = None) -> str | None:
    """Find valid MNIST raw directory containing IDX files (train-images-idx3-ubyte[.gz], etc.)."""
    candidates: list[str] = []
    if custom_path:
        expanded_custom = os.path.abspath(os.path.expanduser(custom_path))
        candidates.extend(
            [
                expanded_custom,
                os.path.join(expanded_custom, "MNIST", "raw"),
                os.path.join(expanded_custom, "raw"),
                os.path.join(expanded_custom, "MNIST"),
            ]
        )
    for env_var in ["DATA_DIR", "FEDIG_DATA_DIR", "FEDDACI_DATA_DIR"]:
        env_val = os.environ.get(env_var)
        if env_val:
            expanded_env = os.path.abspath(os.path.expanduser(env_val))
            candidates.extend(
                [
                    os.path.join(expanded_env, "MNIST", "raw"),
                    os.path.join(expanded_env, "raw"),
                    os.path.join(expanded_env, "MNIST"),
                    expanded_env,
                ]
            )
    candidates.extend(_DEFAULT_SEARCH_PATHS)

    for base in candidates:
        if not base or not os.path.isdir(base):
            continue
        tr_x = _find_idx_file(base, "train-images-idx3-ubyte")
        tr_y = _find_idx_file(base, "train-labels-idx1-ubyte")
        if tr_x is not None and tr_y is not None:
            return base
    return None


def _read_idx_file(path: str) -> np.ndarray:
    """Read MNIST idx format file (raw or .gz) using magic bytes for decompression."""
    with open(path, "rb") as f:
        raw_data = f.read()

    # Detect gzip header (0x1f, 0x8b) regardless of file extension
    if len(raw_data) >= 2 and raw_data[:2] == b"\x1f\x8b":
        data = gzip.decompress(raw_data)
    else:
        data = raw_data

    magic = int.from_bytes(data[0:4], byteorder="big")
    if magic == 2051:  # images: magic(4), num_images(4), rows(4), cols(4)
        num_images = int.from_bytes(data[4:8], byteorder="big")
        rows = int.from_bytes(data[8:12], byteorder="big")
        cols = int.from_bytes(data[12:16], byteorder="big")
        arr = np.frombuffer(data, dtype=np.uint8, offset=16)
        return arr.reshape(num_images, rows, cols)
    elif magic == 2049:  # labels: magic(4), num_items(4)
        num_items = int.from_bytes(data[4:8], byteorder="big")
        arr = np.frombuffer(data, dtype=np.uint8, offset=8)
        return arr.reshape(num_items)
    else:
        raise ValueError(f"Unknown IDX magic number {magic} in {path}")


def load_mnist_raw(
    data_dir: str | None = None,
    search_paths: list[str] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Find and load raw MNIST numpy arrays (train_x, train_y, test_x, test_y)."""
    resolved = resolve_mnist_dir(data_dir)
    for base in ([resolved] if resolved is not None else []) + (search_paths or []):
        tr_x_p = _find_idx_file(base, "train-images-idx3-ubyte")
        tr_y_p = _find_idx_file(base, "train-labels-idx1-ubyte")
        if not (tr_x_p and tr_y_p):
            continue
        te_x_p = _find_idx_file(base, "t10k-images-idx3-ubyte")
        te_y_p = _find_idx_file(base, "t10k-labels-idx1-ubyte")
        if not (te_x_p and te_y_p):  # testing on training digits would be leakage
            raise FileNotFoundError(f"MNIST test files (t10k-*-ubyte) are missing from {base}")
        return tuple(_read_idx_file(p) for p in (tr_x_p, tr_y_p, te_x_p, te_y_p))

    # Random digits only when explicitly allowed (tests): an experiment must never train on them by accident.
    if not os.environ.get("FEDIG_ALLOW_SYNTHETIC_MNIST"):
        raise FileNotFoundError(
            "MNIST IDX files not found; pass --data-dir or set DATA_DIR (searched e.g. ./data/MNIST/raw). "
            "Run scripts/download_datasets.py, or set FEDIG_ALLOW_SYNTHETIC_MNIST=1 to use random digits in tests."
        )
    rng = np.random.default_rng(0)
    train_x = rng.integers(0, 255, size=(1000, 28, 28), dtype=np.uint8)
    train_y = rng.integers(0, 10, size=(1000,), dtype=np.uint8)
    test_x = rng.integers(0, 255, size=(200, 28, 28), dtype=np.uint8)
    test_y = rng.integers(0, 10, size=(200,), dtype=np.uint8)
    return train_x, train_y, test_x, test_y


def colorize_images_vectorized(
    images: np.ndarray,
    digits: np.ndarray,
    delta: float,
    label_flip_prob: float = 0.25,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Colorize grayscale images using JAX/NumPy vectorization.

    Args:
        images: shape (N, 28, 28) in [0, 255] or float
        digits: shape (N,) with digits in [0..9]
        delta: color-label correlation probability in [0, 1]
        label_flip_prob: probability of flipping binary label before coloring
        seed: random seed for reproducibility

    Returns:
        (colored_images, binary_labels)
        colored_images: shape (N, 28, 28, 3) in [0, 1] float32
        binary_labels: shape (N,) binary class (0 or 1)
    """
    rng = np.random.default_rng(seed)
    N = len(digits)

    # 1. Binary target: 0 if digit <= 4 else 1
    y = (digits > 4).astype(np.int32)

    # 2. Randomly flip label with probability label_flip_prob
    if label_flip_prob > 0.0:
        flip_mask = rng.uniform(0.0, 1.0, size=N) < label_flip_prob
        y = np.where(flip_mask, 1 - y, y)

    # 3. Assign color based on correlation delta:
    #    p(red | y=1) = delta, p(red | y=0) = 1 - delta
    prob_red = np.where(y == 1, delta, 1.0 - delta)
    is_red = (rng.uniform(0.0, 1.0, size=N) < prob_red).astype(np.float32)

    # 4. Normalize grayscale image to [0, 1]
    norm_img = images.astype(np.float32) / 255.0

    # 5. Form RGB channels: red on channel 0, green on channel 1, blue is zero
    red_ch = norm_img * is_red[:, None, None]
    green_ch = norm_img * (1.0 - is_red)[:, None, None]
    blue_ch = np.zeros_like(norm_img)

    colored = np.stack([red_ch, green_ch, blue_ch], axis=-1)  # (N, 28, 28, 3)
    return colored.astype(np.float32), y.astype(np.int32)


def create_irm_prob_colored_mnist(
    batch_size: int = 64,
    samples_per_client: int | None = None,
    data_dir: str | None = None,
    seed: int = 42,
    val_fraction: float = 0.2,
    val_source: str = "train_domain",
    test_holdout_fraction: float = 0.05,
    split_seed: int = 0,
    worker_count: int = 0,
    num_threads: int = 0,
    prefetch_buffer_size: int = 2,
) -> tuple[VectorizedClientDataLoader, DatasetSplit, DatasetSplit]:
    """Create the classic IRM benchmark Colored MNIST dataset with 2 train environments.

    Environment 0: e = 0.2 (delta = 0.8), flip = 0.25
    Environment 1: e = 0.1 (delta = 0.9), flip = 0.25
    Test Environment: e = 0.9 (delta = 0.1), flip = 0.25

    Validation groups 0 / 1 are the env 0 / 1 holdouts. ``val_source="test_holdout"`` adds a fixed
    ``test_holdout_fraction`` of the test environment (removed from the reported test set) as group 2. Worst-group
    selection then rejects both colour models (holdout ~10%) and inverted-colour models (train envs ~15%): only a
    shape-based predictor scores near the 75% ceiling on all three. Without it, test is untouched, but every
    train-only metric prefers colour (mean accuracy 85% vs 75%, worst environment 80% vs 75%).
    """
    if val_source not in ("train_domain", "test_holdout"):
        raise ValueError(f"val_source must be 'train_domain' or 'test_holdout', got {val_source!r}")
    train_x, train_y, test_x, test_y = load_mnist_raw(data_dir=data_dir)
    half = len(train_x) // 2

    if samples_per_client is not None:
        half = min(half, samples_per_client)

    # Client / Env 0
    c0_imgs = train_x[:half]
    c0_digs = train_y[:half]
    c0_x, c0_y = colorize_images_vectorized(c0_imgs, c0_digs, delta=0.8, label_flip_prob=0.25, seed=seed)

    # Client / Env 1
    c1_imgs = train_x[half : 2 * half]
    c1_digs = train_y[half : 2 * half]
    c1_x, c1_y = colorize_images_vectorized(c1_imgs, c1_digs, delta=0.9, label_flip_prob=0.25, seed=seed + 1)

    # Test Env (anti-correlated)
    te_x, te_y = colorize_images_vectorized(test_x, test_y, delta=0.1, label_flip_prob=0.25, seed=seed + 2)

    client_data, val_split = holdout_validation([(c0_x, c0_y), (c1_x, c1_y)], val_fraction, seed)
    env_sizes = [half - len(client_data[0][1]), half - len(client_data[1][1])]
    val_split = DatasetSplit(x=val_split.x, y=val_split.y, groups=np.repeat(np.arange(2, dtype=np.int32), env_sizes))
    if val_source == "test_holdout":
        perm = np.random.default_rng(split_seed).permutation(len(te_y))
        n_holdout = int(round(test_holdout_fraction * len(te_y)))
        hold, rest = perm[:n_holdout], perm[n_holdout:]
        val_split = DatasetSplit(
            x=np.concatenate([val_split.x, te_x[hold]]),
            y=np.concatenate([val_split.y, te_y[hold]]),
            groups=np.repeat(np.arange(3, dtype=np.int32), [*env_sizes, n_holdout]),
        )
        te_x, te_y = te_x[rest], te_y[rest]
    train_loader = VectorizedClientDataLoader(
        client_data=client_data,
        batch_size=batch_size,
        seed=seed,
        worker_count=worker_count,
        num_threads=num_threads,
        prefetch_buffer_size=prefetch_buffer_size,
    )
    test_split = DatasetSplit(x=te_x, y=te_y)
    return train_loader, val_split, test_split


def create_prob_colored_mnist(
    num_clients: int = 15,
    samples_per_client: int = 300,
    alpha: float = 8.5,
    beta: float = 2.0,
    batch_size: int = 64,
    data_dir: str | None = None,
    seed: int = 42,
    val_fraction: float = 0.2,
    worker_count: int = 0,
    num_threads: int = 0,
    prefetch_buffer_size: int = 2,
) -> tuple[VectorizedClientDataLoader, DatasetSplit, DatasetSplit]:
    """Create multi-client Probabilistic Colored MNIST with Beta-distributed correlation."""
    train_x, train_y, test_x, test_y = load_mnist_raw(data_dir=data_dir)
    rng = np.random.default_rng(seed)

    client_data = []
    total_needed = num_clients * samples_per_client
    if total_needed > len(train_x):
        # Sample with replacement
        all_indices = rng.choice(len(train_x), size=total_needed, replace=True)
    else:
        all_indices = rng.permutation(len(train_x))[:total_needed]

    for k in range(num_clients):
        # Sample client correlation strength from Beta(alpha, beta)
        client_rng = np.random.default_rng(seed + k)
        delta_k = float(client_rng.beta(alpha, beta))

        idx_k = all_indices[k * samples_per_client : (k + 1) * samples_per_client]
        imgs_k = train_x[idx_k]
        digs_k = train_y[idx_k]

        cx, cy = colorize_images_vectorized(imgs_k, digs_k, delta=delta_k, label_flip_prob=0.25, seed=seed + k)
        client_data.append((cx, cy))

    # Test is anti-correlated (delta=0.1) or uncorrelated (delta=0.5)
    te_x, te_y = colorize_images_vectorized(test_x, test_y, delta=0.1, label_flip_prob=0.25, seed=seed + 999)

    client_data, val_split = holdout_validation(client_data, val_fraction, seed)
    train_loader = VectorizedClientDataLoader(
        client_data=client_data,
        batch_size=batch_size,
        seed=seed,
        worker_count=worker_count,
        num_threads=num_threads,
        prefetch_buffer_size=prefetch_buffer_size,
    )
    test_split = DatasetSplit(x=te_x, y=te_y)
    return train_loader, val_split, test_split


__all__ = [
    "colorize_images_vectorized",
    "create_irm_prob_colored_mnist",
    "create_prob_colored_mnist",
    "load_mnist_raw",
    "resolve_mnist_dir",
]
