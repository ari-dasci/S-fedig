"""In-memory VLCS Dataset loader for federated domain generalization."""

import os

import numpy as np
from PIL import Image

from fedig.data.base import DatasetSplit, VectorizedClientDataLoader, holdout_validation

VLCS_DOMAINS = ["Caltech101", "LabelMe", "SUN09", "VOC2007"]
VLCS_CLASSES = ["bird", "car", "chair", "dog", "person"]
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

_DEFAULT_VLCS_PATHS = [
    "./data/VLCS",
    "./data/vlcs",
    "./data",
    os.path.expanduser("~/data/VLCS"),
    os.path.expanduser("~/data/vlcs"),
    os.path.expanduser("~/VLCS"),
    os.path.expanduser("~/Documentos/VLCS"),
    os.path.expanduser("~/Documentos/datasets/VLCS"),
    os.path.expanduser("~/Documentos/datasets/vlcs"),
]


def _find_domain_dir(base: str, domains: list[str], max_depth: int = 2) -> str | None:
    """Check if base or any subfolder down to max_depth contains the domain folders."""
    if not os.path.isdir(base):
        return None
    try:
        subdirs = {d.lower(): d for d in os.listdir(base) if os.path.isdir(os.path.join(base, d))}
    except OSError:
        return None
    if any(d.lower() in subdirs for d in domains):
        return base
    if max_depth <= 0:
        return None
    for sub in sorted(os.listdir(base)):
        sub_p = os.path.join(base, sub)
        if os.path.isdir(sub_p):
            found = _find_domain_dir(sub_p, domains, max_depth - 1)
            if found is not None:
                return found
    return None


def resolve_vlcs_dir(custom_path: str | None = None) -> str | None:
    """Find valid VLCS directory containing domain folders."""
    candidates = []
    if custom_path:
        expanded_custom = os.path.abspath(os.path.expanduser(custom_path))
        candidates.extend(
            [
                expanded_custom,
                os.path.join(expanded_custom, "VLCS", "VLCS"),
                os.path.join(expanded_custom, "VLCS"),
                os.path.join(expanded_custom, "vlcs", "vlcs"),
                os.path.join(expanded_custom, "vlcs"),
            ]
        )
    for env_var in ["DATA_DIR", "FEDIG_DATA_DIR", "FEDDACI_DATA_DIR"]:
        env_val = os.environ.get(env_var)
        if env_val:
            expanded_env = os.path.abspath(os.path.expanduser(env_val))
            candidates.extend(
                [
                    os.path.join(expanded_env, "VLCS", "VLCS"),
                    os.path.join(expanded_env, "VLCS"),
                    os.path.join(expanded_env, "vlcs", "vlcs"),
                    os.path.join(expanded_env, "vlcs"),
                    expanded_env,
                ]
            )
    candidates.extend(_DEFAULT_VLCS_PATHS)

    for p in candidates:
        if p and os.path.isdir(p):
            found = _find_domain_dir(p, VLCS_DOMAINS, max_depth=2)
            if found is not None:
                return found
    return None


def _load_domain_images(
    domain_path: str,
    image_size: int = 64,
    max_samples: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Load and preprocess images from a VLCS domain folder."""
    images = []
    labels = []
    class_to_idx = {c: i for i, c in enumerate(VLCS_CLASSES)}
    try:
        subdirs_map = {d.lower(): d for d in os.listdir(domain_path) if os.path.isdir(os.path.join(domain_path, d))}
    except OSError:
        subdirs_map = {}

    for class_name, class_idx in class_to_idx.items():
        matched_dir_name = subdirs_map.get(class_name.lower())
        if matched_dir_name is None:
            continue
        cdir = os.path.join(domain_path, matched_dir_name)
        try:
            filenames = sorted(os.listdir(cdir))
        except OSError:
            continue
        for fname in filenames:
            fpath = os.path.join(cdir, fname)
            try:
                with Image.open(fpath) as img:
                    img_rgb = img.convert("RGB").resize((image_size, image_size))
                    arr = np.asarray(img_rgb, dtype=np.float32) / 255.0
                    arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
                    images.append(arr)
                    labels.append(class_idx)
            except Exception:
                continue
            if max_samples is not None and len(images) >= max_samples:
                break
        if max_samples is not None and len(images) >= max_samples:
            break

    if len(images) == 0:
        return np.zeros((0, image_size, image_size, 3), dtype=np.float32), np.zeros((0,), dtype=np.int32)
    return np.asarray(images, dtype=np.float32), np.asarray(labels, dtype=np.int32)


def create_vlcs_federated(
    test_domain: str = "VOC2007",
    image_size: int = 64,
    batch_size: int = 64,
    num_clients: int | None = None,
    data_dir: str | None = None,
    max_samples_per_domain: int | None = None,
    seed: int = 42,
    val_fraction: float = 0.2,
    worker_count: int = 0,
    num_threads: int = 0,
    prefetch_buffer_size: int = 2,
) -> tuple[VectorizedClientDataLoader, DatasetSplit, DatasetSplit]:
    """Load VLCS dataset where each training domain is one client.

    Args:
        test_domain: One of VLCS_DOMAINS to hold out for testing.
        image_size: Spatial resolution for resizing.
        batch_size: Minibatch size per client.
        num_clients: Optional limit on the number of clients (domains).
        data_dir: Optional directory override.
        max_samples_per_domain: Optional cap for fast development.
        seed: Random seed.
        val_fraction: Fraction of each training domain held out as validation (the test
            domain is never used for model selection).
        worker_count: Number of worker processes for Grain.
        num_threads: Number of background threads for Grain prefetching.
        prefetch_buffer_size: Buffer size for Grain prefetching.

    Returns:
        (train_loader, val_split, test_split)
    """
    resolved_dir = resolve_vlcs_dir(data_dir)

    if resolved_dir is None:
        # Fallback synthetic VLCS dataset for testing
        rng = np.random.default_rng(seed)
        train_clients = []
        n_clients = num_clients if num_clients is not None else 3
        for i in range(n_clients):
            n_samples = max_samples_per_domain or 200
            x_syn = rng.normal(size=(n_samples, image_size, image_size, 3)).astype(np.float32)
            y_syn = rng.integers(0, 5, size=(n_samples,)).astype(np.int32)
            train_clients.append((x_syn, y_syn))
        n_test = max_samples_per_domain or 100
        x_te = rng.normal(size=(n_test, image_size, image_size, 3)).astype(np.float32)
        y_te = rng.integers(0, 5, size=(n_test,)).astype(np.int32)
        train_clients, val_split = holdout_validation(train_clients, val_fraction, seed)
        return (
            VectorizedClientDataLoader(
                train_clients,
                batch_size=batch_size,
                seed=seed,
                worker_count=worker_count,
                num_threads=num_threads,
                prefetch_buffer_size=prefetch_buffer_size,
            ),
            val_split,
            DatasetSplit(x=x_te, y=y_te),
        )

    try:
        subdirs_map = {d.lower(): d for d in os.listdir(resolved_dir) if os.path.isdir(os.path.join(resolved_dir, d))}
    except OSError:
        subdirs_map = {}

    train_domains = [d for d in VLCS_DOMAINS if d.lower() != test_domain.lower()]
    if num_clients is not None:
        train_domains = train_domains[:num_clients]
    client_data = []
    for d in train_domains:
        actual_name = subdirs_map.get(d.lower(), d)
        dpath = os.path.join(resolved_dir, actual_name)
        x_d, y_d = _load_domain_images(dpath, image_size=image_size, max_samples=max_samples_per_domain)
        client_data.append((x_d, y_d))

    test_actual_name = subdirs_map.get(test_domain.lower(), test_domain)
    test_path = os.path.join(resolved_dir, test_actual_name)
    x_test, y_test = _load_domain_images(test_path, image_size=image_size, max_samples=max_samples_per_domain)

    client_data, val_split = holdout_validation(client_data, val_fraction, seed)
    train_loader = VectorizedClientDataLoader(
        client_data,
        batch_size=batch_size,
        seed=seed,
        worker_count=worker_count,
        num_threads=num_threads,
        prefetch_buffer_size=prefetch_buffer_size,
    )
    test_split = DatasetSplit(x=x_test, y=y_test)
    return train_loader, val_split, test_split


__all__ = [
    "IMAGENET_MEAN",
    "IMAGENET_STD",
    "VLCS_CLASSES",
    "VLCS_DOMAINS",
    "create_vlcs_federated",
    "resolve_vlcs_dir",
]
