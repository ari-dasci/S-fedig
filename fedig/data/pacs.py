"""PACS loader (DomainBed leave-one-domain-out protocol) for federated domain generalization."""

import os
from typing import Any

import numpy as np
from PIL import Image

from fedig.data.arrayrecord import find_arrayrecord_bundle, load_arrayrecord_federated
from fedig.data.base import DatasetSplit, VectorizedClientDataLoader

PACS_DOMAINS = ["art_painting", "cartoon", "photo", "sketch"]
PACS_CLASSES = ["dog", "elephant", "giraffe", "guitar", "horse", "house", "person"]

# DomainBed evaluation protocol: leave one domain out, select on a holdout of the training domains,
# test on the full held-out domain. Stored in ArrayRecord partition metadata so stale bundles are rejected.
PACS_PROTOCOL = "domainbed_train_domain_val"
PACS_VAL_FRACTION = 0.2
PACS_SPLIT_SEED = 0

_DEFAULT_PACS_PATHS = [
    "./data/PACS/PACS",
    "./data/PACS",
    "./data/pacs/pacs",
    "./data/pacs",
    "./data",
    os.path.expanduser("~/data/PACS/PACS"),
    os.path.expanduser("~/data/PACS"),
    os.path.expanduser("~/data/pacs"),
    os.path.expanduser("~/PACS/PACS"),
    os.path.expanduser("~/PACS"),
    os.path.expanduser("~/Documentos/PACS/PACS"),
    os.path.expanduser("~/Documentos/PACS"),
    os.path.expanduser("~/Documentos/datasets/PACS"),
    os.path.expanduser("~/Documentos/datasets/pacs"),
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


def resolve_pacs_dir(custom_path: str | None = None) -> str | None:
    """Find valid PACS directory containing domain folders."""
    candidates = []
    if custom_path:
        expanded_custom = os.path.abspath(os.path.expanduser(custom_path))
        candidates.extend(
            [
                expanded_custom,
                os.path.join(expanded_custom, "PACS", "PACS"),
                os.path.join(expanded_custom, "PACS", "kfold"),
                os.path.join(expanded_custom, "PACS"),
                os.path.join(expanded_custom, "pacs", "pacs"),
                os.path.join(expanded_custom, "pacs", "kfold"),
                os.path.join(expanded_custom, "pacs"),
                os.path.join(expanded_custom, "kfold"),
            ]
        )
    for env_var in ["DATA_DIR", "FEDIG_DATA_DIR", "FEDDACI_DATA_DIR"]:
        env_val = os.environ.get(env_var)
        if env_val:
            expanded_env = os.path.abspath(os.path.expanduser(env_val))
            candidates.extend(
                [
                    os.path.join(expanded_env, "PACS", "PACS"),
                    os.path.join(expanded_env, "PACS", "kfold"),
                    os.path.join(expanded_env, "PACS"),
                    os.path.join(expanded_env, "pacs", "pacs"),
                    os.path.join(expanded_env, "pacs", "kfold"),
                    os.path.join(expanded_env, "pacs"),
                    os.path.join(expanded_env, "kfold"),
                    expanded_env,
                ]
            )
    candidates.extend(_DEFAULT_PACS_PATHS)

    for p in candidates:
        if p and os.path.isdir(p):
            found = _find_domain_dir(p, PACS_DOMAINS, max_depth=2)
            if found is not None:
                return found
    return None


def _load_domain_images(
    domain_path: str,
    image_size: int = 224,
    max_samples: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Load and preprocess images from a PACS domain folder."""
    images = []
    labels = []
    class_to_idx = {c: i for i, c in enumerate(PACS_CLASSES)}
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
                    arr = np.asarray(img_rgb, dtype=np.uint8)
                    images.append(arr)
                    labels.append(class_idx)
            except Exception:
                continue
            if max_samples is not None and len(images) >= max_samples:
                break
        if max_samples is not None and len(images) >= max_samples:
            break

    if len(images) == 0:
        return np.zeros((0, image_size, image_size, 3), dtype=np.uint8), np.zeros((0,), dtype=np.int32)
    return np.asarray(images, dtype=np.uint8), np.asarray(labels, dtype=np.int32)


def domainbed_holdout(n: int, domain: str, val_fraction: float, split_seed: int) -> tuple[np.ndarray, np.ndarray]:
    """DomainBed training-domain validation split of one domain: returns (train_idx, val_idx).

    The permutation depends only on (split_seed, domain), never on the held-out test domain or the
    training seed, so a domain is split identically in every leave-one-domain-out experiment.
    """
    rng = np.random.default_rng([split_seed, PACS_DOMAINS.index(domain)])
    perm = rng.permutation(n)
    n_val = int(round(n * val_fraction)) if n > 1 else 0
    return np.sort(perm[n_val:]), np.sort(perm[:n_val])


def _empty_split(image_size: int) -> DatasetSplit:
    return DatasetSplit(x=np.zeros((0, image_size, image_size, 3), np.uint8), y=np.zeros((0,), np.int32))


def create_pacs_federated(
    test_domain: str = "cartoon",
    image_size: int = 224,
    batch_size: int = 64,
    num_clients: int | None = None,
    data_dir: str | None = None,
    max_samples_per_domain: int | None = None,
    max_samples_eval: int | None = None,
    seed: int = 42,
    val_fraction: float = PACS_VAL_FRACTION,
    split_seed: int = PACS_SPLIT_SEED,
    worker_count: int = 0,
    num_threads: int = 0,
    prefetch_buffer_size: int = 2,
) -> tuple[Any, DatasetSplit, DatasetSplit]:
    """PACS in the DomainBed leave-one-domain-out protocol with training-domain validation.

    * Each of the three training domains is one federated client and contributes a random
      ``val_fraction`` holdout (fixed by ``split_seed``) to a pooled validation split used for model selection.
    * The held-out ``test_domain`` is used in full for testing and never for selection.

    Uses a precomputed ArrayRecord bundle when one matching the protocol, test domain, image size and
    split exists (see ``scripts/convert_pacs_to_arrayrecord.py``); otherwise loads domain folders in memory.

    Returns:
        (train_loader, val_split, test_split)
    """
    test_domain = test_domain.lower()
    if test_domain not in PACS_DOMAINS:
        raise ValueError(f"test_domain '{test_domain}' is not valid. Choose from: {PACS_DOMAINS}")
    resolved_dir = resolve_pacs_dir(data_dir)

    bundle = find_arrayrecord_bundle(
        [data_dir, resolved_dir],
        [f"pacs_{test_domain}", "pacs"],
        required_meta={
            "protocol": PACS_PROTOCOL,
            "test_domain": test_domain,
            "image_size": image_size,
            "val_fraction": val_fraction,
            "split_seed": split_seed,
        },
    )
    if bundle is not None:
        return load_arrayrecord_federated(
            bundle,
            (image_size, image_size, 3),
            batch_size=batch_size,
            num_clients=num_clients,
            seed=seed,
            worker_count=worker_count,
            num_threads=num_threads,
            prefetch_buffer_size=prefetch_buffer_size,
            max_samples_eval=max_samples_eval,
        )

    train_domains = [d for d in PACS_DOMAINS if d != test_domain][:num_clients]
    if resolved_dir is None:
        print("[fedig WARNING] PACS data not found; using a random synthetic stand-in (for tests only).")
        rng = np.random.default_rng(seed)
        n = max_samples_per_domain or 200

        def load(_: str, cap: int | None) -> tuple[np.ndarray, np.ndarray]:
            k = min(n, cap) if cap is not None else n
            return (
                rng.integers(0, 256, size=(k, image_size, image_size, 3), dtype=np.uint8),
                rng.integers(0, len(PACS_CLASSES), size=(k,)).astype(np.int32),
            )
    else:
        subdirs = {d.lower(): d for d in os.listdir(resolved_dir) if os.path.isdir(os.path.join(resolved_dir, d))}

        def load(domain: str, cap: int | None) -> tuple[np.ndarray, np.ndarray]:
            path = os.path.join(resolved_dir, subdirs.get(domain, domain))
            return _load_domain_images(path, image_size=image_size, max_samples=cap)

    client_data, val_x, val_y = [], [], []
    for d in train_domains:
        x_d, y_d = load(d, max_samples_per_domain)
        tr_idx, va_idx = domainbed_holdout(len(x_d), d, val_fraction, split_seed)
        client_data.append((x_d[tr_idx], y_d[tr_idx]))
        val_x.append(x_d[va_idx])
        val_y.append(y_d[va_idx])
    x_test, y_test = load(test_domain, max_samples_eval)
    val_split = DatasetSplit(x=np.concatenate(val_x)[:max_samples_eval], y=np.concatenate(val_y)[:max_samples_eval])
    test_split = DatasetSplit(x=x_test, y=y_test) if len(x_test) else _empty_split(image_size)

    train_loader = VectorizedClientDataLoader(
        client_data,
        batch_size=batch_size,
        seed=seed,
        worker_count=worker_count,
        num_threads=num_threads,
        prefetch_buffer_size=prefetch_buffer_size,
    )
    return train_loader, val_split, test_split


__all__ = [
    "PACS_PROTOCOL",
    "PACS_SPLIT_SEED",
    "PACS_VAL_FRACTION",
    "domainbed_holdout",
    "PACS_CLASSES",
    "PACS_DOMAINS",
    "create_pacs_federated",
    "resolve_pacs_dir",
]
