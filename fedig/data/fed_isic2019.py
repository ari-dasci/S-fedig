"""FLamby Fed-ISIC-2019 Dataset loader with ArrayRecord zero-copy streaming."""

import os
from typing import Any

import numpy as np
from PIL import Image

from fedig.data.arrayrecord import find_arrayrecord_bundle, load_arrayrecord_federated
from fedig.data.base import DatasetSplit, VectorizedClientDataLoader

FED_ISIC2019_CLASSES = [
    "MEL",
    "NV",
    "BCC",
    "AK",
    "BKL",
    "DF",
    "VASC",
    "SCC",
]
FED_ISIC2019_CENTERS = [0, 1, 2, 3, 4, 5]
# FLamby resizes the short side to 224 keeping the aspect ratio (the flwrlabs/fed-isic2019 images already are);
# a centred square is stored so batches have a fixed shape. Eval CenterCrop(200) is unaffected.
FED_ISIC2019_PREPROCESS = "short_side_center_crop"

_DEFAULT_SEARCH_PATHS = [
    "./data/fed_isic2019",
    "./data/fed-isic2019",
    "./data/fedisic2019",
    "./data/ISIC2019",
    "./data",
    os.path.expanduser("~/data/fed_isic2019"),
    os.path.expanduser("~/data/fed-isic2019"),
    os.path.expanduser("~/data"),
    os.path.expanduser("~/Documentos/fed_isic2019"),
    os.path.expanduser("~/Documentos/fed-isic2019"),
]


def resolve_fed_isic2019_dir(custom_path: str | None = None) -> str | None:
    """Find valid directory containing fed_isic2019 data or Parquet files."""
    candidates = []
    if custom_path:
        expanded = os.path.abspath(os.path.expanduser(custom_path))
        candidates.extend([expanded, os.path.join(expanded, "fed_isic2019"), os.path.join(expanded, "fed-isic2019")])
    env_dir = os.environ.get("FED_ISIC2019_DIR") or os.environ.get("DATA_DIR")
    if env_dir:
        candidates.append(os.path.abspath(os.path.expanduser(env_dir)))
        candidates.append(os.path.join(os.path.abspath(os.path.expanduser(env_dir)), "fed_isic2019"))
    candidates.extend(_DEFAULT_SEARCH_PATHS)

    for c in candidates:
        if os.path.isdir(c):
            # Check for parquet or arrayrecord or folders
            if any(
                os.path.isfile(os.path.join(c, f))
                for f in [
                    "fed_isic2019_train.arrayrecord",
                    "train-00000-of-00001.parquet",
                    "fed_isic2019_train.parquet",
                ]
            ):
                return c
            # Check if any center subfolder exists
            if any(
                os.path.isdir(os.path.join(c, f"center_{i}")) or os.path.isdir(os.path.join(c, str(i)))
                for i in range(6)
            ):
                return c
    return None


def resize_short_side_center_crop(img: Image.Image, size: int = 224) -> np.ndarray:
    """FLamby ``resize_images.py`` resize (short side to ``size``, aspect kept) + centred square crop, uint8."""
    img = img.convert("RGB")
    w, h = img.size
    if min(w, h) != size:
        ratio = size / min(w, h)
        img = img.resize((max(size, int(w * ratio)), max(size, int(h * ratio))), Image.Resampling.BILINEAR)
        w, h = img.size
    left, top = (w - size) // 2, (h - size) // 2
    return np.asarray(img.crop((left, top, left + size, top + size)), dtype=np.uint8)


def _load_center_images(
    center_path: str,
    image_size: int = 224,
    max_samples: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Load images for a single center directory into uint8 numpy arrays."""
    images = []
    labels = []
    class_to_idx = {c.lower(): i for i, c in enumerate(FED_ISIC2019_CLASSES)}

    if not os.path.isdir(center_path):
        return np.zeros((0, image_size, image_size, 3), dtype=np.uint8), np.zeros((0,), dtype=np.int32)

    try:
        subdirs_map = {d.lower(): d for d in os.listdir(center_path) if os.path.isdir(os.path.join(center_path, d))}
    except OSError:
        subdirs_map = {}

    for cls_name, cls_idx in class_to_idx.items():
        matched_dir = subdirs_map.get(cls_name) or subdirs_map.get(str(cls_idx))
        if matched_dir is None:
            continue
        cdir = os.path.join(center_path, matched_dir)
        try:
            fnames = sorted(os.listdir(cdir))
        except OSError:
            continue

        for fname in fnames:
            fpath = os.path.join(cdir, fname)
            try:
                with Image.open(fpath) as img:
                    images.append(resize_short_side_center_crop(img, image_size))
                    labels.append(cls_idx)
            except Exception:
                continue
            if max_samples is not None and len(images) >= max_samples:
                break
        if max_samples is not None and len(images) >= max_samples:
            break

    if len(images) == 0:
        return np.zeros((0, image_size, image_size, 3), dtype=np.uint8), np.zeros((0,), dtype=np.int32)
    return np.asarray(images, dtype=np.uint8), np.asarray(labels, dtype=np.int32)


def create_fed_isic2019_federated(
    test_center: int = 5,
    val_center: int = 4,
    image_size: int = 224,
    batch_size: int = 64,
    num_clients: int | None = None,
    data_dir: str | None = None,
    max_samples_per_center: int | None = None,
    max_samples_per_client: int | None = None,
    max_samples_eval: int | None = None,
    seed: int = 42,
    worker_count: int = 0,
    num_threads: int = 0,
    prefetch_buffer_size: int = 2,
) -> tuple[Any, DatasetSplit, DatasetSplit]:
    """Load Fed-ISIC-2019 dataset in Leave-One-Center-Out federated configuration.

    Supports precomputed Google ArrayRecord format for zero-copy H100 feeding,
    with automatic fallback to in-memory directory loading or synthetic testing.

    Args:
        test_center: Center held out for testing (default: 5).
        val_center: Center held out for validation (default: 4).
        image_size: Spatial resolution for resizing (default: 224).
        batch_size: Minibatch size per client.
        num_clients: Optional limit on the number of training clients.
        data_dir: Optional directory override.
        max_samples_per_center: Optional cap for fast development.
        max_samples_eval: Optional cap for validation and test samples.
        seed: Random seed.
        worker_count: Number of worker processes for Grain.
        num_threads: Number of background threads for Grain prefetching.
        prefetch_buffer_size: Buffer size for Grain prefetching.

    Returns:
        (train_loader, val_split, test_split)
    """
    try:
        test_center = int(test_center)
    except (ValueError, TypeError):
        pass
    try:
        val_center = int(val_center)
    except (ValueError, TypeError):
        pass

    if max_samples_per_center is None and max_samples_per_client is not None:
        max_samples_per_center = max_samples_per_client

    resolved_dir = resolve_fed_isic2019_dir(data_dir)

    # 1. Precomputed ArrayRecord bundle for this held-out center (high-throughput out-of-core pipeline)
    bundle = find_arrayrecord_bundle(
        [data_dir, resolved_dir],
        [f"fed_isic2019_center{test_center}", "fed_isic2019"],
        required_meta={
            "test_center": test_center,
            "val_center": val_center,
            "image_size": image_size,
            "preprocess": FED_ISIC2019_PREPROCESS,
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

    # 2. In-memory folder loading fallback
    client_data = []
    x_val, y_val = None, None
    x_test, y_test = None, None
    if resolved_dir is not None:
        train_centers = [c for c in FED_ISIC2019_CENTERS if c != test_center and c != val_center]
        if num_clients is not None:
            train_centers = train_centers[:num_clients]

        for c in train_centers:
            c_path = os.path.join(resolved_dir, f"center_{c}")
            if not os.path.isdir(c_path):
                c_path = os.path.join(resolved_dir, str(c))
            x_c, y_c = _load_center_images(c_path, image_size=image_size, max_samples=max_samples_per_center)
            client_data.append((x_c, y_c))

        val_path = os.path.join(resolved_dir, f"center_{val_center}")
        if not os.path.isdir(val_path):
            val_path = os.path.join(resolved_dir, str(val_center))
        x_val, y_val = _load_center_images(val_path, image_size=image_size, max_samples=max_samples_eval)

        test_path = os.path.join(resolved_dir, f"center_{test_center}")
        if not os.path.isdir(test_path):
            test_path = os.path.join(resolved_dir, str(test_center))
        x_test, y_test = _load_center_images(test_path, image_size=image_size, max_samples=max_samples_eval)

    # 3. Fallback synthetic Fed-ISIC-2019 dataset for offline testing if folders don't exist
    if (
        not client_data
        or any(len(x_c) == 0 for x_c, _ in client_data)
        or x_val is None
        or len(x_val) == 0
        or x_test is None
        or len(x_test) == 0
    ):
        rng = np.random.default_rng(seed)
        train_clients = []
        n_clients = num_clients if num_clients is not None else 4
        for _ in range(n_clients):
            n_samples = max_samples_per_center or 100
            x_syn = rng.integers(0, 256, size=(n_samples, image_size, image_size, 3), dtype=np.uint8)
            y_syn = rng.integers(0, 8, size=(n_samples,)).astype(np.int32)
            train_clients.append((x_syn, y_syn))

        n_val = max_samples_eval or 50
        x_val = rng.integers(0, 256, size=(n_val, image_size, image_size, 3), dtype=np.uint8)
        y_val = rng.integers(0, 8, size=(n_val,)).astype(np.int32)

        n_test = max_samples_eval or 50
        x_te = rng.integers(0, 256, size=(n_test, image_size, image_size, 3), dtype=np.uint8)
        y_te = rng.integers(0, 8, size=(n_test,)).astype(np.int32)

        return (
            VectorizedClientDataLoader(
                train_clients,
                batch_size=batch_size,
                seed=seed,
                worker_count=worker_count,
                num_threads=num_threads,
                prefetch_buffer_size=prefetch_buffer_size,
            ),
            DatasetSplit(x=x_val, y=y_val),
            DatasetSplit(x=x_te, y=y_te),
        )

    train_loader = VectorizedClientDataLoader(
        client_data,
        batch_size=batch_size,
        seed=seed,
        worker_count=worker_count,
        num_threads=num_threads,
        prefetch_buffer_size=prefetch_buffer_size,
    )
    return train_loader, DatasetSplit(x=x_val, y=y_val), DatasetSplit(x=x_test, y=y_test)


__all__ = [
    "FED_ISIC2019_CENTERS",
    "FED_ISIC2019_CLASSES",
    "create_fed_isic2019_federated",
    "resolve_fed_isic2019_dir",
]
