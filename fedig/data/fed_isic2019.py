"""FLamby Fed-ISIC-2019 loader (leave-one-center-out protocol) with ArrayRecord zero-copy streaming."""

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
# Leave-one-center-out with training-center validation (as the DomainBed protocol used for PACS): the test
# center is held out in full and every training center contributes a stratified holdout to validation.
FED_ISIC2019_PROTOCOL = "loco_train_center_val"
FED_ISIC2019_VAL_FRACTION = 0.2
FED_ISIC2019_SPLIT_SEED = 0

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


def center_holdout(
    labels: np.ndarray, center: int, val_fraction: float, split_seed: int
) -> tuple[np.ndarray, np.ndarray]:
    """Class-stratified validation holdout of one training center: returns (train_idx, val_idx).

    Depends only on (split_seed, center) and the center's labels, never on the held-out test center or the
    training seed, so a center is split identically in every leave-one-center-out experiment.
    """
    labels = np.asarray(labels)
    rng = np.random.default_rng([split_seed, center])
    val = [np.zeros(0, np.int64)]
    for c in np.unique(labels):
        idx = rng.permutation(np.flatnonzero(labels == c))
        val.append(idx[: int(round(len(idx) * val_fraction))])
    val_idx = np.sort(np.concatenate(val))
    return np.setdiff1d(np.arange(len(labels)), val_idx), val_idx


def _center_path(root: str, center: int) -> str:
    path = os.path.join(root, f"center_{center}")
    return path if os.path.isdir(path) else os.path.join(root, str(center))


def create_fed_isic2019_federated(
    test_center: int = 5,
    image_size: int = 224,
    batch_size: int = 64,
    num_clients: int | None = None,
    data_dir: str | None = None,
    max_samples_per_center: int | None = None,
    max_samples_per_client: int | None = None,
    max_samples_eval: int | None = None,
    seed: int = 42,
    val_fraction: float = FED_ISIC2019_VAL_FRACTION,
    split_seed: int = FED_ISIC2019_SPLIT_SEED,
    worker_count: int = 0,
    num_threads: int = 0,
    prefetch_buffer_size: int = 2,
) -> tuple[Any, DatasetSplit, DatasetSplit]:
    """Fed-ISIC-2019 in a leave-one-center-out protocol with training-center validation.

    * Each of the five training centers is one federated client and contributes a class-stratified
      ``val_fraction`` holdout (fixed by ``split_seed``) to a pooled validation split used for model selection.
    * The held-out ``test_center`` is used in full for testing and never for selection.

    Uses a precomputed ArrayRecord bundle when one matching the protocol, test center, image size and split
    exists (see ``scripts/convert_fed_isic2019_to_arrayrecord.py``); otherwise loads center folders in memory,
    or a random synthetic stand-in when no data is found (tests only).

    Returns:
        (train_loader, val_split, test_split)
    """
    test_center = int(test_center)
    if test_center not in FED_ISIC2019_CENTERS:
        raise ValueError(f"test_center {test_center} is not valid. Choose from: {FED_ISIC2019_CENTERS}")
    if max_samples_per_center is None and max_samples_per_client is not None:
        max_samples_per_center = max_samples_per_client

    resolved_dir = resolve_fed_isic2019_dir(data_dir)
    bundle = find_arrayrecord_bundle(
        [data_dir, resolved_dir],
        [f"fed_isic2019_center{test_center}"],
        required_meta={
            "protocol": FED_ISIC2019_PROTOCOL,
            "test_center": test_center,
            "image_size": image_size,
            "preprocess": FED_ISIC2019_PREPROCESS,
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

    train_centers = [c for c in FED_ISIC2019_CENTERS if c != test_center][:num_clients]
    has_folders = resolved_dir is not None and all(
        os.path.isdir(_center_path(resolved_dir, c)) for c in [*train_centers, test_center]
    )
    if has_folders:
        assert resolved_dir is not None

        def load(center: int, cap: int | None) -> tuple[np.ndarray, np.ndarray]:
            return _load_center_images(_center_path(resolved_dir, center), image_size=image_size, max_samples=cap)
    else:
        print("[fedig WARNING] Fed-ISIC-2019 center folders not found; using a random synthetic stand-in.")
        rng = np.random.default_rng(seed)

        def load(center: int, cap: int | None) -> tuple[np.ndarray, np.ndarray]:
            k = min(100, cap) if cap is not None else 100
            return (
                rng.integers(0, 256, size=(k, image_size, image_size, 3), dtype=np.uint8),
                rng.integers(0, len(FED_ISIC2019_CLASSES), size=(k,)).astype(np.int32),
            )

    client_data, val_x, val_y = [], [], []
    for c in train_centers:
        x_c, y_c = load(c, max_samples_per_center)
        tr_idx, va_idx = center_holdout(y_c, c, val_fraction, split_seed)
        client_data.append((x_c[tr_idx], y_c[tr_idx]))
        val_x.append(x_c[va_idx])
        val_y.append(y_c[va_idx])
    x_test, y_test = load(test_center, max_samples_eval)
    val_split = DatasetSplit(x=np.concatenate(val_x)[:max_samples_eval], y=np.concatenate(val_y)[:max_samples_eval])

    train_loader = VectorizedClientDataLoader(
        client_data,
        batch_size=batch_size,
        seed=seed,
        worker_count=worker_count,
        num_threads=num_threads,
        prefetch_buffer_size=prefetch_buffer_size,
    )
    return train_loader, val_split, DatasetSplit(x=x_test, y=y_test)


__all__ = [
    "FED_ISIC2019_CENTERS",
    "FED_ISIC2019_PROTOCOL",
    "FED_ISIC2019_SPLIT_SEED",
    "FED_ISIC2019_VAL_FRACTION",
    "center_holdout",
    "FED_ISIC2019_CLASSES",
    "create_fed_isic2019_federated",
    "resolve_fed_isic2019_dir",
]
