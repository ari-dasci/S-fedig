"""FLamby Fed-ISIC-2019 Dataset loader with ArrayRecord zero-copy streaming."""

import concurrent.futures
import os
from typing import Any

import grain.python as grain
import numpy as np
from PIL import Image

from fedig.data.base import DatasetSplit, FederatedBatch, VectorizedClientDataLoader
from fedig.data.fl_datasource import (
    FLRoundDataSource,
    decode_image_record,
    make_image_decoder,
)
from fedig.data.loader import build_fl_dataloader
from fedig.data.partitioners import PrecomputedCSRPartitioner

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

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
                    img_rgb = img.convert("RGB").resize((image_size, image_size))
                    images.append(np.asarray(img_rgb, dtype=np.uint8))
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

    # 1. Check for precomputed ArrayRecord files (H100 high-performance pipeline)
    def _find_ar_file(dir_path: str, candidates: list[str]) -> str | None:
        for n in candidates:
            p = os.path.join(dir_path, n)
            if os.path.isfile(p):
                return p
        return None

    def _load_ar_split(ar_path: str, max_samples: int | None = None) -> DatasetSplit:
        src = grain.ArrayRecordDataSource(ar_path)
        n = len(src) if max_samples is None else min(len(src), max_samples)
        if n == 0:
            return DatasetSplit(
                x=np.empty((0, image_size, image_size, 3), dtype=np.uint8),
                y=np.empty((0,), dtype=np.int32),
            )

        imgs = np.empty((n, image_size, image_size, 3), dtype=np.uint8)
        lbls = np.empty(n, dtype=np.int32)

        def _read_range(r: tuple[int, int]) -> None:
            start, end = r
            for i in range(start, end):
                rec = decode_image_record(src[i], shape=(image_size, image_size, 3))
                imgs[i] = rec["x"]
                lbls[i] = rec["y"]

        chunk_size = 500
        ranges = [(i, min(i + chunk_size, n)) for i in range(0, n, chunk_size)]
        workers = min(16, os.cpu_count() or 4)
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            list(ex.map(_read_range, ranges))

        return DatasetSplit(x=imgs, y=lbls)

    search_dirs = [d for d in [data_dir, resolved_dir] if d is not None and os.path.isdir(d)]
    train_ar, train_csr, val_ar, test_ar = None, None, None, None
    for d in search_dirs:
        t_candidates = [
            f"fed_isic2019_center{test_center}_train.arrayrecord",
            "fed_isic2019_train.arrayrecord",
            "train.arrayrecord",
        ]
        c_candidates = [
            f"fed_isic2019_center{test_center}_partition.npz",
            "fed_isic2019_partition.npz",
            "partition.npz",
        ]
        t_ar = _find_ar_file(d, t_candidates)
        c_npz = _find_ar_file(d, c_candidates)

        if t_ar and c_npz:
            match_ok = True
            try:
                part_meta = np.load(c_npz, allow_pickle=True)
                if "test_center" in part_meta:
                    saved_tc = int(part_meta["test_center"])
                    if saved_tc != test_center:
                        match_ok = False
                if "val_center" in part_meta:
                    saved_vc = int(part_meta["val_center"])
                    if saved_vc != val_center:
                        match_ok = False
                if "image_size" in part_meta:
                    saved_sz = int(part_meta["image_size"])
                    if saved_sz != image_size:
                        match_ok = False
            except Exception:
                pass

            if not match_ok:
                continue

            train_ar, train_csr = t_ar, c_npz
            v_candidates = [
                f"fed_isic2019_center{test_center}_val.arrayrecord",
                "fed_isic2019_val.arrayrecord",
                "val.arrayrecord",
            ]
            te_candidates = [
                f"fed_isic2019_center{test_center}_test.arrayrecord",
                "fed_isic2019_test.arrayrecord",
                "test.arrayrecord",
            ]
            val_ar = _find_ar_file(d, v_candidates)
            test_ar = _find_ar_file(d, te_candidates)
            break

    if train_ar and train_csr:
        csr_part = PrecomputedCSRPartitioner(train_csr)
        fl_source = FLRoundDataSource(
            array_record_paths=train_ar,
            partitioner=csr_part,
            decode_fn=make_image_decoder((image_size, image_size, 3), np.uint8),
            clients_per_round=min(num_clients or csr_part.num_clients, csr_part.num_clients),
            local_steps=1,
            batch_size=batch_size,
            num_rounds=100_000,
            seed=seed,
            squeeze_steps=True,
            reader_threads=num_threads or 8,
        )
        ar_loader = build_fl_dataloader(
            cohort_source=fl_source,
            worker_count=worker_count if worker_count is not None else 4,
            worker_buffer_size=prefetch_buffer_size,
        )
        ar_loader.num_clients = fl_source.clients_per_round

        # Attach sample_batch and close for compatibility
        _iter = iter(ar_loader)

        def _sample_batch() -> FederatedBatch:
            b = next(_iter)
            if isinstance(b, dict):
                return FederatedBatch(x=b["x"], y=b["y"])
            return b

        def _close() -> None:
            if hasattr(_iter, "close"):
                try:
                    _iter.close()
                except Exception:
                    pass

        ar_loader.sample_batch = _sample_batch
        ar_loader.close = _close

        v_split = (
            _load_ar_split(val_ar, max_samples_eval)
            if val_ar
            else DatasetSplit(
                x=np.empty((0, image_size, image_size, 3), dtype=np.uint8), y=np.empty((0,), dtype=np.int32)
            )
        )
        t_split = (
            _load_ar_split(test_ar, max_samples_eval)
            if test_ar
            else DatasetSplit(
                x=np.empty((0, image_size, image_size, 3), dtype=np.uint8), y=np.empty((0,), dtype=np.int32)
            )
        )
        return ar_loader, v_split, t_split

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
    "IMAGENET_MEAN",
    "IMAGENET_STD",
    "create_fed_isic2019_federated",
    "resolve_fed_isic2019_dir",
]
