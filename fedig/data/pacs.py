"""In-memory PACS Dataset loader for federated domain generalization."""

import concurrent.futures
import os
from typing import Any

import grain.python as grain
import numpy as np
from PIL import Image

from fedig.data.base import DatasetSplit, FederatedBatch, VectorizedClientDataLoader, holdout_validation
from fedig.data.fl_datasource import FLRoundDataSource, decode_image_record, make_image_decoder
from fedig.data.loader import build_fl_dataloader
from fedig.data.partitioners import PrecomputedCSRPartitioner

PACS_DOMAINS = ["art_painting", "cartoon", "photo", "sketch"]
PACS_CLASSES = ["dog", "elephant", "giraffe", "guitar", "horse", "house", "person"]
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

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
    image_size: int = 64,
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


def create_pacs_federated(
    test_domain: str = "cartoon",
    image_size: int = 64,
    batch_size: int = 64,
    num_clients: int | None = None,
    data_dir: str | None = None,
    max_samples_per_domain: int | None = None,
    max_samples_eval: int | None = None,
    seed: int = 42,
    val_fraction: float = 0.2,
    val_source: str = "target",
    worker_count: int = 0,
    num_threads: int = 0,
    prefetch_buffer_size: int = 2,
) -> tuple[Any, DatasetSplit, DatasetSplit]:
    """Load PACS dataset where each training domain is one client.

    Supports precomputed ArrayRecord format for zero-copy H100 feeding,
    with automatic fallback to in-memory directory loading or synthetic testing.

    Args:
        test_domain: One of PACS_DOMAINS to hold out for testing (default: cartoon).
        image_size: Spatial resolution for resizing (e.g. 64 for fast runs, 224 for full).
        batch_size: Minibatch size per client.
        num_clients: Optional limit on the number of clients (domains).
        data_dir: Optional directory override.
        max_samples_per_domain: Optional cap for fast development.
        max_samples_eval: Optional cap for validation and test samples.
        seed: Random seed.
        val_fraction: Fraction held out for validation (from test domain if val_source='target',
            or from training domains if val_source='train').
        val_source: Source of validation split ('target' for held-out from test domain,
            'train' for pooled from training domains).
        worker_count: Number of worker processes for Grain.
        num_threads: Number of background threads for Grain prefetching.
        prefetch_buffer_size: Buffer size for Grain prefetching.

    Returns:
        (train_loader, val_split, test_split)
    """
    resolved_dir = resolve_pacs_dir(data_dir)

    # 1. Check for precomputed ArrayRecord files (H100 high-performance out-of-core pipeline)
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
            f"pacs_{test_domain.lower()}_train.arrayrecord",
            "pacs_train.arrayrecord",
            "train.arrayrecord",
        ]
        c_candidates = [
            f"pacs_{test_domain.lower()}_partition.npz",
            "pacs_partition.npz",
            "pacs_train_csr.npz",
            "partition.npz",
            "train_csr.npz",
        ]
        t_ar = _find_ar_file(d, t_candidates)
        c_npz = _find_ar_file(d, c_candidates)

        if t_ar and c_npz:
            match_ok = True
            try:
                part_meta = np.load(c_npz, allow_pickle=True)
                if "test_domain" in part_meta:
                    saved_td = str(part_meta["test_domain"]).lower()
                    if saved_td != test_domain.lower():
                        match_ok = False
                if "image_size" in part_meta:
                    saved_sz = int(part_meta["image_size"])
                    if saved_sz != image_size:
                        match_ok = False
                if "val_source" in part_meta:
                    saved_vs = str(part_meta["val_source"]).lower()
                    if saved_vs != val_source.lower():
                        match_ok = False
            except Exception:
                pass

            if not match_ok:
                continue

            train_ar, train_csr = t_ar, c_npz
            v_candidates = [
                f"pacs_{test_domain.lower()}_val.arrayrecord",
                "pacs_val.arrayrecord",
                "val.arrayrecord",
            ]
            t_candidates_split = [
                f"pacs_{test_domain.lower()}_test.arrayrecord",
                "pacs_test.arrayrecord",
                "test.arrayrecord",
            ]
            val_ar = _find_ar_file(d, v_candidates)
            test_ar = _find_ar_file(d, t_candidates_split)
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

        # Attach sample_batch for backward compatibility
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

    if resolved_dir is None:
        # Fallback synthetic PACS dataset for testing
        rng = np.random.default_rng(seed)
        train_clients = []
        n_clients = num_clients if num_clients is not None else 3
        for i in range(n_clients):
            n_samples = max_samples_per_domain or 200
            x_syn = rng.normal(size=(n_samples, image_size, image_size, 3)).astype(np.float32)
            y_syn = rng.integers(0, 7, size=(n_samples,)).astype(np.int32)
            train_clients.append((x_syn, y_syn))
        n_test = max_samples_per_domain or 100
        x_te = rng.normal(size=(n_test, image_size, image_size, 3)).astype(np.float32)
        y_te = rng.integers(0, 7, size=(n_test,)).astype(np.int32)
        if val_source == "target" and val_fraction > 0 and n_test > 1:
            n_val = int(round(n_test * val_fraction))
            perm = rng.permutation(n_test)
            val_split = DatasetSplit(x=x_te[perm[:n_val]], y=y_te[perm[:n_val]])
            test_split = DatasetSplit(x=x_te[perm[n_val:]], y=y_te[perm[n_val:]])
        else:
            train_clients, val_split = holdout_validation(train_clients, val_fraction, seed)
            test_split = DatasetSplit(x=x_te, y=y_te)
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
            test_split,
        )

    try:
        subdirs_map = {d.lower(): d for d in os.listdir(resolved_dir) if os.path.isdir(os.path.join(resolved_dir, d))}
    except OSError:
        subdirs_map = {}

    train_domains = [d for d in PACS_DOMAINS if d.lower() != test_domain.lower()]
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

    if val_source == "target" and val_fraction > 0 and len(x_test) > 1:
        rng = np.random.default_rng(seed)
        n_test = len(x_test)
        n_val = int(round(n_test * val_fraction))
        perm = rng.permutation(n_test)
        val_split = DatasetSplit(x=x_test[perm[:n_val]], y=y_test[perm[:n_val]])
        test_split = DatasetSplit(x=x_test[perm[n_val:]], y=y_test[perm[n_val:]])
    else:
        client_data, val_split = holdout_validation(client_data, val_fraction, seed)
        test_split = DatasetSplit(x=x_test, y=y_test)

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
    "IMAGENET_MEAN",
    "IMAGENET_STD",
    "PACS_CLASSES",
    "PACS_DOMAINS",
    "create_pacs_federated",
    "resolve_pacs_dir",
]
