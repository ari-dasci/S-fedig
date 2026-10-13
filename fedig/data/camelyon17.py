"""In-memory CAMELYON17-WILDS Dataset loader for federated domain generalization."""

import csv
import os

import numpy as np
from PIL import Image

from fedig.data.base import DatasetSplit, VectorizedClientDataLoader, holdout_validation

CAMELYON17_CENTERS = [0, 1, 2, 3, 4]
DEFAULT_TEST_CENTER = 2  # WILDS official test hospital
DEFAULT_VAL_CENTER = 1  # WILDS official validation hospital
DEFAULT_TRAIN_CENTERS = [0, 3, 4]  # WILDS official training hospitals (K=3)

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

_DEFAULT_CAMELYON17_PATHS = [
    "./data/camelyon17_v1.0",
    "./data/camelyon17",
    "./data",
    os.path.expanduser("~/data/camelyon17_v1.0"),
    os.path.expanduser("~/data/camelyon17"),
    os.path.expanduser("~/camelyon17_v1.0"),
    os.path.expanduser("~/camelyon17"),
    os.path.expanduser("~/Documentos/camelyon17_v1.0"),
    os.path.expanduser("~/Documentos/camelyon17"),
    os.path.expanduser("~/Documentos/datasets/camelyon17_v1.0"),
    os.path.expanduser("~/Documentos/datasets/camelyon17"),
]


def _find_camelyon17_meta_dir(base: str, max_depth: int = 2) -> str | None:
    """Check if base or any subfolder down to max_depth contains metadata.csv or data/*.parquet."""
    if not os.path.isdir(base):
        return None
    if os.path.isfile(os.path.join(base, "metadata.csv")):
        return base
    data_sub = os.path.join(base, "data")
    if os.path.isdir(data_sub) and any(f.endswith(".parquet") for f in os.listdir(data_sub)):
        return base
    if any(f.endswith(".parquet") for f in os.listdir(base) if os.path.isfile(os.path.join(base, f))):
        return base
    if max_depth <= 0:
        return None
    try:
        subdirs = sorted(os.listdir(base))
    except OSError:
        return None
    for sub in subdirs:
        sub_p = os.path.join(base, sub)
        if os.path.isdir(sub_p):
            found = _find_camelyon17_meta_dir(sub_p, max_depth - 1)
            if found is not None:
                return found
    return None


def resolve_camelyon17_dir(custom_path: str | None = None) -> str | None:
    """Find valid Camelyon17 directory containing metadata.csv."""
    candidates = []
    if custom_path:
        expanded_custom = os.path.abspath(os.path.expanduser(custom_path))
        candidates.extend(
            [
                expanded_custom,
                os.path.join(expanded_custom, "camelyon17_v1.0"),
                os.path.join(expanded_custom, "camelyon17"),
            ]
        )
    for env_var in ["DATA_DIR", "FEDIG_DATA_DIR", "FEDDACI_DATA_DIR"]:
        env_val = os.environ.get(env_var)
        if env_val:
            expanded_env = os.path.abspath(os.path.expanduser(env_val))
            candidates.extend(
                [
                    os.path.join(expanded_env, "camelyon17_v1.0"),
                    os.path.join(expanded_env, "camelyon17"),
                    expanded_env,
                ]
            )
    candidates.extend(_DEFAULT_CAMELYON17_PATHS)

    for p in candidates:
        if p and os.path.isdir(p):
            found = _find_camelyon17_meta_dir(p, max_depth=2)
            if found is not None:
                return found
    return None


def resolve_camelyon17_embeddings_file(data_dir: str | None = None) -> str | None:
    """Find pre-extracted Camelyon17 feature embeddings npz file if present."""
    targets = [
        "camelyon17_densenet121.npz",
        "camelyon17_resnet50.npz",
        "camelyon17_features.npz",
    ]
    candidate_dirs = []
    if data_dir is not None:
        candidate_dirs.append(data_dir)
        candidate_dirs.append(os.path.join(data_dir, "camelyon17_v1.0"))
        candidate_dirs.append(os.path.join(data_dir, "camelyon17"))
        resolved_dir = resolve_camelyon17_dir(data_dir)
        if resolved_dir:
            candidate_dirs.append(resolved_dir)
            candidate_dirs.append(os.path.dirname(resolved_dir))

    resolved_dir = resolve_camelyon17_dir(None)
    if resolved_dir:
        candidate_dirs.append(resolved_dir)
        candidate_dirs.append(os.path.dirname(resolved_dir))
    candidate_dirs.extend(["data", "./data/camelyon17_v1.0", "./data/camelyon17"])

    for d in candidate_dirs:
        for t in targets:
            full_path = os.path.join(d, t)
            if os.path.isfile(full_path):
                return os.path.abspath(full_path)
    return None


def _resolve_patch_file(base_dir: str, rel_filename: str) -> str | None:
    """Resolve full patch image path handling potential nested directory roots."""
    candidates = [
        os.path.join(base_dir, rel_filename),
        os.path.join(base_dir, "camelyon17_v1.0", rel_filename),
        os.path.join(os.path.dirname(base_dir), rel_filename),
    ]
    for c in candidates:
        if os.path.isfile(c):
            return c
    return None


def _load_camelyon17_metadata(base_dir: str) -> list[dict]:
    """Read metadata.csv into list of row dictionaries."""
    meta_path = os.path.join(base_dir, "metadata.csv")
    if not os.path.isfile(meta_path):
        return []
    rows = []
    with open(meta_path, mode="r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for r in reader:
            rows.append(r)
    return rows


def _load_center_samples(
    base_dir: str,
    rows: list[dict],
    image_size: int,
    max_samples: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load and preprocess images, labels, and slide IDs for a specific set of rows."""
    images = []
    labels = []
    slides = []

    for r in rows:
        patient = r.get("patient", "")
        node = r.get("node", "")
        x_coord = r.get("x_coord", "")
        y_coord = r.get("y_coord", "")

        # Standard WILDS filename format
        rel_path = (
            f"patches/patient_{patient}_node_{node}/patch_patient_{patient}_node_{node}_x_{x_coord}_y_{y_coord}.png"
        )
        img_p = _resolve_patch_file(base_dir, rel_path)

        if img_p is None:
            # Fallback to direct img_filename if present in CSV
            if "img_filename" in r:
                img_p = _resolve_patch_file(base_dir, r["img_filename"])

        if img_p is None or not os.path.isfile(img_p):
            continue

        try:
            with Image.open(img_p) as img:
                img_rgb = img.convert("RGB")
                if img_rgb.size != (image_size, image_size):
                    img_rgb = img_rgb.resize((image_size, image_size))
                arr = np.asarray(img_rgb, dtype=np.float32) / 255.0
                arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
                images.append(arr)
                labels.append(int(r.get("tumor", r.get("y", 0))))
                slides.append(int(r.get("slide", 0)))
        except Exception:
            continue

        if max_samples is not None and len(images) >= max_samples:
            break

    if len(images) == 0:
        return (
            np.zeros((0, image_size, image_size, 3), dtype=np.float32),
            np.zeros((0,), dtype=np.int32),
            np.zeros((0,), dtype=np.int32),
        )

    return (
        np.asarray(images, dtype=np.float32),
        np.asarray(labels, dtype=np.int32),
        np.asarray(slides, dtype=np.int32),
    )


def _find_parquet_files(base_dir: str, prefix: str) -> list[str]:
    """Find all parquet files matching prefix (e.g. 'train-', 'validation-', 'test-')."""
    candidates = []
    dirs_to_check = [base_dir, os.path.join(base_dir, "data")]
    for d in dirs_to_check:
        if os.path.isdir(d):
            try:
                for f in sorted(os.listdir(d)):
                    if f.startswith(prefix) and f.endswith(".parquet"):
                        candidates.append(os.path.join(d, f))
            except OSError:
                continue
    return candidates


def _load_center_samples_parquet(
    parquet_files: list[str],
    center: int,
    image_size: int,
    max_samples: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load and preprocess images from Hugging Face parquet shards for a given hospital center."""
    try:
        import io

        import pyarrow.parquet as pq
    except ImportError as err:
        raise ImportError(
            "pyarrow is required to load CAMELYON17 parquet shards. "
            "Please install it in your environment (e.g. `uv add pyarrow` or `pip install pyarrow`)."
        ) from err

    images = []
    labels = []
    slides = []

    for pf in parquet_files:
        try:
            table = pq.read_table(pf, columns=["image", "label", "center", "slide"])
        except Exception:
            continue

        center_col = table["center"]
        label_col = table["label"]
        slide_col = table["slide"]
        image_col = table["image"]

        for i in range(table.num_rows):
            if center_col[i].as_py() != center:
                continue

            raw_img = image_col[i]
            # Hugging Face image struct contains 'bytes'
            b = raw_img["bytes"].as_py() if hasattr(raw_img, "__getitem__") else raw_img.as_py()
            try:
                with Image.open(io.BytesIO(b)) as img:
                    img_rgb = img.convert("RGB")
                    if img_rgb.size != (image_size, image_size):
                        img_rgb = img_rgb.resize((image_size, image_size))
                    arr = np.asarray(img_rgb, dtype=np.float32) / 255.0
                    arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
                    images.append(arr)
                    labels.append(int(label_col[i].as_py()))
                    slides.append(int(slide_col[i].as_py()))
            except Exception:
                continue

            if max_samples is not None and len(images) >= max_samples:
                break

        if max_samples is not None and len(images) >= max_samples:
            break

    if len(images) == 0:
        return (
            np.zeros((0, image_size, image_size, 3), dtype=np.float32),
            np.zeros((0,), dtype=np.int32),
            np.zeros((0,), dtype=np.int32),
        )

    return (
        np.asarray(images, dtype=np.float32),
        np.asarray(labels, dtype=np.int32),
        np.asarray(slides, dtype=np.int32),
    )


def create_camelyon17_federated(
    test_center: int = DEFAULT_TEST_CENTER,
    val_center: int = DEFAULT_VAL_CENTER,
    image_size: int = 96,
    batch_size: int = 64,
    num_clients: int | None = None,
    data_dir: str | None = None,
    max_samples_per_client: int | None = None,
    max_samples_eval: int | None = None,
    seed: int = 42,
    val_fraction: float = 0.0,
    use_embeddings: bool = False,
    worker_count: int = 0,
    num_threads: int = 0,
    prefetch_buffer_size: int = 2,
) -> tuple[VectorizedClientDataLoader, DatasetSplit, DatasetSplit]:
    """Load CAMELYON17-WILDS dataset and partition across federated hospital clients.

    Canonical WILDS Benchmark partitioning:
        - Training Clients (K=3): Hospitals 0, 3, and 4
        - Validation Split: Hospital 1 (OOD model selection & tuning)
        - Test Split: Hospital 2 (OOD final generalization evaluation)

    Args:
        test_center: Center ID to hold out for OOD testing (default: 2).
        val_center: Center ID to hold out for OOD validation (default: 1).
        image_size: Spatial resolution for resizing (default: 96, matches WILDS native).
        batch_size: Minibatch size per client.
        num_clients: Number of federated training clients (default: 3, one per hospital).
        data_dir: Directory containing metadata.csv and patches/ or pre-extracted embeddings.
        max_samples_per_client: Optional cap per training client for fast development.
        max_samples_eval: Optional cap for validation and test splits.
        seed: Random seed for data loader and sampling.
        val_fraction: Optional fraction of client training data to additionally hold out
            for in-distribution validation. If 0.0 (default), uses official val_center.
        use_embeddings: If True and embeddings npz exists, load pre-extracted features.
        worker_count: Number of worker processes for Grain.
        num_threads: Number of background threads for Grain prefetching.
        prefetch_buffer_size: Buffer size for Grain prefetching.

    Returns:
        (train_loader, val_split, test_split)
    """
    emb_path = resolve_camelyon17_embeddings_file(data_dir)
    if use_embeddings and emb_path:
        with np.load(emb_path) as data:
            # Expected keys: x_train_0, y_train_0, ..., x_val, y_val, x_test, y_test
            # or x_centers, y_centers
            train_clients = []
            target_n_clients = num_clients or 3
            if "x_0" in data and "y_0" in data:
                for k in range(target_n_clients):
                    x_k = data.get(f"x_{k}", np.zeros((0, 1024), dtype=np.float32))
                    y_k = data.get(f"y_{k}", np.zeros((0,), dtype=np.int32))
                    if max_samples_per_client is not None:
                        x_k, y_k = x_k[:max_samples_per_client], y_k[:max_samples_per_client]
                    train_clients.append((x_k, y_k))
                val_x = data.get("x_val", np.zeros((0, 1024), dtype=np.float32))
                val_y = data.get("y_val", np.zeros((0,), dtype=np.int32))
                test_x = data.get("x_test", np.zeros((0, 1024), dtype=np.float32))
                test_y = data.get("y_test", np.zeros((0,), dtype=np.int32))
                val_split = DatasetSplit(x=val_x, y=val_y)
                test_split = DatasetSplit(x=test_x, y=test_y)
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

    resolved_dir = resolve_camelyon17_dir(data_dir)

    if resolved_dir is None:
        # Fallback synthetic CAMELYON17 dataset for offline testing and fast CI
        rng = np.random.default_rng(seed)
        n_clients = num_clients if num_clients is not None else 3
        train_clients = []
        for _ in range(n_clients):
            n_samples = max_samples_per_client or 200
            x_syn = rng.normal(size=(n_samples, image_size, image_size, 3)).astype(np.float32)
            y_syn = rng.integers(0, 2, size=(n_samples,)).astype(np.int32)
            train_clients.append((x_syn, y_syn))

        n_val = max_samples_eval or 100
        x_val = rng.normal(size=(n_val, image_size, image_size, 3)).astype(np.float32)
        y_val = rng.integers(0, 2, size=(n_val,)).astype(np.int32)
        val_split = DatasetSplit(x=x_val, y=y_val)

        n_test = max_samples_eval or 100
        x_te = rng.normal(size=(n_test, image_size, image_size, 3)).astype(np.float32)
        y_te = rng.integers(0, 2, size=(n_test,)).astype(np.int32)
        test_split = DatasetSplit(x=x_te, y=y_te)

        if val_fraction > 0:
            train_clients, extra_val = holdout_validation(train_clients, val_fraction, seed)
            val_split = DatasetSplit(
                x=np.concatenate([val_split.x, extra_val.x], axis=0),
                y=np.concatenate([val_split.y, extra_val.y], axis=0),
            )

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

    # Check if directory contains Hugging Face parquet shards
    train_parquet = _find_parquet_files(resolved_dir, "train-")
    val_parquet = _find_parquet_files(resolved_dir, "validation-")
    test_parquet = _find_parquet_files(resolved_dir, "test-")
    has_parquet = len(train_parquet) > 0 or len(test_parquet) > 0

    if has_parquet:
        training_centers = [c for c in CAMELYON17_CENTERS if c != test_center and c != val_center]
        if num_clients is not None and num_clients < len(training_centers):
            training_centers = training_centers[:num_clients]

        raw_clients: list[tuple[np.ndarray, np.ndarray]] = []
        for c in training_centers:
            x_c, y_c, _ = _load_center_samples_parquet(
                parquet_files=train_parquet,
                center=c,
                image_size=image_size,
                max_samples=max_samples_per_client,
            )
            if len(x_c) == 0:
                raise RuntimeError(
                    f"CAMELYON17 loader found 0 samples for hospital center {c} in {resolved_dir}. "
                    "Ensure parquet shards in data/ are downloaded and valid."
                )
            raw_clients.append((x_c, y_c))

        if num_clients is not None and num_clients > len(raw_clients) and len(raw_clients) > 0:
            sub_clients: list[tuple[np.ndarray, np.ndarray]] = []
            clients_per_center = int(np.ceil(num_clients / len(raw_clients)))
            for x_c, y_c in raw_clients:
                if len(x_c) == 0:
                    continue
                splits_x = np.array_split(x_c, clients_per_center)
                splits_y = np.array_split(y_c, clients_per_center)
                for sx, sy in zip(splits_x, splits_y):
                    if len(sub_clients) < num_clients:
                        sub_clients.append((sx, sy))
            raw_clients = sub_clients

        eval_cap = (
            max_samples_eval
            if max_samples_eval is not None
            else (max_samples_per_client * 2 if max_samples_per_client is not None else None)
        )

        x_val, y_val, groups_val = _load_center_samples_parquet(
            parquet_files=val_parquet if len(val_parquet) > 0 else train_parquet,
            center=val_center,
            image_size=image_size,
            max_samples=eval_cap,
        )
        val_split = DatasetSplit(x=x_val, y=y_val, groups=groups_val)

        x_test, y_test, groups_test = _load_center_samples_parquet(
            parquet_files=test_parquet if len(test_parquet) > 0 else train_parquet,
            center=test_center,
            image_size=image_size,
            max_samples=eval_cap,
        )
        test_split = DatasetSplit(x=x_test, y=y_test, groups=groups_test)

        if val_fraction > 0:
            raw_clients, extra_val = holdout_validation(raw_clients, val_fraction, seed)
            if len(extra_val.x) > 0:
                if len(val_split.x) > 0:
                    val_split = DatasetSplit(
                        x=np.concatenate([val_split.x, extra_val.x], axis=0),
                        y=np.concatenate([val_split.y, extra_val.y], axis=0),
                    )
                else:
                    val_split = extra_val

        return (
            VectorizedClientDataLoader(
                raw_clients,
                batch_size=batch_size,
                seed=seed,
                worker_count=worker_count,
                num_threads=num_threads,
                prefetch_buffer_size=prefetch_buffer_size,
            ),
            val_split,
            test_split,
        )

    # Load from disk metadata.csv
    rows = _load_camelyon17_metadata(resolved_dir)

    # Group rows by center
    rows_by_center: dict[int, list[dict]] = {c: [] for c in CAMELYON17_CENTERS}
    for r in rows:
        try:
            c = int(r["center"])
            if c in rows_by_center:
                rows_by_center[c].append(r)
        except (KeyError, ValueError):
            continue

    # Training centers: default [0, 3, 4]
    training_centers = [c for c in CAMELYON17_CENTERS if c != test_center and c != val_center]

    # Handle client count
    if num_clients is not None and num_clients < len(training_centers):
        training_centers = training_centers[:num_clients]

    raw_clients: list[tuple[np.ndarray, np.ndarray]] = []
    for c in training_centers:
        c_rows = rows_by_center.get(c, [])
        x_c, y_c, _ = _load_center_samples(
            base_dir=resolved_dir,
            rows=c_rows,
            image_size=image_size,
            max_samples=max_samples_per_client,
        )
        raw_clients.append((x_c, y_c))

    # If requested more clients than centers, sub-partition each center's data
    if num_clients is not None and num_clients > len(raw_clients) and len(raw_clients) > 0:
        sub_clients: list[tuple[np.ndarray, np.ndarray]] = []
        clients_per_center = int(np.ceil(num_clients / len(raw_clients)))
        for x_c, y_c in raw_clients:
            if len(x_c) == 0:
                continue
            splits_x = np.array_split(x_c, clients_per_center)
            splits_y = np.array_split(y_c, clients_per_center)
            for sx, sy in zip(splits_x, splits_y):
                if len(sub_clients) < num_clients:
                    sub_clients.append((sx, sy))
        raw_clients = sub_clients

    eval_cap = (
        max_samples_eval
        if max_samples_eval is not None
        else (max_samples_per_client * 2 if max_samples_per_client is not None else None)
    )

    # Load validation split (Hospital val_center)
    val_rows = rows_by_center.get(val_center, [])
    x_val, y_val, groups_val = _load_center_samples(
        base_dir=resolved_dir,
        rows=val_rows,
        image_size=image_size,
        max_samples=eval_cap,
    )
    val_split = DatasetSplit(x=x_val, y=y_val, groups=groups_val)

    # Load test split (Hospital test_center)
    test_rows = rows_by_center.get(test_center, [])
    x_test, y_test, groups_test = _load_center_samples(
        base_dir=resolved_dir,
        rows=test_rows,
        image_size=image_size,
        max_samples=eval_cap,
    )
    test_split = DatasetSplit(x=x_test, y=y_test, groups=groups_test)

    # Optional in-distribution holdout validation
    if val_fraction > 0:
        raw_clients, extra_val = holdout_validation(raw_clients, val_fraction, seed)
        if len(extra_val.x) > 0:
            if len(val_split.x) > 0:
                val_split = DatasetSplit(
                    x=np.concatenate([val_split.x, extra_val.x], axis=0),
                    y=np.concatenate([val_split.y, extra_val.y], axis=0),
                )
            else:
                val_split = extra_val

    loader = VectorizedClientDataLoader(
        raw_clients,
        batch_size=batch_size,
        seed=seed,
        worker_count=worker_count,
        num_threads=num_threads,
        prefetch_buffer_size=prefetch_buffer_size,
    )
    return loader, val_split, test_split
