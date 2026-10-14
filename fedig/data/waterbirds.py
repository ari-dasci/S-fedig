"""In-memory Waterbirds Dataset loader with Beta-skew federated partitioning."""

import csv
import os

import numpy as np
from PIL import Image

from fedig.data.base import DatasetSplit, VectorizedClientDataLoader

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

_DEFAULT_WATERBIRDS_PATHS = [
    "./data/waterbird_complete95_forest2water2",
    "./data/waterbirds/waterbird_complete95_forest2water2",
    "./data/waterbirds",
    "./data",
    os.path.expanduser("~/data/waterbird_complete95_forest2water2"),
    os.path.expanduser("~/data/waterbirds/waterbird_complete95_forest2water2"),
    os.path.expanduser("~/data/waterbirds"),
    os.path.expanduser("~/Documentos/waterbirds/waterbird_complete95_forest2water2"),
    os.path.expanduser("~/Documentos/waterbirds"),
    os.path.expanduser("~/Documentos/datasets/waterbirds"),
]


def _find_waterbirds_meta_dir(base: str, max_depth: int = 2) -> str | None:
    """Check if base or any subfolder down to max_depth contains metadata.csv."""
    if not os.path.isdir(base):
        return None
    if os.path.isfile(os.path.join(base, "metadata.csv")):
        return base
    if max_depth <= 0:
        return None
    for sub in sorted(os.listdir(base)):
        sub_p = os.path.join(base, sub)
        if os.path.isdir(sub_p):
            found = _find_waterbirds_meta_dir(sub_p, max_depth - 1)
            if found is not None:
                return found
    return None


def resolve_waterbirds_dir(custom_path: str | None = None) -> str | None:
    """Find valid Waterbirds directory containing metadata.csv."""
    candidates = []
    if custom_path:
        expanded_custom = os.path.abspath(os.path.expanduser(custom_path))
        candidates.extend(
            [
                expanded_custom,
                os.path.join(expanded_custom, "waterbird_complete95_forest2water2"),
                os.path.join(expanded_custom, "waterbirds"),
                os.path.join(expanded_custom, "waterbirds", "waterbird_complete95_forest2water2"),
                os.path.join(expanded_custom, "waterbirds_v1.0"),
                os.path.join(expanded_custom, "waterbirds_v1.0", "waterbird_complete95_forest2water2"),
            ]
        )
    for env_var in ["DATA_DIR", "FEDIG_DATA_DIR", "FEDDACI_DATA_DIR"]:
        env_val = os.environ.get(env_var)
        if env_val:
            expanded_env = os.path.abspath(os.path.expanduser(env_val))
            candidates.extend(
                [
                    os.path.join(expanded_env, "waterbird_complete95_forest2water2"),
                    os.path.join(expanded_env, "waterbirds"),
                    os.path.join(expanded_env, "waterbirds", "waterbird_complete95_forest2water2"),
                    os.path.join(expanded_env, "waterbirds_v1.0"),
                    expanded_env,
                ]
            )
    candidates.extend(_DEFAULT_WATERBIRDS_PATHS)

    for p in candidates:
        if p and os.path.isdir(p):
            found = _find_waterbirds_meta_dir(p, max_depth=2)
            if found is not None:
                return found
    return None


def _resolve_image_file(base_dir: str, rel_filename: str) -> str | None:
    """Resolve full image path handling nested archive directories."""
    candidates = [
        os.path.join(base_dir, rel_filename),
        os.path.join(base_dir, "waterbird_complete95_forest2water2", rel_filename),
        os.path.join(os.path.dirname(base_dir), rel_filename),
    ]
    # If rel_filename starts with waterbird_complete95_forest2water2/
    prefix = "waterbird_complete95_forest2water2/"
    if rel_filename.startswith(prefix):
        stripped = rel_filename[len(prefix) :]
        candidates.append(os.path.join(base_dir, stripped))
    for c in candidates:
        if os.path.isfile(c):
            return c
    return None


def resolve_waterbirds_embeddings_file(data_dir: str | None = None) -> str | None:
    """Find pre-extracted ResNet-50 embeddings npz file if present."""
    if data_dir is not None:
        candidates = [
            os.path.join(data_dir, "waterbirds_resnet50.npz"),
            os.path.join(data_dir, "waterbirds", "waterbirds_resnet50.npz"),
        ]
        resolved_dir = resolve_waterbirds_dir(data_dir)
        if resolved_dir:
            candidates.append(os.path.join(resolved_dir, "waterbirds_resnet50.npz"))
            candidates.append(os.path.join(os.path.dirname(resolved_dir), "waterbirds_resnet50.npz"))
        for c in candidates:
            if os.path.isfile(c):
                return os.path.abspath(c)
        return None

    candidates = [
        "data/waterbirds_resnet50.npz",
        os.path.join(os.path.dirname(__file__), "../../data/waterbirds_resnet50.npz"),
    ]
    resolved_dir = resolve_waterbirds_dir(None)
    if resolved_dir:
        candidates.append(os.path.join(resolved_dir, "waterbirds_resnet50.npz"))
        candidates.append(os.path.join(os.path.dirname(resolved_dir), "waterbirds_resnet50.npz"))
    for c in candidates:
        if os.path.isfile(c):
            return os.path.abspath(c)
    return None


def _load_split(base_dir: str, rows: list[dict], image_size: int) -> DatasetSplit:
    """Preload an evaluation split (validation or test) from metadata rows."""
    images = []
    labels = []
    groups = []
    for r in rows:
        img_p = _resolve_image_file(base_dir, r["img_filename"])
        if img_p is None:
            continue
        try:
            with Image.open(img_p) as img:
                arr = np.asarray(img.convert("RGB").resize((image_size, image_size)), dtype=np.float32) / 255.0
                arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
                images.append(arr)
                y_val = int(r["y"])
                place_val = int(r.get("place", 0))
                labels.append(y_val)
                groups.append(2 * y_val + place_val)
        except Exception:
            continue
    if len(images) == 0:
        return DatasetSplit(
            x=np.zeros((0, image_size, image_size, 3), dtype=np.float32),
            y=np.zeros((0,), dtype=np.int32),
            groups=np.zeros((0,), dtype=np.int32),
        )
    return DatasetSplit(
        x=np.asarray(images, dtype=np.float32),
        y=np.asarray(labels, dtype=np.int32),
        groups=np.asarray(groups, dtype=np.int32),
    )


def partition_waterbirds_indices(
    groups: np.ndarray,
    num_clients: int,
    alpha: float = 8.5,
    beta: float = 2.0,
    seed: int = 42,
    skew_mode: str = "unidirectional",
) -> list[list[int]]:
    """Partition sample indices across num_clients based on Beta correlation skew.

    Args:
        groups: Array of group IDs (0 to 3).
        num_clients: Number of clients to partition into.
        alpha, beta: Beta distribution shape parameters.
        seed: Random seed.
        skew_mode: Correlation skew diversity mode:
            - 'unidirectional': all clients sampled from Beta(alpha, beta) (default, delta ~ 0.8)
            - 'bidirectional': half from Beta(alpha, beta), half from Beta(beta, alpha) (bimodal shift)
            - 'extreme': all clients sampled from Beta(0.5, 0.5) (U-shaped high diversity)
    """
    rng = np.random.default_rng(seed)
    client_indices: list[list[int]] = [[] for _ in range(num_clients)]

    # Draw client target correlation strengths according to skew_mode
    if skew_mode == "bidirectional":
        half = num_clients // 2
        deltas = np.zeros(num_clients)
        deltas[:half] = rng.beta(alpha, beta, size=half)
        deltas[half:] = rng.beta(beta, alpha, size=num_clients - half)
    elif skew_mode in ("extreme", "u_shaped"):
        deltas = rng.beta(0.5, 0.5, size=num_clients)
    else:
        deltas = np.array([rng.beta(alpha, beta) for _ in range(num_clients)])

    # Group 0: (landbird, land) - majority
    # Group 1: (landbird, water) - minority
    # Group 2: (waterbird, land) - minority
    # Group 3: (waterbird, water) - majority
    for g in range(4):
        g_indices = np.where(groups == g)[0]
        rng.shuffle(g_indices)

        if g in (0, 3):
            affinities = deltas
        else:
            affinities = (1.0 - deltas) + 1e-4

        probs = affinities / (affinities.sum() + 1e-8)
        counts = rng.multinomial(len(g_indices), probs)

        start = 0
        for k, count in enumerate(counts):
            client_indices[k].extend(g_indices[start : start + count].tolist())
            start += count

    return client_indices


def create_waterbirds_federated(
    num_clients: int = 15,
    image_size: int = 64,
    batch_size: int = 64,
    alpha: float = 8.5,
    beta: float = 2.0,
    data_dir: str | None = None,
    max_samples: int | None = None,
    seed: int = 42,
    use_embeddings: bool = True,
    skew_mode: str = "unidirectional",
    worker_count: int = 0,
    num_threads: int = 0,
    prefetch_buffer_size: int = 2,
) -> tuple[VectorizedClientDataLoader, DatasetSplit, DatasetSplit]:
    """Load Waterbirds dataset and partition training split across clients.

    Uses the official splits: 0 = train, 1 = validation (model selection), 2 = test.
    If cached ResNet-50 embeddings exist and use_embeddings is True, loads 2048-dim
    features directly following Sagawa et al. (ICLR 2020).

    Args:
        num_clients: Number of federated clients.
        image_size: Spatial resolution for resizing (used in raw image mode).
        batch_size: Minibatch size per client.
        alpha, beta: Beta distribution parameters for client correlation skew.
        data_dir: Directory containing metadata.csv or waterbirds_resnet50.npz.
        max_samples: Optional cap on total loaded samples for fast verification.
        seed: Random seed.
        use_embeddings: If True, transparently load pre-extracted embeddings when present.
        skew_mode: Mode of client group skew ('unidirectional', 'bidirectional', 'extreme').
        worker_count: Number of worker processes for Grain.
        num_threads: Number of background threads for Grain prefetching.
        prefetch_buffer_size: Buffer size for Grain prefetching.

    Returns:
        (train_loader, val_split, test_split)
    """
    # 1. Check for cached pre-extracted embeddings
    if use_embeddings:
        emb_file = resolve_waterbirds_embeddings_file(data_dir)
        if emb_file is not None:
            try:
                npz = np.load(emb_file)
                train_x = np.asarray(npz["train_x"], dtype=np.float32)
                train_y = np.asarray(npz["train_y"], dtype=np.int32)
                train_groups = np.asarray(npz["train_groups"], dtype=np.int32)
                val_x = np.asarray(npz["val_x"], dtype=np.float32)
                val_y = np.asarray(npz["val_y"], dtype=np.int32)
                val_groups = np.asarray(npz["val_groups"], dtype=np.int32)
                test_x = np.asarray(npz["test_x"], dtype=np.float32)
                test_y = np.asarray(npz["test_y"], dtype=np.int32)
                test_groups = np.asarray(npz["test_groups"], dtype=np.int32)

                if max_samples is not None:
                    train_x = train_x[:max_samples]
                    train_y = train_y[:max_samples]
                    train_groups = train_groups[:max_samples]
                    val_x = val_x[: max(1, max_samples // 4)]
                    val_y = val_y[: max(1, max_samples // 4)]
                    val_groups = val_groups[: max(1, max_samples // 4)]
                    test_x = test_x[: max(1, max_samples // 4)]
                    test_y = test_y[: max(1, max_samples // 4)]
                    test_groups = test_groups[: max(1, max_samples // 4)]

                client_indices = partition_waterbirds_indices(
                    train_groups,
                    num_clients=num_clients,
                    alpha=alpha,
                    beta=beta,
                    seed=seed,
                    skew_mode=skew_mode,
                )

                client_data = []
                for idx_k in client_indices:
                    if len(idx_k) == 0 and len(train_x) > 0:
                        sample_size = min(10, len(train_x))
                        idx_k = (
                            np.random.default_rng(seed)
                            .choice(len(train_x), size=sample_size, replace=(sample_size > len(train_x)))
                            .tolist()
                        )
                    client_data.append((train_x[idx_k], train_y[idx_k]))

                train_loader = VectorizedClientDataLoader(
                    client_data,
                    batch_size=batch_size,
                    seed=seed,
                    worker_count=worker_count,
                    num_threads=num_threads,
                    prefetch_buffer_size=prefetch_buffer_size,
                )
                val_split = DatasetSplit(x=val_x, y=val_y, groups=val_groups)
                test_split = DatasetSplit(x=test_x, y=test_y, groups=test_groups)
                return train_loader, val_split, test_split
            except Exception:
                pass  # Fallback to raw images if embeddings fail to load

    resolved_dir = resolve_waterbirds_dir(data_dir)

    def _synthetic_fallback():
        rng = np.random.default_rng(seed)
        n_per_client = 100
        client_data = []
        for _ in range(num_clients):
            x_syn = rng.normal(size=(n_per_client, image_size, image_size, 3)).astype(np.float32)
            y_syn = rng.integers(0, 2, size=(n_per_client,)).astype(np.int32)
            client_data.append((x_syn, y_syn))
        n_val = 200
        x_val = rng.normal(size=(n_val, image_size, image_size, 3)).astype(np.float32)
        y_val = rng.integers(0, 2, size=(n_val,)).astype(np.int32)
        g_val = rng.integers(0, 4, size=(n_val,)).astype(np.int32)
        n_te = 200
        x_te = rng.normal(size=(n_te, image_size, image_size, 3)).astype(np.float32)
        y_te = rng.integers(0, 2, size=(n_te,)).astype(np.int32)
        g_te = rng.integers(0, 4, size=(n_te,)).astype(np.int32)
        return (
            VectorizedClientDataLoader(
                client_data,
                batch_size=batch_size,
                seed=seed,
                worker_count=worker_count,
                num_threads=num_threads,
                prefetch_buffer_size=prefetch_buffer_size,
            ),
            DatasetSplit(x=x_val, y=y_val, groups=g_val),
            DatasetSplit(x=x_te, y=y_te, groups=g_te),
        )

    if resolved_dir is None:
        return _synthetic_fallback()

    # Read metadata.csv
    meta_path = os.path.join(resolved_dir, "metadata.csv")
    train_rows = []
    val_rows = []
    test_rows = []

    try:
        with open(meta_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                split = int(row["split"])
                if split == 0:
                    train_rows.append(row)
                elif split == 1:
                    val_rows.append(row)
                elif split == 2:
                    test_rows.append(row)
    except Exception:
        return _synthetic_fallback()

    if max_samples is not None:
        train_rows = train_rows[:max_samples]
        val_rows = val_rows[: max(1, max_samples // 4)]
        test_rows = test_rows[: max(1, max_samples // 4)]

    # Preload train images and groups
    train_images = []
    train_labels = []
    train_groups = []

    for r in train_rows:
        img_p = _resolve_image_file(resolved_dir, r["img_filename"])
        if img_p is None:
            continue
        try:
            with Image.open(img_p) as img:
                arr = np.asarray(img.convert("RGB").resize((image_size, image_size)), dtype=np.float32) / 255.0
                arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
                train_images.append(arr)
                y_val = int(r["y"])
                place_val = int(r["place"])
                train_labels.append(y_val)
                train_groups.append(2 * y_val + place_val)
        except Exception:
            continue

    if len(train_images) == 0:
        return _synthetic_fallback()

    train_images = np.asarray(train_images, dtype=np.float32)
    train_labels = np.asarray(train_labels, dtype=np.int32)
    train_groups = np.asarray(train_groups, dtype=np.int32)

    # Partition train across clients
    client_indices = partition_waterbirds_indices(
        train_groups,
        num_clients=num_clients,
        alpha=alpha,
        beta=beta,
        seed=seed,
        skew_mode=skew_mode,
    )

    client_data = []
    for idx_k in client_indices:
        if len(idx_k) == 0 and len(train_images) > 0:
            sample_size = min(10, len(train_images))
            idx_k = (
                np.random.default_rng(seed)
                .choice(len(train_images), size=sample_size, replace=(sample_size > len(train_images)))
                .tolist()
            )
        client_data.append((train_images[idx_k], train_labels[idx_k]))

    val_split = _load_split(resolved_dir, val_rows, image_size)
    test_split = _load_split(resolved_dir, test_rows, image_size)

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
    "create_waterbirds_federated",
    "partition_waterbirds_indices",
    "resolve_waterbirds_dir",
    "resolve_waterbirds_embeddings_file",
]
