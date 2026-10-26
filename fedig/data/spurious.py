"""Shared plumbing for spurious-correlation benchmarks (CelebA, Spawrious).

Each benchmark has two input modes:

* ``images``: one uint8 ArrayRecord bundle written once by a converter script. The client partition depends on the
  training seed (as for Waterbirds), so it is computed at load time and cached next to the bundle as a small CSR file
  (``<prefix>_partition_<tag>.npz``) instead of rewriting the records per seed.
* ``embeddings``: frozen ImageNet ResNet-50 features (``<name>_resnet50.npz``) extracted from that bundle in JAX by
  ``scripts/extract_embeddings.py``; trained with an MLP head as Waterbirds.
"""

import io
import os
from collections.abc import Callable, Iterable, Sequence
from typing import Any

import numpy as np
from PIL import Image

from fedig.data.arrayrecord import (
    ArrayRecordBundle,
    find_arrayrecord_bundle,
    load_arrayrecord_federated,
    write_csr_partition,
)
from fedig.data.base import DatasetSplit, VectorizedClientDataLoader

_ENV_VARS = ("DATA_DIR", "FEDIG_DATA_DIR", "FEDDACI_DATA_DIR")
INPUT_MODES = ("auto", "embeddings", "images")


def resolve_dataset_dir(subdirs: Sequence[str], marker: Callable[[str], bool], data_dir: str | None) -> str | None:
    """First of ``data_dir``, ``data_dir/<sub>``, ``$DATA_DIR/<sub>`` and ``./data/<sub>`` for which ``marker`` holds."""
    roots = [data_dir] + [os.environ.get(v) for v in _ENV_VARS] + ["./data"]
    candidates = []
    for root in roots:
        if not root:
            continue
        root = os.path.abspath(os.path.expanduser(root))
        candidates += [root] + [os.path.join(root, s) for s in subdirs]
    for c in dict.fromkeys(candidates):
        if os.path.isdir(c) and marker(c):
            return c
    return None


def find_file(name: str, dirs: Sequence[str | None]) -> str | None:
    for d in dirs:
        if d and os.path.isfile(os.path.join(d, name)):
            return os.path.join(d, name)
    return None


def fill_empty_clients(client_indices: list[list[int]], pool: np.ndarray, seed: int, k: int = 10) -> list[list[int]]:
    """Give clients that received no samples ``k`` random ones from ``pool`` (as the Waterbirds loader does)."""
    rng = np.random.default_rng(seed)
    return [c if c else rng.choice(pool, size=min(k, len(pool)), replace=False).tolist() for c in client_indices]


def resize_rgb_uint8(img_bytes: bytes, image_size: int, center_crop: int | None = None) -> np.ndarray:
    """Decode an image, optionally center-crop it to a square, and resize to ``image_size`` (PIL bilinear)."""
    with Image.open(io.BytesIO(img_bytes)) as img:
        img = img.convert("RGB")
        if center_crop is not None:
            w, h = img.size
            left, top = (w - center_crop) // 2, (h - center_crop) // 2
            img = img.crop((left, top, left + center_crop, top + center_crop))
        if img.size != (image_size, image_size):
            img = img.resize((image_size, image_size), Image.Resampling.BILINEAR)
        return np.asarray(img, dtype=np.uint8)


def write_image_records(path: str, items: Iterable[tuple[np.ndarray, int]]) -> int:
    """Write ``(uint8 image, label)`` pairs to an ArrayRecord file; returns the number of records."""
    from array_record.python import array_record_module

    from fedig.data.fl_datasource import encode_image_record

    writer = array_record_module.ArrayRecordWriter(path, "group_size:1")
    n = 0
    for img, label in items:
        writer.write(encode_image_record(img, label))
        n += 1
    writer.close()
    print(f"  -> {path} ({os.path.getsize(path) / 2**20:.1f} MB, {n} records)")
    return n


def load_bundle_with_partition(
    bundle: ArrayRecordBundle,
    image_size: int,
    client_indices: list[list[int]],
    tag: str,
    batch_size: int,
    seed: int,
    worker_count: int,
    num_threads: int,
    prefetch_buffer_size: int,
    max_samples_eval: int | None = None,
    val_groups: np.ndarray | None = None,
    test_groups: np.ndarray | None = None,
) -> tuple[Any, DatasetSplit, DatasetSplit]:
    """Load a bundle with a client partition computed at load time and cached as ``<prefix>_partition_<tag>.npz``."""
    cache = bundle.partition.removesuffix(".npz") + f"_{tag}.npz"
    if not os.path.isfile(cache):
        write_csr_partition(cache, client_indices)
    return load_arrayrecord_federated(
        bundle,
        (image_size, image_size, 3),
        batch_size=batch_size,
        num_clients=len(client_indices),
        seed=seed,
        worker_count=worker_count,
        num_threads=num_threads,
        prefetch_buffer_size=prefetch_buffer_size,
        max_samples_eval=max_samples_eval,
        partition_path=cache,
        val_groups=val_groups,
        test_groups=test_groups,
    )


def noisy_labels(y: np.ndarray, records: np.ndarray, rate: float, num_classes: int, seed: int) -> np.ndarray:
    """Copy of ``y`` with each of ``records`` flipped, with probability ``rate``, to a uniformly random other class.

    Flips are drawn for every record and then masked, so a record's noisy label depends only on its index and
    ``seed`` (not on which subset is passed, the benchmark, the training seed or the method).
    """
    rng = np.random.default_rng([seed, 2718])
    flip = rng.random(len(y)) < rate
    shift = rng.integers(1, num_classes, size=len(y))
    mask = np.zeros(len(y), bool)
    mask[records] = True
    out = np.asarray(y).astype(np.int32, copy=True)
    out[flip & mask] = (out[flip & mask] + shift[flip & mask]) % num_classes
    return out


def clients_from_indices(
    x: np.ndarray,
    y: np.ndarray,
    client_indices: list[list[int]],
    batch_size: int,
    seed: int,
    worker_count: int,
    num_threads: int,
    prefetch_buffer_size: int,
) -> VectorizedClientDataLoader:
    """In-memory federated loader (embedding mode) from per-client index lists."""
    return VectorizedClientDataLoader(
        [(x[np.sort(idx)], y[np.sort(idx)]) for idx in client_indices],
        batch_size=batch_size,
        seed=seed,
        worker_count=worker_count,
        num_threads=num_threads,
        prefetch_buffer_size=prefetch_buffer_size,
    )


def find_bundle(name: str, dirs: Sequence[str | None], required_meta: dict[str, Any]) -> ArrayRecordBundle | None:
    return find_arrayrecord_bundle(list(dirs), [name], required_meta)


def synthetic_stand_in(
    name: str,
    num_clients: int,
    num_classes: int,
    n_groups: int,
    image_size: int,
    batch_size: int,
    seed: int,
    worker_count: int,
    num_threads: int,
    prefetch_buffer_size: int,
) -> tuple[Any, DatasetSplit, DatasetSplit]:
    """Random uint8 data with the dataset's shapes, for tests only."""
    print(f"[fedig WARNING] {name} data not found; using a random synthetic stand-in (for tests only).")
    rng = np.random.default_rng(seed)

    def split(n: int) -> DatasetSplit:
        return DatasetSplit(
            x=rng.integers(0, 256, size=(n, image_size, image_size, 3), dtype=np.uint8),
            y=rng.integers(0, num_classes, size=(n,)).astype(np.int32),
            groups=rng.integers(0, n_groups, size=(n,)).astype(np.int32),
        )

    clients = [split(50) for _ in range(num_clients)]
    loader = VectorizedClientDataLoader(
        [(c.x, c.y) for c in clients],
        batch_size=batch_size,
        seed=seed,
        worker_count=worker_count,
        num_threads=num_threads,
        prefetch_buffer_size=prefetch_buffer_size,
    )
    return loader, split(64), split(64)


def resolve_input_mode(input_mode: str, embeddings_file: str | None, bundle: ArrayRecordBundle | None) -> str | None:
    """``auto`` prefers embeddings, then the image bundle; returns None when the requested source is missing."""
    if input_mode not in INPUT_MODES:
        raise ValueError(f"input_mode must be one of {INPUT_MODES}, got {input_mode!r}")
    if input_mode in ("auto", "embeddings") and embeddings_file is not None:
        return "embeddings"
    if input_mode in ("auto", "images") and bundle is not None:
        return "images"
    if input_mode == "embeddings":
        raise FileNotFoundError(
            "input_mode='embeddings' but no embeddings file found (run scripts/extract_embeddings.py)"
        )
    if input_mode == "images":
        raise FileNotFoundError("input_mode='images' but no matching ArrayRecord bundle found (run the converter)")
    return None


__all__ = [
    "INPUT_MODES",
    "clients_from_indices",
    "fill_empty_clients",
    "find_bundle",
    "find_file",
    "load_bundle_with_partition",
    "resize_rgb_uint8",
    "resolve_dataset_dir",
    "resolve_input_mode",
    "synthetic_stand_in",
    "write_image_records",
]
