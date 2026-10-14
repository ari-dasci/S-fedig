"""On-demand streaming CAMELYON17-WILDS Dataset loader for federated domain generalization."""

import concurrent.futures
import csv
import io
import os
import threading
from dataclasses import dataclass
from typing import Any

import jax.numpy as jnp
import numpy as np
from grain.sources import ArrayRecordDataSource, RandomAccessDataSource
from PIL import Image

from fedig.data.base import DatasetSplit, VectorizedClientDataLoader, holdout_validation
from fedig.data.fl_datasource import FLRoundDataSource, decode_image_record, make_image_decoder
from fedig.data.loader import build_fl_dataloader
from fedig.data.partitioners import PrecomputedCSRPartitioner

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


def _find_parquet_files(base_dir: str, prefix: str = "") -> list[str]:
    """Find all parquet files matching prefix (e.g. 'train-', 'validation-', 'test-')."""
    candidates = []
    dirs_to_check = [base_dir, os.path.join(base_dir, "data")]
    for d in dirs_to_check:
        if os.path.isdir(d):
            try:
                for f in sorted(os.listdir(d)):
                    if f.endswith(".parquet") and (not prefix or f.startswith(prefix)):
                        candidates.append(os.path.abspath(os.path.join(d, f)))
            except OSError:
                continue
    return list(dict.fromkeys(candidates))


class LazyParquetArray:
    """Lazy array interface backed by Camelyon17ParquetSource.

    Behaves like a NumPy array of shape (N, H, W, C) for slicing, shape inspection,
    and length checks, but decodes images on demand in minibatches to prevent OOM.
    """

    def __init__(self, source: "Camelyon17ParquetSource"):
        self._source = source
        self.shape = (len(source), source.image_size, source.image_size, 3)
        self.dtype = np.dtype(np.float32)
        self.ndim = 4

    def __len__(self) -> int:
        return len(self._source)

    @property
    def size(self) -> int:
        return int(np.prod(self.shape))

    def __getitem__(self, key: Any) -> np.ndarray:
        if isinstance(key, tuple):
            if len(key) == 0:
                return self[:]
            first = key[0]
            rest = key[1:]
            batch = self[first]
            if len(rest) > 0:
                if isinstance(first, (int, np.integer)):
                    return batch[rest]
                return batch[(slice(None), *rest)]
            return batch
        elif isinstance(key, slice):
            start, stop, step = key.indices(len(self._source))
            if step != 1:
                indices = np.arange(start, stop, step, dtype=np.int32)
                if len(indices) == 0:
                    return np.zeros((0, *self.shape[1:]), dtype=np.float32)
                return self._source.get_batch(indices)[0]
            indices = np.arange(start, stop, dtype=np.int32)
            if len(indices) == 0:
                return np.zeros((0, *self.shape[1:]), dtype=np.float32)
            return self._source.get_batch(indices)[0]
        elif isinstance(key, (int, np.integer)):
            idx = int(key)
            if idx < 0:
                idx = idx + len(self._source)
            if idx < 0 or idx >= len(self._source):
                raise IndexError(f"Index {key} out of range [0, {len(self._source)})")
            return self._source[idx]["x"]
        elif isinstance(key, (list, np.ndarray)):
            indices = np.asarray(key, dtype=np.int32)
            if len(indices) == 0:
                return np.zeros((0, *self.shape[1:]), dtype=np.float32)
            return self._source.get_batch(indices)[0]
        else:
            raise TypeError(f"Unsupported key type for LazyParquetArray: {type(key)}")

    def to_jax(self) -> "LazyJaxParquetArray":
        return LazyJaxParquetArray(self)

    def __array__(self, dtype: Any = None) -> np.ndarray:
        if len(self._source) == 0:
            return np.zeros((0, *self.shape[1:]), dtype=dtype or np.float32)
        chunks = []
        chunk_size = 256
        for start in range(0, len(self._source), chunk_size):
            end = min(start + chunk_size, len(self._source))
            indices = np.arange(start, end, dtype=np.int32)
            chunk, _ = self._source.get_batch(indices)
            chunks.append(chunk)
        arr = np.concatenate(chunks, axis=0)
        if dtype is not None:
            return arr.astype(dtype)
        return arr

    def __repr__(self) -> str:
        return f"LazyParquetArray(shape={self.shape}, dtype={self.dtype})"


class LazyJaxParquetArray:
    """Lazy JAX-compatible array that returns JAX DeviceArrays on slicing."""

    def __init__(self, lazy_array: Any):
        if isinstance(lazy_array, LazyJaxParquetArray):
            self._lazy_array = lazy_array._lazy_array
        else:
            self._lazy_array = lazy_array
        self.shape = self._lazy_array.shape
        self.dtype = np.dtype(np.float32)
        self.ndim = self._lazy_array.ndim

    def __len__(self) -> int:
        return len(self._lazy_array)

    @property
    def size(self) -> int:
        return int(np.prod(self.shape))

    def __getitem__(self, key: Any) -> jnp.ndarray:
        batch_np = self._lazy_array[key]
        return jnp.asarray(batch_np)

    def __array__(self, dtype: Any = None) -> np.ndarray:
        return self._lazy_array.__array__(dtype=dtype)

    def __jax_array__(self) -> jnp.ndarray:
        return jnp.asarray(self.__array__())

    def __repr__(self) -> str:
        return f"LazyJaxParquetArray(shape={self.shape}, dtype={self.dtype})"


@dataclass
class LazyParquetDatasetSplit(DatasetSplit):
    """DatasetSplit subclass backed by LazyParquetArray for memory-efficient evaluation."""

    x: LazyParquetArray
    y: np.ndarray
    groups: np.ndarray | None = None
    source: Any = None

    def to_jax(self) -> tuple[LazyJaxParquetArray, jnp.ndarray]:
        return LazyJaxParquetArray(self.x), jnp.asarray(self.y)


class _ParquetFileReader:
    """Fast row-group indexed reader for a single Parquet file."""

    def __init__(self, file_path: str):
        import pyarrow.parquet as pq

        self.file_path = file_path
        self.pf = pq.ParquetFile(file_path)
        names = self.pf.schema_arrow.names
        self.image_col = next((c for c in ["image", "img"] if c in names), names[0])
        self.rg_sizes = [self.pf.metadata.row_group(i).num_rows for i in range(self.pf.num_row_groups)]
        self.rg_offsets = np.cumsum([0] + self.rg_sizes)
        self.total_rows = int(self.rg_offsets[-1])

    def get_row_group_and_offset(self, row_idx: int) -> tuple[int, int]:
        rg = int(np.searchsorted(self.rg_offsets[1:], row_idx, side="right"))
        off = row_idx - int(self.rg_offsets[rg])
        return rg, off


class Camelyon17ParquetSource(RandomAccessDataSource):
    """Grain RandomAccessDataSource streaming CAMELYON17 samples from Parquet shards on demand."""

    def __init__(
        self,
        file_paths: list[str],
        file_indices: np.ndarray,
        row_indices: np.ndarray,
        labels: np.ndarray,
        slides: np.ndarray,
        image_size: int = 96,
        return_uint8: bool = True,
    ):
        self.file_paths = list(file_paths)
        self.file_indices = np.asarray(file_indices, dtype=np.int16)
        self.row_indices = np.asarray(row_indices, dtype=np.int32)
        self.labels = np.asarray(labels, dtype=np.int32)
        self.slides = np.asarray(slides, dtype=np.int32)
        self.image_size = image_size
        self.return_uint8 = return_uint8

        self._lock = threading.Lock()
        self._readers: dict[int, _ParquetFileReader] = {}
        self._pool: concurrent.futures.ThreadPoolExecutor | None = None
        self.x = LazyParquetArray(self)
        self.y = self.labels
        self.groups = self.slides

    def __len__(self) -> int:
        return len(self.file_indices)

    def _get_reader(self, f_idx: int) -> _ParquetFileReader:
        with self._lock:
            if f_idx not in self._readers:
                self._readers[f_idx] = _ParquetFileReader(self.file_paths[f_idx])
            return self._readers[f_idx]

    def _get_pool(self) -> concurrent.futures.ThreadPoolExecutor:
        with self._lock:
            if self._pool is None:
                self._pool = concurrent.futures.ThreadPoolExecutor(max_workers=min(16, os.cpu_count() or 4))
            return self._pool

    def _decode_image(self, b: bytes | Any) -> np.ndarray:
        dtype = np.uint8 if self.return_uint8 else np.float32
        if b is None:
            return np.zeros((self.image_size, self.image_size, 3), dtype=dtype)
        try:
            if isinstance(b, Image.Image):
                img_rgb = b.convert("RGB")
                if img_rgb.size != (self.image_size, self.image_size):
                    img_rgb = img_rgb.resize((self.image_size, self.image_size))
                arr = np.asarray(img_rgb, dtype=np.uint8)
                if self.return_uint8:
                    return arr
                return (arr.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
            if isinstance(b, np.ndarray):
                if b.ndim == 3 and b.shape == (self.image_size, self.image_size, 3):
                    if self.return_uint8:
                        return b.astype(np.uint8) if b.dtype != np.uint8 else b
                    arr = b.astype(np.float32)
                    if arr.max() > 1.0:
                        arr = arr / 255.0
                    return (arr - IMAGENET_MEAN) / IMAGENET_STD
            raw_bytes = b if isinstance(b, (bytes, bytearray)) else bytes(b)
            with Image.open(io.BytesIO(raw_bytes)) as img:
                img_rgb = img.convert("RGB")
                if img_rgb.size != (self.image_size, self.image_size):
                    img_rgb = img_rgb.resize((self.image_size, self.image_size))
                arr = np.asarray(img_rgb, dtype=np.uint8)
                if self.return_uint8:
                    return arr
                return (arr.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
        except Exception:
            return np.zeros((self.image_size, self.image_size, 3), dtype=dtype)

    def read_image_bytes(self, f_idx: int, row_idx: int) -> bytes:
        try:
            reader = self._get_reader(f_idx)
            rg, off = reader.get_row_group_and_offset(row_idx)
            with self._lock:
                tbl = reader.pf.read_row_group(rg, columns=[reader.image_col])
            raw = tbl[reader.image_col][off].as_py()
            if isinstance(raw, dict) and "bytes" in raw:
                return raw["bytes"]
            return raw
        except Exception:
            return b""

    def __getitem__(self, idx: int) -> dict[str, np.ndarray]:
        if idx < 0:
            idx = idx + len(self)
        if idx < 0 or idx >= len(self):
            raise IndexError(f"Index {idx} out of range [0, {len(self)}) for Camelyon17ParquetSource.")
        f_idx = int(self.file_indices[idx])
        r_idx = int(self.row_indices[idx])
        b = self.read_image_bytes(f_idx, r_idx)
        arr = self._decode_image(b)
        return {"x": arr, "y": self.labels[idx]}

    def get_batch(self, sub_idx: np.ndarray | list[int]) -> tuple[np.ndarray, np.ndarray]:
        sub_idx = np.asarray(sub_idx, dtype=np.int32)
        n_samples = len(sub_idx)
        if n_samples == 0:
            return (
                np.zeros((0, self.image_size, self.image_size, 3), dtype=np.float32),
                np.zeros((0,), dtype=np.int32),
            )

        f_ids = self.file_indices[sub_idx]
        r_ids = self.row_indices[sub_idx]
        batch_labels = self.labels[sub_idx]

        batch_images: list[np.ndarray | None] = [None] * n_samples
        unique_f = np.unique(f_ids)

        raw_payloads: dict[tuple[int, int, int], Any] = {}
        item_keys: list[tuple[int, tuple[int, int, int]]] = []

        for f_idx in unique_f:
            f_int = int(f_idx)
            reader = self._get_reader(f_int)
            mask = f_ids == f_idx
            positions = np.where(mask)[0]
            target_rows = r_ids[positions]

            # Map target rows to row groups
            rg_groups: dict[int, list[tuple[int, int]]] = {}
            for pos, r in zip(positions, target_rows):
                r_int = int(r)
                rg, off = reader.get_row_group_and_offset(r_int)
                rg_groups.setdefault(rg, []).append((pos, off))

            for rg, items in rg_groups.items():
                try:
                    with self._lock:
                        tbl = reader.pf.read_row_group(rg, columns=[reader.image_col])
                    col = tbl[reader.image_col]
                    for pos, off in items:
                        key = (f_int, rg, off)
                        item_keys.append((pos, key))
                        if key not in raw_payloads:
                            raw_val = col[off].as_py()
                            b = raw_val["bytes"] if isinstance(raw_val, dict) and "bytes" in raw_val else raw_val
                            raw_payloads[key] = b
                except Exception:
                    for pos, _ in items:
                        batch_images[pos] = np.zeros((self.image_size, self.image_size, 3), dtype=np.float32)

        default_arr = np.zeros(
            (self.image_size, self.image_size, 3),
            dtype=np.uint8 if self.return_uint8 else np.float32,
        )
        unique_keys = list(raw_payloads.keys())
        if len(unique_keys) <= 4:
            decoded_dict = {k: self._decode_image(raw_payloads[k]) for k in unique_keys}
        else:
            pool = self._get_pool()
            decoded_list = list(pool.map(self._decode_image, [raw_payloads[k] for k in unique_keys]))
            decoded_dict = dict(zip(unique_keys, decoded_list))

        for pos, key in item_keys:
            batch_images[pos] = decoded_dict.get(key, default_arr)

        for pos in range(n_samples):
            if batch_images[pos] is None:
                batch_images[pos] = default_arr

        batch_x = np.stack(batch_images, axis=0)
        return batch_x, batch_labels

    def subset(self, indices: np.ndarray | list[int]) -> "Camelyon17ParquetSource":
        idx = np.asarray(indices, dtype=np.int32)
        return Camelyon17ParquetSource(
            file_paths=self.file_paths,
            file_indices=self.file_indices[idx],
            row_indices=self.row_indices[idx],
            labels=self.labels[idx],
            slides=self.slides[idx],
            image_size=self.image_size,
            return_uint8=self.return_uint8,
        )

    @classmethod
    def concatenate(cls, sources: list["Camelyon17ParquetSource"]) -> "Camelyon17ParquetSource":
        if not sources:
            raise ValueError("Cannot concatenate empty list of sources")
        if len(sources) == 1:
            return sources[0]

        all_paths: list[str] = []
        path_to_id: dict[str, int] = {}
        for s in sources:
            for p in s.file_paths:
                if p not in path_to_id:
                    path_to_id[p] = len(all_paths)
                    all_paths.append(p)

        concat_f_idx = []
        concat_r_idx = []
        concat_labels = []
        concat_slides = []
        for s in sources:
            source_map = np.array([path_to_id[p] for p in s.file_paths], dtype=np.int16)
            remap = source_map[s.file_indices]
            concat_f_idx.append(remap)
            concat_r_idx.append(s.row_indices)
            concat_labels.append(s.labels)
            concat_slides.append(s.slides)

        return cls(
            file_paths=all_paths,
            file_indices=np.concatenate(concat_f_idx, axis=0),
            row_indices=np.concatenate(concat_r_idx, axis=0),
            labels=np.concatenate(concat_labels, axis=0),
            slides=np.concatenate(concat_slides, axis=0),
            image_size=sources[0].image_size,
            return_uint8=sources[0].return_uint8,
        )

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        state["_readers"] = {}
        state["_lock"] = None
        state["_pool"] = None
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        self._lock = threading.Lock()
        self._readers = {}
        self._pool = None

    def __repr__(self) -> str:
        return f"Camelyon17ParquetSource(num_samples={len(self)}, image_size={self.image_size})"


_PARQUET_INDEX_CACHE: dict[tuple[str, ...], dict[int, dict[str, np.ndarray]]] = {}


def _create_parquet_sources_by_center(
    parquet_files: list[str],
    centers: list[int],
    image_size: int = 96,
    max_samples_per_center: int | None = None,
) -> list[Camelyon17ParquetSource]:
    """Create streaming Camelyon17ParquetSource objects partitioned by hospital center."""
    try:
        import pyarrow.parquet as pq
    except ImportError as err:
        raise ImportError(
            "pyarrow is required to load CAMELYON17 parquet shards. "
            "Please install it in your environment (e.g. `uv add pyarrow` or `pip install pyarrow`)."
        ) from err

    parquet_files = sorted(os.path.abspath(f) for f in parquet_files)
    cache_key = tuple(parquet_files)

    if cache_key not in _PARQUET_INDEX_CACHE:
        center_f_idx: dict[int, list[np.ndarray]] = {}
        center_r_idx: dict[int, list[np.ndarray]] = {}
        center_labels: dict[int, list[np.ndarray]] = {}
        center_slides: dict[int, list[np.ndarray]] = {}

        for f_idx, pf in enumerate(parquet_files):
            try:
                schema = pq.read_schema(pf)
                available = schema.names
                center_col = next((c for c in ["center", "hospital", "domain"] if c in available), None)
                label_col = next((c for c in ["label", "tumor", "y"] if c in available), None)
                slide_col = next((c for c in ["slide", "slide_id", "patient", "node"] if c in available), None)

                if center_col is None:
                    continue

                cols_to_read = [center_col]
                if label_col:
                    cols_to_read.append(label_col)
                if slide_col:
                    cols_to_read.append(slide_col)

                table = pq.read_table(pf, columns=cols_to_read)
            except Exception:
                continue

            c_raw = table[center_col].to_numpy()
            try:
                c_arr = c_raw.astype(np.int32)
            except Exception:
                continue

            l_arr = table[label_col].to_numpy().astype(np.int32) if label_col else np.zeros(len(table), dtype=np.int32)
            s_arr = table[slide_col].to_numpy().astype(np.int32) if slide_col else np.zeros(len(table), dtype=np.int32)

            unique_c = np.unique(c_arr)
            for c in unique_c:
                c_int = int(c)
                mask = c_arr == c
                rows = np.where(mask)[0].astype(np.int32)
                center_f_idx.setdefault(c_int, []).append(np.full(len(rows), f_idx, dtype=np.int16))
                center_r_idx.setdefault(c_int, []).append(rows)
                center_labels.setdefault(c_int, []).append(l_arr[rows])
                center_slides.setdefault(c_int, []).append(s_arr[rows])

        indexed: dict[int, dict[str, np.ndarray]] = {}
        for c, f_list in center_f_idx.items():
            if f_list:
                indexed[c] = {
                    "file_indices": np.concatenate(f_list, axis=0),
                    "row_indices": np.concatenate(center_r_idx[c], axis=0),
                    "labels": np.concatenate(center_labels[c], axis=0),
                    "slides": np.concatenate(center_slides[c], axis=0),
                }
        _PARQUET_INDEX_CACHE[cache_key] = indexed

    index_map = _PARQUET_INDEX_CACHE[cache_key]
    sources: list[Camelyon17ParquetSource] = []

    for c in centers:
        data = index_map.get(int(c))
        if data is None or len(data["file_indices"]) == 0:
            raise RuntimeError(
                f"CAMELYON17 loader found 0 samples for hospital center {c} in {parquet_files}. "
                "Ensure parquet shards in data/ are downloaded and valid."
            )

        f_idx = data["file_indices"]
        r_idx = data["row_indices"]
        labels = data["labels"]
        slides = data["slides"]

        if max_samples_per_center is not None:
            f_idx = f_idx[:max_samples_per_center]
            r_idx = r_idx[:max_samples_per_center]
            labels = labels[:max_samples_per_center]
            slides = slides[:max_samples_per_center]

        src = Camelyon17ParquetSource(
            file_paths=parquet_files,
            file_indices=f_idx,
            row_indices=r_idx,
            labels=labels,
            slides=slides,
            image_size=image_size,
        )
        sources.append(src)

    return sources


def _load_center_samples_parquet(
    parquet_files: list[str],
    center: int,
    image_size: int,
    max_samples: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load and preprocess images from Hugging Face parquet shards for a given hospital center."""
    sources = _create_parquet_sources_by_center(
        parquet_files=parquet_files,
        centers=[center],
        image_size=image_size,
        max_samples_per_center=max_samples,
    )
    if not sources or len(sources[0]) == 0:
        return (
            np.zeros((0, image_size, image_size, 3), dtype=np.float32),
            np.zeros((0,), dtype=np.int32),
            np.zeros((0,), dtype=np.int32),
        )
    src = sources[0]
    return np.asarray(src.x), src.labels, src.slides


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

    # Check for precomputed ArrayRecord files (H100 high-performance out-of-core pipeline)
    def _find_ar_file(dir_path: str, candidates: list[str]) -> str | None:
        for n in candidates:
            p = os.path.join(dir_path, n)
            if os.path.isfile(p):
                return p
        return None

    def _load_ar_split(ar_path: str, max_samples: int | None = None) -> DatasetSplit:
        src = ArrayRecordDataSource(ar_path)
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
        t_ar = _find_ar_file(d, ["camelyon17_train.arrayrecord", "camelyon17.arrayrecord", "train.arrayrecord"])
        c_npz = _find_ar_file(
            d, ["camelyon17_partition.npz", "camelyon17_train_csr.npz", "partition.npz", "train_csr.npz"]
        )
        if t_ar and c_npz:
            train_ar, train_csr = t_ar, c_npz
            val_ar = _find_ar_file(d, ["camelyon17_val.arrayrecord", "val.arrayrecord"])
            test_ar = _find_ar_file(d, ["camelyon17_test.arrayrecord", "test.arrayrecord"])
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
            worker_count=worker_count or 4,
            worker_buffer_size=prefetch_buffer_size,
        )
        ar_loader.num_clients = fl_source.clients_per_round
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
    all_parquet = _find_parquet_files(resolved_dir, "")
    has_parquet = len(all_parquet) > 0

    if has_parquet:
        training_centers = [c for c in CAMELYON17_CENTERS if c != test_center and c != val_center]
        if num_clients is not None and num_clients < len(training_centers):
            training_centers = training_centers[:num_clients]

        train_sources = _create_parquet_sources_by_center(
            parquet_files=all_parquet,
            centers=training_centers,
            image_size=image_size,
            max_samples_per_center=max_samples_per_client,
        )

        if num_clients is not None and num_clients > len(train_sources) and len(train_sources) > 0:
            sub_sources: list[Camelyon17ParquetSource] = []
            base_k = num_clients // len(train_sources)
            rem = num_clients % len(train_sources)
            for idx_src, src in enumerate(train_sources):
                n = len(src)
                if n == 0:
                    continue
                k_c = base_k + (1 if idx_src < rem else 0)
                if k_c <= 1:
                    sub_sources.append(src)
                else:
                    splits = np.array_split(np.arange(n, dtype=np.int32), k_c)
                    for s in splits:
                        sub_sources.append(src.subset(s))
            train_sources = sub_sources

        eval_cap = (
            max_samples_eval
            if max_samples_eval is not None
            else (max_samples_per_client * 2 if max_samples_per_client is not None else None)
        )

        val_sources = _create_parquet_sources_by_center(
            parquet_files=all_parquet,
            centers=[val_center],
            image_size=image_size,
            max_samples_per_center=eval_cap,
        )
        val_src = val_sources[0]
        val_split = LazyParquetDatasetSplit(
            x=LazyParquetArray(val_src),
            y=val_src.labels,
            groups=val_src.slides,
            source=val_src,
        )

        test_sources = _create_parquet_sources_by_center(
            parquet_files=all_parquet,
            centers=[test_center],
            image_size=image_size,
            max_samples_per_center=eval_cap,
        )
        test_src = test_sources[0]
        test_split = LazyParquetDatasetSplit(
            x=LazyParquetArray(test_src),
            y=test_src.labels,
            groups=test_src.slides,
            source=test_src,
        )

        if val_fraction > 0:
            train_sources, extra_val = holdout_validation(train_sources, val_fraction, seed)
            if len(extra_val.x) > 0:
                extra_src = getattr(extra_val, "source", getattr(extra_val.x, "_source", None))
                if len(val_split.x) > 0 and hasattr(val_split, "source") and val_split.source is not None:
                    if extra_src is not None:
                        combined_val_src = Camelyon17ParquetSource.concatenate([val_split.source, extra_src])
                        val_split = LazyParquetDatasetSplit(
                            x=LazyParquetArray(combined_val_src),
                            y=combined_val_src.labels,
                            groups=combined_val_src.slides,
                            source=combined_val_src,
                        )
                elif extra_src is not None:
                    val_split = LazyParquetDatasetSplit(
                        x=LazyParquetArray(extra_src),
                        y=extra_src.labels,
                        groups=extra_src.slides,
                        source=extra_src,
                    )
                else:
                    val_split = extra_val

        return (
            VectorizedClientDataLoader(
                train_sources,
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


__all__ = [
    "CAMELYON17_CENTERS",
    "DEFAULT_TEST_CENTER",
    "DEFAULT_TRAIN_CENTERS",
    "DEFAULT_VAL_CENTER",
    "Camelyon17ParquetSource",
    "LazyJaxParquetArray",
    "LazyParquetArray",
    "LazyParquetDatasetSplit",
    "create_camelyon17_federated",
    "resolve_camelyon17_dir",
    "resolve_camelyon17_embeddings_file",
]
