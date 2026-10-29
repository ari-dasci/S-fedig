"""DomainBed image-folder datasets (PACS, VLCS): leave-one-domain-out with training-domain validation.

A dataset is laid out as ``<root>/<domain>/<class>/*.jpg`` and described by a :class:`DomainBedSpec`.
Each training domain is one federated client and contributes a random ``val_fraction`` holdout (fixed by
``split_seed``) to a pooled validation split used for model selection; the held-out domain is the full test set.
The same split is used by the in-memory loader and by :func:`convert_domainbed_to_arrayrecord`.
"""

import io
import os
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
from PIL import Image, ImageFile

from fedig.data.arrayrecord import find_arrayrecord_bundle, load_arrayrecord_federated
from fedig.data.base import DatasetSplit, VectorizedClientDataLoader

# Stored in ArrayRecord partition metadata so stale bundles are rejected.
DOMAINBED_PROTOCOL = "domainbed_train_domain_val"
DOMAINBED_VAL_FRACTION = 0.2
DOMAINBED_SPLIT_SEED = 0
# Frozen ImageNet backbone of the ``embeddings`` input mode (``<name>_<test>_resnet18.npz`` next to the bundle).
DOMAINBED_EMBEDDING_BACKBONE = "resnet18"

_ENV_VARS = ("DATA_DIR", "FEDIG_DATA_DIR", "FEDDACI_DATA_DIR")

# The DomainBed VLCS release has 4 truncated LabelMe JPEGs; DomainBed decodes them partially, and so do we.
ImageFile.LOAD_TRUNCATED_IMAGES = True


@dataclass(frozen=True)
class DomainBedSpec:
    name: str  # dataset identifier, also the ArrayRecord bundle prefix
    domains: tuple[str, ...]  # canonical folder names; the index seeds the holdout split
    classes: tuple[str, ...]
    default_paths: tuple[str, ...]  # searched after data_dir and the DATA_DIR environment variables
    nested_dirs: tuple[str, ...]  # subfolders of a data root that may hold the domain folders

    def canonical_domain(self, domain: str) -> str:
        """Case-insensitive lookup of a domain name (``voc2007`` -> ``VOC2007``)."""
        by_lower = {d.lower(): d for d in self.domains}
        if domain.lower() not in by_lower:
            raise ValueError(f"test_domain '{domain}' is not valid for {self.name}. Choose from: {list(self.domains)}")
        return by_lower[domain.lower()]

    def bundle_prefix(self, test_domain: str) -> str:
        return f"{self.name}_{self.canonical_domain(test_domain).lower()}"

    def embeddings_file(self, test_domain: str) -> str:
        return f"{self.bundle_prefix(test_domain)}_{DOMAINBED_EMBEDDING_BACKBONE}.npz"


def _find_domain_dir(base: str, domains: tuple[str, ...], max_depth: int = 2) -> str | None:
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


def resolve_domainbed_dir(spec: DomainBedSpec, custom_path: str | None = None) -> str | None:
    """Find the directory holding the domain folders of ``spec``."""
    candidates = []
    if custom_path:
        expanded_custom = os.path.abspath(os.path.expanduser(custom_path))
        candidates.append(expanded_custom)
        candidates.extend(os.path.join(expanded_custom, n) for n in spec.nested_dirs)
    for env_var in _ENV_VARS:
        env_val = os.environ.get(env_var)
        if env_val:
            expanded_env = os.path.abspath(os.path.expanduser(env_val))
            candidates.extend(os.path.join(expanded_env, n) for n in spec.nested_dirs)
            candidates.append(expanded_env)
    candidates.extend(spec.default_paths)

    for p in candidates:
        if p and os.path.isdir(p):
            found = _find_domain_dir(p, spec.domains, max_depth=2)
            if found is not None:
                return found
    return None


def _subdirs(path: str) -> dict[str, str]:
    try:
        return {d.lower(): d for d in os.listdir(path) if os.path.isdir(os.path.join(path, d))}
    except OSError:
        return {}


def list_domain_files(spec: DomainBedSpec, domain_path: str) -> list[tuple[str, int]]:
    """``(path, label)`` of every file in a domain folder, ordered by class then file name."""
    class_dirs = _subdirs(domain_path)
    files = []
    for class_idx, class_name in enumerate(spec.classes):
        actual = class_dirs.get(class_name.lower())
        if actual is None:
            continue
        cdir = os.path.join(domain_path, actual)
        try:
            files += [(os.path.join(cdir, f), class_idx) for f in sorted(os.listdir(cdir))]
        except OSError:
            continue
    return files


def domain_path(root: str, domain: str) -> str:
    return os.path.join(root, _subdirs(root).get(domain.lower(), domain))


def load_domain_images(
    spec: DomainBedSpec,
    domain_path: str,
    image_size: int = 224,
    max_samples: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Load a domain folder as uint8 ``(N, image_size, image_size, 3)`` images and int32 labels."""
    images = []
    labels = []
    for fpath, class_idx in list_domain_files(spec, domain_path):
        try:
            with Image.open(fpath) as img:
                images.append(np.asarray(img.convert("RGB").resize((image_size, image_size)), dtype=np.uint8))
                labels.append(class_idx)
        except Exception:
            continue
        if max_samples is not None and len(images) >= max_samples:
            break

    if len(images) == 0:
        return np.zeros((0, image_size, image_size, 3), dtype=np.uint8), np.zeros((0,), dtype=np.int32)
    return np.asarray(images, dtype=np.uint8), np.asarray(labels, dtype=np.int32)


def domainbed_holdout(n: int, domain_index: int, val_fraction: float, split_seed: int) -> tuple[np.ndarray, np.ndarray]:
    """DomainBed training-domain validation split of one domain: returns (train_idx, val_idx).

    The permutation depends only on (split_seed, domain), never on the held-out test domain or the
    training seed, so a domain is split identically in every leave-one-domain-out experiment.
    """
    rng = np.random.default_rng([split_seed, domain_index])
    perm = rng.permutation(n)
    n_val = int(round(n * val_fraction)) if n > 1 else 0
    return np.sort(perm[n_val:]), np.sort(perm[:n_val])


def _empty_split(image_size: int) -> DatasetSplit:
    return DatasetSplit(x=np.zeros((0, image_size, image_size, 3), np.uint8), y=np.zeros((0,), np.int32))


def create_domainbed_federated(
    spec: DomainBedSpec,
    test_domain: str,
    image_size: int = 224,
    batch_size: int = 64,
    num_clients: int | None = None,
    data_dir: str | None = None,
    max_samples_per_domain: int | None = None,
    max_samples_eval: int | None = None,
    seed: int = 42,
    val_fraction: float = DOMAINBED_VAL_FRACTION,
    split_seed: int = DOMAINBED_SPLIT_SEED,
    input_mode: str = "images",
    worker_count: int = 0,
    num_threads: int = 0,
    prefetch_buffer_size: int = 2,
) -> tuple[Any, DatasetSplit, DatasetSplit]:
    """Leave-one-domain-out federated split of a DomainBed dataset with training-domain validation.

    Uses a precomputed ArrayRecord bundle when one matching the protocol, test domain, image size and
    split exists (see :func:`convert_domainbed_to_arrayrecord`); otherwise loads domain folders in memory.
    ``input_mode="embeddings"`` loads the frozen ResNet-18 features of that bundle instead
    (``scripts/extract_embeddings.py``), the same split as float32 vectors.

    Returns:
        (train_loader, val_split, test_split)
    """
    test_domain = spec.canonical_domain(test_domain)
    resolved_dir = resolve_domainbed_dir(spec, data_dir)
    if input_mode == "embeddings":
        return load_domainbed_embeddings(
            spec,
            test_domain,
            [data_dir, resolved_dir],
            batch_size=batch_size,
            max_samples_eval=max_samples_eval,
            seed=seed,
            val_fraction=val_fraction,
            split_seed=split_seed,
            worker_count=worker_count,
            num_threads=num_threads,
            prefetch_buffer_size=prefetch_buffer_size,
        )

    bundle = find_arrayrecord_bundle(
        [data_dir, resolved_dir],
        [spec.bundle_prefix(test_domain), spec.name],
        required_meta={
            "protocol": DOMAINBED_PROTOCOL,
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

    train_domains = [d for d in spec.domains if d != test_domain][:num_clients]
    if resolved_dir is None:
        print(f"[fedig WARNING] {spec.name} data not found; using a random synthetic stand-in (for tests only).")
        rng = np.random.default_rng(seed)
        n = max_samples_per_domain or 200

        def load(_: str, cap: int | None) -> tuple[np.ndarray, np.ndarray]:
            k = min(n, cap) if cap is not None else n
            return (
                rng.integers(0, 256, size=(k, image_size, image_size, 3), dtype=np.uint8),
                rng.integers(0, len(spec.classes), size=(k,)).astype(np.int32),
            )
    else:

        def load(domain: str, cap: int | None) -> tuple[np.ndarray, np.ndarray]:
            return load_domain_images(spec, domain_path(resolved_dir, domain), image_size=image_size, max_samples=cap)

    client_data, val_x, val_y = [], [], []
    for d in train_domains:
        x_d, y_d = load(d, max_samples_per_domain)
        tr_idx, va_idx = domainbed_holdout(len(x_d), spec.domains.index(d), val_fraction, split_seed)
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


def load_domainbed_embeddings(
    spec: DomainBedSpec,
    test_domain: str,
    dirs: list[str | None],
    batch_size: int,
    max_samples_eval: int | None,
    seed: int,
    val_fraction: float,
    split_seed: int,
    worker_count: int = 0,
    num_threads: int = 0,
    prefetch_buffer_size: int = 2,
) -> tuple[VectorizedClientDataLoader, DatasetSplit, DatasetSplit]:
    """Frozen-backbone features of a bundle: one client per training domain (the bundle's CSR offsets)."""
    name = spec.embeddings_file(test_domain)
    path = next((os.path.join(d, name) for d in dirs if d and os.path.isfile(os.path.join(d, name))), None)
    if path is None:
        raise FileNotFoundError(
            f"input_mode='embeddings' but {name} not found; run scripts/extract_embeddings.py --dataset {spec.name}"
        )
    meta = np.load(path)
    expected = {"protocol": DOMAINBED_PROTOCOL, "test_domain": test_domain, "val_fraction": val_fraction}
    expected["split_seed"] = split_seed
    stale = {k: meta[k].item() for k, v in expected.items() if meta[k].item() != v}
    if stale:
        raise ValueError(f"{path} was extracted from another split ({stale}); re-extract it")
    off = meta["offsets"]
    x, y = meta["train_x"], meta["train_y"]
    loader = VectorizedClientDataLoader(
        [(x[a:b], y[a:b]) for a, b in zip(off[:-1], off[1:])],
        batch_size=batch_size,
        seed=seed,
        worker_count=worker_count,
        num_threads=num_threads,
        prefetch_buffer_size=prefetch_buffer_size,
    )
    val = DatasetSplit(x=meta["val_x"][:max_samples_eval], y=meta["val_y"][:max_samples_eval])
    test = DatasetSplit(x=meta["test_x"][:max_samples_eval], y=meta["test_y"][:max_samples_eval])
    return loader, val, test


# ----------------------------------------------------------------------------- ArrayRecord conversion


def read_domain_records(spec: DomainBedSpec, root: str) -> dict[str, list[tuple[bytes, int]]]:
    """Raw encoded image bytes and labels of every domain folder under ``root``."""
    print(f"  Scanning {spec.name} domain folders in: {root} ...")
    records: dict[str, list[tuple[bytes, int]]] = {}
    for domain in spec.domains:
        records[domain] = []
        for fpath, label in list_domain_files(spec, domain_path(root, domain)):
            try:
                with open(fpath, "rb") as f:
                    b = f.read()
            except OSError:
                continue
            if b:
                records[domain].append((b, label))
    return records


def _process_image_to_uint8(img_bytes: bytes, target_size: int) -> np.ndarray:
    """Decode image bytes and resize to (target_size, target_size, 3) uint8."""
    with Image.open(io.BytesIO(img_bytes)) as pil_img:
        resized = pil_img.convert("RGB").resize((target_size, target_size), Image.Resampling.BILINEAR)
        return np.asarray(resized, dtype=np.uint8)


def _write_records(path: str, records: list[tuple[bytes, int]], image_size: int) -> None:
    from array_record.python import array_record_module

    from fedig.data.fl_datasource import encode_image_record

    writer = array_record_module.ArrayRecordWriter(path, "group_size:1")
    for img_b, lbl in records:
        writer.write(encode_image_record(_process_image_to_uint8(img_b, image_size), lbl))
    writer.close()
    print(f"  -> {path} ({os.path.getsize(path) / 2**20:.1f} MB, {len(records)} records)")


def convert_domainbed_to_arrayrecord(
    spec: DomainBedSpec,
    records_by_domain: dict[str, list[tuple[bytes, int]]],
    out_dir: str,
    test_domain: str,
    image_size: int = 224,
    val_fraction: float = DOMAINBED_VAL_FRACTION,
    split_seed: int = DOMAINBED_SPLIT_SEED,
    max_train_samples_per_domain: int | None = None,
    max_eval_samples: int | None = None,
) -> None:
    """Pack one held-out test domain following the DomainBed protocol.

    Writes ``<name>_<test>_{train,val,test}.arrayrecord`` and ``<name>_<test>_partition.npz``:
      * train: the training domains (one client each) minus their validation holdout
      * val:   pooled ``val_fraction`` holdout of every training domain (model selection)
      * test:  the full held-out domain
    The holdout is :func:`domainbed_holdout`, identical to the in-memory loader.
    """
    test_domain = spec.canonical_domain(test_domain)
    os.makedirs(out_dir, exist_ok=True)
    prefix = os.path.join(out_dir, spec.bundle_prefix(test_domain))
    train_domains = [d for d in spec.domains if d != test_domain]

    print("=" * 80)
    print(f"  {spec.name} -> ArrayRecord ({DOMAINBED_PROTOCOL})")
    print(f"  Output         : {prefix}_*")
    print(f"  Test domain    : {test_domain} (100%)")
    print(f"  Train domains  : {train_domains} ({val_fraction:.0%} of each held out for validation)")
    print(f"  Image size     : {image_size}x{image_size} uint8, split_seed={split_seed}")
    print("=" * 80)

    t0 = time.perf_counter()
    train_records: list[tuple[bytes, int]] = []
    val_records: list[tuple[bytes, int]] = []
    offsets = [0]
    for d in train_domains:
        recs = records_by_domain.get(d, [])[:max_train_samples_per_domain]
        tr_idx, va_idx = domainbed_holdout(len(recs), spec.domains.index(d), val_fraction, split_seed)
        train_records += [recs[i] for i in tr_idx]
        val_records += [recs[i] for i in va_idx]
        offsets.append(len(train_records))
        print(f"  Client '{d}': {len(tr_idx)} train / {len(va_idx)} val")

    _write_records(f"{prefix}_train.arrayrecord", train_records, image_size)
    _write_records(f"{prefix}_val.arrayrecord", val_records[:max_eval_samples], image_size)
    _write_records(f"{prefix}_test.arrayrecord", records_by_domain.get(test_domain, [])[:max_eval_samples], image_size)
    np.savez(
        f"{prefix}_partition.npz",
        indices=np.arange(len(train_records), dtype=np.int64),
        offsets=np.array(offsets, dtype=np.int64),
        protocol=DOMAINBED_PROTOCOL,
        test_domain=test_domain,
        train_domains=np.array(train_domains),
        image_size=image_size,
        val_fraction=val_fraction,
        split_seed=split_seed,
    )
    print(f"  Done in {time.perf_counter() - t0:.1f}s. Runs with --dataset {spec.name} --test-domain {test_domain}")
    print(f"  --data-dir {out_dir} will use this bundle automatically.")


__all__ = [
    "DOMAINBED_EMBEDDING_BACKBONE",
    "DOMAINBED_PROTOCOL",
    "DOMAINBED_SPLIT_SEED",
    "DOMAINBED_VAL_FRACTION",
    "DomainBedSpec",
    "convert_domainbed_to_arrayrecord",
    "create_domainbed_federated",
    "domain_path",
    "domainbed_holdout",
    "list_domain_files",
    "load_domain_images",
    "load_domainbed_embeddings",
    "read_domain_records",
    "resolve_domainbed_dir",
]
