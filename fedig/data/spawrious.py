"""Spawrious (Lynch et al., 2023): dog breeds whose backgrounds are spuriously correlated with the class.

The six benchmarks (``o2o_{easy,medium,hard}``, ``m2m_{easy,medium,hard}``) are index subsets of one download
(``spawrious224/{0,1}/{location}/{class}/*.png``). ``scripts/convert_spawrious_to_arrayrecord.py`` packs every image
once into ``spawrious_train.arrayrecord`` + ``spawrious_partition.npz`` (class / location / folder / rank metadata), and
:func:`build_spawrious` selects a benchmark's records exactly as upstream ``spawrious/torch.py``
(``_get_combinations`` / ``build_combination``). The one change: files are taken in **sorted** order (upstream uses
unsorted ``os.listdir``), so the selection is deterministic.

Clients (``env_partition``):
  * ``official``: each of the two training environments is split uniformly into ``num_clients // 2`` clients
    (``num_clients=2`` is the original benchmark).
  * ``beta_skew``: both environments are pooled and redistributed with
    :func:`fedig.data.partitioners.beta_skew_partition` over (class, source) groups, so each client has its own
    correlation strength (O2O: the class's spurious location vs the filler; M2M: first vs second location).

Validation: a fixed 20% holdout of each training environment (DomainBed-style, ``split_seed``), group = class x
location. Test: the official test combinations, same groups. Report average test accuracy (Spawrious' metric) and WGA.
"""

import os
from dataclasses import dataclass
from typing import Any

import numpy as np

from fedig.data.arrayrecord import build_arrayrecord_train_loader, load_arrayrecord_split, write_csr_partition
from fedig.data.base import DatasetSplit
from fedig.data.domainbed import DOMAINBED_SPLIT_SEED, DOMAINBED_VAL_FRACTION, domainbed_holdout
from fedig.data.partitioners import beta_skew_partition
from fedig.data.spurious import (
    clients_from_indices,
    fill_empty_clients,
    find_bundle,
    find_file,
    noisy_labels,
    resolve_dataset_dir,
    resolve_input_mode,
    synthetic_stand_in,
)

SPAWRIOUS_CLASSES = ("bulldog", "corgi", "dachshund", "labrador")
SPAWRIOUS_LOCATIONS = ("desert", "jungle", "dirt", "mountain", "snow", "beach")
SPAWRIOUS_TOTAL = 3168  # images per class and environment in upstream ``build_combination``
SPAWRIOUS_PROTOCOL = "spawrious224_all_v1"
SPAWRIOUS_EMBEDDINGS = "spawrious_resnet50.npz"
SPAWRIOUS_BENCHMARKS = ("o2o_easy", "o2o_medium", "o2o_hard", "m2m_easy", "m2m_medium", "m2m_hard")
ENV_PARTITIONS = ("official", "beta_skew")

# Upstream ``_get_combinations``: (training location per class group, test location per class group, filler).
# Class groups are ordered (bulldog, dachshund, labrador, corgi), as in ``build_combination``.
_COMBINATIONS = {
    "o2o_easy": (("desert", "jungle", "dirt", "snow"), ("dirt", "snow", "desert", "jungle"), "beach"),
    "o2o_medium": (("mountain", "beach", "dirt", "jungle"), ("jungle", "dirt", "beach", "snow"), "desert"),
    "o2o_hard": (("jungle", "mountain", "snow", "desert"), ("mountain", "snow", "desert", "jungle"), "beach"),
    "m2m_hard": (("dirt", "jungle", "snow", "beach"), ("snow", "beach", "dirt", "jungle"), None),
    "m2m_easy": (("desert", "mountain", "dirt", "jungle"), ("dirt", "jungle", "mountain", "desert"), None),
    "m2m_medium": (("beach", "snow", "mountain", "desert"), ("desert", "mountain", "beach", "snow"), None),
}
_CLASS_ORDER = ("bulldog", "dachshund", "labrador", "corgi")


@dataclass(frozen=True)
class Selection:
    """One upstream ``CustomImageFolder``: the first ``limit`` (sorted) images of folder/location/class."""

    env: int  # training environment (0 or 1); -1 for test
    cls: str
    folder: int
    location: str
    limit: int | None
    aligned: bool  # beta_skew source: class-aligned location (O2O spurious / M2M first) vs the other one


def spawrious_selections(benchmark: str, total: int = SPAWRIOUS_TOTAL) -> list[Selection]:
    """Upstream ``build_combination`` for one benchmark, as a flat list of image-folder selections."""
    if benchmark not in _COMBINATIONS:
        raise ValueError(f"Unknown Spawrious benchmark {benchmark!r}; choose from {SPAWRIOUS_BENCHMARKS}")
    group, test, filler = _COMBINATIONS[benchmark]
    sel = []
    if benchmark.startswith("m2m"):
        # Folder 0 only; environment 1 swaps the two locations of each class pair.
        env_locations = {
            "bulldog": (group[0], group[1]),
            "dachshund": (group[1], group[0]),
            "labrador": (group[2], group[3]),
            "corgi": (group[3], group[2]),
        }
        test_locations = {
            "bulldog": (test[0], test[1]),
            "dachshund": (test[1], test[0]),
            "labrador": (test[2], test[3]),
            "corgi": (test[3], test[2]),
        }
        for cls in _CLASS_ORDER:
            for env, loc in enumerate(env_locations[cls]):
                sel.append(Selection(env, cls, 0, loc, total, aligned=env == 0))
            for loc in test_locations[cls]:
                sel.append(Selection(-1, cls, 0, loc, None, aligned=True))
    else:
        # Folder = environment; int(0.97 T) / int(0.87 T) images from the spurious location, the rest from the filler.
        counts = (int(0.97 * total), int(0.87 * total))
        for i, cls in enumerate(_CLASS_ORDER):
            for env in (0, 1):
                sel.append(Selection(env, cls, env, group[i], counts[env], aligned=True))
                sel.append(Selection(env, cls, env, filler, total - counts[env], aligned=False))
                sel.append(Selection(-1, cls, env, test[i], None, aligned=True))
    return sel


@dataclass
class SpawriousSplit:
    """Record indices (into the all-images bundle) of one benchmark."""

    train: np.ndarray  # training records (validation holdout removed)
    train_env: np.ndarray  # environment (0/1) of each training record
    train_source: np.ndarray  # 2 * class + (0 aligned / 1 other), for beta_skew
    val: np.ndarray
    test: np.ndarray


def build_spawrious(
    cls: np.ndarray,
    loc: np.ndarray,
    folder: np.ndarray,
    rank: np.ndarray,
    benchmark: str,
    total: int = SPAWRIOUS_TOTAL,
    val_fraction: float = DOMAINBED_VAL_FRACTION,
    split_seed: int = DOMAINBED_SPLIT_SEED,
) -> SpawriousSplit:
    """Select a benchmark from per-record metadata (class / location index, folder, rank in sorted file order)."""
    envs: list[list[tuple[np.ndarray, int]]] = [[], []]
    test = []
    for s in spawrious_selections(benchmark, total):
        c, l_ = SPAWRIOUS_CLASSES.index(s.cls), SPAWRIOUS_LOCATIONS.index(s.location)
        idx = np.where((cls == c) & (loc == l_) & (folder == s.folder))[0]
        idx = idx[np.argsort(rank[idx], kind="stable")][: s.limit]
        if s.env < 0:
            test.append(idx)
        else:
            envs[s.env].append((idx, 2 * c + (0 if s.aligned else 1)))

    train, train_env, train_source, val = [], [], [], []
    for e, parts in enumerate(envs):
        idx = np.concatenate([p for p, _ in parts])
        src = np.concatenate([np.full(len(p), g, np.int32) for p, g in parts])
        tr, va = domainbed_holdout(len(idx), e, val_fraction, split_seed)
        train.append(idx[tr])
        train_env.append(np.full(len(tr), e, np.int32))
        train_source.append(src[tr])
        val.append(idx[va])
    return SpawriousSplit(
        train=np.concatenate(train),
        train_env=np.concatenate(train_env),
        train_source=np.concatenate(train_source),
        val=np.sort(np.concatenate(val)),
        test=np.sort(np.concatenate(test)),
    )


def spawrious_client_indices(
    split: SpawriousSplit,
    env_partition: str,
    num_clients: int,
    alpha: float,
    beta: float,
    seed: int,
    skew_mode: str,
) -> list[list[int]]:
    """Client partition as positions into ``split.train``."""
    if env_partition == "official":
        if num_clients % 2:
            raise ValueError(f"env_partition='official' splits 2 environments evenly; num_clients={num_clients} is odd")
        rng = np.random.default_rng(seed)
        clients = []
        for e in (0, 1):
            pos = rng.permutation(np.where(split.train_env == e)[0])
            clients += [np.sort(c).tolist() for c in np.array_split(pos, num_clients // 2)]
        return clients
    if env_partition == "beta_skew":
        aligned = tuple(2 * c for c in range(len(SPAWRIOUS_CLASSES)))
        n_groups = 2 * len(SPAWRIOUS_CLASSES)
        clients = beta_skew_partition(split.train_source, n_groups, aligned, num_clients, alpha, beta, seed, skew_mode)
        return fill_empty_clients(clients, np.arange(len(split.train)), seed)
    raise ValueError(f"env_partition must be one of {ENV_PARTITIONS}, got {env_partition!r}")


def spawrious_test_holdout(test: np.ndarray, fraction: float, split_seed: int) -> tuple[np.ndarray, np.ndarray]:
    """(holdout, remaining test) record indices: a fixed random ``fraction`` of the test environment."""
    perm = np.random.default_rng([split_seed, 1729]).permutation(len(test))
    n = int(round(fraction * len(test)))
    return np.sort(test[perm[:n]]), np.sort(test[perm[n:]])


def _has_spawrious(path: str) -> bool:
    return any(
        os.path.exists(os.path.join(path, f)) for f in ("spawrious_partition.npz", SPAWRIOUS_EMBEDDINGS, "spawrious224")
    )


def resolve_spawrious_dir(data_dir: str | None = None) -> str | None:
    """Directory holding ``spawrious224/``, the bundle or the embeddings."""
    return resolve_dataset_dir(["spawrious", "Spawrious"], _has_spawrious, data_dir)


def create_spawrious_federated(
    benchmark: str = "o2o_hard",
    env_partition: str = "official",
    num_clients: int = 2,
    image_size: int = 224,
    batch_size: int = 64,
    alpha: float = 8.5,
    beta: float = 2.0,
    skew_mode: str = "unidirectional",
    data_dir: str | None = None,
    input_mode: str = "auto",
    max_samples_eval: int | None = None,
    seed: int = 42,
    worker_count: int = 0,
    num_threads: int = 0,
    prefetch_buffer_size: int = 2,
    total: int = SPAWRIOUS_TOTAL,
    val_source: str = "train_domain",
    test_holdout_fraction: float = 0.05,
    label_noise: float = 0.0,
    split_seed: int = DOMAINBED_SPLIT_SEED,
) -> tuple[Any, DatasetSplit, DatasetSplit]:
    """Federated Spawrious ``benchmark`` with official or Beta-skew clients (see the module docstring).

    ``val_source="test_holdout"`` validates on a fixed random ``test_holdout_fraction`` of the test environment (the
    same for every seed, fixed by ``split_seed``) and removes it from the reported test set. That validation split
    carries no group ids, so model selection uses its accuracy (Spawrious' metric). The protocol peeks at the test
    distribution and must be disclosed.

    ``label_noise`` flips that fraction of the training-environment labels (train and its validation holdout) to a
    random other class, fixed by ``split_seed`` (same noisy data for every seed and method); test labels, and so the
    test holdout, stay clean.

    Returns:
        (train_loader, val_split, test_split)
    """
    root = resolve_spawrious_dir(data_dir)
    dirs = [data_dir, root]
    emb_file = find_file(SPAWRIOUS_EMBEDDINGS, dirs)
    bundle = find_bundle("spawrious", dirs, {"protocol": SPAWRIOUS_PROTOCOL, "image_size": image_size})
    mode = resolve_input_mode(input_mode, emb_file, bundle)
    if mode is None:
        return synthetic_stand_in(
            "Spawrious",
            num_clients,
            len(SPAWRIOUS_CLASSES),
            len(SPAWRIOUS_CLASSES) * len(SPAWRIOUS_LOCATIONS),
            image_size,
            batch_size,
            seed,
            worker_count,
            num_threads,
            prefetch_buffer_size,
        )

    meta = np.load(emb_file if mode == "embeddings" else bundle.partition)
    cls, loc = meta["cls"], meta["loc"]
    split = build_spawrious(cls, loc, meta["folder"], meta["rank"], benchmark, total)
    groups = (cls * len(SPAWRIOUS_LOCATIONS) + loc).astype(np.int32)
    positions = spawrious_client_indices(split, env_partition, num_clients, alpha, beta, seed, skew_mode)
    client_records = [split.train[p].tolist() for p in positions]
    val_idx, test_idx, val_groups = split.val, split.test, groups[split.val]
    if val_source == "test_holdout":
        val_idx, test_idx = spawrious_test_holdout(split.test, test_holdout_fraction, split_seed)
        val_groups = None
    elif val_source != "train_domain":
        raise ValueError(f"val_source must be 'train_domain' or 'test_holdout', got {val_source!r}")
    val_idx, test_idx = val_idx[:max_samples_eval], test_idx[:max_samples_eval]
    val_groups = None if val_groups is None else val_groups[: len(val_idx)]
    y = cls.astype(np.int32) if mode == "images" else meta["y"]  # image records are labelled with the class index
    y_train = y
    if label_noise > 0:
        sources = np.concatenate([split.train, split.val])
        y_train = noisy_labels(y, sources, label_noise, len(SPAWRIOUS_CLASSES), split_seed)

    if mode == "images":
        tag = f"{benchmark}_{env_partition}_{skew_mode}_a{alpha:g}_b{beta:g}_k{num_clients}_s{seed}_t{total}"
        cache = bundle.partition.removesuffix(".npz") + f"_{tag}.npz"
        if not os.path.isfile(cache):
            write_csr_partition(cache, client_records)
        shape = (image_size, image_size, 3)
        loader = build_arrayrecord_train_loader(
            bundle,
            shape,
            batch_size,
            num_clients,
            seed,
            worker_count,
            num_threads,
            prefetch_buffer_size,
            cache,
            label_map=y_train if label_noise > 0 else None,
        )
        val = load_arrayrecord_split(bundle.train, shape, groups=val_groups, indices=val_idx)
        val.y = y_train[val_idx]
        test = load_arrayrecord_split(bundle.train, shape, groups=groups[test_idx], indices=test_idx)
        return loader, val, test

    x = meta["x"]
    loader = clients_from_indices(
        x, y_train, client_records, batch_size, seed, worker_count, num_threads, prefetch_buffer_size
    )
    val = DatasetSplit(x=x[val_idx], y=y_train[val_idx], groups=val_groups)
    test = DatasetSplit(x=x[test_idx], y=y[test_idx], groups=groups[test_idx])
    return loader, val, test


__all__ = [
    "ENV_PARTITIONS",
    "SPAWRIOUS_BENCHMARKS",
    "SPAWRIOUS_CLASSES",
    "SPAWRIOUS_EMBEDDINGS",
    "SPAWRIOUS_LOCATIONS",
    "SPAWRIOUS_PROTOCOL",
    "SPAWRIOUS_TOTAL",
    "SpawriousSplit",
    "build_spawrious",
    "create_spawrious_federated",
    "resolve_spawrious_dir",
    "spawrious_client_indices",
    "spawrious_selections",
    "spawrious_test_holdout",
]
