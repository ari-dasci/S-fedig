"""CelebA (Blond_Hair vs Male) with Beta-skew federated partitioning, as Waterbirds.

Target ``y = Blond_Hair``, spurious attribute ``a = Male``, group ``g = 2y + a`` (Sagawa et al., ICLR 2020).
Blond hair is strongly correlated with being female, so (non-blond, male) and (blond, female) are the aligned groups
and blond males (about 1% of train) the hardest minority. Clients get their own correlation strength via
:func:`fedig.data.partitioners.beta_skew_partition`, or ``skew_mode="groups"`` makes each of the 4 groups one
client (FedIG's client worst case then spans the Group DRO set, and uniform FedAvg is group-balanced ERM). Validation and test are the official splits with group labels;
model selection uses validation worst-group accuracy, as for Waterbirds.

Data: the ``flwrlabs/celeba`` parquet shards, packed by ``scripts/convert_celeba_to_arrayrecord.py`` into
``celeba_{train,val,test}.arrayrecord`` + ``celeba_partition.npz`` (groups + protocol metadata) after the Group DRO
preprocessing (center crop 178, resize). ``scripts/extract_embeddings.py --dataset celeba`` then writes
``celeba_resnet50.npz`` from that bundle.
"""

import os
from typing import Any

import numpy as np

from fedig.data.base import DatasetSplit
from fedig.data.partitioners import beta_skew_partition, group_partition
from fedig.data.spurious import (
    clients_from_indices,
    fill_empty_clients,
    find_bundle,
    find_file,
    load_bundle_with_partition,
    resolve_dataset_dir,
    resolve_input_mode,
    synthetic_stand_in,
)

CELEBA_TARGET = "Blond_Hair"
CELEBA_SPURIOUS = "Male"
CELEBA_N_GROUPS = 4
CELEBA_ALIGNED_GROUPS = (1, 2)  # (non-blond, male), (blond, female)
CELEBA_CENTER_CROP = 178
CELEBA_PROTOCOL = "celeba_blond_male_v1"
CELEBA_PREPROCESS = "center_crop178_resize"
CELEBA_PARQUET_DIR = "img_align+identity+attr"
CELEBA_EMBEDDINGS = "celeba_resnet50.npz"


def _has_celeba(path: str) -> bool:
    return any(
        os.path.exists(os.path.join(path, f)) for f in ("celeba_partition.npz", CELEBA_EMBEDDINGS, CELEBA_PARQUET_DIR)
    )


def resolve_celeba_dir(data_dir: str | None = None) -> str | None:
    """Directory holding the CelebA parquet shards, bundle or embeddings."""
    return resolve_dataset_dir(["celeba", "CelebA"], _has_celeba, data_dir)


def celeba_groups(blond: np.ndarray, male: np.ndarray) -> np.ndarray:
    return (2 * np.asarray(blond, np.int32) + np.asarray(male, np.int32)).astype(np.int32)


def create_celeba_federated(
    num_clients: int = 15,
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
) -> tuple[Any, DatasetSplit, DatasetSplit]:
    """Federated CelebA: Beta-skewed clients over the official train split, official val / test with groups.

    ``input_mode``: ``embeddings`` (frozen ResNet-50 features, MLP head), ``images`` (uint8 bundle, end-to-end) or
    ``auto`` (embeddings when extracted, else the bundle). The client partition depends on ``seed``.

    Returns:
        (train_loader, val_split, test_split)
    """
    root = resolve_celeba_dir(data_dir)
    dirs = [data_dir, root]
    emb_file = find_file(CELEBA_EMBEDDINGS, dirs)
    bundle = find_bundle("celeba", dirs, {"protocol": CELEBA_PROTOCOL, "image_size": image_size})
    mode = resolve_input_mode(input_mode, emb_file, bundle)
    if mode is None:
        return synthetic_stand_in(
            "CelebA",
            num_clients,
            2,
            CELEBA_N_GROUPS,
            image_size,
            batch_size,
            seed,
            worker_count,
            num_threads,
            prefetch_buffer_size,
        )

    meta = np.load(emb_file if mode == "embeddings" else bundle.partition)
    train_groups = meta["train_groups"]
    if skew_mode == "groups":
        if num_clients != CELEBA_N_GROUPS:
            raise ValueError(f"skew_mode='groups' needs num_clients={CELEBA_N_GROUPS}, got {num_clients}")
        client_indices = group_partition(train_groups, CELEBA_N_GROUPS)
    else:
        client_indices = beta_skew_partition(
            train_groups, CELEBA_N_GROUPS, CELEBA_ALIGNED_GROUPS, num_clients, alpha, beta, seed, skew_mode
        )
    client_indices = fill_empty_clients(client_indices, np.arange(len(train_groups)), seed)

    if mode == "images":
        tag = f"{skew_mode}_a{alpha:g}_b{beta:g}_k{num_clients}_s{seed}"
        return load_bundle_with_partition(
            bundle,
            image_size,
            client_indices,
            tag,
            batch_size,
            seed,
            worker_count,
            num_threads,
            prefetch_buffer_size,
            max_samples_eval,
            meta["val_groups"],
            meta["test_groups"],
        )

    n_eval = max_samples_eval
    loader = clients_from_indices(
        meta["train_x"],
        meta["train_y"],
        client_indices,
        batch_size,
        seed,
        worker_count,
        num_threads,
        prefetch_buffer_size,
    )
    val = DatasetSplit(x=meta["val_x"][:n_eval], y=meta["val_y"][:n_eval], groups=meta["val_groups"][:n_eval])
    test = DatasetSplit(x=meta["test_x"][:n_eval], y=meta["test_y"][:n_eval], groups=meta["test_groups"][:n_eval])
    return loader, val, test


__all__ = [
    "CELEBA_ALIGNED_GROUPS",
    "CELEBA_CENTER_CROP",
    "CELEBA_EMBEDDINGS",
    "CELEBA_PARQUET_DIR",
    "CELEBA_PREPROCESS",
    "CELEBA_PROTOCOL",
    "CELEBA_SPURIOUS",
    "CELEBA_TARGET",
    "celeba_groups",
    "create_celeba_federated",
    "resolve_celeba_dir",
]
