"""PACS loader (DomainBed leave-one-domain-out protocol) for federated domain generalization."""

import os
from typing import Any

import numpy as np

from fedig.data import domainbed
from fedig.data.base import DatasetSplit
from fedig.data.domainbed import DOMAINBED_PROTOCOL, DOMAINBED_SPLIT_SEED, DOMAINBED_VAL_FRACTION, DomainBedSpec

PACS_DOMAINS = ["art_painting", "cartoon", "photo", "sketch"]
PACS_CLASSES = ["dog", "elephant", "giraffe", "guitar", "horse", "house", "person"]

PACS_PROTOCOL = DOMAINBED_PROTOCOL
PACS_VAL_FRACTION = DOMAINBED_VAL_FRACTION
PACS_SPLIT_SEED = DOMAINBED_SPLIT_SEED

PACS_SPEC = DomainBedSpec(
    name="pacs",
    domains=tuple(PACS_DOMAINS),
    classes=tuple(PACS_CLASSES),
    default_paths=(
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
    ),
    nested_dirs=("PACS/PACS", "PACS/kfold", "PACS", "pacs/pacs", "pacs/kfold", "pacs", "kfold"),
)


def resolve_pacs_dir(custom_path: str | None = None) -> str | None:
    """Find valid PACS directory containing domain folders."""
    return domainbed.resolve_domainbed_dir(PACS_SPEC, custom_path)


def domainbed_holdout(n: int, domain: str, val_fraction: float, split_seed: int) -> tuple[np.ndarray, np.ndarray]:
    """DomainBed training-domain validation split of one PACS domain: returns (train_idx, val_idx)."""
    return domainbed.domainbed_holdout(n, PACS_DOMAINS.index(domain), val_fraction, split_seed)


def create_pacs_federated(
    test_domain: str = "cartoon",
    image_size: int = 224,
    batch_size: int = 64,
    num_clients: int | None = None,
    data_dir: str | None = None,
    max_samples_per_domain: int | None = None,
    max_samples_eval: int | None = None,
    seed: int = 42,
    val_fraction: float = PACS_VAL_FRACTION,
    split_seed: int = PACS_SPLIT_SEED,
    worker_count: int = 0,
    num_threads: int = 0,
    prefetch_buffer_size: int = 2,
) -> tuple[Any, DatasetSplit, DatasetSplit]:
    """PACS in the DomainBed leave-one-domain-out protocol with training-domain validation.

    See :func:`fedig.data.domainbed.create_domainbed_federated`; bundles are written by
    ``scripts/convert_pacs_to_arrayrecord.py``.

    Returns:
        (train_loader, val_split, test_split)
    """
    return domainbed.create_domainbed_federated(
        PACS_SPEC,
        test_domain,
        image_size=image_size,
        batch_size=batch_size,
        num_clients=num_clients,
        data_dir=data_dir,
        max_samples_per_domain=max_samples_per_domain,
        max_samples_eval=max_samples_eval,
        seed=seed,
        val_fraction=val_fraction,
        split_seed=split_seed,
        worker_count=worker_count,
        num_threads=num_threads,
        prefetch_buffer_size=prefetch_buffer_size,
    )


__all__ = [
    "PACS_PROTOCOL",
    "PACS_SPEC",
    "PACS_SPLIT_SEED",
    "PACS_VAL_FRACTION",
    "domainbed_holdout",
    "PACS_CLASSES",
    "PACS_DOMAINS",
    "create_pacs_federated",
    "resolve_pacs_dir",
]
