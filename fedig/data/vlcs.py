"""VLCS loader (DomainBed leave-one-domain-out protocol) for federated domain generalization."""

import os
from typing import Any

from fedig.data.base import DatasetSplit
from fedig.data.domainbed import (
    DOMAINBED_SPLIT_SEED,
    DOMAINBED_VAL_FRACTION,
    DomainBedSpec,
    create_domainbed_federated,
    resolve_domainbed_dir,
)

VLCS_DOMAINS = ["Caltech101", "LabelMe", "SUN09", "VOC2007"]
VLCS_CLASSES = ["bird", "car", "chair", "dog", "person"]
# Image counts of the DomainBed release, used to sanity-check downloads.
VLCS_DOMAIN_SIZES = {"Caltech101": 1415, "LabelMe": 2656, "SUN09": 3282, "VOC2007": 3376}

VLCS_SPEC = DomainBedSpec(
    name="vlcs",
    domains=tuple(VLCS_DOMAINS),
    classes=tuple(VLCS_CLASSES),
    default_paths=(
        "./data/VLCS",
        "./data/vlcs",
        "./data",
        os.path.expanduser("~/data/VLCS"),
        os.path.expanduser("~/data/vlcs"),
        os.path.expanduser("~/VLCS"),
        os.path.expanduser("~/Documentos/VLCS"),
        os.path.expanduser("~/Documentos/datasets/VLCS"),
        os.path.expanduser("~/Documentos/datasets/vlcs"),
    ),
    nested_dirs=("VLCS/VLCS", "VLCS", "vlcs/vlcs", "vlcs"),
)


def resolve_vlcs_dir(custom_path: str | None = None) -> str | None:
    """Find valid VLCS directory containing domain folders."""
    return resolve_domainbed_dir(VLCS_SPEC, custom_path)


def create_vlcs_federated(
    test_domain: str = "VOC2007",
    image_size: int = 224,
    batch_size: int = 64,
    num_clients: int | None = None,
    data_dir: str | None = None,
    max_samples_per_domain: int | None = None,
    max_samples_eval: int | None = None,
    seed: int = 42,
    val_fraction: float = DOMAINBED_VAL_FRACTION,
    split_seed: int = DOMAINBED_SPLIT_SEED,
    worker_count: int = 0,
    num_threads: int = 0,
    prefetch_buffer_size: int = 2,
) -> tuple[Any, DatasetSplit, DatasetSplit]:
    """VLCS in the DomainBed leave-one-domain-out protocol with training-domain validation.

    See :func:`fedig.data.domainbed.create_domainbed_federated`; bundles are written by
    ``scripts/convert_vlcs_to_arrayrecord.py``. ``test_domain`` is case-insensitive.

    Returns:
        (train_loader, val_split, test_split)
    """
    return create_domainbed_federated(
        VLCS_SPEC,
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
    "VLCS_CLASSES",
    "VLCS_DOMAINS",
    "VLCS_DOMAIN_SIZES",
    "VLCS_SPEC",
    "create_vlcs_federated",
    "resolve_vlcs_dir",
]
