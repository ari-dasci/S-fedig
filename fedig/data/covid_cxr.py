"""Covid-CXR (Salaudeen et al., TMLR 2025): five COVID-19 chest X-ray sources, DomainBed leave-one-domain-out.

Each source is one domain (one federated client when it trains); labels are binary (COVID-19 positive or not).
``scripts/prepare_covid_cxr.py`` normalizes the raw downloads into ``<root>/<domain>/<negative|positive>/*.png``,
after which the dataset follows the PACS / VLCS pipeline unchanged (:mod:`fedig.data.domainbed`).
Salaudeen et al. find an inverse ID/OOD correlation when ``covid_chestxray`` or ``covid_qu_ex`` is held out.
"""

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

# Environment order of the paper's DomainBed ``CovidCXR`` (env 0-4).
COVID_CXR_DOMAINS = ["cov_caldas", "covid_chestxray", "covid_gr", "covid_qu_ex", "polcovid"]
COVID_CXR_CLASSES = ["negative", "positive"]
# Train + test image counts reported by Salaudeen et al. (their file list is not public), to sanity-check prepares.
COVID_CXR_PAPER_SIZES = {
    "cov_caldas": 3935,
    "covid_chestxray": 782,
    "covid_gr": 852,
    "covid_qu_ex": 28503,
    "polcovid": 4793,
}

COVID_CXR_SPEC = DomainBedSpec(
    name="covid_cxr",
    domains=tuple(COVID_CXR_DOMAINS),
    classes=tuple(COVID_CXR_CLASSES),
    default_paths=(
        "./data/covid_cxr",
        "./data",
        os.path.expanduser("~/data/covid_cxr"),
        os.path.expanduser("~/Documentos/datasets/covid_cxr"),
    ),
    nested_dirs=("covid_cxr",),
)


def resolve_covid_cxr_dir(custom_path: str | None = None) -> str | None:
    """Find the directory holding the prepared Covid-CXR domain folders."""
    return resolve_domainbed_dir(COVID_CXR_SPEC, custom_path)


def create_covid_cxr_federated(
    test_domain: str = "covid_chestxray",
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
    """Covid-CXR in the DomainBed leave-one-domain-out protocol with training-domain validation.

    See :func:`fedig.data.domainbed.create_domainbed_federated`; bundles are written by
    ``scripts/convert_covid_cxr_to_arrayrecord.py``.

    Returns:
        (train_loader, val_split, test_split)
    """
    return create_domainbed_federated(
        COVID_CXR_SPEC,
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
    "COVID_CXR_CLASSES",
    "COVID_CXR_DOMAINS",
    "COVID_CXR_PAPER_SIZES",
    "COVID_CXR_SPEC",
    "create_covid_cxr_federated",
    "resolve_covid_cxr_dir",
]
