"""Dataset loading and dispatching for FedIG."""

from typing import Any

import numpy as np

from fedig.config import ExperimentConfig
from fedig.data.arrayrecord import (
    ArrayRecordBundle,
    RoundLoader,
    find_arrayrecord_bundle,
    load_arrayrecord_federated,
    load_arrayrecord_split,
)
from fedig.data.base import (
    ClientPartitioner,
    DatasetSplit,
    DirichletPartitioner,
    DomainPartitioner,
    FederatedClientDataSource,
    IIDPartitioner,
    IndexListPartitioner,
    PrecomputedCSRPartitioner,
    VectorizedClientDataLoader,
    holdout_validation,
)
from fedig.data.blender_shapes import (
    SYNTH01_TEST_ENVS,
    create_blender_shapes_federated,
    create_synth02_federated,
    resolve_blender_shapes_dir,
)
from fedig.data.camelyon17 import (
    Camelyon17ParquetSource,
    LazyParquetArray,
    LazyParquetDatasetSplit,
    create_camelyon17_federated,
    resolve_camelyon17_dir,
)
from fedig.data.celeba import create_celeba_federated, resolve_celeba_dir
from fedig.data.civil_comments import create_civil_comments_federated
from fedig.data.colored_mnist import (
    create_irm_prob_colored_mnist,
    create_prob_colored_mnist,
    resolve_mnist_dir,
)
from fedig.data.covid_cxr import COVID_CXR_SPEC, create_covid_cxr_federated, resolve_covid_cxr_dir
from fedig.data.domainbed import DomainBedSpec, create_domainbed_federated
from fedig.data.fed_isic2019 import create_fed_isic2019_federated, resolve_fed_isic2019_dir
from fedig.data.fl_datasource import FLRoundDataSource, encode_image_record, make_image_decoder
from fedig.data.loader import H100PrefetchIterator, build_fl_dataloader, get_default_accelerator_device
from fedig.data.pacs import PACS_SPEC, create_pacs_federated, resolve_pacs_dir
from fedig.data.spawrious import create_spawrious_federated, resolve_spawrious_dir
from fedig.data.vlcs import VLCS_SPEC, create_vlcs_federated, resolve_vlcs_dir
from fedig.data.waterbirds import create_waterbirds_federated, resolve_waterbirds_dir

# One spec per name in ``fedig.config.DOMAINBED_DATASETS``.
DOMAINBED_SPECS: dict[str, DomainBedSpec] = {s.name: s for s in (PACS_SPEC, VLCS_SPEC, COVID_CXR_SPEC)}


def get_federated_data(
    config: ExperimentConfig,
) -> tuple[Any, DatasetSplit, DatasetSplit]:
    """Instantiate the federated train loader, validation split and test split.

    Validation is for hyperparameter/round selection; test is only for final reporting.
    """
    dataset = config.dataset
    batch_size = config.batch_size
    seed = config.seed
    worker_count = config.data_workers
    num_threads = config.data_threads
    prefetch_buffer_size = config.data_prefetch

    if dataset == "irm_prob_colored_mnist":
        return create_irm_prob_colored_mnist(
            batch_size=batch_size,
            samples_per_client=config.samples_per_client,
            data_dir=config.data_dir,
            seed=seed,
            val_fraction=config.val_fraction,
            val_source=config.val_source,
            worker_count=worker_count,
            num_threads=num_threads,
            prefetch_buffer_size=prefetch_buffer_size,
        )
    elif dataset == "prob_colored_mnist":
        return create_prob_colored_mnist(
            num_clients=config.num_clients,
            samples_per_client=config.samples_per_client or 300,
            alpha=config.beta_alpha,
            beta=config.beta_beta,
            batch_size=batch_size,
            data_dir=config.data_dir,
            seed=seed,
            val_fraction=config.val_fraction,
            worker_count=worker_count,
            num_threads=num_threads,
            prefetch_buffer_size=prefetch_buffer_size,
        )
    elif dataset in ("synth01", "synth01_l"):
        return create_blender_shapes_federated(
            batch_size=batch_size,
            samples_per_client=config.samples_per_client,
            data_dir=config.data_dir,
            seed=seed,
            val_fraction=config.val_fraction,
            val_source=config.val_source,
            test_envs=SYNTH01_TEST_ENVS,
            subdir=dataset,
            worker_count=worker_count,
            num_threads=num_threads,
            prefetch_buffer_size=prefetch_buffer_size,
        )
    elif dataset.startswith("synth02_"):
        return create_synth02_federated(
            condition=dataset.removeprefix("synth02_"),
            batch_size=batch_size,
            data_dir=config.data_dir,
            seed=seed,
            val_fraction=config.val_fraction,
            val_source=config.val_source,
            worker_count=worker_count,
            num_threads=num_threads,
            prefetch_buffer_size=prefetch_buffer_size,
        )
    elif dataset == "blender_shapes":
        return create_blender_shapes_federated(
            batch_size=batch_size,
            samples_per_client=config.samples_per_client,
            data_dir=config.data_dir,
            seed=seed,
            val_fraction=config.val_fraction,
            worker_count=worker_count,
            num_threads=num_threads,
            prefetch_buffer_size=prefetch_buffer_size,
        )
    elif dataset in DOMAINBED_SPECS:
        return create_domainbed_federated(
            DOMAINBED_SPECS[dataset],
            config.test_domain,
            image_size=config.image_shape[0],
            batch_size=batch_size,
            num_clients=config.num_clients,
            data_dir=config.data_dir,
            max_samples_per_domain=config.samples_per_client,
            max_samples_eval=config.max_samples_eval,
            seed=seed,
            val_fraction=config.val_fraction,
            input_mode=config.input_mode,
            worker_count=worker_count,
            num_threads=num_threads,
            prefetch_buffer_size=prefetch_buffer_size,
        )
    elif dataset == "civil_comments":
        return create_civil_comments_federated(
            config.test_domain,
            batch_size=batch_size,
            num_clients=config.num_clients,
            data_dir=config.data_dir,
            max_samples_eval=config.max_samples_eval,
            seed=seed,
            val_fraction=config.val_fraction,
            worker_count=worker_count,
            num_threads=num_threads,
            prefetch_buffer_size=prefetch_buffer_size,
        )
    elif dataset == "waterbirds":
        img_size = config.image_shape[0]
        return create_waterbirds_federated(
            num_clients=config.num_clients,
            image_size=img_size,
            batch_size=batch_size,
            alpha=config.beta_alpha,
            beta=config.beta_beta,
            data_dir=config.data_dir,
            seed=seed,
            skew_mode=config.skew_mode,
            worker_count=worker_count,
            num_threads=num_threads,
            prefetch_buffer_size=prefetch_buffer_size,
        )
    elif dataset == "celeba":
        return create_celeba_federated(
            num_clients=config.num_clients,
            image_size=config.image_shape[0],
            batch_size=batch_size,
            alpha=config.beta_alpha,
            beta=config.beta_beta,
            skew_mode=config.skew_mode,
            data_dir=config.data_dir,
            input_mode=config.input_mode,
            max_samples_eval=config.max_samples_eval,
            seed=seed,
            worker_count=worker_count,
            num_threads=num_threads,
            prefetch_buffer_size=prefetch_buffer_size,
        )
    elif dataset == "spawrious":
        return create_spawrious_federated(
            benchmark=config.test_domain or "o2o_hard",
            env_partition=config.env_partition,
            val_source=config.val_source,
            test_holdout_fraction=config.test_holdout_fraction,
            label_noise=config.label_noise,
            num_clients=config.num_clients,
            image_size=config.image_shape[0],
            batch_size=batch_size,
            alpha=config.beta_alpha,
            beta=config.beta_beta,
            skew_mode=config.skew_mode,
            data_dir=config.data_dir,
            input_mode=config.input_mode,
            max_samples_eval=config.max_samples_eval,
            seed=seed,
            worker_count=worker_count,
            num_threads=num_threads,
            prefetch_buffer_size=prefetch_buffer_size,
        )
    elif dataset == "camelyon17":
        test_center = int(config.test_domain) if config.test_domain is not None else 2
        img_size = config.image_shape[0]
        return create_camelyon17_federated(
            test_center=test_center,
            image_size=img_size,
            batch_size=batch_size,
            num_clients=config.num_clients,
            data_dir=config.data_dir,
            max_samples_per_client=config.samples_per_client,
            max_samples_eval=config.max_samples_eval,
            seed=seed,
            val_fraction=config.val_fraction,
            worker_count=worker_count,
            num_threads=num_threads,
            prefetch_buffer_size=prefetch_buffer_size,
        )
    elif dataset == "fed_isic2019":
        test_center = int(config.test_domain) if config.test_domain is not None else 5
        img_size = config.image_shape[0]
        return create_fed_isic2019_federated(
            test_center=test_center,
            val_fraction=config.val_fraction,
            image_size=img_size,
            batch_size=batch_size,
            num_clients=config.num_clients,
            data_dir=config.data_dir,
            max_samples_per_center=config.samples_per_client,
            max_samples_eval=config.max_samples_eval,
            seed=seed,
            worker_count=worker_count,
            num_threads=num_threads,
            prefetch_buffer_size=prefetch_buffer_size,
        )
    elif dataset == "synthetic":
        rng = np.random.default_rng(seed)
        K = config.num_clients
        N = 100
        H, W, C = config.image_shape
        C_out = config.num_classes
        client_data = [
            (
                rng.normal(size=(N, H, W, C)).astype(np.float32),
                rng.integers(0, C_out, size=(N,)).astype(np.int32),
            )
            for _ in range(K)
        ]
        val_x = rng.normal(size=(50, H, W, C)).astype(np.float32)
        val_y = rng.integers(0, C_out, size=(50,)).astype(np.int32)
        test_x = rng.normal(size=(50, H, W, C)).astype(np.float32)
        test_y = rng.integers(0, C_out, size=(50,)).astype(np.int32)
        return (
            VectorizedClientDataLoader(
                client_data,
                batch_size=batch_size,
                seed=seed,
                worker_count=worker_count,
                num_threads=num_threads,
                prefetch_buffer_size=prefetch_buffer_size,
            ),
            DatasetSplit(x=val_x, y=val_y),
            DatasetSplit(x=test_x, y=test_y),
        )
    else:
        raise ValueError(f"Unknown dataset: {dataset}")


__all__ = [
    "ArrayRecordBundle",
    "DOMAINBED_SPECS",
    "Camelyon17ParquetSource",
    "ClientPartitioner",
    "DatasetSplit",
    "DirichletPartitioner",
    "DomainPartitioner",
    "FLRoundDataSource",
    "FederatedClientDataSource",
    "H100PrefetchIterator",
    "IIDPartitioner",
    "IndexListPartitioner",
    "LazyParquetArray",
    "LazyParquetDatasetSplit",
    "PrecomputedCSRPartitioner",
    "RoundLoader",
    "VectorizedClientDataLoader",
    "build_fl_dataloader",
    "create_blender_shapes_federated",
    "create_camelyon17_federated",
    "create_celeba_federated",
    "create_fed_isic2019_federated",
    "create_irm_prob_colored_mnist",
    "create_pacs_federated",
    "create_prob_colored_mnist",
    "create_spawrious_federated",
    "create_vlcs_federated",
    "create_covid_cxr_federated",
    "create_waterbirds_federated",
    "encode_image_record",
    "find_arrayrecord_bundle",
    "get_default_accelerator_device",
    "get_federated_data",
    "holdout_validation",
    "load_arrayrecord_federated",
    "load_arrayrecord_split",
    "make_image_decoder",
    "resolve_blender_shapes_dir",
    "resolve_camelyon17_dir",
    "resolve_celeba_dir",
    "resolve_fed_isic2019_dir",
    "resolve_mnist_dir",
    "resolve_pacs_dir",
    "resolve_spawrious_dir",
    "resolve_vlcs_dir",
    "resolve_covid_cxr_dir",
    "resolve_waterbirds_dir",
]
