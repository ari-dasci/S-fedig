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
    resolve_blender_shapes_dir,
)
from fedig.data.civil_comments import create_civil_comments_federated
from fedig.data.colored_mnist import (
    create_irm_prob_colored_mnist,
    resolve_mnist_dir,
)
from fedig.data.domainbed import DomainBedSpec, create_domainbed_federated
from fedig.data.fl_datasource import FLRoundDataSource, encode_image_record, make_image_decoder
from fedig.data.loader import H100PrefetchIterator, build_fl_dataloader, get_default_accelerator_device
from fedig.data.pacs import PACS_SPEC, create_pacs_federated, resolve_pacs_dir
from fedig.data.vlcs import VLCS_SPEC, create_vlcs_federated, resolve_vlcs_dir
from fedig.data.waterbirds import create_waterbirds_federated, resolve_waterbirds_dir

# One spec per name in ``fedig.config.DOMAINBED_DATASETS``.
DOMAINBED_SPECS: dict[str, DomainBedSpec] = {s.name: s for s in (PACS_SPEC, VLCS_SPEC)}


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
    elif dataset == "synth01":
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
    "ClientPartitioner",
    "DatasetSplit",
    "DirichletPartitioner",
    "DomainPartitioner",
    "FLRoundDataSource",
    "FederatedClientDataSource",
    "H100PrefetchIterator",
    "IIDPartitioner",
    "IndexListPartitioner",
    "PrecomputedCSRPartitioner",
    "RoundLoader",
    "VectorizedClientDataLoader",
    "build_fl_dataloader",
    "create_blender_shapes_federated",
    "create_civil_comments_federated",
    "create_irm_prob_colored_mnist",
    "create_pacs_federated",
    "create_vlcs_federated",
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
    "resolve_mnist_dir",
    "resolve_pacs_dir",
    "resolve_vlcs_dir",
    "resolve_waterbirds_dir",
]
