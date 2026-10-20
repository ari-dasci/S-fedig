"""Unit tests for vectorized data loading and image preprocessing."""

import os

import jax.numpy as jnp
import numpy as np
import pytest

from fedig.config import ExperimentConfig
from fedig.data import (
    create_camelyon17_federated,
    create_fed_isic2019_federated,
    create_irm_prob_colored_mnist,
    create_pacs_federated,
    create_prob_colored_mnist,
    create_vlcs_federated,
    create_waterbirds_federated,
    get_federated_data,
)
from fedig.data.colored_mnist import colorize_images_vectorized


def test_colorize_images_vectorized():
    N = 100
    images = np.ones((N, 28, 28), dtype=np.uint8) * 255
    digits = np.array([3] * 50 + [7] * 50, dtype=np.uint8)  # 50 label 0, 50 label 1

    colored, binary_labels = colorize_images_vectorized(
        images=images,
        digits=digits,
        delta=1.0,  # perfect correlation
        label_flip_prob=0.0,
        seed=42,
    )

    assert colored.shape == (N, 28, 28, 3)
    assert binary_labels.shape == (N,)
    assert set(np.unique(binary_labels)).issubset({0, 1})

    # For delta=1.0, y=1 is purely red (channel 0 == 1, channel 1 == 0)
    idx_1 = np.where(binary_labels == 1)[0]
    assert np.all(colored[idx_1, :, :, 0] == 1.0)
    assert np.all(colored[idx_1, :, :, 1] == 0.0)

    # y=0 is purely green (channel 0 == 0, channel 1 == 1)
    idx_0 = np.where(binary_labels == 0)[0]
    assert np.all(colored[idx_0, :, :, 0] == 0.0)
    assert np.all(colored[idx_0, :, :, 1] == 1.0)


def test_irm_prob_colored_mnist_loader():
    train_loader, _val, test_split = create_irm_prob_colored_mnist(batch_size=16, samples_per_client=100, seed=42)
    assert train_loader.num_clients == 2
    batch = train_loader.sample_batch()
    assert batch.x.shape == (2, 16, 28, 28, 3)
    assert batch.y.shape == (2, 16)
    assert len(test_split.x) > 0


def test_prob_colored_mnist_loader():
    train_loader, _val, test_split = create_prob_colored_mnist(
        num_clients=4, samples_per_client=50, batch_size=8, seed=42
    )
    assert train_loader.num_clients == 4
    batch = train_loader.sample_batch()
    assert batch.x.shape == (4, 8, 28, 28, 3)
    assert batch.y.shape == (4, 8)


def test_pacs_and_vlcs_loaders():
    # PACS
    pacs_loader, _val, pacs_test = create_pacs_federated(test_domain="sketch", image_size=32, batch_size=4)
    assert pacs_loader.num_clients == 3
    batch = pacs_loader.sample_batch()
    assert batch.x.shape == (3, 4, 32, 32, 3)

    # VLCS
    vlcs_loader, _val, vlcs_test = create_vlcs_federated(test_domain="VOC2007", image_size=32, batch_size=4)
    assert vlcs_loader.num_clients == 3
    batch_v = vlcs_loader.sample_batch()
    assert batch_v.x.shape == (3, 4, 32, 32, 3)


def test_waterbirds_loader():
    # Test raw image loading
    wb_loader, _val, wb_test = create_waterbirds_federated(
        num_clients=4, image_size=32, batch_size=4, max_samples=100, use_embeddings=False
    )
    assert wb_loader.num_clients == 4
    batch = wb_loader.sample_batch()
    assert batch.x.shape == (4, 4, 32, 32, 3)

    # Test pre-extracted embeddings loading
    wb_loader_emb, _val_emb, wb_test_emb = create_waterbirds_federated(
        num_clients=4, batch_size=4, max_samples=100, use_embeddings=True
    )
    assert wb_loader_emb.num_clients == 4
    batch_emb = wb_loader_emb.sample_batch()
    assert batch_emb.x.shape == (4, 4, 2048)


def test_camelyon17_loader():
    # Test fallback synthetic Camelyon17 loading
    cam_loader, val_split, test_split = create_camelyon17_federated(
        image_size=32, batch_size=4, max_samples_per_client=20
    )
    assert cam_loader.num_clients == 3
    batch = cam_loader.sample_batch()
    assert batch.x.shape == (3, 4, 32, 32, 3)
    assert batch.y.shape == (3, 4)
    assert len(val_split.x) > 0
    assert len(test_split.x) > 0


def test_fed_isic2019_loader():
    # Test fallback synthetic fed_isic2019 loading
    isic_loader, val_split, test_split = create_fed_isic2019_federated(
        image_size=32, batch_size=4, max_samples_per_client=20
    )
    assert isic_loader.num_clients == 4
    batch = isic_loader.sample_batch()
    assert batch.x.shape == (4, 4, 32, 32, 3)
    assert batch.y.shape == (4, 4)
    assert len(val_split.x) > 0
    assert len(test_split.x) > 0


def test_resolve_dataset_dirs(tmp_path, monkeypatch):
    """Verify that dataset path resolvers respect custom arguments and environment variables."""
    from fedig.data import (
        resolve_camelyon17_dir,
        resolve_fed_isic2019_dir,
        resolve_mnist_dir,
        resolve_pacs_dir,
        resolve_vlcs_dir,
        resolve_waterbirds_dir,
    )
    from scripts.download_datasets import download_all

    # 1. Clear env vars for isolation
    monkeypatch.delenv("DATA_DIR", raising=False)
    monkeypatch.delenv("FEDIG_DATA_DIR", raising=False)
    monkeypatch.delenv("FEDDACI_DATA_DIR", raising=False)

    # 2. Populate mock datasets in tmp_path
    mock_dir = str(tmp_path / "mock_root")
    download_all(data_dir=mock_dir, mock=True)

    # Test explicit custom_path argument resolution
    mnist_resolved = resolve_mnist_dir(mock_dir)
    assert mnist_resolved is not None
    assert "MNIST" in mnist_resolved

    pacs_resolved = resolve_pacs_dir(mock_dir)
    assert pacs_resolved is not None
    assert "PACS" in pacs_resolved

    vlcs_resolved = resolve_vlcs_dir(mock_dir)
    assert vlcs_resolved is not None
    assert "VLCS" in vlcs_resolved

    wb_resolved = resolve_waterbirds_dir(mock_dir)
    assert wb_resolved is not None

    cam_resolved = resolve_camelyon17_dir(mock_dir)
    assert cam_resolved is not None

    isic_resolved = resolve_fed_isic2019_dir(mock_dir)
    assert isic_resolved is not None

    # Test environment variable resolution (DATA_DIR, FEDIG_DATA_DIR)
    monkeypatch.setenv("DATA_DIR", mock_dir)
    assert resolve_mnist_dir() is not None
    assert resolve_pacs_dir() is not None
    assert resolve_vlcs_dir() is not None
    assert resolve_waterbirds_dir() is not None
    assert resolve_camelyon17_dir() is not None
    assert resolve_fed_isic2019_dir() is not None


def test_mock_datasets_loaded_by_loaders(tmp_path):
    """Verify that all data loaders successfully load from a directory created by download_datasets."""
    from scripts.download_datasets import download_all

    mock_dir = str(tmp_path / "datasets")
    download_all(data_dir=mock_dir, mock=True)

    # Test IRM Colored MNIST with data_dir
    irm_loader, _val, irm_split = create_irm_prob_colored_mnist(
        batch_size=8, samples_per_client=10, data_dir=mock_dir, seed=42
    )
    assert irm_loader.num_clients == 2
    batch = irm_loader.sample_batch()
    assert batch.x.shape == (2, 8, 28, 28, 3)

    # Test Prob Colored MNIST with data_dir
    prob_loader, _val, prob_split = create_prob_colored_mnist(
        num_clients=3, samples_per_client=10, batch_size=4, data_dir=mock_dir, seed=42
    )
    assert prob_loader.num_clients == 3
    batch = prob_loader.sample_batch()
    assert batch.x.shape == (3, 4, 28, 28, 3)

    # Test PACS with data_dir (loads real generated JPEG mock images from disk)
    pacs_loader, _val, pacs_split = create_pacs_federated(
        test_domain="sketch", image_size=16, batch_size=2, data_dir=mock_dir, seed=42
    )
    assert pacs_loader.num_clients == 3
    batch = pacs_loader.sample_batch()
    assert batch.x.shape == (3, 2, 16, 16, 3)

    # Test VLCS with data_dir
    vlcs_loader, _val, vlcs_split = create_vlcs_federated(
        test_domain="VOC2007", image_size=16, batch_size=2, data_dir=mock_dir, seed=42
    )
    assert vlcs_loader.num_clients == 3
    batch = vlcs_loader.sample_batch()
    assert batch.x.shape == (3, 2, 16, 16, 3)

    # Test Waterbirds with data_dir
    wb_loader, _val, wb_split = create_waterbirds_federated(
        num_clients=2, image_size=16, batch_size=2, data_dir=mock_dir, seed=42
    )
    assert wb_loader.num_clients == 2
    batch = wb_loader.sample_batch()
    assert batch.x.shape == (2, 2, 16, 16, 3)

    # Test Camelyon17 with data_dir
    cam_loader, _val, cam_split = create_camelyon17_federated(image_size=16, batch_size=2, data_dir=mock_dir, seed=42)
    assert cam_loader.num_clients == 3
    batch = cam_loader.sample_batch()
    assert batch.x.shape == (3, 2, 16, 16, 3)

    # Test Fed-ISIC2019 with data_dir
    isic_loader, _val_isic, isic_split = create_fed_isic2019_federated(
        image_size=16, batch_size=2, data_dir=mock_dir, seed=42
    )
    assert isic_loader.num_clients == 4
    batch_isic = isic_loader.sample_batch()
    assert batch_isic.x.shape == (4, 2, 16, 16, 3)


def test_get_federated_data_propagates_data_dir(tmp_path):
    """Verify that get_federated_data forwards data_dir for all supported datasets."""
    from scripts.download_datasets import download_all

    mock_dir = str(tmp_path / "all_data")
    download_all(data_dir=mock_dir, mock=True)

    for ds in ["irm_prob_colored_mnist", "prob_colored_mnist", "pacs", "vlcs", "waterbirds", "camelyon17"]:
        img_size = 28 if "mnist" in ds else 16
        cfg = ExperimentConfig(
            dataset=ds,
            num_clients=2,
            batch_size=2,
            image_shape=(img_size, img_size, 3),
            data_dir=mock_dir,
            samples_per_client=10,
        )
        loader, _val, test_split = get_federated_data(cfg)
        batch = loader.sample_batch()
        assert batch.x.shape[0] == 2
        assert batch.x.shape[1] == 2


def test_path_resolvers_tilde_expansion(tmp_path, monkeypatch):
    """Verify that path resolvers expand user home ~ paths properly."""
    from fedig.data import (
        resolve_camelyon17_dir,
        resolve_mnist_dir,
        resolve_pacs_dir,
        resolve_vlcs_dir,
        resolve_waterbirds_dir,
    )
    from scripts.download_datasets import download_all

    # Mock home directory
    fake_home = tmp_path / "fake_home"
    fake_home.mkdir()
    monkeypatch.setenv("HOME", str(fake_home))

    data_in_home = fake_home / "data"
    download_all(data_dir=str(data_in_home), mock=True)

    # Resolvers should resolve "~/data" properly
    assert resolve_mnist_dir("~/data") is not None
    assert resolve_pacs_dir("~/data") is not None
    assert resolve_vlcs_dir("~/data") is not None
    assert resolve_waterbirds_dir("~/data") is not None
    assert resolve_camelyon17_dir("~/data") is not None

    # And via DATA_DIR="~/data"
    monkeypatch.setenv("DATA_DIR", "~/data")
    assert resolve_mnist_dir() is not None
    assert resolve_pacs_dir() is not None
    assert resolve_vlcs_dir() is not None
    assert resolve_waterbirds_dir() is not None
    assert resolve_camelyon17_dir() is not None


def test_nested_kfold_pacs_and_case_insensitive_vlcs(tmp_path):
    """Verify that PACS with nested kfold and VLCS with lowercase folder names resolve cleanly."""
    import os
    import shutil

    from fedig.data import (
        create_pacs_federated,
        create_vlcs_federated,
        resolve_pacs_dir,
        resolve_vlcs_dir,
    )
    from scripts.download_datasets import download_pacs, download_vlcs

    root = str(tmp_path / "nested_test")
    pacs_dir = download_pacs(root, mock=True)
    vlcs_dir = download_vlcs(root, mock=True)

    # 1. Nest PACS into kfold/
    kfold_dir = os.path.join(pacs_dir, "kfold")
    os.makedirs(kfold_dir, exist_ok=True)
    for domain in ["art_painting", "cartoon", "photo", "sketch"]:
        src = os.path.join(pacs_dir, domain)
        dst = os.path.join(kfold_dir, domain)
        if os.path.isdir(src):
            shutil.move(src, dst)

    resolved_pacs = resolve_pacs_dir(root)
    assert resolved_pacs is not None
    assert "kfold" in resolved_pacs
    pacs_loader, _val, pacs_split = create_pacs_federated(
        test_domain="sketch", image_size=16, batch_size=2, data_dir=root
    )
    assert pacs_loader.num_clients == 3

    # 2. Rename VLCS domains to lowercase
    for domain in ["Caltech101", "LabelMe", "SUN09", "VOC2007"]:
        src = os.path.join(vlcs_dir, domain)
        dst = os.path.join(vlcs_dir, domain.lower())
        if os.path.isdir(src) and src != dst:
            shutil.move(src, dst)

    resolved_vlcs = resolve_vlcs_dir(root)
    assert resolved_vlcs is not None
    vlcs_loader, _val, vlcs_split = create_vlcs_federated(
        test_domain="VOC2007", image_size=16, batch_size=2, data_dir=root
    )
    assert vlcs_loader.num_clients == 3


def test_mnist_mixed_compressed_and_raw_loading(tmp_path):
    """Verify that load_mnist_raw handles a mix of compressed and uncompressed files without dropping splits."""
    import os

    from fedig.data.colored_mnist import load_mnist_raw
    from scripts.download_datasets import create_mock_mnist

    mnist_dir = str(tmp_path / "mnist_mixed" / "MNIST" / "raw")
    create_mock_mnist(mnist_dir)

    # Keep train_images uncompressed only, test_images compressed only
    raw_train = os.path.join(mnist_dir, "train-images-idx3-ubyte")
    gz_train = raw_train + ".gz"
    if os.path.isfile(gz_train):
        os.remove(gz_train)

    raw_test = os.path.join(mnist_dir, "t10k-images-idx3-ubyte")
    gz_test = raw_test + ".gz"
    if os.path.isfile(raw_test):
        os.remove(raw_test)
    assert os.path.isfile(gz_test)

    # Both train and test should load correctly
    tr_x, tr_y, te_x, te_y = load_mnist_raw(data_dir=str(tmp_path / "mnist_mixed"))
    assert len(tr_x) == 100
    assert len(te_x) == 50  # mock generates 50 test images


def test_download_datasets_cli_simulation(tmp_path, monkeypatch):
    """Verify that download_datasets CLI entry point works for individual and all datasets."""
    import sys

    from scripts.download_datasets import main

    out_dir = str(tmp_path / "cli_test")
    # Simulate CLI: python scripts/download_datasets.py --data-dir out_dir --dataset pacs --mock
    monkeypatch.setattr(sys, "argv", ["download_datasets.py", "--data-dir", out_dir, "--dataset", "pacs", "--mock"])
    main()
    assert os.path.isdir(os.path.join(out_dir, "PACS"))

    # Simulate CLI for pacs with --to-arrayrecord
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "download_datasets.py",
            "--data-dir",
            out_dir,
            "--dataset",
            "pacs",
            "--mock",
            "--to-arrayrecord",
            "--force",
        ],
    )
    main()
    assert os.path.isfile(os.path.join(out_dir, "PACS", "pacs_train.arrayrecord"))
    assert os.path.isfile(os.path.join(out_dir, "PACS", "pacs_partition.npz"))

    # Simulate CLI for camelyon17
    monkeypatch.setattr(
        sys, "argv", ["download_datasets.py", "--data-dir", out_dir, "--dataset", "camelyon17", "--mock"]
    )
    main()
    assert os.path.isfile(os.path.join(out_dir, "camelyon17_v1.0", "metadata.csv"))

    # Simulate CLI for fed_isic2019 with --to-arrayrecord
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "download_datasets.py",
            "--data-dir",
            out_dir,
            "--dataset",
            "fed_isic2019",
            "--mock",
            "--to-arrayrecord",
            "--force",
        ],
    )
    main()
    assert os.path.isfile(os.path.join(out_dir, "fed_isic2019", "fed_isic2019_train.arrayrecord"))
    assert os.path.isfile(os.path.join(out_dir, "fed_isic2019", "fed_isic2019_partition.npz"))


def test_convert_pacs_to_arrayrecord_cli(tmp_path, monkeypatch):
    """Verify convert_pacs_to_arrayrecord CLI entry point repacks dataset."""
    import sys

    from scripts.convert_pacs_to_arrayrecord import main
    from scripts.download_datasets import create_mock_pacs

    pacs_dir = tmp_path / "pacs_cli"
    pacs_dir.mkdir()
    create_mock_pacs(str(pacs_dir))

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "convert_pacs_to_arrayrecord.py",
            "--data-dir",
            str(pacs_dir),
            "--image-size",
            "32",
            "--test-domain",
            "sketch",
        ],
    )
    main()
    assert (pacs_dir / "pacs_train.arrayrecord").is_file()
    assert (pacs_dir / "pacs_partition.npz").is_file()
    assert (pacs_dir / "pacs_val.arrayrecord").is_file()
    assert (pacs_dir / "pacs_test.arrayrecord").is_file()


def test_convert_fed_isic2019_to_arrayrecord_cli(tmp_path, monkeypatch):
    """Verify convert_fed_isic2019_to_arrayrecord CLI entry point repacks dataset."""
    import sys

    from scripts.convert_fed_isic2019_to_arrayrecord import main
    from scripts.download_datasets import create_mock_fed_isic2019

    isic_dir = tmp_path / "isic_cli"
    isic_dir.mkdir()
    create_mock_fed_isic2019(str(isic_dir))

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "convert_fed_isic2019_to_arrayrecord.py",
            "--data-dir",
            str(isic_dir),
            "--image-size",
            "32",
            "--val-center",
            "4",
            "--test-center",
            "5",
        ],
    )
    main()
    assert (isic_dir / "fed_isic2019_train.arrayrecord").is_file()
    assert (isic_dir / "fed_isic2019_partition.npz").is_file()
    assert (isic_dir / "fed_isic2019_val.arrayrecord").is_file()
    assert (isic_dir / "fed_isic2019_test.arrayrecord").is_file()


def test_vectorized_client_data_loader_replacement_and_edge_cases():
    """Verify VectorizedClientDataLoader with small population, replacement, and irregular sizes."""
    from fedig.data.base import VectorizedClientDataLoader

    # Case 1: N < batch_size (requires replace=True)
    c0 = (np.ones((5, 10), dtype=np.float32), np.zeros((5,), dtype=np.int32))
    c1 = (np.ones((5, 10), dtype=np.float32) * 2, np.ones((5,), dtype=np.int32))
    loader = VectorizedClientDataLoader([c0, c1], batch_size=16, seed=42)
    batch = loader.sample_batch()
    assert batch.x.shape == (2, 16, 10)
    assert batch.y.shape == (2, 16)

    # Case 2: N < num_clients * batch_size but N >= batch_size (e.g. N=10, K=2, B=8 -> 10 < 16)
    # Each client draws 8 from 10 independently without replacement
    c0 = (np.ones((10, 10), dtype=np.float32), np.zeros((10,), dtype=np.int32))
    c1 = (np.ones((10, 10), dtype=np.float32) * 2, np.ones((10,), dtype=np.int32))
    loader = VectorizedClientDataLoader([c0, c1], batch_size=8, seed=42)
    batch = loader.sample_batch()
    assert batch.x.shape == (2, 8, 10)
    assert batch.y.shape == (2, 8)

    # Case 3: Irregular client sizes
    c0 = (np.ones((5, 10), dtype=np.float32), np.zeros((5,), dtype=np.int32))
    c1 = (np.ones((15, 10), dtype=np.float32) * 2, np.ones((15,), dtype=np.int32))
    loader_irreg = VectorizedClientDataLoader([c0, c1], batch_size=8, seed=42)
    assert not loader_irreg.is_uniform_length
    batch_irreg = loader_irreg.sample_batch()
    assert batch_irreg.x.shape == (2, 8, 10)
    assert batch_irreg.y.shape == (2, 8)

    # Case 4: Zero clients boundary
    loader_zero = VectorizedClientDataLoader([], batch_size=8, seed=42)
    batch_zero = loader_zero.sample_batch()
    assert batch_zero.x.shape[0] == 0
    assert batch_zero.y.shape[0] == 0


def test_waterbirds_skew_modes():
    """Verify that partition_waterbirds_indices and create_waterbirds_federated support all skew_modes."""
    from fedig.data.waterbirds import partition_waterbirds_indices

    # Synthetic groups: 0, 1, 2, 3
    groups = np.array([0] * 100 + [1] * 20 + [2] * 20 + [3] * 100, dtype=np.int32)
    for mode in ["unidirectional", "bidirectional", "extreme"]:
        parts = partition_waterbirds_indices(groups, num_clients=4, seed=42, skew_mode=mode)
        assert len(parts) == 4
        # All samples partitioned
        total_idx = sum(len(p) for p in parts)
        assert total_idx == len(groups)

    # Test through create_waterbirds_federated
    for mode in ["unidirectional", "bidirectional", "extreme"]:
        cfg = ExperimentConfig(
            dataset="waterbirds",
            num_clients=4,
            batch_size=8,
            skew_mode=mode,
        )
        loader, val_split, test_split = get_federated_data(cfg)
        assert loader.num_clients == 4
        batch = loader.sample_batch()
        assert batch.x.shape[0] == 4
        assert batch.x.shape[1] == 8


def test_grain_data_sources_direct():
    """Verify Grain FederatedClientDataSource and ClientSliceDataSource interfaces directly."""
    from fedig.data.base import ClientSliceDataSource, FederatedClientDataSource

    # 1. ClientSliceDataSource
    x = np.ones((10, 4), dtype=np.float32)
    y = np.arange(10, dtype=np.int32)
    slice_src = ClientSliceDataSource(x, y)
    assert len(slice_src) == 10
    assert "ClientSliceDataSource" in repr(slice_src)
    item = slice_src[3]
    assert item["x"].shape == (4,)
    assert item["y"] == 3

    # 2. FederatedClientDataSource - uniform lengths
    c0 = (np.ones((10, 4), dtype=np.float32), np.zeros(10, dtype=np.int32))
    c1 = (np.ones((10, 4), dtype=np.float32) * 2, np.ones(10, dtype=np.int32))
    fed_src = FederatedClientDataSource([c0, c1], batch_size=4, seed=42)
    assert fed_src.is_uniform_length
    assert fed_src.num_clients == 2
    assert "FederatedClientDataSource" in repr(fed_src)
    batch = fed_src[0]
    assert batch["x"].shape == (2, 4, 4)
    assert batch["y"].shape == (2, 4)

    # 3. FederatedClientDataSource - irregular lengths
    c2 = (np.ones((7, 4), dtype=np.float32) * 3, np.ones(7, dtype=np.int32) * 2)
    fed_irreg = FederatedClientDataSource([c0, c2], batch_size=4, seed=42)
    assert not fed_irreg.is_uniform_length
    batch_irreg = fed_irreg[0]
    assert batch_irreg["x"].shape == (2, 4, 4)
    assert batch_irreg["y"].shape == (2, 4)


def test_grain_threading_prefetch_and_iterator():
    """Verify VectorizedClientDataLoader with multithreading prefetching and Python iteration."""
    from fedig.data.base import VectorizedClientDataLoader

    c0 = (np.random.randn(20, 8).astype(np.float32), np.zeros(20, dtype=np.int32))
    c1 = (np.random.randn(20, 8).astype(np.float32), np.ones(20, dtype=np.int32))

    loader = VectorizedClientDataLoader(
        [c0, c1],
        batch_size=4,
        seed=42,
        num_threads=2,
        prefetch_buffer_size=4,
    )

    assert loader.grain_source is not None
    assert loader.grain_dataset is not None
    assert loader.grain_iter_dataset is not None

    # Test sample_batch
    batch1 = loader.sample_batch()
    assert batch1.x.shape == (2, 4, 8)
    assert batch1.y.shape == (2, 4)

    # Test Python iterator interface
    count = 0
    for batch in loader:
        assert batch.x.shape == (2, 4, 8)
        assert batch.y.shape == (2, 4)
        count += 1
        if count >= 5:
            break

    loader.close()


def test_grain_multiprocessing_workers():
    """Verify VectorizedClientDataLoader with multi-process workers (worker_count > 0)."""
    from fedig.data.base import VectorizedClientDataLoader

    c0 = (np.random.randn(30, 4).astype(np.float32), np.zeros(30, dtype=np.int32))
    c1 = (np.random.randn(30, 4).astype(np.float32), np.ones(30, dtype=np.int32))

    with VectorizedClientDataLoader(
        [c0, c1],
        batch_size=8,
        seed=100,
        worker_count=2,
        prefetch_buffer_size=2,
    ) as loader:
        b1 = loader.sample_batch()
        b2 = loader.sample_batch()
        assert b1.x.shape == (2, 8, 4)
        assert b1.y.shape == (2, 8)
        assert b2.x.shape == (2, 8, 4)
        assert b2.y.shape == (2, 8)


def test_grain_operations_transform():
    """Verify passing transformations to VectorizedClientDataLoader via operations argument."""
    from fedig.data.base import VectorizedClientDataLoader

    def double_features(element):
        element["x"] = element["x"] * 2.0
        return element

    c0 = (np.ones((10, 4), dtype=np.float32), np.zeros(10, dtype=np.int32))
    c1 = (np.ones((10, 4), dtype=np.float32) * 2, np.ones(10, dtype=np.int32))

    loader = VectorizedClientDataLoader(
        [c0, c1],
        batch_size=4,
        seed=42,
        operations=[double_features],
    )

    batch = loader.sample_batch()
    assert np.allclose(batch.x[0], 2.0)
    assert np.allclose(batch.x[1], 4.0)
    loader.close()


def test_grain_per_client_dataset_access():
    """Verify get_client_source and get_client_dataset on VectorizedClientDataLoader."""
    from fedig.data.base import VectorizedClientDataLoader

    c0 = (np.ones((15, 6), dtype=np.float32), np.zeros(15, dtype=np.int32))
    c1 = (np.ones((25, 6), dtype=np.float32) * 5, np.ones(25, dtype=np.int32))

    loader = VectorizedClientDataLoader([c0, c1], batch_size=4, seed=42)

    src0 = loader.get_client_source(0)
    assert len(src0) == 15
    src1 = loader.get_client_source(1)
    assert len(src1) == 25

    ds0 = loader.get_client_dataset(0, shuffle=True, repeat=False)
    assert len(ds0) == 15
    item0 = ds0[0]
    assert item0["x"].shape == (6,)

    classic_loader = loader.as_grain_dataloader()
    it = iter(classic_loader)
    first_b = next(it)
    assert first_b["x"].shape == (2, 4, 6)
    assert first_b["y"].shape == (2, 4)

    loader.close()


def test_grain_config_propagation():
    """Verify that ExperimentConfig grain options propagate through get_federated_data."""
    cfg = ExperimentConfig(
        dataset="synthetic",
        num_clients=2,
        batch_size=4,
        image_shape=(16, 16, 3),
        data_workers=0,
        data_threads=2,
        data_prefetch=3,
    )
    loader, val_split, test_split = get_federated_data(cfg)
    assert loader.num_threads == 2
    assert loader.prefetch_buffer_size == 3
    batch = loader.sample_batch()
    assert batch.x.shape == (2, 4, 16, 16, 3)
    loader.close()


def test_grain_edge_cases_and_error_handling():
    """Verify bounds checking, negative index wrapping, and zero-client handling."""
    from fedig.data.base import FederatedClientDataSource, VectorizedClientDataLoader

    # 1. Empty DataSource
    empty_src = FederatedClientDataSource([], batch_size=4, seed=42)
    assert len(empty_src) == 0
    with pytest.raises(IndexError):
        _ = empty_src[0]

    # 2. Out of bounds and negative indexing on non-empty DataSource
    c0 = (np.ones((10, 4), dtype=np.float32), np.zeros(10, dtype=np.int32))
    fed_src = FederatedClientDataSource([c0], batch_size=2, seed=42)
    # Negative indexing within bounds should wrap
    last_item = fed_src[-1]
    assert last_item["x"].shape == (1, 2, 4)
    # Out of bounds should raise IndexError
    with pytest.raises(IndexError):
        _ = fed_src[10_000_000]
    with pytest.raises(IndexError):
        _ = fed_src[-10_000_001]

    # 3. Empty VectorizedClientDataLoader iteration stops immediately
    loader_zero = VectorizedClientDataLoader([], batch_size=4, seed=42)
    with pytest.raises(StopIteration):
        next(loader_zero)
    # Empty loader cannot construct Grain DataLoader
    with pytest.raises(ValueError):
        loader_zero.as_grain_dataloader()

    # 4. Negative client indexing on VectorizedClientDataLoader
    c1 = (np.ones((10, 4), dtype=np.float32) * 2, np.ones(10, dtype=np.int32))
    loader = VectorizedClientDataLoader([c0, c1], batch_size=2, seed=42)
    src_last = loader.get_client_source(-1)
    assert np.allclose(src_last.x, 2.0)
    with pytest.raises(IndexError):
        loader.get_client_source(5)
    with pytest.raises(IndexError):
        loader.get_client_source(-5)

    # 5. Operations propagated to as_grain_dataloader
    def add_ten(element):
        element["y"] = element["y"] + 10
        return element

    op_loader = VectorizedClientDataLoader([c0], batch_size=2, seed=42, operations=[add_ten])
    dl = op_loader.as_grain_dataloader()
    batch = next(iter(dl))
    assert np.all(batch["y"] == 10)
    op_loader.close()
    loader.close()


def test_camelyon17_streaming_parquet_details():
    """Verify detailed behavior of Camelyon17 streaming loader, LazyParquetArray, and LazyJaxParquetArray."""
    from fedig.data.camelyon17 import (
        Camelyon17ParquetSource,
        LazyJaxParquetArray,
        LazyParquetDatasetSplit,
    )

    cam_loader, val_split, test_split = create_camelyon17_federated(
        image_size=32, batch_size=4, max_samples_per_client=10, max_samples_eval=15, seed=123
    )
    assert cam_loader.num_clients == 3
    # Check that each client source is a Camelyon17ParquetSource
    for k in range(3):
        src = cam_loader.get_client_source(k)
        assert isinstance(src, Camelyon17ParquetSource)
        assert len(src) == 10
        item = src[0]
        assert item["x"].shape == (32, 32, 3)
        assert isinstance(item["y"], (int, np.integer))

    # Check batch sampling
    batch = cam_loader.sample_batch()
    assert batch.x.shape == (3, 4, 32, 32, 3)
    assert batch.y.shape == (3, 4)

    # Check val_split and test_split
    assert isinstance(val_split, LazyParquetDatasetSplit)
    assert isinstance(test_split, LazyParquetDatasetSplit)
    assert len(val_split.x) == 15
    assert len(test_split.x) == 15
    assert val_split.x.shape == (15, 32, 32, 3)
    assert val_split.x.ndim == 4
    assert val_split.x.dtype == np.float32

    # Test lazy indexing and slicing
    single_img = val_split.x[0]
    assert single_img.shape == (32, 32, 3)
    assert isinstance(single_img, np.ndarray)
    slice_img = val_split.x[0:3]
    assert slice_img.shape == (3, 32, 32, 3)
    assert isinstance(slice_img, np.ndarray)

    # Test to_jax
    val_x_jax, val_y_jax = val_split.to_jax()
    assert isinstance(val_x_jax, LazyJaxParquetArray)
    assert val_x_jax.shape == (15, 32, 32, 3)
    assert val_x_jax.ndim == 4
    jax_slice = val_x_jax[0:2]
    assert jax_slice.shape == (2, 32, 32, 3)

    cam_loader.close()


def test_camelyon17_parquet_subpartitioning_and_holdout():
    """Verify client sub-partitioning (num_clients > 3) and holdout validation with streaming parquet."""
    # Test sub-partitioning
    loader_6, val_split, test_split = create_camelyon17_federated(
        image_size=32, batch_size=2, num_clients=6, max_samples_per_client=20, seed=42
    )
    assert loader_6.num_clients == 6
    b6 = loader_6.sample_batch()
    assert b6.x.shape == (6, 2, 32, 32, 3)
    assert b6.y.shape == (6, 2)
    loader_6.close()

    # Test holdout validation
    loader_holdout, val_holdout, test_holdout = create_camelyon17_federated(
        image_size=32, batch_size=2, max_samples_per_client=20, val_fraction=0.25, seed=42
    )
    assert loader_holdout.num_clients == 3
    # Check that training clients are smaller due to holdout
    assert len(loader_holdout.get_client_source(0)) == 15
    # Check that val split has combined holdout samples
    assert len(val_holdout.x) > 0
    bh = loader_holdout.sample_batch()
    assert bh.x.shape == (3, 2, 32, 32, 3)
    loader_holdout.close()


def test_camelyon17_mock_parquet_shards(tmp_path):
    """Test streaming Parquet pipeline against generated small mock Parquet shards."""
    import io

    import pyarrow as pa
    import pyarrow.parquet as pq
    from PIL import Image

    parquet_dir = tmp_path / "mock_parquet" / "data"
    parquet_dir.mkdir(parents=True)

    # Create dummy PNG bytes
    img = Image.new("RGB", (16, 16), color=(255, 0, 0))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    png_bytes = buf.getvalue()

    # Shard 0: center 0 (5 samples), center 1 (3 samples)
    data0 = {
        "image": [{"bytes": png_bytes}] * 8,
        "label": [0, 1, 0, 1, 0, 1, 0, 1],
        "center": [0, 0, 0, 0, 0, 1, 1, 1],
        "slide": [10, 10, 10, 11, 11, 20, 20, 20],
    }
    t0 = pa.Table.from_pydict(data0)
    pq.write_table(t0, str(parquet_dir / "train-00000-of-00002.parquet"))

    # Shard 1: center 3 (4 samples), center 4 (4 samples), center 2 (3 samples)
    data1 = {
        "image": [{"bytes": png_bytes}] * 11,
        "label": [1, 0, 1, 0, 0, 1, 0, 1, 1, 0, 1],
        "center": [3, 3, 3, 3, 4, 4, 4, 4, 2, 2, 2],
        "slide": [30, 30, 31, 31, 40, 40, 41, 41, 50, 50, 50],
    }
    t1 = pa.Table.from_pydict(data1)
    pq.write_table(t1, str(parquet_dir / "train-00001-of-00002.parquet"))

    # Load via create_camelyon17_federated
    loader, val_split, test_split = create_camelyon17_federated(
        image_size=16,
        batch_size=2,
        data_dir=str(tmp_path / "mock_parquet"),
        seed=42,
    )
    assert loader.num_clients == 3
    batch = loader.sample_batch()
    assert batch.x.shape == (3, 2, 16, 16, 3)
    assert batch.y.shape == (3, 2)
    assert len(val_split.x) == 3
    assert len(test_split.x) == 3
    loader.close()


def test_camelyon17_end_to_end_round(tmp_path):
    """Verify that run_federated_training executes rounds with streaming Camelyon17 data."""
    import io

    import pyarrow as pa
    import pyarrow.parquet as pq
    from PIL import Image

    from fedig.training.federated_runner import run_federated_training

    parquet_dir = tmp_path / "cam17_smoke" / "data"
    parquet_dir.mkdir(parents=True)

    img = Image.new("RGB", (32, 32), color=(100, 150, 200))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    png_bytes = buf.getvalue()

    # 3 training centers: 0, 3, 4; 1 val center: 1; 1 test center: 2
    # 4 samples each center
    centers = [0] * 4 + [3] * 4 + [4] * 4 + [1] * 4 + [2] * 4
    labels = [0, 1] * 10
    slides = [1] * len(centers)
    data = {
        "image": [{"bytes": png_bytes}] * len(centers),
        "label": labels,
        "center": centers,
        "slide": slides,
    }
    t = pa.Table.from_pydict(data)
    pq.write_table(t, str(parquet_dir / "train-00000-of-00001.parquet"))

    cfg = ExperimentConfig(
        dataset="camelyon17",
        model="simple_cnn",
        method="fedig",
        num_clients=3,
        batch_size=2,
        image_shape=(32, 32, 3),
        rounds=1,
        eval_every=1,
        data_dir=str(tmp_path / "cam17_smoke"),
        no_log=True,
    )
    res = run_federated_training(cfg, logger=None)
    assert res["rounds"] == 1
    assert 0.0 <= res["final_test_acc"] <= 1.0


def test_camelyon17_parquet_domain_selection(tmp_path):
    """Verify that any center (e.g. center 0 test, center 3 val) can be selected across parquet shards."""
    import io

    import pyarrow as pa
    import pyarrow.parquet as pq
    from PIL import Image

    parquet_dir = tmp_path / "domain_shards" / "data"
    parquet_dir.mkdir(parents=True)

    img = Image.new("RGB", (16, 16), color=(50, 100, 150))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    png_bytes = buf.getvalue()

    # Create shards with centers 0, 1, 2, 3, 4
    centers = [0] * 5 + [1] * 5 + [2] * 5 + [3] * 5 + [4] * 5
    data = {
        "image": [{"bytes": png_bytes}] * len(centers),
        "label": [0, 1] * 12 + [0],
        "center": centers,
        "slide": [1] * len(centers),
    }
    t = pa.Table.from_pydict(data)
    pq.write_table(t, str(parquet_dir / "data-00000.parquet"))

    # Select non-default domains: test_center=0, val_center=3, train should be 1, 2, 4
    loader, val_split, test_split = create_camelyon17_federated(
        test_center=0,
        val_center=3,
        image_size=16,
        batch_size=2,
        data_dir=str(tmp_path / "domain_shards"),
        seed=42,
    )
    assert loader.num_clients == 3
    assert len(test_split.x) == 5
    assert len(val_split.x) == 5
    b = loader.sample_batch()
    assert b.x.shape == (3, 2, 16, 16, 3)
    loader.close()


def test_camelyon17_parquet_schema_variations(tmp_path):
    """Verify loading from parquet files with missing slide column and alternative column names."""
    import io

    import pyarrow as pa
    import pyarrow.parquet as pq
    from PIL import Image

    parquet_dir = tmp_path / "schema_var" / "data"
    parquet_dir.mkdir(parents=True)

    img = Image.new("RGB", (16, 16), color=(200, 50, 50))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    png_bytes = buf.getvalue()

    # Column 'tumor' instead of 'label', missing 'slide'
    centers = [0] * 4 + [3] * 4 + [4] * 4 + [1] * 4 + [2] * 4
    data = {
        "image": [{"bytes": png_bytes}] * len(centers),
        "tumor": [0, 1] * 10,
        "center": centers,
    }
    t = pa.Table.from_pydict(data)
    pq.write_table(t, str(parquet_dir / "shards-00001.parquet"))

    loader, val_split, test_split = create_camelyon17_federated(
        image_size=16,
        batch_size=2,
        data_dir=str(tmp_path / "schema_var"),
        seed=42,
    )
    assert loader.num_clients == 3
    assert len(val_split.x) == 4
    assert len(test_split.x) == 4
    # Slides should default cleanly to zeros
    assert np.all(val_split.groups == 0)
    b = loader.sample_batch()
    assert b.x.shape == (3, 2, 16, 16, 3)
    loader.close()


def test_camelyon17_lazy_array_slicing_and_size(tmp_path):
    """Verify tuple slicing, .size property, and array conversion on LazyParquetArray and LazyJaxParquetArray."""
    import io

    import pyarrow as pa
    import pyarrow.parquet as pq
    from PIL import Image

    from fedig.data.camelyon17 import LazyJaxParquetArray

    parquet_dir = tmp_path / "slice_test" / "data"
    parquet_dir.mkdir(parents=True)

    img = Image.new("RGB", (16, 16), color=(10, 20, 30))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    png_bytes = buf.getvalue()

    centers = [0] * 6 + [3] * 6 + [4] * 6 + [1] * 6 + [2] * 6
    data = {
        "image": [{"bytes": png_bytes}] * len(centers),
        "label": [0, 1] * 15,
        "center": centers,
        "slide": [1] * len(centers),
    }
    t = pa.Table.from_pydict(data)
    pq.write_table(t, str(parquet_dir / "train-00000.parquet"))

    loader, val_split, test_split = create_camelyon17_federated(
        image_size=16,
        batch_size=2,
        data_dir=str(tmp_path / "slice_test"),
        seed=42,
    )
    lazy_x = val_split.x
    assert lazy_x.size == 6 * 16 * 16 * 3

    # Multi-dimensional slicing
    sub_slice = lazy_x[0:2, ...]
    assert sub_slice.shape == (2, 16, 16, 3)
    sub_slice2 = lazy_x[0:2, 0:8, 0:8, :]
    assert sub_slice2.shape == (2, 8, 8, 3)

    # Conversion to numpy and jax
    arr_np = np.asarray(lazy_x)
    assert arr_np.shape == (6, 16, 16, 3)

    jax_lazy = LazyJaxParquetArray(lazy_x)
    assert jax_lazy.size == lazy_x.size
    arr_jax = jnp.asarray(jax_lazy)
    assert arr_jax.shape == (6, 16, 16, 3)

    # Single int with tuple indexing
    single = lazy_x[0, 0:4, 0:4, :]
    assert single.shape == (4, 4, 3)

    loader.close()


def test_camelyon17_subpartitioning_lossless(tmp_path):
    """Verify that num_clients > len(centers) divides data losslessly without dropping samples."""
    import io

    import pyarrow as pa
    import pyarrow.parquet as pq
    from PIL import Image

    parquet_dir = tmp_path / "subpart_lossless" / "data"
    parquet_dir.mkdir(parents=True)

    img = Image.new("RGB", (16, 16), color=(70, 80, 90))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    png_bytes = buf.getvalue()

    # 3 training centers: 0, 3, 4 with 10 samples each
    centers = [0] * 10 + [3] * 10 + [4] * 10 + [1] * 5 + [2] * 5
    data = {
        "image": [{"bytes": png_bytes}] * len(centers),
        "label": [0] * len(centers),
        "center": centers,
        "slide": [1] * len(centers),
    }
    t = pa.Table.from_pydict(data)
    pq.write_table(t, str(parquet_dir / "train-00000.parquet"))

    # Request 5 clients across 3 centers (divides 2, 2, 1 -> 5 clients total)
    loader, _val, _test = create_camelyon17_federated(
        num_clients=5,
        image_size=16,
        batch_size=2,
        data_dir=str(tmp_path / "subpart_lossless"),
        seed=42,
    )
    assert loader.num_clients == 5
    total_samples = sum(len(loader.get_client_source(k)) for k in range(5))
    assert total_samples == 30  # All 30 samples preserved, zero data dropped!
    loader.close()


def test_client_partitioners():
    """Verify IIDPartitioner, DirichletPartitioner, and IndexListPartitioner."""
    from fedig.data.base import DirichletPartitioner, DomainPartitioner, IIDPartitioner, IndexListPartitioner

    # 1. IIDPartitioner
    iid = IIDPartitioner(total_samples=100, num_clients=4, seed=42)
    assert iid.num_clients == 4
    all_indices = np.concatenate([iid.get_client_indices(i) for i in range(4)])
    assert len(np.unique(all_indices)) == 100

    # 2. DirichletPartitioner
    labels = np.array([0] * 50 + [1] * 50 + [2] * 50)
    dirichlet = DirichletPartitioner(labels=labels, num_clients=3, alpha=0.5, min_size=5, seed=42)
    assert dirichlet.num_clients == 3
    for c in range(3):
        assert len(dirichlet.get_client_indices(c)) >= 5

    # 3. IndexListPartitioner / DomainPartitioner
    parts = [[0, 1, 2], [3, 4, 5, 6], [7, 8]]
    idx_part = IndexListPartitioner(parts)
    assert idx_part.num_clients == 3
    assert np.array_equal(idx_part.get_client_indices(0), np.array([0, 1, 2]))
    assert DomainPartitioner is IndexListPartitioner


def test_fl_cohort_data_source():
    """Verify FLCohortDataSource produces (C, B, ...) and (C, K, B, ...) shapes."""
    from fedig.data.base import ClientSliceDataSource, FLCohortDataSource, IIDPartitioner

    N = 120
    x = np.random.randn(N, 16, 16, 3).astype(np.float32)
    y = np.random.randint(0, 2, size=(N,)).astype(np.int32)
    base_src = ClientSliceDataSource(x, y)
    partitioner = IIDPartitioner(total_samples=N, num_clients=4, seed=42)

    # local_steps=1, squeeze_steps=True -> (C, B, H, W, C)
    cohort_src = FLCohortDataSource(
        base_source=base_src,
        partitioner=partitioner,
        clients_per_round=3,
        batch_size=8,
        num_rounds=10,
        local_steps=1,
        seed=123,
    )
    assert len(cohort_src) == 10
    round_0 = cohort_src[0]
    assert round_0["x"].shape == (3, 8, 16, 16, 3)
    assert round_0["y"].shape == (3, 8)
    assert len(round_0["client_ids"]) == 3
    assert round_0["round_idx"] == 0

    # Reproducibility test
    round_0_again = cohort_src[0]
    assert np.array_equal(round_0["client_ids"], round_0_again["client_ids"])
    assert np.array_equal(round_0["x"], round_0_again["x"])

    # local_steps=4, squeeze_steps=False -> (C, K, B, H, W, C)
    cohort_horizon = FLCohortDataSource(
        base_source=base_src,
        partitioner=partitioner,
        clients_per_round=2,
        batch_size=4,
        num_rounds=5,
        local_steps=4,
        squeeze_steps=False,
        seed=123,
    )
    round_h = cohort_horizon[1]
    assert round_h["x"].shape == (2, 4, 4, 16, 16, 3)
    assert round_h["y"].shape == (2, 4, 4)


def test_h100_in_memory_fl_source():
    """Verify H100InMemoryFLSource vectorized fancy indexing and speed."""
    from fedig.data.base import H100InMemoryFLSource, IIDPartitioner

    N = 200
    images = np.random.randint(0, 256, size=(N, 8, 8, 3), dtype=np.uint8)
    labels = np.random.randint(0, 5, size=(N,), dtype=np.int32)
    partitioner = IIDPartitioner(total_samples=N, num_clients=5, seed=42)

    h100_src = H100InMemoryFLSource(
        features={"image": images, "label": labels},
        partitioner=partitioner,
        clients_per_round=3,
        batch_size=16,
        num_rounds=20,
        local_steps=1,
        seed=42,
    )
    assert len(h100_src) == 20
    batch = h100_src[0]
    assert batch["image"].shape == (3, 16, 8, 8, 3)
    assert batch["image"].dtype == np.uint8
    assert batch["label"].shape == (3, 16)
    assert len(batch["client_ids"]) == 3


def test_vectorized_normalize():
    """Verify VectorizedNormalize operates on full multi-client arrays."""
    from fedig.data.base import VectorizedNormalize

    norm = VectorizedNormalize(key="image")
    batch = {
        "image": np.full((3, 8, 4, 4, 3), fill_value=255, dtype=np.uint8),
        "label": np.zeros((3, 8), dtype=np.int32),
    }
    out = norm.map(batch)
    assert out["image"].shape == (3, 8, 4, 4, 3)
    assert out["image"].dtype == np.float32
    assert np.allclose(out["image"], 1.0)


def test_prefetch_to_device_and_dataloader():
    """Verify prefetch_to_device stages batches and create_fl_dataloader builds Grain pipeline."""
    from fedig.data.base import (
        ClientSliceDataSource,
        FederatedBatch,
        IIDPartitioner,
        create_fl_dataloader,
        prefetch_to_device,
    )

    N = 64
    x = np.random.randn(N, 8, 8, 3).astype(np.float32)
    y = np.random.randint(0, 2, size=(N,)).astype(np.int32)
    base_src = ClientSliceDataSource(x, y)
    partitioner = IIDPartitioner(total_samples=N, num_clients=2, seed=42)

    # 1. Test create_fl_dataloader with device_prefetch=False
    loader = create_fl_dataloader(
        base_source=base_src,
        partitioner=partitioner,
        clients_per_round=2,
        batch_size=4,
        num_rounds=3,
        local_steps=1,
        num_workers=0,
        read_threads=0,
        device_prefetch=False,
    )
    batches = list(loader)
    assert len(batches) == 3
    assert batches[0]["x"].shape == (2, 4, 8, 8, 3)

    # 2. Test prefetch_to_device wrapping DataLoader
    prefetched_iter = prefetch_to_device(batches, size=2)
    first_b = next(prefetched_iter)
    assert isinstance(first_b, FederatedBatch)
    assert first_b.x.shape == (2, 4, 8, 8, 3)
    assert first_b.y.shape == (2, 4)
