"""Unit tests for vectorized data loading and image preprocessing."""

import os
import shutil
import sys

import numpy as np
import pytest

from fedig.config import ExperimentConfig
from fedig.data import (
    create_irm_prob_colored_mnist,
    create_pacs_federated,
    create_vlcs_federated,
    create_waterbirds_federated,
    get_federated_data,
    resolve_mnist_dir,
    resolve_pacs_dir,
    resolve_vlcs_dir,
    resolve_waterbirds_dir,
)
from fedig.data.base import (
    DirichletPartitioner,
    DomainPartitioner,
    IIDPartitioner,
    IndexListPartitioner,
    VectorizedClientDataLoader,
)
from fedig.data.colored_mnist import colorize_images_vectorized, load_mnist_raw
from fedig.data.waterbirds import partition_waterbirds_indices
from scripts.data.convert_pacs_to_arrayrecord import main as convert_pacs_main
from scripts.data.download_datasets import (
    create_mock_mnist,
    create_mock_pacs,
    download_all,
    download_pacs,
    download_vlcs,
)
from scripts.data.download_datasets import main as download_main


def test_colorize_images_vectorized():
    N = 100
    images = np.ones((N, 28, 28), dtype=np.uint8) * 255
    digits = np.array([3] * 50 + [7] * 50, dtype=np.uint8)

    colored, binary_labels = colorize_images_vectorized(
        images=images,
        digits=digits,
        delta=1.0,
        label_flip_prob=0.0,
        seed=42,
    )

    assert colored.shape == (N, 28, 28, 3)
    assert binary_labels.shape == (N,)
    assert set(np.unique(binary_labels)).issubset({0, 1})

    idx_1 = np.where(binary_labels == 1)[0]
    assert colored.dtype == np.uint8
    assert np.all(colored[idx_1, :, :, 0] == 255)
    assert np.all(colored[idx_1, :, :, 1] == 0)

    idx_0 = np.where(binary_labels == 0)[0]
    assert np.all(colored[idx_0, :, :, 0] == 0)
    assert np.all(colored[idx_0, :, :, 1] == 255)


def test_irm_prob_colored_mnist_loader():
    train_loader, _val, test_split = create_irm_prob_colored_mnist(batch_size=16, samples_per_client=100, seed=42)
    assert train_loader.num_clients == 2
    batch = next(iter(train_loader))
    assert batch["x"].shape == (2, 16, 28, 28, 3)
    assert batch["y"].shape == (2, 16)
    assert len(test_split.x) > 0


def test_pacs_and_vlcs_loaders():
    pacs_loader, _val, _pacs_test = create_pacs_federated(test_domain="sketch", image_size=32, batch_size=4)
    assert pacs_loader.num_clients == 3
    batch = next(iter(pacs_loader))
    assert batch["x"].shape == (3, 4, 32, 32, 3)

    vlcs_loader, _val, _vlcs_test = create_vlcs_federated(test_domain="VOC2007", image_size=32, batch_size=4)
    assert vlcs_loader.num_clients == 3
    batch_v = next(iter(vlcs_loader))
    assert batch_v["x"].shape == (3, 4, 32, 32, 3)


def test_waterbirds_loader(tmp_path):
    wb_loader, _val, _wb_test = create_waterbirds_federated(
        num_clients=4, image_size=32, batch_size=4, max_samples=100, use_embeddings=False
    )
    assert wb_loader.num_clients == 4
    batch = next(iter(wb_loader))
    assert batch["x"].shape == (4, 4, 32, 32, 3)

    rng = np.random.default_rng(0)
    np.savez(
        tmp_path / "waterbirds_resnet50.npz",
        train_x=rng.normal(size=(40, 2048)).astype(np.float32),
        train_y=rng.integers(0, 2, size=40).astype(np.int32),
        train_groups=rng.integers(0, 4, size=40).astype(np.int32),
        val_x=rng.normal(size=(16, 2048)).astype(np.float32),
        val_y=rng.integers(0, 2, size=16).astype(np.int32),
        val_groups=rng.integers(0, 4, size=16).astype(np.int32),
        test_x=rng.normal(size=(16, 2048)).astype(np.float32),
        test_y=rng.integers(0, 2, size=16).astype(np.int32),
        test_groups=rng.integers(0, 4, size=16).astype(np.int32),
    )
    wb_loader_emb, _val_emb, _wb_test_emb = create_waterbirds_federated(
        num_clients=4, batch_size=4, max_samples=100, data_dir=str(tmp_path), use_embeddings=True
    )
    assert wb_loader_emb.num_clients == 4
    batch_emb = next(iter(wb_loader_emb))
    assert batch_emb["x"].shape == (4, 4, 2048)


def test_resolve_dataset_dirs(tmp_path, monkeypatch):
    """Verify that dataset path resolvers respect custom arguments and environment variables."""
    monkeypatch.delenv("DATA_DIR", raising=False)
    monkeypatch.delenv("FEDIG_DATA_DIR", raising=False)

    mock_dir = str(tmp_path / "mock_root")
    download_all(data_dir=mock_dir, mock=True)

    assert "MNIST" in (resolve_mnist_dir(mock_dir) or "")
    assert "PACS" in (resolve_pacs_dir(mock_dir) or "")
    assert "VLCS" in (resolve_vlcs_dir(mock_dir) or "")
    assert resolve_waterbirds_dir(mock_dir) is not None

    monkeypatch.setenv("DATA_DIR", mock_dir)
    assert resolve_mnist_dir() is not None
    assert resolve_pacs_dir() is not None
    assert resolve_vlcs_dir() is not None
    assert resolve_waterbirds_dir() is not None


def test_mock_datasets_loaded_by_loaders(tmp_path):
    """Verify that all data loaders successfully load from a directory created by download_datasets."""
    mock_dir = str(tmp_path / "datasets")
    download_all(data_dir=mock_dir, mock=True)

    irm_loader, _val, _irm_split = create_irm_prob_colored_mnist(
        batch_size=8, samples_per_client=10, data_dir=mock_dir, seed=42
    )
    assert irm_loader.num_clients == 2
    assert next(iter(irm_loader))["x"].shape == (2, 8, 28, 28, 3)

    pacs_loader, _val, _pacs_split = create_pacs_federated(
        test_domain="sketch", image_size=16, batch_size=2, data_dir=mock_dir, seed=42
    )
    assert pacs_loader.num_clients == 3
    assert next(iter(pacs_loader))["x"].shape == (3, 2, 16, 16, 3)

    vlcs_loader, _val, _vlcs_split = create_vlcs_federated(
        test_domain="VOC2007", image_size=16, batch_size=2, data_dir=mock_dir, seed=42
    )
    assert vlcs_loader.num_clients == 3
    assert next(iter(vlcs_loader))["x"].shape == (3, 2, 16, 16, 3)

    wb_loader, _val, _wb_split = create_waterbirds_federated(
        num_clients=2, image_size=16, batch_size=2, data_dir=mock_dir, seed=42
    )
    assert wb_loader.num_clients == 2
    assert next(iter(wb_loader))["x"].shape == (2, 2, 16, 16, 3)


def test_get_federated_data_propagates_data_dir(tmp_path):
    """Verify that get_federated_data forwards data_dir for all supported datasets."""
    mock_dir = str(tmp_path / "all_data")
    download_all(data_dir=mock_dir, mock=True)

    for ds in ["irm_prob_colored_mnist", "pacs", "vlcs", "waterbirds"]:
        img_size = 28 if "mnist" in ds else 16
        cfg = ExperimentConfig(
            dataset=ds,
            num_clients=2,
            batch_size=2,
            image_shape=(img_size, img_size, 3),
            data_dir=mock_dir,
            samples_per_client=10,
        )
        loader, _val, _test_split = get_federated_data(cfg)
        batch = next(iter(loader))
        assert batch["x"].shape[0] == 2
        assert batch["x"].shape[1] == 2


def test_path_resolvers_tilde_expansion(tmp_path, monkeypatch):
    """Verify that path resolvers expand user home ~ paths properly."""
    fake_home = tmp_path / "fake_home"
    fake_home.mkdir()
    monkeypatch.setenv("HOME", str(fake_home))

    data_in_home = fake_home / "data"
    download_all(data_dir=str(data_in_home), mock=True)

    assert resolve_mnist_dir("~/data") is not None
    assert resolve_pacs_dir("~/data") is not None
    assert resolve_vlcs_dir("~/data") is not None
    assert resolve_waterbirds_dir("~/data") is not None

    monkeypatch.setenv("DATA_DIR", "~/data")
    assert resolve_mnist_dir() is not None
    assert resolve_pacs_dir() is not None
    assert resolve_vlcs_dir() is not None
    assert resolve_waterbirds_dir() is not None


def test_nested_kfold_pacs_and_case_insensitive_vlcs(tmp_path):
    """Verify that PACS with nested kfold and VLCS with lowercase folder names resolve cleanly."""
    root = str(tmp_path / "nested_test")
    pacs_dir = download_pacs(root, mock=True)
    vlcs_dir = download_vlcs(root, mock=True)

    kfold_dir = os.path.join(pacs_dir, "kfold")
    os.makedirs(kfold_dir, exist_ok=True)
    for domain in ["art_painting", "cartoon", "photo", "sketch"]:
        src = os.path.join(pacs_dir, domain)
        dst = os.path.join(kfold_dir, domain)
        if os.path.isdir(src):
            shutil.move(src, dst)

    resolved_pacs = resolve_pacs_dir(root)
    assert resolved_pacs is not None and "kfold" in resolved_pacs
    pacs_loader, _val, _pacs_split = create_pacs_federated(
        test_domain="sketch", image_size=16, batch_size=2, data_dir=root
    )
    assert pacs_loader.num_clients == 3

    for domain in ["Caltech101", "LabelMe", "SUN09", "VOC2007"]:
        src = os.path.join(vlcs_dir, domain)
        dst = os.path.join(vlcs_dir, domain.lower())
        if os.path.isdir(src) and src != dst:
            shutil.move(src, dst)

    assert resolve_vlcs_dir(root) is not None
    vlcs_loader, _val, _vlcs_split = create_vlcs_federated(
        test_domain="VOC2007", image_size=16, batch_size=2, data_dir=root
    )
    assert vlcs_loader.num_clients == 3


def test_mnist_mixed_compressed_and_raw_loading(tmp_path):
    """Verify that load_mnist_raw handles a mix of compressed and uncompressed files without dropping splits."""
    mnist_dir = str(tmp_path / "mnist_mixed" / "MNIST" / "raw")
    create_mock_mnist(mnist_dir)

    raw_train = os.path.join(mnist_dir, "train-images-idx3-ubyte")
    gz_train = raw_train + ".gz"
    if os.path.isfile(gz_train):
        os.remove(gz_train)

    raw_test = os.path.join(mnist_dir, "t10k-images-idx3-ubyte")
    gz_test = raw_test + ".gz"
    if os.path.isfile(raw_test):
        os.remove(raw_test)
    assert os.path.isfile(gz_test)

    tr_x, _tr_y, te_x, _te_y = load_mnist_raw(data_dir=str(tmp_path / "mnist_mixed"))
    assert len(tr_x) == 100
    assert len(te_x) == 50


def test_download_datasets_cli_simulation(tmp_path, monkeypatch):
    """Verify that download_datasets CLI entry point works for supported datasets."""
    out_dir = str(tmp_path / "cli_test")
    monkeypatch.setattr(sys, "argv", ["download_datasets.py", "--data-dir", out_dir, "--dataset", "pacs", "--mock"])
    download_main()
    assert os.path.isdir(os.path.join(out_dir, "PACS"))

    monkeypatch.setattr(
        sys,
        "argv",
        ["download_datasets.py", "--data-dir", out_dir, "--dataset", "pacs", "--mock", "--to-arrayrecord", "--force"],
    )
    download_main()
    assert os.path.isfile(os.path.join(out_dir, "PACS", "pacs_cartoon_train.arrayrecord"))
    assert os.path.isfile(os.path.join(out_dir, "PACS", "pacs_cartoon_partition.npz"))


def test_convert_pacs_to_arrayrecord_cli(tmp_path, monkeypatch):
    """Verify convert_pacs_to_arrayrecord CLI entry point repacks dataset."""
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
    convert_pacs_main()
    assert (pacs_dir / "pacs_sketch_train.arrayrecord").is_file()
    assert (pacs_dir / "pacs_sketch_partition.npz").is_file()
    assert (pacs_dir / "pacs_sketch_val.arrayrecord").is_file()
    assert (pacs_dir / "pacs_sketch_test.arrayrecord").is_file()


def test_vectorized_client_data_loader_replacement_and_edge_cases():
    """Verify VectorizedClientDataLoader with small population, replacement, and irregular sizes."""
    c0 = (np.ones((5, 10), dtype=np.float32), np.zeros((5,), dtype=np.int32))
    c1 = (np.ones((5, 10), dtype=np.float32) * 2, np.ones((5,), dtype=np.int32))
    loader = VectorizedClientDataLoader([c0, c1], batch_size=16, seed=42)
    batch = next(iter(loader))
    assert batch["x"].shape == (2, 16, 10)
    assert batch["y"].shape == (2, 16)

    c0 = (np.ones((10, 10), dtype=np.float32), np.zeros((10,), dtype=np.int32))
    c1 = (np.ones((10, 10), dtype=np.float32) * 2, np.ones((10,), dtype=np.int32))
    loader = VectorizedClientDataLoader([c0, c1], batch_size=8, seed=42)
    batch = next(iter(loader))
    assert batch["x"].shape == (2, 8, 10)
    assert batch["y"].shape == (2, 8)

    c0 = (np.ones((5, 10), dtype=np.float32), np.zeros((5,), dtype=np.int32))
    c1 = (np.ones((15, 10), dtype=np.float32) * 2, np.ones((15,), dtype=np.int32))
    loader_irreg = VectorizedClientDataLoader([c0, c1], batch_size=8, seed=42)
    batch_irreg = next(iter(loader_irreg))
    assert batch_irreg["x"].shape == (2, 8, 10)
    assert batch_irreg["y"].shape == (2, 8)


def test_waterbirds_extreme_skew_mode():
    """Verify that Waterbirds only supports extreme Beta(0.5, 0.5) partitioning."""
    groups = np.array([0] * 100 + [1] * 20 + [2] * 20 + [3] * 100, dtype=np.int32)
    parts = partition_waterbirds_indices(groups, num_clients=4, seed=42, skew_mode="extreme")
    assert len(parts) == 4
    assert sum(len(p) for p in parts) == len(groups)

    with pytest.raises(ValueError, match="extreme"):
        partition_waterbirds_indices(groups, num_clients=4, seed=42, skew_mode="unidirectional")

    cfg = ExperimentConfig(dataset="waterbirds", num_clients=4, batch_size=8, skew_mode="extreme")
    loader, _val_split, _test_split = get_federated_data(cfg)
    assert loader.num_clients == 4
    batch = next(iter(loader))
    assert batch["x"].shape[:2] == (4, 8)


def test_grain_threading_prefetch_and_iterator():
    """Verify VectorizedClientDataLoader with multithreading prefetching and Python iteration."""
    c0 = (np.random.randn(20, 8).astype(np.float32), np.zeros(20, dtype=np.int32))
    c1 = (np.random.randn(20, 8).astype(np.float32), np.ones(20, dtype=np.int32))

    loader = VectorizedClientDataLoader([c0, c1], batch_size=4, seed=42, num_threads=2, prefetch_buffer_size=4)
    batch1 = next(iter(loader))
    assert batch1["x"].shape == (2, 4, 8)
    assert batch1["y"].shape == (2, 4)

    for count, batch in enumerate(loader, start=1):
        assert batch["x"].shape == (2, 4, 8)
        assert batch["y"].shape == (2, 4)
        if count >= 5:
            break


def test_grain_multiprocessing_workers():
    """Verify VectorizedClientDataLoader with multi-process workers (worker_count > 0)."""
    c0 = (np.random.randn(30, 4).astype(np.float32), np.zeros(30, dtype=np.int32))
    c1 = (np.random.randn(30, 4).astype(np.float32), np.ones(30, dtype=np.int32))

    loader = VectorizedClientDataLoader([c0, c1], batch_size=8, seed=100, worker_count=2, prefetch_buffer_size=2)
    it = iter(loader)
    b1, b2 = next(it), next(it)
    assert b1["x"].shape == (2, 8, 4)
    assert b1["y"].shape == (2, 8)
    assert b2["x"].shape == (2, 8, 4)
    assert not np.array_equal(b1["x"], b2["x"])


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
    loader, _val_split, _test_split = get_federated_data(cfg)
    assert next(iter(loader))["x"].shape == (2, 4, 16, 16, 3)


def test_client_partitioners():
    """Verify IIDPartitioner, DirichletPartitioner, and IndexListPartitioner."""
    iid = IIDPartitioner(total_samples=100, num_clients=4, seed=42)
    assert iid.num_clients == 4
    all_indices = np.concatenate([iid.get_client_indices(i) for i in range(4)])
    assert len(np.unique(all_indices)) == 100

    labels = np.array([0] * 50 + [1] * 50 + [2] * 50)
    dirichlet = DirichletPartitioner(labels=labels, num_clients=3, alpha=0.5, min_size=5, seed=42)
    assert dirichlet.num_clients == 3
    for c in range(3):
        assert len(dirichlet.get_client_indices(c)) >= 5

    parts = [[0, 1, 2], [3, 4, 5, 6], [7, 8]]
    idx_part = IndexListPartitioner(parts)
    assert idx_part.num_clients == 3
    assert np.array_equal(idx_part.get_client_indices(0), np.array([0, 1, 2]))
    assert DomainPartitioner is IndexListPartitioner
