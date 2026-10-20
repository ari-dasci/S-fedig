"""Unit tests for the out-of-core Grain + JAX FL data pipeline and H100 trainer."""

import os
import tempfile
from typing import Any

import grain.python as grain
import jax
import jax.numpy as jnp
import numpy as np
import optax
from array_record.python import array_record_module

from fedig.data.fl_datasource import (
    FLRoundDataSource,
    encode_image_record,
    make_image_decoder,
)
from fedig.data.loader import (
    H100PrefetchIterator,
    build_fl_dataloader,
)
from fedig.data.offline_sorter import repack_array_record_by_client
from fedig.data.partitioners import (
    DirichletPartitioner,
    IIDPartitioner,
    IndexListPartitioner,
    PrecomputedCSRPartitioner,
)
from fedig.training.fl_trainer_h100 import create_h100_train_step


def test_iid_partitioner():
    N = 100
    C = 4
    part = IIDPartitioner(total_samples=N, num_clients=C, seed=42)
    assert part.num_clients == C

    all_indices = []
    for c in range(C):
        idx = part.get_client_indices(c)
        assert len(idx) == 25
        all_indices.extend(idx.tolist())

    assert sorted(all_indices) == list(range(N))

    weights = part.get_client_weights()
    assert len(weights) == C
    assert np.allclose(weights, 0.25)


def test_dirichlet_and_precomputed_csr_partitioner():
    labels = np.array([0] * 50 + [1] * 50 + [2] * 50)
    C = 5
    part = DirichletPartitioner(labels=labels, num_clients=C, alpha=0.5, min_size=5, seed=42)
    assert part.num_clients == C

    weights = part.get_client_weights()
    assert len(weights) == C
    assert np.isclose(weights.sum(), 1.0)

    total_gathered = 0
    for c in range(C):
        c_idx = part.get_client_indices(c)
        assert len(c_idx) >= 5
        total_gathered += len(c_idx)
    assert total_gathered == len(labels)

    with tempfile.NamedTemporaryFile(suffix=".npz", delete=False) as f:
        npz_path = f.name

    try:
        part.save_csr(npz_path)
        csr_part = PrecomputedCSRPartitioner(npz_path)
        assert csr_part.num_clients == C
        for c in range(C):
            assert np.array_equal(part.get_client_indices(c), csr_part.get_client_indices(c))
        assert np.allclose(part.get_client_weights(), csr_part.get_client_weights())
    finally:
        if os.path.exists(npz_path):
            os.remove(npz_path)


def test_index_list_partitioner():
    c0 = np.array([0, 1, 2])
    c1 = np.array([3, 4, 5, 6])
    part = IndexListPartitioner([c0, c1])
    assert part.num_clients == 2
    assert np.array_equal(part.get_client_indices(0), c0)
    assert np.array_equal(part.get_client_indices(1), c1)
    weights = part.get_client_weights()
    assert np.isclose(weights[0], 3 / 7)
    assert np.isclose(weights[1], 4 / 7)


def test_fl_round_datasource_and_dataloader():
    with tempfile.NamedTemporaryFile(suffix=".arrayrecord", delete=False) as f:
        ar_path = f.name

    N = 120
    writer = array_record_module.ArrayRecordWriter(ar_path, "group_size:1")
    rng = np.random.default_rng(42)
    for i in range(N):
        img = rng.integers(0, 256, size=(16, 16, 3), dtype=np.uint8)
        lbl = i % 3
        writer.write(encode_image_record(img, lbl))
    writer.close()

    try:
        part = IIDPartitioner(total_samples=N, num_clients=6, seed=42)
        decoder = make_image_decoder(shape=(16, 16, 3), dtype=np.uint8)

        # 1. Test shape with local_steps=2, squeeze_steps=False
        ds = FLRoundDataSource(
            array_record_paths=ar_path,
            partitioner=part,
            decode_fn=decoder,
            clients_per_round=4,
            local_steps=2,
            batch_size=4,
            num_rounds=5,
            seed=100,
            squeeze_steps=False,
            reader_threads=4,
        )
        assert len(ds) == 5
        batch0 = ds[0]
        assert batch0["x"].shape == (4, 2, 4, 16, 16, 3)
        assert batch0["y"].shape == (4, 2, 4)
        assert batch0["client_ids"].shape == (4,)
        assert batch0["client_weights"].shape == (4,)
        assert np.isclose(batch0["client_weights"].sum(), 1.0)
        assert batch0["round_idx"] == 0

        # Deterministic check
        batch0_again = ds[0]
        assert np.array_equal(batch0["x"], batch0_again["x"])
        assert np.array_equal(batch0["y"], batch0_again["y"])

        # 2. Test shape with local_steps=1, squeeze_steps=True
        ds_squeezed = FLRoundDataSource(
            array_record_paths=ar_path,
            partitioner=part,
            decode_fn=decoder,
            clients_per_round=3,
            local_steps=1,
            batch_size=8,
            num_rounds=3,
            seed=200,
            squeeze_steps=True,
            reader_threads=4,
        )
        batch_sq = ds_squeezed[0]
        assert batch_sq["x"].shape == (3, 8, 16, 16, 3)
        assert batch_sq["y"].shape == (3, 8)

        # 3. Test build_fl_dataloader & H100PrefetchIterator
        loader = build_fl_dataloader(ds, worker_count=0, worker_buffer_size=1)
        prefetch = H100PrefetchIterator(loader, buffer_size=2)
        rounds_seen = 0
        for b in prefetch:
            rounds_seen += 1
            assert b["x"].shape == (4, 2, 4, 16, 16, 3)
        assert rounds_seen == 5

    finally:
        if os.path.exists(ar_path):
            os.remove(ar_path)


def test_h100_train_step_vmap_and_scan():
    # Simple linear model for testing step function
    def forward_fn(params: dict[str, Any], x: jnp.ndarray) -> jnp.ndarray:
        w = params["w"]
        b = params["b"]
        # x is (B, 16, 16, 3) -> flatten to (B, 768)
        x_flat = jnp.reshape(x, (x.shape[0], -1))
        return jnp.matmul(x_flat, w) + b

    rng = jax.random.PRNGKey(0)
    k1, k2 = jax.random.split(rng)
    params = {"w": jax.random.normal(k1, (768, 3)) * 0.01, "b": jnp.zeros((3,))}

    client_opt = optax.sgd(learning_rate=0.05)
    server_opt = optax.adam(learning_rate=0.01)
    server_opt_state = server_opt.init(params)

    # 1. Test step with full vmap across C=4 clients, local_steps K=3
    train_step_vmap = create_h100_train_step(
        forward_fn=forward_fn,
        client_optimizer=client_opt,
        server_optimizer=server_opt,
        local_steps=3,
        vmap_chunk_size=None,
        compute_dtype=jnp.float32,
        augment=False,
    )

    batch = {
        "x": jnp.ones((4, 3, 8, 16, 16, 3), dtype=jnp.uint8) * 128,
        "y": jnp.zeros((4, 3, 8), dtype=jnp.int32),
        "client_weights": jnp.array([0.25, 0.25, 0.25, 0.25], dtype=jnp.float32),
    }

    new_params, new_opt_state, metrics = train_step_vmap(params, server_opt_state, batch, k2)
    assert "loss" in metrics
    assert "accuracy" in metrics
    assert not jnp.isnan(metrics["loss"])
    assert metrics["loss"] > 0

    # 2. Test step with micro-batched vmap chunks (vmap_chunk_size=2)
    # Note: params were donated in step 1, so initialize fresh params for step 2
    params_c = {"w": jax.random.normal(k1, (768, 3)) * 0.01, "b": jnp.zeros((3,))}
    server_opt_state_c = server_opt.init(params_c)

    train_step_chunked = create_h100_train_step(
        forward_fn=forward_fn,
        client_optimizer=client_opt,
        server_optimizer=server_opt,
        local_steps=3,
        vmap_chunk_size=2,
        compute_dtype=jnp.float32,
        augment=False,
    )

    new_params_c, new_opt_state_c, metrics_c = train_step_chunked(params_c, server_opt_state_c, batch, k2)
    assert jnp.allclose(metrics["loss"], metrics_c["loss"], atol=1e-5)


def test_offline_sorter():
    with tempfile.NamedTemporaryFile(suffix=".arrayrecord", delete=False) as f_src:
        src_path = f_src.name
    with tempfile.NamedTemporaryFile(suffix=".arrayrecord", delete=False) as f_dst:
        dst_path = f_dst.name
    with tempfile.NamedTemporaryFile(suffix=".npz", delete=False) as f_csr:
        csr_path = f_csr.name

    try:
        # Write 20 records
        writer = array_record_module.ArrayRecordWriter(src_path, "group_size:1")
        for i in range(20):
            writer.write(f"rec_{i}".encode("utf-8"))
        writer.close()

        # Partition: client 0 gets odd indices, client 1 gets even indices
        c0 = np.arange(1, 20, 2)
        c1 = np.arange(0, 20, 2)
        part = IndexListPartitioner([c0, c1])

        total_written, offsets = repack_array_record_by_client(
            source_paths=src_path,
            output_path=dst_path,
            partitioner=part,
            save_csr_npz_path=csr_path,
        )

        assert total_written == 20
        assert np.array_equal(offsets, np.array([0, 10, 20]))

        # Read back repacked records
        repacked_reader = grain.ArrayRecordDataSource(dst_path)
        client0_repacked = [repacked_reader[i] for i in range(0, 10)]
        client1_repacked = [repacked_reader[i] for i in range(10, 20)]

        expected_c0 = [f"rec_{i}".encode("utf-8") for i in c0]
        expected_c1 = [f"rec_{i}".encode("utf-8") for i in c1]

        assert client0_repacked == expected_c0
        assert client1_repacked == expected_c1

        # Check saved CSR
        csr_part = PrecomputedCSRPartitioner(csr_path)
        assert np.array_equal(csr_part.get_client_indices(0), np.arange(0, 10))
        assert np.array_equal(csr_part.get_client_indices(1), np.arange(10, 20))

    finally:
        for p in (src_path, dst_path, csr_path):
            if os.path.exists(p):
                os.remove(p)


def test_camelyon17_arrayrecord_discovery_and_loading(tmp_path):
    """Verify that create_camelyon17_federated correctly discovers and loads ArrayRecord files."""
    from fedig.data.camelyon17 import create_camelyon17_federated

    ar_dir = tmp_path / "camelyon17_ar"
    ar_dir.mkdir()

    # 1. Write mock training ArrayRecord + CSR
    train_ar = str(ar_dir / "camelyon17_train.arrayrecord")
    train_csr = str(ar_dir / "camelyon17_partition.npz")
    writer = array_record_module.ArrayRecordWriter(train_ar, "group_size:1")
    dummy_img = np.zeros((96, 96, 3), dtype=np.uint8)
    for i in range(30):
        writer.write(encode_image_record(dummy_img, i % 2))
    writer.close()

    # 3 clients with 10 records each
    np.savez(train_csr, indices=np.arange(30, dtype=np.int64), offsets=np.array([0, 10, 20, 30], dtype=np.int64))

    # 2. Write mock val and test ArrayRecords
    val_ar = str(ar_dir / "camelyon17_val.arrayrecord")
    w_val = array_record_module.ArrayRecordWriter(val_ar, "group_size:1")
    for i in range(10):
        w_val.write(encode_image_record(dummy_img, i % 2))
    w_val.close()

    test_ar = str(ar_dir / "camelyon17_test.arrayrecord")
    w_test = array_record_module.ArrayRecordWriter(test_ar, "group_size:1")
    for i in range(10):
        w_test.write(encode_image_record(dummy_img, i % 2))
    w_test.close()

    # 3. Call create_camelyon17_federated pointing to ar_dir
    loader, val_split, test_split = create_camelyon17_federated(
        batch_size=4,
        data_dir=str(ar_dir),
        seed=42,
    )

    assert loader is not None
    batch = next(iter(loader))
    assert batch["x"].shape == (3, 4, 96, 96, 3)
    assert batch["x"].dtype == np.uint8
    assert len(val_split.x) == 10
    assert len(test_split.x) == 10
    assert val_split.x.shape == (10, 96, 96, 3)


def test_pacs_arrayrecord_conversion_and_loading(tmp_path):
    """Verify that convert_pacs creates valid ArrayRecord files and create_pacs_federated loads them."""
    from fedig.data.pacs import create_pacs_federated
    from scripts.convert_pacs_to_arrayrecord import convert_pacs
    from scripts.download_datasets import create_mock_pacs

    pacs_raw_dir = tmp_path / "pacs_raw"
    pacs_raw_dir.mkdir()
    create_mock_pacs(str(pacs_raw_dir))

    ar_out_dir = tmp_path / "pacs_ar"
    ar_out_dir.mkdir()

    convert_pacs(
        data_dir=str(pacs_raw_dir),
        output_dir=str(ar_out_dir),
        image_size=32,
        test_domain="sketch",
        val_fraction=0.2,
        seed=42,
    )

    assert (ar_out_dir / "pacs_train.arrayrecord").is_file()
    assert (ar_out_dir / "pacs_partition.npz").is_file()
    assert (ar_out_dir / "pacs_val.arrayrecord").is_file()
    assert (ar_out_dir / "pacs_test.arrayrecord").is_file()

    loader, val_split, test_split = create_pacs_federated(
        test_domain="sketch",
        image_size=32,
        batch_size=4,
        data_dir=str(ar_out_dir),
        seed=42,
        worker_count=0,
    )

    assert loader is not None
    assert loader.num_clients == 3

    # Test grain iterator
    batch = next(iter(loader))
    assert batch["x"].shape == (3, 4, 32, 32, 3)
    assert batch["x"].dtype == np.uint8
    assert batch["y"].shape == (3, 4)

    # Test sample_batch method
    fb = loader.sample_batch()
    assert fb.x.shape == (3, 4, 32, 32, 3)
    assert fb.x.dtype == np.uint8

    assert len(val_split.x) > 0
    assert len(test_split.x) > 0
    assert val_split.x.shape[1:] == (32, 32, 3)
    assert test_split.x.shape[1:] == (32, 32, 3)
    loader.close()


def test_download_pacs_to_arrayrecord_mock(tmp_path):
    """Verify download_pacs with to_arrayrecord=True repacks mock PACS."""
    from fedig.data.pacs import create_pacs_federated
    from scripts.download_datasets import download_pacs

    pacs_dir = download_pacs(str(tmp_path), mock=True, to_arrayrecord=True, image_size=32)
    assert os.path.isdir(pacs_dir)
    assert os.path.isfile(os.path.join(pacs_dir, "pacs_train.arrayrecord"))
    assert os.path.isfile(os.path.join(pacs_dir, "pacs_partition.npz"))

    loader, val_split, test_split = create_pacs_federated(
        data_dir=pacs_dir,
        image_size=32,
        batch_size=2,
        worker_count=0,
    )
    assert loader.num_clients == 3
    b = loader.sample_batch()
    assert b.x.shape == (3, 2, 32, 32, 3)
    loader.close()


def test_fed_isic2019_arrayrecord_conversion_and_loading(tmp_path):
    """Verify that convert_fed_isic2019 creates valid ArrayRecords and create_fed_isic2019_federated loads them."""
    from fedig.data.fed_isic2019 import create_fed_isic2019_federated
    from scripts.convert_fed_isic2019_to_arrayrecord import convert_fed_isic2019
    from scripts.download_datasets import create_mock_fed_isic2019

    isic_raw = tmp_path / "isic_raw"
    isic_raw.mkdir()
    create_mock_fed_isic2019(str(isic_raw))

    ar_out = tmp_path / "isic_ar"
    ar_out.mkdir()

    convert_fed_isic2019(
        data_dir=str(isic_raw),
        output_dir=str(ar_out),
        image_size=32,
        val_center="4",
        test_center="5",
        seed=42,
    )

    assert (ar_out / "fed_isic2019_train.arrayrecord").is_file()
    assert (ar_out / "fed_isic2019_partition.npz").is_file()
    assert (ar_out / "fed_isic2019_val.arrayrecord").is_file()
    assert (ar_out / "fed_isic2019_test.arrayrecord").is_file()

    loader, val_split, test_split = create_fed_isic2019_federated(
        test_center="5",
        val_center="4",
        image_size=32,
        batch_size=2,
        data_dir=str(ar_out),
        seed=42,
        worker_count=0,
    )

    assert loader is not None
    assert loader.num_clients == 4

    # Test grain iterator
    batch = next(iter(loader))
    assert batch["x"].shape == (4, 2, 32, 32, 3)
    assert batch["x"].dtype == np.uint8
    assert batch["y"].shape == (4, 2)

    # Test sample_batch method
    fb = loader.sample_batch()
    assert fb.x.shape == (4, 2, 32, 32, 3)
    assert fb.x.dtype == np.uint8

    assert len(val_split.x) > 0
    assert len(test_split.x) > 0
    assert val_split.x.shape[1:] == (32, 32, 3)
    assert test_split.x.shape[1:] == (32, 32, 3)
    loader.close()
