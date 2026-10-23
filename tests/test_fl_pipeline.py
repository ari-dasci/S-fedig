"""Unit tests for the out-of-core Grain + JAX FL data pipeline and H100 trainer."""

import os
import tempfile

import jax.numpy as jnp
import numpy as np
from array_record.python import array_record_module

from fedig.data.arrayrecord import RoundLoader
from fedig.data.fl_datasource import (
    FLRoundDataSource,
    encode_image_record,
    make_image_decoder,
)
from fedig.data.loader import (
    H100PrefetchIterator,
    build_fl_dataloader,
)
from fedig.data.partitioners import (
    DirichletPartitioner,
    IIDPartitioner,
    IndexListPartitioner,
    PrecomputedCSRPartitioner,
)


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

        # 3. Test build_fl_dataloader & H100PrefetchIterator (one round per block)
        loader = build_fl_dataloader(ds, worker_count=0, worker_buffer_size=1)
        prefetch = H100PrefetchIterator(loader, buffer_size=2)
        rounds_seen = 0
        for b in prefetch:
            rounds_seen += 1
            assert b["x"].shape == (1, 4, 2, 4, 16, 16, 3)
            assert b["x"].dtype == jnp.uint8
        assert rounds_seen == 5

        # 4. Fused blocks of 2 rounds stay uint8; the incomplete trailing block is dropped
        prefetch = H100PrefetchIterator(build_fl_dataloader(ds, worker_count=0), buffer_size=2, rounds_per_step=2)
        blocks = list(prefetch)
        assert len(blocks) == 2
        assert blocks[0]["x"].shape == (2, 4, 2, 4, 16, 16, 3)
        assert blocks[0]["x"].dtype == jnp.uint8
        assert np.array_equal(np.asarray(blocks[0]["x"][1]), ds[1]["x"])

    finally:
        if os.path.exists(ar_path):
            os.remove(ar_path)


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
    """convert_pacs writes a DomainBed bundle that create_pacs_federated loads; stale bundles are rejected."""
    from fedig.data.pacs import PACS_PROTOCOL, create_pacs_federated
    from scripts.convert_pacs_to_arrayrecord import convert_pacs
    from scripts.download_datasets import create_mock_pacs

    pacs_raw_dir = tmp_path / "pacs_raw"
    pacs_raw_dir.mkdir()
    create_mock_pacs(str(pacs_raw_dir))
    ar_out_dir = tmp_path / "pacs_ar"
    ar_out_dir.mkdir()

    convert_pacs(data_dir=str(pacs_raw_dir), output_dir=str(ar_out_dir), image_size=32, test_domain="sketch")
    for suffix in ("train.arrayrecord", "partition.npz", "val.arrayrecord", "test.arrayrecord"):
        assert (ar_out_dir / f"pacs_sketch_{suffix}").is_file()
    meta = np.load(ar_out_dir / "pacs_sketch_partition.npz")
    assert str(meta["protocol"]) == PACS_PROTOCOL
    assert list(meta["train_domains"]) == ["art_painting", "cartoon", "photo"]

    loader, val_split, test_split = create_pacs_federated(
        test_domain="sketch", image_size=32, batch_size=4, data_dir=str(ar_out_dir), seed=42, worker_count=0
    )
    assert loader.num_clients == 3
    batch = next(iter(loader))
    assert batch["x"].shape == (3, 4, 32, 32, 3)
    assert batch["x"].dtype == np.uint8
    assert batch["y"].shape == (3, 4)
    assert val_split.x.dtype == np.uint8 and test_split.x.dtype == np.uint8

    # DomainBed protocol: the whole held-out domain is the test set; train + val partition the training domains.
    _, _, folder_test = create_pacs_federated(test_domain="sketch", image_size=32, data_dir=str(pacs_raw_dir))
    assert len(test_split.y) == len(folder_test.y) > 0
    n_train = int(meta["offsets"][-1])
    _, folder_val, _ = create_pacs_federated(test_domain="sketch", image_size=32, data_dir=str(pacs_raw_dir))
    assert len(val_split.y) == len(folder_val.y) > 0
    assert n_train + len(val_split.y) == sum(
        len(create_pacs_federated(test_domain=d, image_size=32, data_dir=str(pacs_raw_dir))[2].y)
        for d in ("art_painting", "cartoon", "photo")
    )

    # A bundle produced with another protocol (e.g. the old test-domain validation) is never used.
    stale = dict(meta)
    stale["protocol"] = "test_domain_val"
    np.savez(ar_out_dir / "pacs_sketch_partition.npz", **stale)
    from fedig.data.arrayrecord import find_arrayrecord_bundle

    required = {"protocol": PACS_PROTOCOL}
    assert find_arrayrecord_bundle([str(ar_out_dir)], ["pacs_sketch"], required) is None


def test_download_pacs_to_arrayrecord_mock(tmp_path):
    """Verify download_pacs with to_arrayrecord=True repacks mock PACS."""
    from fedig.data.pacs import create_pacs_federated
    from scripts.download_datasets import download_pacs

    pacs_dir = download_pacs(str(tmp_path), mock=True, to_arrayrecord=True, image_size=32)
    assert os.path.isdir(pacs_dir)
    assert os.path.isfile(os.path.join(pacs_dir, "pacs_cartoon_train.arrayrecord"))
    assert os.path.isfile(os.path.join(pacs_dir, "pacs_cartoon_partition.npz"))

    loader, val_split, test_split = create_pacs_federated(
        data_dir=pacs_dir,
        image_size=32,
        batch_size=2,
        worker_count=0,
    )
    assert loader.num_clients == 3
    b = next(iter(loader))
    assert b["x"].shape == (3, 2, 32, 32, 3)


def test_vlcs_arrayrecord_conversion_and_loading(tmp_path):
    """convert_vlcs writes a DomainBed bundle that create_vlcs_federated loads; stale bundles are rejected."""
    from fedig.data.arrayrecord import find_arrayrecord_bundle
    from fedig.data.domainbed import DOMAINBED_PROTOCOL
    from fedig.data.vlcs import create_vlcs_federated
    from scripts.convert_vlcs_to_arrayrecord import convert_vlcs
    from scripts.download_datasets import create_mock_vlcs

    raw_dir = tmp_path / "vlcs_raw"
    create_mock_vlcs(str(raw_dir))
    ar_dir = tmp_path / "vlcs_ar"

    convert_vlcs(data_dir=str(raw_dir), output_dir=str(ar_dir), image_size=32, test_domain="voc2007")
    for suffix in ("train.arrayrecord", "partition.npz", "val.arrayrecord", "test.arrayrecord"):
        assert (ar_dir / f"vlcs_voc2007_{suffix}").is_file()
    meta = np.load(ar_dir / "vlcs_voc2007_partition.npz")
    assert str(meta["protocol"]) == DOMAINBED_PROTOCOL
    assert str(meta["test_domain"]) == "VOC2007"
    assert list(meta["train_domains"]) == ["Caltech101", "LabelMe", "SUN09"]

    loader, val_split, test_split = create_vlcs_federated(
        test_domain="VOC2007", image_size=32, batch_size=4, data_dir=str(ar_dir), worker_count=0
    )
    assert loader.num_clients == 3
    batch = next(iter(loader))
    assert batch["x"].shape == (3, 4, 32, 32, 3)
    assert batch["x"].dtype == np.uint8
    assert val_split.x.dtype == np.uint8 and test_split.x.dtype == np.uint8

    # The bundle and the in-memory folder loader produce the same DomainBed split.
    _, folder_val, folder_test = create_vlcs_federated(test_domain="VOC2007", image_size=32, data_dir=str(raw_dir))
    assert len(test_split.y) == len(folder_test.y) == 15
    assert len(val_split.y) == len(folder_val.y) > 0
    np.testing.assert_array_equal(val_split.y, folder_val.y)
    assert int(meta["offsets"][-1]) + len(val_split.y) == 3 * 15

    stale = dict(meta)
    stale["image_size"] = 64
    np.savez(ar_dir / "vlcs_voc2007_partition.npz", **stale)
    assert find_arrayrecord_bundle([str(ar_dir)], ["vlcs_voc2007"], {"image_size": 32}) is None


def test_download_vlcs_to_arrayrecord_mock(tmp_path):
    """download_vlcs(to_arrayrecord=True) writes one bundle per held-out domain."""
    from fedig.data.vlcs import VLCS_DOMAINS, create_vlcs_federated
    from scripts.download_datasets import download_vlcs

    vlcs_dir = download_vlcs(str(tmp_path), mock=True, to_arrayrecord=True, image_size=32)
    for d in VLCS_DOMAINS:
        assert os.path.isfile(os.path.join(vlcs_dir, f"vlcs_{d.lower()}_partition.npz"))

    loader, _, _ = create_vlcs_federated(test_domain="SUN09", data_dir=vlcs_dir, image_size=32, batch_size=2)
    assert next(iter(loader))["x"].shape == (3, 2, 32, 32, 3)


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

    # The mock has 2 images per class per center; a 50% stratified holdout keeps 1 of each for validation.
    convert_fed_isic2019(
        data_dir=str(isic_raw), output_dir=str(ar_out), image_size=32, test_center="all", val_fraction=0.5
    )

    for t in range(6):
        for part in ("train.arrayrecord", "partition.npz", "val.arrayrecord", "test.arrayrecord"):
            assert (ar_out / f"fed_isic2019_center{t}_{part}").is_file()

    loader, val_split, test_split = create_fed_isic2019_federated(
        test_center="5",
        image_size=32,
        batch_size=2,
        data_dir=str(ar_out),
        seed=42,
        val_fraction=0.5,
        worker_count=0,
    )

    assert loader is not None
    assert loader.num_clients == 5  # leave-one-center-out: every other center is a client
    assert isinstance(loader, RoundLoader)  # the bundle was used, not the in-memory fallback

    # Test grain iterator
    batch = next(iter(loader))
    assert batch["x"].shape == (5, 2, 32, 32, 3)
    assert batch["x"].dtype == np.uint8
    assert batch["y"].shape == (5, 2)
    assert len(test_split.x) == 16  # the whole held-out center
    assert len(val_split.x) == 5 * 8  # one image per class from each training center

    assert len(val_split.x) > 0
    assert len(test_split.x) > 0
    assert val_split.x.shape[1:] == (32, 32, 3)
    assert test_split.x.shape[1:] == (32, 32, 3)
