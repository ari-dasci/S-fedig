"""CelebA and Spawrious: Beta-skew partition, upstream Spawrious selection, bundles, embeddings and training."""

import os

import numpy as np
import pytest

from fedig.data.partitioners import beta_skew_partition
from fedig.data.spawrious import (
    SPAWRIOUS_CLASSES,
    SPAWRIOUS_LOCATIONS,
    build_spawrious,
    spawrious_client_indices,
)
from fedig.data.waterbirds import partition_waterbirds_indices


@pytest.mark.parametrize("skew_mode", ["unidirectional", "bidirectional", "extreme"])
def test_beta_skew_partition_matches_waterbirds(skew_mode):
    groups = np.random.default_rng(1).choice(4, size=3000, p=[0.7, 0.05, 0.05, 0.2])
    for seed in (0, 42):
        expected = partition_waterbirds_indices(groups, 15, seed=seed, skew_mode=skew_mode)
        assert beta_skew_partition(groups, 4, (0, 3), 15, seed=seed, skew_mode=skew_mode) == expected
    flat = np.concatenate([np.asarray(c, int) for c in expected])
    assert np.array_equal(np.sort(flat), np.arange(len(groups)))


def _mock_meta(n: int = 40):
    """Per-record metadata of a full grid: n images per (folder, location, class)."""
    rows = [
        (c, loc, f, r)
        for f in (0, 1)
        for loc in range(len(SPAWRIOUS_LOCATIONS))
        for c in range(len(SPAWRIOUS_CLASSES))
        for r in range(n)
    ]
    return tuple(np.array(col, np.int32) for col in zip(*rows, strict=True))


def test_spawrious_o2o_selection_follows_upstream():
    cls, loc, folder, rank = _mock_meta()
    total = 20  # upstream counts: int(0.97 T) = 19 from the spurious location, T - 19 = 1 from the filler (env 0)
    split = build_spawrious(cls, loc, folder, rank, "o2o_hard", total=total)
    n_env = len(SPAWRIOUS_CLASSES) * total
    n_val = round(0.2 * n_env)
    assert len(split.train) == 2 * (n_env - n_val) and len(split.val) == 2 * n_val
    assert len(split.test) == len(SPAWRIOUS_CLASSES) * 2 * 40  # both folders of the test location, no limit
    all_idx = np.concatenate([split.train, split.val, split.test])
    assert len(np.unique(all_idx)) == len(all_idx)

    # o2o_hard: bulldog trains on jungle (folder = env), filler beach, tests on mountain.
    bulldog, jungle, beach = SPAWRIOUS_CLASSES.index("bulldog"), SPAWRIOUS_LOCATIONS.index("jungle"), 5
    env0 = np.concatenate([split.train[split.train_env == 0], split.val[folder[split.val] == 0]])
    b0 = env0[cls[env0] == bulldog]
    assert (np.sum(loc[b0] == jungle), np.sum(loc[b0] == beach)) == (19, 1)
    assert set(folder[b0]) == {0}
    b_test = split.test[cls[split.test] == bulldog]
    assert set(loc[b_test]) == {SPAWRIOUS_LOCATIONS.index("mountain")} and set(folder[b_test]) == {0, 1}
    # Only the first `limit` files in sorted order are used.
    assert rank[b0[loc[b0] == jungle]].max() == 18


def test_spawrious_m2m_selection_and_partitions():
    cls, loc, folder, rank = _mock_meta()
    split = build_spawrious(cls, loc, folder, rank, "m2m_hard", total=10)
    assert set(folder[split.train]) == {0} and set(folder[split.test]) == {0}
    # m2m_hard: bulldog env 0 = dirt, env 1 = jungle; test = snow + beach.
    bulldog = SPAWRIOUS_CLASSES.index("bulldog")
    tr = split.train[cls[split.train] == bulldog]
    env = split.train_env[cls[split.train] == bulldog]
    assert set(loc[tr[env == 0]]) == {SPAWRIOUS_LOCATIONS.index("dirt")}
    assert set(loc[tr[env == 1]]) == {SPAWRIOUS_LOCATIONS.index("jungle")}
    assert set(loc[split.test[cls[split.test] == bulldog]]) == {SPAWRIOUS_LOCATIONS.index(s) for s in ("snow", "beach")}

    official = spawrious_client_indices(split, "official", 4, 8.5, 2.0, 0, "unidirectional")
    assert len(official) == 4
    assert [set(split.train_env[c]) for c in official] == [{0}, {0}, {1}, {1}]
    skewed = spawrious_client_indices(split, "beta_skew", 6, 8.5, 2.0, 0, "extreme")
    assert len(skewed) == 6 and all(len(c) > 0 for c in skewed)
    with pytest.raises(ValueError):
        spawrious_client_indices(split, "official", 3, 8.5, 2.0, 0, "unidirectional")


def test_spawrious_bundle_and_embeddings(tmp_path):
    from fedig.data.spawrious import create_spawrious_federated
    from scripts.convert_spawrious_to_arrayrecord import convert_spawrious
    from scripts.download_datasets import create_mock_spawrious
    from scripts.extract_embeddings import extract_spawrious, make_feature_fn

    root = tmp_path / "spawrious"
    create_mock_spawrious(str(root), n_per_folder=6)
    convert_spawrious(data_dir=str(root), image_size=32, workers=2)
    assert (root / "spawrious_train.arrayrecord").is_file()

    loader, val, test = create_spawrious_federated(
        "o2o_easy", "official", 2, image_size=32, batch_size=4, data_dir=str(root), input_mode="images", total=5
    )
    batch = next(iter(loader))
    assert batch["x"].shape == (2, 4, 32, 32, 3) and batch["x"].dtype == np.uint8
    assert val.groups is not None and test.groups is not None and len(test.y) == 4 * 2 * 6
    assert set(np.unique(test.y)) == set(range(4))

    _, val2, _ = create_spawrious_federated(
        "o2o_easy", "beta_skew", 4, image_size=32, batch_size=2, data_dir=str(root), input_mode="images", total=5
    )
    np.testing.assert_array_equal(val.y, val2.y)  # validation does not depend on the client partition
    assert len([f for f in os.listdir(root) if f.startswith("spawrious_partition_")]) == 2

    out, arrays = extract_spawrious(str(root), 16, make_feature_fn(pretrained=False))
    np.savez(out, **arrays)
    loader, val_e, test_e = create_spawrious_federated(
        "o2o_easy", "official", 2, image_size=32, batch_size=4, data_dir=str(root), input_mode="embeddings", total=5
    )
    assert next(iter(loader))["x"].shape == (2, 4, 2048)
    np.testing.assert_array_equal(val_e.y, val.y)
    np.testing.assert_array_equal(test_e.groups, test.groups)


def test_celeba_bundle_embeddings_and_training(tmp_path):
    from fedig.config import ExperimentConfig
    from fedig.data.celeba import create_celeba_federated
    from fedig.training.runner import run_training
    from scripts.convert_celeba_to_arrayrecord import convert_celeba
    from scripts.download_datasets import create_mock_celeba
    from scripts.extract_embeddings import extract_celeba, make_feature_fn

    root = tmp_path / "celeba"
    create_mock_celeba(str(root), n_per_split=40)
    convert_celeba(data_dir=str(root), image_size=32, workers=2)
    meta = np.load(root / "celeba_partition.npz")
    assert np.bincount(meta["train_groups"], minlength=4).tolist() == [10, 10, 10, 10]

    loader, val, test = create_celeba_federated(
        num_clients=4, image_size=32, batch_size=4, data_dir=str(root), input_mode="images", skew_mode="extreme"
    )
    batch = next(iter(loader))
    assert batch["x"].shape == (4, 4, 32, 32, 3) and batch["x"].dtype == np.uint8
    np.testing.assert_array_equal(val.groups, meta["val_groups"])
    np.testing.assert_array_equal(test.y, meta["test_groups"] // 2)  # label = Blond_Hair
    with pytest.raises(FileNotFoundError):  # a bundle of another resolution is never used
        create_celeba_federated(image_size=64, data_dir=str(root), input_mode="images")

    out, arrays = extract_celeba(str(root), 16, make_feature_fn(pretrained=False))
    np.savez(out, **arrays)
    config = ExperimentConfig(
        method="fedig", dataset="celeba", data_dir=str(root), num_clients=4, batch_size=4,
        rounds=2, eval_every=1, rounds_per_step=1, no_log=True,
    )  # fmt: skip
    assert config.input_mode == "embeddings"
    results = run_training(config)
    assert results["best_round"] >= 1 and 0.0 <= results["test_wga"] <= 1.0


def test_new_dataset_config_defaults():
    from fedig.config import ExperimentConfig

    celeba = ExperimentConfig(dataset="celeba")
    assert (celeba.num_classes, celeba.num_clients, celeba.input_mode, celeba.augmentation) == (
        2,
        15,
        "embeddings",
        "none",
    )
    spaw = ExperimentConfig(dataset="spawrious")
    assert (spaw.num_classes, spaw.num_clients, spaw.test_domain, spaw.augmentation) == (4, 2, "o2o_hard", "domainbed")
    assert ExperimentConfig(dataset="spawrious", env_partition="beta_skew").num_clients == 10


def test_celeba_groups_as_clients(tmp_path):
    from fedig.config import ExperimentConfig
    from fedig.data.celeba import create_celeba_federated
    from scripts.convert_celeba_to_arrayrecord import convert_celeba
    from scripts.download_datasets import create_mock_celeba

    config = ExperimentConfig(dataset="celeba", skew_mode="groups")
    assert config.num_clients == 4
    with pytest.raises(ValueError):
        ExperimentConfig(dataset="celeba", skew_mode="groups", num_clients=15)
    with pytest.raises(ValueError):
        ExperimentConfig(dataset="waterbirds", skew_mode="groups")

    root = tmp_path / "celeba"
    create_mock_celeba(str(root), n_per_split=40)
    convert_celeba(data_dir=str(root), image_size=32, workers=2)
    loader, _, _ = create_celeba_federated(
        num_clients=4, image_size=32, batch_size=4, data_dir=str(root), input_mode="images", skew_mode="groups"
    )
    # Each client holds one group, so one label (Blond_Hair = g // 2); the cohort order within a round is shuffled.
    y = next(iter(loader))["y"]
    assert all(len(set(row.tolist())) == 1 for row in y)
    assert sorted(y[:, 0].tolist()) == [0, 0, 1, 1]


def test_spawrious_test_holdout(tmp_path):
    from fedig.data.spawrious import create_spawrious_federated
    from scripts.convert_spawrious_to_arrayrecord import convert_spawrious
    from scripts.download_datasets import create_mock_spawrious

    root = tmp_path / "spawrious"
    create_mock_spawrious(str(root), n_per_folder=10)
    convert_spawrious(data_dir=str(root), image_size=32, workers=2)
    kw = dict(image_size=32, batch_size=2, data_dir=str(root), input_mode="images", total=5)
    _, val_td, test_full = create_spawrious_federated("o2o_easy", "official", 2, **kw)
    _, val_th, test_th = create_spawrious_federated("o2o_easy", "official", 2, val_source="test_holdout", **kw)
    _, val_th2, _ = create_spawrious_federated("o2o_easy", "official", 2, val_source="test_holdout", seed=7, **kw)

    n_test = len(test_full.y)
    assert len(val_th.y) == round(0.05 * n_test) and len(val_th.y) + len(test_th.y) == n_test
    assert val_th.groups is None and test_th.groups is not None  # holdout selection uses accuracy
    np.testing.assert_array_equal(val_th.x, val_th2.x)  # fixed across training seeds
    held = {v.tobytes() for v in val_th.x}
    assert not any(t.tobytes() in held for t in test_th.x)  # disjoint from the reported test set
    assert val_td.groups is not None and len(val_td.y) != len(val_th.y)


def test_images_mode_defaults_and_names():
    from fedig.config import ExperimentConfig
    from sweeps.common import config_variant

    celeba = ExperimentConfig(dataset="celeba", input_mode="images")
    assert (celeba.model, celeba.batch_size, celeba.eval_batch_size) == ("resnet50", 8, 128)  # 15 clients x 8
    spaw = ExperimentConfig(dataset="spawrious", input_mode="images", val_source="test_holdout")
    assert (spaw.model, spaw.batch_size) == ("resnet50", 64)  # 2 clients x 64
    assert ExperimentConfig(dataset="celeba").batch_size == 64  # embeddings mode unchanged
    with pytest.raises(ValueError):
        ExperimentConfig(dataset="celeba", val_source="test_holdout")

    assert config_variant(celeba) == "images_resnet50-sel50-cos"
    assert config_variant(spaw) == "images_resnet50-testhold5-sel50-cos"
    loss = ExperimentConfig(dataset="celeba", input_mode="images", model_selection_metric="val_loss")
    assert config_variant(loss) == "images_resnet50-val_loss-sel50-cos"
    # Existing (constant learning rate) studies keep their names
    assert config_variant(ExperimentConfig(dataset="celeba", lr_schedule="constant")) == "embeddings-sel50"


def test_noisy_labels_are_fixed_per_record():
    from fedig.data.spurious import noisy_labels

    y = np.random.default_rng(0).integers(0, 4, 20000).astype(np.int32)
    records = np.arange(0, 20000, 2)
    noisy = noisy_labels(y, records, 0.25, 4, seed=0)
    changed = noisy != y
    assert not changed[1::2].any()  # only the given records change
    assert abs(changed[records].mean() - 0.25) < 0.02 and set(np.unique(noisy)) == set(range(4))
    np.testing.assert_array_equal(noisy, noisy_labels(y, records, 0.25, 4, seed=0))
    subset = noisy_labels(y, records[:100], 0.25, 4, seed=0)  # a record's flip does not depend on the subset
    np.testing.assert_array_equal(subset[records[:100]], noisy[records[:100]])
    assert not (noisy_labels(y, records, 0.25, 4, seed=1) == noisy).all()


def test_spawrious_label_noise(tmp_path):
    from fedig.config import ExperimentConfig
    from fedig.data.arrayrecord import load_arrayrecord_split
    from fedig.data.spawrious import create_spawrious_federated
    from scripts.convert_spawrious_to_arrayrecord import convert_spawrious
    from scripts.download_datasets import create_mock_spawrious
    from sweeps.common import config_variant

    root = tmp_path / "spawrious"
    create_mock_spawrious(str(root), n_per_folder=10)
    convert_spawrious(data_dir=str(root), image_size=32, workers=2)
    kw = dict(image_size=32, batch_size=8, data_dir=str(root), input_mode="images", total=5)
    _, val, test = create_spawrious_federated("o2o_easy", "official", 2, **kw)
    loader, val_n, test_n = create_spawrious_federated("o2o_easy", "official", 2, label_noise=0.9, **kw)
    _, val_h, test_h = create_spawrious_federated(
        "o2o_easy", "official", 2, label_noise=0.9, val_source="test_holdout", **kw
    )
    np.testing.assert_array_equal(test_n.y, test.y)  # test stays clean
    _, val_hc, _ = create_spawrious_federated("o2o_easy", "official", 2, val_source="test_holdout", **kw)
    np.testing.assert_array_equal(val_h.y, val_hc.y)  # and so does the test holdout
    assert (val_n.y != val.y).mean() > 0.6  # the training-environment validation is noisy

    every = load_arrayrecord_split(str(root / "spawrious_train.arrayrecord"), (32, 32, 3))
    clean = {x.tobytes(): y for x, y in zip(every.x, every.y, strict=True)}
    batch = next(iter(loader))
    true = np.array([clean[x.tobytes()] for x in batch["x"].reshape(-1, 32, 32, 3)])
    assert (batch["y"].reshape(-1) != true).mean() > 0.6  # training rounds carry the noisy labels

    cfg = ExperimentConfig(
        dataset="spawrious", input_mode="images", label_noise=0.25, model_selection_metric="val_loss"
    )
    assert config_variant(cfg) == "images_resnet50-noise25-val_loss-sel50-cos"
    with pytest.raises(ValueError):
        ExperimentConfig(dataset="celeba", label_noise=0.25)
