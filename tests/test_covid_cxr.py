"""Covid-CXR: source adapters of scripts/prepare_covid_cxr.py and the DomainBed pipeline on prepared folders."""

import csv

import numpy as np
from PIL import Image

from fedig.config import DOMAINBED_DATASETS, ExperimentConfig
from fedig.data import DOMAINBED_SPECS, get_federated_data
from fedig.data.covid_cxr import COVID_CXR_DOMAINS, COVID_CXR_SPEC
from fedig.data.domainbed import convert_domainbed_to_arrayrecord, list_domain_files, read_domain_records
from scripts.prepare_covid_cxr import (
    cohen_records,
    folder_records,
    manifest_records,
    prepare_domain,
    source_records,
    to_uint8,
)


def _img(path, value=128, size=(40, 30), mode="L"):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new(mode, size, value).save(path)


def test_cohen_keeps_frontal_xrays(tmp_path):
    rows = [
        ("Pneumonia/Viral/COVID-19", "PA", "X-ray", "a.png"),
        ("Pneumonia/Bacterial/Streptococcus", "AP Supine", "X-ray", "b.png"),
        ("Pneumonia/Viral/COVID-19", "L", "X-ray", "c.png"),  # lateral: dropped
        ("Pneumonia/Viral/COVID-19", "Axial", "CT", "d.png"),  # CT: dropped
        ("No Finding", "AP Erect", "X-ray", "e.png"),
    ]
    with open(tmp_path / "metadata.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["finding", "view", "modality", "folder", "filename"])
        w.writerows((fi, v, m, "images", fn) for fi, v, m, fn in rows)
    recs = cohen_records(tmp_path)
    assert [(p.name, y) for p, y in recs] == [("a.png", 1), ("b.png", 0), ("e.png", 0)]


def test_folder_adapters(tmp_path):
    qu = tmp_path / "covidqu"
    for split in ("Train", "Test"):
        for cls in ("COVID-19", "Non-COVID", "Normal"):
            _img(qu / "Lung Segmentation Data" / split / cls / "images" / f"{cls}_{split}.png")
            _img(qu / "Lung Segmentation Data" / split / cls / "lung masks" / f"{cls}_{split}.png")
        _img(qu / "Infection Segmentation Data" / split / "COVID-19" / "images" / "dup.png")
    _img(qu / "Lung Segmentation Data" / "Val" / "Normal" / "images" / "val.png")  # not used by the paper
    recs = source_records("covid_qu_ex", str(qu))
    assert len(recs) == 6 and all("lung masks" not in str(p) and "Infection" not in str(p) for p, _ in recs)
    assert sorted(y for _, y in recs) == [0, 0, 0, 0, 1, 1]

    gr = tmp_path / "COVIDGR_1.0"
    _img(gr / "P" / "p1.jpg")
    _img(gr / "N" / "n1.jpg")
    _img(gr / "readme_figs" / "x.jpg")  # no class folder: ignored
    assert sorted((p.name, y) for p, y in source_records("covid_gr", str(gr))) == [("n1.jpg", 0), ("p1.jpg", 1)]

    # Cov-Caldas: the label is the archive folder; ROI derivatives are skipped.
    cal = tmp_path / "cov_caldas"
    for arch, n in (("POSITIVE - MIDS", 2), ("NEGATIVE_-_MIDS", 1)):
        for i in range(n):
            _img(cal / arch / "MIDS" / f"sub-S{i}" / "ses-E1" / "mod-rx" / f"sub-S{i}_vp-ap_cr.png")
        _img(cal / arch / "MIDS" / "derivatives" / "roi" / "x.png")
        _img(cal / arch / "MIDS" / "sub-L" / "ses-E1" / "mod-rx" / "sub-L_run-1_bp-chest_vp-ll_cr.png")  # lateral
    _img(cal / "POSITIVE - Tables" / "t.png")  # only the MIDS archives are read
    recs = source_records("cov_caldas", str(cal))
    assert sorted(y for _, y in recs) == [0, 1, 1] and not any("derivatives" in str(p) for p, _ in recs)

    # Nearest class folder wins; masks are skipped.
    pol = tmp_path / "polcovid"
    _img(pol / "normal" / "covid_like_name" / "a.png")
    _img(pol / "covid" / "b.png")
    _img(pol / "covid" / "masks" / "b.png")
    recs = folder_records(pol, ("covid",), ("normal",), skip=("masks",))
    assert sorted((p.name, y) for p, y in recs) == [("a.png", 0), ("b.png", 1)]


def test_manifest_and_bit_depth(tmp_path):
    _img(tmp_path / "x" / "a.png")
    with open(tmp_path / "labels.csv", "w") as f:
        f.write("path,label\nx/a.png,1\n")
    assert source_records("cov_caldas", str(tmp_path / "labels.csv")) == manifest_records(tmp_path / "labels.csv")
    assert manifest_records(tmp_path / "labels.csv") == [(tmp_path / "x" / "a.png", 1)]

    px = np.array([[0, 1000], [2000, 4095]], np.uint16)
    np.testing.assert_array_equal(to_uint8(px), [[0, 62], [125, 255]])
    np.testing.assert_array_equal(to_uint8(px, invert=True), [[255, 193], [130, 0]])
    assert to_uint8(np.full((2, 2), 7)).max() == 0  # constant image does not divide by zero


def _prepared(tmp_path, n=6):
    """Prepared folders with n images per class and domain; each domain gets its own gray level."""
    src = tmp_path / "src"
    for d_i, d in enumerate(COVID_CXR_DOMAINS):
        recs = []
        for i in range(2 * n):
            p = src / d / f"{i}.png"
            _img(p, value=20 * d_i + i, size=(300, 200))
            recs.append((p, i % 2))
        counts = prepare_domain(d, recs, tmp_path / "covid_cxr", max_side=64, workers=2)
        assert counts == {"negative": n, "positive": n}
    return tmp_path / "covid_cxr"


def test_prepared_folders_follow_domainbed_protocol(tmp_path):
    root = _prepared(tmp_path)
    files = list_domain_files(COVID_CXR_SPEC, str(root / "polcovid"))
    assert len(files) == 12 and sorted({y for _, y in files}) == [0, 1]
    with Image.open(files[0][0]) as im:
        assert im.mode == "L" and max(im.size) == 64  # downscaled, aspect kept

    assert set(DOMAINBED_SPECS) == set(DOMAINBED_DATASETS)
    cfg = ExperimentConfig(dataset="covid_cxr", data_dir=str(root), image_shape=(32, 32, 3), batch_size=4)
    assert (cfg.num_clients, cfg.test_domain, cfg.model, cfg.augmentation) == (
        4,
        "covid_chestxray",
        "resnet18",
        "domainbed",
    )
    loader, val, test = get_federated_data(cfg)
    assert loader.num_clients == 4
    assert next(iter(loader))["x"].shape == (4, 4, 32, 32, 3)
    assert len(test.x) == 12 and len(val.x) == 4 * round(0.2 * 12)
    held_out_gray = 20 * COVID_CXR_DOMAINS.index("covid_chestxray")
    assert set(np.unique(test.x[..., 0])) <= set(range(held_out_gray, held_out_gray + 12))


def test_arrayrecord_bundle_matches_in_memory_split(tmp_path):
    root = _prepared(tmp_path)
    records = read_domain_records(COVID_CXR_SPEC, str(root))
    out = tmp_path / "bundle"
    convert_domainbed_to_arrayrecord(COVID_CXR_SPEC, records, str(out), "COVID_QU_EX", image_size=32)
    assert (out / "covid_cxr_covid_qu_ex_partition.npz").exists()

    kw = dict(dataset="covid_cxr", test_domain="covid_qu_ex", image_shape=(32, 32, 3), batch_size=4)
    _, val_b, test_b = get_federated_data(ExperimentConfig(data_dir=str(out), **kw))
    _, val_m, test_m = get_federated_data(ExperimentConfig(data_dir=str(root), **kw))
    np.testing.assert_array_equal(np.asarray(test_b.y), np.asarray(test_m.y))
    np.testing.assert_array_equal(np.asarray(val_b.y), np.asarray(val_m.y))


def test_embeddings_mode_matches_bundle_split(tmp_path):
    from scripts.extract_embeddings import extract_domainbed, make_feature_fn
    from sweeps.common import config_variant

    root = _prepared(tmp_path)
    out = tmp_path / "bundle"
    convert_domainbed_to_arrayrecord(
        COVID_CXR_SPEC, read_domain_records(COVID_CXR_SPEC, str(root)), str(out), "polcovid", 32
    )
    [(path, arrays)] = extract_domainbed("covid_cxr", ["POLCOVID"], str(out), 8, make_feature_fn(False, "resnet18"))
    assert path == str(out / "covid_cxr_polcovid_resnet18.npz") and arrays["train_x"].shape[1] == 512
    np.savez(path, **arrays)

    kw = dict(dataset="covid_cxr", test_domain="polcovid", data_dir=str(out), image_shape=(32, 32, 3), batch_size=4)
    emb = ExperimentConfig(input_mode="embeddings", **kw)
    loader, val, test = get_federated_data(emb)
    _, val_img, test_img = get_federated_data(ExperimentConfig(**kw))
    assert loader.num_clients == 4 and next(iter(loader))["x"].shape == (4, 4, 512)
    np.testing.assert_array_equal(np.asarray(val.y), np.asarray(val_img.y))
    np.testing.assert_array_equal(np.asarray(test.y), np.asarray(test_img.y))
    assert (config_variant(emb), config_variant(ExperimentConfig(**kw))) == ("embeddings-cos", "cos")
