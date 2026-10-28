"""Normalize the five Covid-CXR sources (Salaudeen et al., TMLR 2025) into DomainBed domain folders.

Writes ``<out>/<domain>/<negative|positive>/<n>.png`` (8-bit grayscale, longest side <= --max-side), which
``fedig.data.covid_cxr`` and ``scripts/convert_covid_cxr_to_arrayrecord.py`` read like PACS / VLCS. Positive means
COVID-19; every other finding (normal, other pneumonia, ...) is negative. Downloads are manual:

  --cov-caldas       Cov-Caldas, figshare 10.6084/m9.figshare.c.5833484 (Hospital Universitario de Caldas)
  --covid-chestxray  github.com/ieee8023/covid-chestxray-dataset (folder with metadata.csv): frontal X-rays only
  --covid-gr         COVIDGR-1.0, github.com/ari-dasci/OD-covidgr releases (N / P folders)
  --covid-qu-ex      kaggle.com/datasets/anasmohammedtahir/covidqu ("Lung Segmentation Data" Train + Test images;
                     kagglehub downloads it without credentials)
  --polcovid         POLCOVID, synapse.org syn50877085 (registration required); original images, not lung crops

Each argument is a directory, read by the source's adapter, or a CSV manifest with ``path,label`` columns (label 1 =
COVID-19; relative paths are resolved against the manifest's folder), for layouts the adapter does not cover.
The folder adapters label an image by the nearest enclosing folder whose name is a known class name.
A source without an argument is taken from ``<raw-dir>/<domain>`` (or ``<raw-dir>/<domain>.csv``) when it exists.

Examples:
  # extract each download into data/covid_cxr_raw/<domain> (cov_caldas, covid_chestxray, covid_gr, ...), then
  uv run python scripts/prepare_covid_cxr.py
  # or point at the downloads directly
  uv run python scripts/prepare_covid_cxr.py --covid-chestxray ~/dl/covid-chestxray-dataset \\
      --covid-gr ~/dl/COVIDGR_1.0 --covid-qu-ex ~/dl/covidqu --out data/covid_cxr
"""

import argparse
import csv
import os
import sys
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fedig.data.covid_cxr import COVID_CXR_CLASSES, COVID_CXR_DOMAINS, COVID_CXR_PAPER_SIZES  # noqa: E402

IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".dcm", ".tif", ".tiff", ".bmp")
Record = tuple[Path, int]


def manifest_records(path: Path) -> list[Record]:
    """``path,label`` rows of a CSV manifest; relative paths are taken from the manifest's folder."""
    with open(path, newline="") as f:
        return [(path.parent / row["path"], int(row["label"])) for row in csv.DictReader(f)]


def folder_records(
    root: Path,
    positive: Iterable[str],
    negative: Iterable[str],
    skip: Iterable[str] = (),
    require: str | None = None,
) -> list[Record]:
    """Images under ``root`` labelled by their nearest enclosing class folder (names compared lowercased).

    Files under a folder named in ``skip`` (e.g. segmentation masks), or without ``require`` among their folders,
    are ignored; so are files with no class folder above them.
    """
    pos, neg, skip = {n.lower() for n in positive}, {n.lower() for n in negative}, {n.lower() for n in skip}
    records = []
    for p in sorted(root.rglob("*")):
        if p.suffix.lower() not in IMAGE_EXTS or not p.is_file():
            continue
        parts = [s.lower() for s in p.relative_to(root).parts[:-1]]
        if skip & set(parts) or (require is not None and require.lower() not in parts):
            continue
        label = next((int(s in pos) for s in reversed(parts) if s in pos or s in neg), None)
        if label is not None:
            records.append((p, label))
    return records


def caldas_records(root: Path) -> list[Record]:
    """Cov-Caldas MIDS release: the radiograph PNGs of ``POSITIVE - MIDS`` / ``NEGATIVE - MIDS``.

    Both figshare archives hold the same ``MIDS/sub-*/ses-*/mod-rx/*.png`` tree, so each must be extracted into a
    folder named after the archive (``scripts/download_datasets.py`` does); ROI derivatives are skipped, and so are
    lateral views (``vp-ll`` / ``vp-lateral``), as for ``covid_chestxray`` (3,767 frontal images; the paper has 3,935
    from an unpublished file list).
    """
    records = []
    for top in sorted(p for p in root.iterdir() if p.is_dir()):
        name = top.name.lower().replace("_", " ")
        label = {"positive": 1, "negative": 0}.get(name.split(" ")[0])
        if label is None or "mids" not in name:
            continue
        records += [
            (p, label)
            for p in sorted(top.rglob("*.png"))
            if "derivatives" not in p.parts and "_vp-ll_" not in p.name and "_vp-lateral_" not in p.name
        ]
    return records


def cohen_records(root: Path) -> list[Record]:
    """covid-chestxray-dataset: frontal X-rays (every view but lateral), positive iff the finding has COVID-19.

    This keeps 782 images, the size of the paper's ``covid_chestxray`` environment (625 train + 157 test).
    ``root`` is the repository (a git clone, or a GitHub archive holding it in a subfolder).
    """
    root = min(root.rglob("metadata.csv"), key=lambda p: len(p.parts)).parent
    with open(root / "metadata.csv", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["modality"] == "X-ray" and r["view"] != "L"]
    return [(root / r["folder"] / r["filename"], int("COVID-19" in r["finding"])) for r in rows]


ADAPTERS: dict[str, Callable[[Path], list[Record]]] = {
    "cov_caldas": lambda r: caldas_records(r),
    "covid_chestxray": cohen_records,
    "covid_gr": lambda r: folder_records(r, ("p",), ("n",)),
    "covid_qu_ex": lambda r: folder_records(
        r,
        ("covid-19",),
        ("non-covid", "normal"),
        # Salaudeen et al. use the official Train + Test splits (21,715 + 6,788) and leave out Val (5,417)
        skip=("lung masks", "infection masks", "val"),
        require="lung segmentation data",  # the infection set repeats a subset of its COVID-19 images
    ),
    "polcovid": lambda r: folder_records(
        r, ("covid", "covid-19", "covid19"), ("pneumonia", "normal"), skip=("masks", "lung masks", "preprocessed")
    ),
}


def to_uint8(pixels: np.ndarray, invert: bool = False, clip_percentile: float = 0.0) -> np.ndarray:
    """Scale a 2D image of any integer / float depth to uint8 (16-bit DICOMs and TIFFs included).

    Values are mapped linearly from the ``clip_percentile`` to the ``100 - clip_percentile`` percentile (min-max by
    default), so a few extreme pixels (burned-in labels, collimator edges) do not wash out the lungs.
    """
    x = pixels.astype(np.float64)
    lo, hi = (float(v) for v in np.percentile(x, [clip_percentile, 100.0 - clip_percentile]))
    x = np.clip(x, lo, hi)
    x = (x - lo) / (hi - lo) if hi > lo else np.zeros_like(x)
    if invert:  # DICOM MONOCHROME1: low values are white
        x = 1.0 - x
    return np.round(255.0 * x).astype(np.uint8)


def load_grayscale(path: Path) -> np.ndarray:
    """Decode a chest X-ray to a 2D uint8 array."""
    if path.suffix.lower() == ".dcm":
        import pydicom  # optional: uv sync --extra prep
        from pydicom.pixels import apply_modality_lut

        ds = pydicom.dcmread(path)
        x = apply_modality_lut(ds.pixel_array, ds).astype(np.float64)
        if x.ndim == 3:  # a few sources store RGB DICOMs
            x = x.mean(axis=-1)
        # Stored display windows are inconsistent across hospitals; percentile clipping gives uniform contrast.
        invert = getattr(ds, "PhotometricInterpretation", "") == "MONOCHROME1"
        return to_uint8(x, invert=invert, clip_percentile=0.5)
    with Image.open(path) as img:
        if img.mode in ("I", "I;16", "I;16B", "F"):
            # 16-bit PNG / TIFF, as for DICOMs. Cov-Caldas sidecars may say MONOCHROME1, but its PNG export already
            # applied the polarity, so no inversion here.
            return to_uint8(np.asarray(img), clip_percentile=0.5)
        return np.asarray(img.convert("L"), dtype=np.uint8)


def write_png(src: Path, dst: Path, max_side: int) -> bool:
    try:
        img = Image.fromarray(load_grayscale(src))
    except Exception as e:  # unreadable or truncated files are reported and skipped
        print(f"  [skip] {src}: {e}")
        return False
    if max(img.size) > max_side:
        img.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    img.save(dst)
    return True


def prepare_domain(domain: str, records: list[Record], out: Path, max_side: int, workers: int) -> dict[str, int]:
    """Write one domain's images; returns the per-class counts written."""
    for c in COVID_CXR_CLASSES:
        (out / domain / c).mkdir(parents=True, exist_ok=True)
    dsts = [out / domain / COVID_CXR_CLASSES[label] / f"{i:06d}.png" for i, (_, label) in enumerate(records)]
    with ThreadPoolExecutor(workers) as ex:
        ok = list(ex.map(lambda a: write_png(a[0][0], a[1], max_side), zip(records, dsts)))
    return {c: sum(o for o, (_, label) in zip(ok, records) if COVID_CXR_CLASSES[label] == c) for c in COVID_CXR_CLASSES}


def source_records(domain: str, src: str) -> list[Record]:
    p = Path(src).expanduser()
    return manifest_records(p) if p.suffix.lower() == ".csv" else ADAPTERS[domain](p)


def prepare_covid_cxr(
    raw_dir: str | Path = "data/covid_cxr_raw",
    out: str | Path = "data/covid_cxr",
    sources: dict[str, str | None] | None = None,
    max_side: int = 256,
    workers: int = min(16, os.cpu_count() or 1),
) -> dict[str, int]:
    """Prepare every available source; ``sources`` overrides ``<raw_dir>/<domain>`` per domain.

    Domains already prepared in ``out`` are kept. Returns the number of images per prepared domain.
    """
    out, raw = Path(out).expanduser(), Path(raw_dir).expanduser()
    sources = dict(sources or {})
    for d in COVID_CXR_DOMAINS:
        if not sources.get(d):
            found = next((p for p in (raw / d, raw / f"{d}.csv") if p.exists()), None)
            sources[d] = str(found) if found else None
    given = [d for d in COVID_CXR_DOMAINS if sources[d]]
    missing = [d for d in COVID_CXR_DOMAINS if d not in given]
    if missing:
        print(f"  Sources not found, skipped: {missing} (expected in {raw}/<domain> or as --<domain> paths)")
    totals = {}
    for d in given:
        if (out / d).exists() and any((out / d).rglob("*.png")):
            print(f"  [{d}] {out / d} already has images; delete it to prepare again.")
            continue
        counts = prepare_domain(d, source_records(d, sources[d]), out, max_side, workers)
        totals[d] = sum(counts.values())
        print(f"  [{d}] {totals[d]} images {counts} (Salaudeen et al.: {COVID_CXR_PAPER_SIZES[d]})")
        if totals[d] == 0:
            print(f"  [{d}] WARNING: no labelled images found; check the layout or pass a path,label manifest.")
    return totals


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for d in COVID_CXR_DOMAINS:
        parser.add_argument(f"--{d.replace('_', '-')}", dest=d, default=None, help=f"{d}: directory or CSV manifest")
    parser.add_argument(
        "--raw-dir", default="data/covid_cxr_raw", help="Holds <domain>/ or <domain>.csv for sources not passed"
    )
    parser.add_argument("--out", default="data/covid_cxr", help="Output root (default: data/covid_cxr)")
    parser.add_argument("--max-side", type=int, default=256, help="Longest side of the saved PNGs (default: 256)")
    parser.add_argument("--workers", type=int, default=min(16, os.cpu_count() or 1))
    args = parser.parse_args()

    raw = Path(args.raw_dir).expanduser()
    sources = {d: getattr(args, d) for d in COVID_CXR_DOMAINS}
    if not any(sources.values()) and not any(
        p.exists() for d in COVID_CXR_DOMAINS for p in (raw / d, raw / f"{d}.csv")
    ):
        parser.error(
            f"no source found: extract the downloads into {raw}/<domain> ({', '.join(COVID_CXR_DOMAINS)}), pass "
            "--<domain> paths, or run scripts/download_datasets.py --dataset covid_cxr"
        )
    prepare_covid_cxr(raw, args.out, sources, args.max_side, args.workers)


if __name__ == "__main__":
    main()
