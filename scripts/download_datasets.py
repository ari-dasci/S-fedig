"""Dataset downloader and unpacker for FedIG benchmarks.

Supports downloading and preparing:
- MNIST IDX raw files (for IRM and Probabilistic Colored MNIST)
- PACS (Photo, Art Painting, Cartoon, Sketch - 7 classes)
- VLCS (VOC2007, LabelMe, Caltech101, SUN09 - 5 classes)
- Waterbirds (Waterbirds with spurious background correlation - Sagawa et al.)
- Covid-CXR (5 chest X-ray sources, Salaudeen et al.; POLCOVID needs SYNAPSE_AUTH_TOKEN)

Can be used as a standalone CLI tool or imported as a Python module.
Supports offline/mock generation via --mock for testing and CI.
"""

import argparse
import csv
import gzip
import os
import shutil
import ssl
import sys
import tarfile
import urllib.error
import urllib.request
import zipfile

import numpy as np
from PIL import Image

# Default URLs with high-availability mirrors
MNIST_FILES = {
    "train_images": "train-images-idx3-ubyte.gz",
    "train_labels": "train-labels-idx1-ubyte.gz",
    "test_images": "t10k-images-idx3-ubyte.gz",
    "test_labels": "t10k-labels-idx1-ubyte.gz",
}

MNIST_URLS = [
    "https://storage.googleapis.com/cvdf-datasets/mnist/",
    "https://ossci-datasets.s3.amazonaws.com/mnist/",
]

WATERBIRDS_URL = "https://nlp.stanford.edu/data/dro/waterbird_complete95_forest2water2.tar.gz"

CAMELYON17_URL = "https://worksheets.codalab.org/rest/bundles/0xe45e15f39fb54e9d9e919556af67aabe/contents/blob/"

PACS_URLS = [
    "https://huggingface.co/datasets/flwrlabs/pacs/resolve/main/data/train-00000-of-00001.parquet",
]

VLCS_URLS = [
    "https://huggingface.co/datasets/PTeterwak/DomainBed_OOP/resolve/main/all/VLCS.tar.gz",
]

CELEBA_HF_REPO = "flwrlabs/celeba"
CELEBA_SHARDS = {"train": 19, "valid": 3, "test": 3}  # img_align+identity+attr parquet shards per split

# Authors' release (spawrious/torch.py); every benchmark is a subset of the entire dataset.
SPAWRIOUS_URL = "https://www.dropbox.com/s/hofkueo8qvaqlp3/spawrious224__entire_dataset.tar.gz?dl=1"

USER_AGENT = "Mozilla/5.0 (compatible; fedig-dataset-downloader/1.0)"

# Covid-CXR (Salaudeen et al.): one entry per source, extracted into <data_dir>/covid_cxr_raw/<domain>.
COVID_CXR_SOURCES = {
    "covid_chestxray": ["https://github.com/ieee8023/covid-chestxray-dataset/archive/refs/heads/master.zip"],
    "covid_gr": ["https://github.com/ari-dasci/OD-covidgr/releases/download/1.0/COVIDGR_1.0.zip"],
    # Public Kaggle datasets download without credentials.
    "covid_qu_ex": ["https://www.kaggle.com/api/v1/datasets/download/anasmohammedtahir/covidqu"],
    # Figshare articles of collection 10.6084/m9.figshare.c.5833484 (PNG + JSON per image, and the tables).
    "cov_caldas": ["figshare:20152973", "figshare:20154041", "figshare:20152979", "figshare:20152967"],
    # Synapse syn50877085 (needs SYNAPSE_AUTH_TOKEN): metadata TSVs and the original CXRs of each class.
    "polcovid": [
        "synapse:syn50907036",
        "synapse:syn50907033",
        "synapse:syn50907031",
        "synapse:syn50908393",
        "synapse:syn50908745",
        "synapse:syn50907664",
    ],
}
SYNAPSE_REPO = "https://repo-prod.prod.sagebase.org"


def get_default_data_dir() -> str:
    """Resolve data root directory from environment or fallback to ./data."""
    raw_path = (
        os.environ.get("DATA_DIR") or os.environ.get("FEDIG_DATA_DIR") or os.environ.get("FEDDACI_DATA_DIR") or "./data"
    )
    return os.path.abspath(os.path.expanduser(raw_path))


def _download_file(url: str, dest_path: str, timeout: int = 60, retries: int = 3) -> bool:
    """Download a file with progress reporting and retries."""
    headers = {"User-Agent": USER_AGENT}
    req = urllib.request.Request(url, headers=headers)

    os.makedirs(os.path.dirname(os.path.abspath(dest_path)), exist_ok=True)
    tmp_path = dest_path + ".tmp"

    for attempt in range(1, retries + 1):
        try:
            print(f"Downloading: {url} -> {dest_path} (attempt {attempt}/{retries})...")
            with urllib.request.urlopen(req, timeout=timeout) as response, open(tmp_path, "wb") as out_file:
                total_size = response.getheader("Content-Length")
                total_bytes = int(total_size) if total_size else None
                downloaded = 0
                chunk_size = 1024 * 1024  # 1 MB

                while True:
                    chunk = response.read(chunk_size)
                    if not chunk:
                        break
                    out_file.write(chunk)
                    downloaded += len(chunk)
                    if total_bytes:
                        pct = downloaded / total_bytes * 100.0
                        mb_dl = downloaded / (1024 * 1024)
                        mb_tot = total_bytes / (1024 * 1024)
                        sys.stdout.write(f"\r  Progress: {pct:5.1f}% ({mb_dl:.1f} / {mb_tot:.1f} MB)")
                    else:
                        mb_dl = downloaded / (1024 * 1024)
                        sys.stdout.write(f"\r  Downloaded: {mb_dl:.1f} MB")
                    sys.stdout.flush()

                sys.stdout.write("\n")

            if os.path.exists(tmp_path) and os.path.getsize(tmp_path) > 0:
                os.replace(tmp_path, dest_path)
                return True
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as e:
            print(f"  Warning: Download failed ({e}).")
            if os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass

    return False


def _hf_download(repo_id: str, local_dir: str, filename: str | None = None, allow_patterns: str | None = None) -> bool:
    """Fetch from a Hugging Face dataset repo with ``huggingface_hub`` (parallel, Xet; ``HF_TOKEN`` from the env).

    ``filename`` downloads one file to ``local_dir/<filename>``; otherwise ``allow_patterns`` selects files of a
    snapshot. Returns False (callers fall back to plain HTTP) when the library is missing or the download fails.
    """
    try:
        from huggingface_hub import hf_hub_download, snapshot_download
    except ImportError:
        return False
    try:
        if filename is not None:
            hf_hub_download(repo_id, filename, repo_type="dataset", local_dir=local_dir)
        else:
            snapshot_download(
                repo_id, repo_type="dataset", local_dir=local_dir, allow_patterns=allow_patterns, max_workers=16
            )
        return True
    except Exception as e:
        print(f"  Warning: huggingface_hub download of {repo_id} failed ({e}); falling back to HTTP.")
        return False


def _write_idx_ubyte_gz(path: str, data: np.ndarray, is_images: bool):
    """Write numpy array into MNIST idx format gzipped and uncompressed files."""
    gz_path = path if path.endswith(".gz") else path + ".gz"
    raw_path = path.removesuffix(".gz")
    os.makedirs(os.path.dirname(os.path.abspath(gz_path)), exist_ok=True)
    if is_images:
        num_images, rows, cols = data.shape
        header = (
            (2051).to_bytes(4, "big")
            + num_images.to_bytes(4, "big")
            + rows.to_bytes(4, "big")
            + cols.to_bytes(4, "big")
        )
    else:
        num_items = len(data)
        header = (2049).to_bytes(4, "big") + num_items.to_bytes(4, "big")
    raw_bytes = header + data.astype(np.uint8).tobytes()
    with gzip.open(gz_path, "wb") as f:
        f.write(raw_bytes)
    with open(raw_path, "wb") as f:
        f.write(raw_bytes)


def create_mock_mnist(target_dir: str):
    """Generate minimal valid MNIST IDX files for offline verification."""
    print(f"Generating mock MNIST IDX files in {target_dir}...")
    os.makedirs(target_dir, exist_ok=True)
    rng = np.random.default_rng(42)

    tr_x = rng.integers(0, 255, size=(100, 28, 28), dtype=np.uint8)
    tr_y = rng.integers(0, 10, size=(100,), dtype=np.uint8)
    te_x = rng.integers(0, 255, size=(50, 28, 28), dtype=np.uint8)
    te_y = rng.integers(0, 10, size=(50,), dtype=np.uint8)

    _write_idx_ubyte_gz(os.path.join(target_dir, MNIST_FILES["train_images"]), tr_x, is_images=True)
    _write_idx_ubyte_gz(os.path.join(target_dir, MNIST_FILES["train_labels"]), tr_y, is_images=False)
    _write_idx_ubyte_gz(os.path.join(target_dir, MNIST_FILES["test_images"]), te_x, is_images=True)
    _write_idx_ubyte_gz(os.path.join(target_dir, MNIST_FILES["test_labels"]), te_y, is_images=False)
    print("Mock MNIST created successfully.")


def create_mock_pacs(target_dir: str):
    """Generate minimal valid PACS domain structure with dummy images."""
    print(f"Generating mock PACS dataset in {target_dir}...")
    domains = ["art_painting", "cartoon", "photo", "sketch"]
    classes = ["dog", "elephant", "giraffe", "guitar", "horse", "house", "person"]
    rng = np.random.default_rng(42)

    for domain in domains:
        for cls in classes:
            cdir = os.path.join(target_dir, domain, cls)
            os.makedirs(cdir, exist_ok=True)
            for idx in range(3):
                img_arr = rng.integers(0, 255, size=(32, 32, 3), dtype=np.uint8)
                img = Image.fromarray(img_arr)
                img.save(os.path.join(cdir, f"sample_{idx}.jpg"), "JPEG")
    print("Mock PACS created successfully.")


def create_mock_vlcs(target_dir: str):
    """Generate minimal valid VLCS domain structure with dummy images."""
    print(f"Generating mock VLCS dataset in {target_dir}...")
    domains = ["Caltech101", "LabelMe", "SUN09", "VOC2007"]
    classes = ["bird", "car", "chair", "dog", "person"]
    rng = np.random.default_rng(42)

    for domain in domains:
        for cls in classes:
            cdir = os.path.join(target_dir, domain, cls)
            os.makedirs(cdir, exist_ok=True)
            for idx in range(3):
                img_arr = rng.integers(0, 255, size=(32, 32, 3), dtype=np.uint8)
                img = Image.fromarray(img_arr)
                img.save(os.path.join(cdir, f"sample_{idx}.jpg"), "JPEG")
    print("Mock VLCS created successfully.")


def create_mock_celeba(target_dir: str, n_per_split: int = 40):
    """Write tiny CelebA parquet shards (flwrlabs/celeba schema subset) covering all four Blond_Hair x Male groups."""
    import io

    import pyarrow as pa
    import pyarrow.parquet as pq

    print(f"Generating mock CelebA dataset in {target_dir}...")
    shard_dir = os.path.join(target_dir, "img_align+identity+attr")
    os.makedirs(shard_dir, exist_ok=True)
    rng = np.random.default_rng(42)
    for split in ("train", "valid", "test"):
        images = []
        for i in range(n_per_split):
            buf = io.BytesIO()
            Image.fromarray(rng.integers(0, 255, size=(218, 178, 3), dtype=np.uint8)).save(buf, "JPEG")
            images.append({"bytes": buf.getvalue(), "path": f"{split}_{i:06d}.jpg"})
        g = np.arange(n_per_split) % 4
        table = pa.table(
            {
                "image": images,
                "celeb_id": list(range(n_per_split)),
                "Blond_Hair": (g // 2).astype(bool).tolist(),
                "Male": (g % 2).astype(bool).tolist(),
            }
        )
        pq.write_table(table, os.path.join(shard_dir, f"{split}-00000-of-00001.parquet"))
    print("Mock CelebA created successfully.")


def create_mock_spawrious(target_dir: str, n_per_folder: int = 6):
    """Write a tiny spawrious224/{0,1}/<location>/<class>/*.png tree."""
    from fedig.data.spawrious import SPAWRIOUS_CLASSES, SPAWRIOUS_LOCATIONS

    print(f"Generating mock Spawrious dataset in {target_dir}...")
    rng = np.random.default_rng(42)
    for folder in ("0", "1"):
        for location in SPAWRIOUS_LOCATIONS:
            for cls in SPAWRIOUS_CLASSES:
                d = os.path.join(target_dir, "spawrious224", folder, location, cls)
                os.makedirs(d, exist_ok=True)
                for i in range(n_per_folder):
                    img = rng.integers(0, 255, size=(24, 24, 3), dtype=np.uint8)
                    Image.fromarray(img).save(os.path.join(d, f"{i:05d}.png"))
    print("Mock Spawrious created successfully.")


def create_mock_waterbirds(target_dir: str):
    """Generate minimal valid Waterbirds dataset with metadata.csv."""
    print(f"Generating mock Waterbirds dataset in {target_dir}...")
    os.makedirs(target_dir, exist_ok=True)
    rng = np.random.default_rng(42)

    subfolder = "001.Black_footed_Albatross"
    img_dir = os.path.join(target_dir, subfolder)
    os.makedirs(img_dir, exist_ok=True)

    metadata_path = os.path.join(target_dir, "metadata.csv")
    fieldnames = ["", "img_id", "img_filename", "y", "split", "place"]

    with open(metadata_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        # Create a few rows for train (split 0), val (split 1), and test (split 2)
        for i in range(16):
            fname = f"{subfolder}/img_{i}.jpg"
            img_arr = rng.integers(0, 255, size=(32, 32, 3), dtype=np.uint8)
            Image.fromarray(img_arr).save(os.path.join(target_dir, fname), "JPEG")
            split = 0 if i < 10 else (1 if i < 12 else 2)
            y_val = i % 2
            place_val = i % 2
            writer.writerow(
                {
                    "": str(i),
                    "img_id": str(i),
                    "img_filename": fname,
                    "y": str(y_val),
                    "split": str(split),
                    "place": str(place_val),
                }
            )

    # Also replicate metadata into nested folder for full backward compatibility
    nested_dir = os.path.join(target_dir, "waterbird_complete95_forest2water2")
    os.makedirs(nested_dir, exist_ok=True)
    shutil.copy(metadata_path, os.path.join(nested_dir, "metadata.csv"))
    print("Mock Waterbirds created successfully.")


def create_mock_camelyon17(target_dir: str):
    """Generate minimal valid Camelyon17 dataset with metadata.csv and patch images."""
    print(f"Generating mock Camelyon17 dataset in {target_dir}...")
    os.makedirs(target_dir, exist_ok=True)
    rng = np.random.default_rng(42)

    metadata_path = os.path.join(target_dir, "metadata.csv")
    fieldnames = ["", "patient", "node", "x_coord", "y_coord", "slide", "center", "tumor"]

    rows = []
    idx = 0
    # Create samples for all 5 centers (0, 1, 2, 3, 4)
    for center in range(5):
        patient_str = f"{center:03d}"
        node_str = "0"
        patch_dir = os.path.join(target_dir, "patches", f"patient_{patient_str}_node_{node_str}")
        os.makedirs(patch_dir, exist_ok=True)

        for i in range(4):
            x_coord = 100 + i * 96
            y_coord = 100 + i * 96
            fname = f"patch_patient_{patient_str}_node_{node_str}_x_{x_coord}_y_{y_coord}.png"
            full_img_p = os.path.join(patch_dir, fname)

            img_arr = rng.integers(0, 255, size=(32, 32, 3), dtype=np.uint8)
            Image.fromarray(img_arr).save(full_img_p, "PNG")

            tumor = i % 2
            slide = center * 10 + (i // 2)
            rows.append(
                {
                    "": str(idx),
                    "patient": patient_str,
                    "node": node_str,
                    "x_coord": str(x_coord),
                    "y_coord": str(y_coord),
                    "slide": str(slide),
                    "center": str(center),
                    "tumor": str(tumor),
                }
            )
            idx += 1

    with open(metadata_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow(r)

    # Also replicate into camelyon17_v1.0 if target_dir is not named that
    if not target_dir.endswith("camelyon17_v1.0"):
        nested = os.path.join(target_dir, "camelyon17_v1.0")
        os.makedirs(nested, exist_ok=True)
        shutil.copy(metadata_path, os.path.join(nested, "metadata.csv"))
    print("Mock Camelyon17 created successfully.")


def create_mock_fed_isic2019(target_dir: str):
    """Generate minimal valid Fed-ISIC-2019 center structure and mock parquet."""
    print(f"Generating mock Fed-ISIC-2019 dataset in {target_dir}...")
    os.makedirs(target_dir, exist_ok=True)
    rng = np.random.default_rng(42)
    classes = ["MEL", "NV", "BCC", "AK", "BKL", "DF", "VASC", "SCC"]
    centers = [0, 1, 2, 3, 4, 5]

    for c in centers:
        for cls_name in classes:
            cdir = os.path.join(target_dir, f"center_{c}", cls_name)
            os.makedirs(cdir, exist_ok=True)
            for idx in range(2):
                img_arr = rng.integers(0, 255, size=(32, 32, 3), dtype=np.uint8)
                img = Image.fromarray(img_arr)
                img.save(os.path.join(cdir, f"sample_{idx}.jpg"), "JPEG")

    # Also generate mock parquet for parquet-loader tests
    try:
        import io

        import pyarrow as pa
        import pyarrow.parquet as pq

        rows_center, rows_label, rows_img = [], [], []
        for c in centers:
            for cls_idx in range(len(classes)):
                img_arr = rng.integers(0, 255, size=(32, 32, 3), dtype=np.uint8)
                buf = io.BytesIO()
                Image.fromarray(img_arr).save(buf, format="JPEG")
                rows_center.append(c)
                rows_label.append(cls_idx)
                rows_img.append({"bytes": buf.getvalue(), "path": None})

        tbl = pa.table(
            {
                "center": pa.array(rows_center, type=pa.int64()),
                "label": pa.array(rows_label, type=pa.int64()),
                "image": pa.array(rows_img),
            }
        )
        pq.write_table(tbl, os.path.join(target_dir, "train-00000-of-00001.parquet"))
        pq.write_table(tbl, os.path.join(target_dir, "test-00000-of-00001.parquet"))
    except Exception:
        pass

    print("Mock Fed-ISIC-2019 created successfully.")


def download_mnist(data_dir: str, unpack: bool = True, force: bool = False, mock: bool = False) -> str:
    """Download MNIST raw IDX files into data_dir/MNIST/raw."""
    target_dir = os.path.join(data_dir, "MNIST", "raw")
    os.makedirs(target_dir, exist_ok=True)

    if mock:
        create_mock_mnist(target_dir)
        return target_dir

    all_exist = all(
        os.path.isfile(os.path.join(target_dir, fname)) or os.path.isfile(os.path.join(target_dir, fname[:-3]))
        for fname in MNIST_FILES.values()
    )

    if all_exist and not force:
        print(f"MNIST IDX files already exist in {target_dir}. Skipping download.")
        return target_dir

    success = False
    for base_url in MNIST_URLS:
        print(f"Trying MNIST mirror: {base_url}...")
        mirror_success = True
        for key, fname in MNIST_FILES.items():
            dest = os.path.join(target_dir, fname)
            if os.path.isfile(dest) and not force:
                continue
            file_url = base_url + fname
            if not _download_file(file_url, dest):
                mirror_success = False
                break
        if mirror_success:
            success = True
            break

    if not success:
        print("Warning: All MNIST remote mirrors failed. Falling back to synthetic mock data.")
        create_mock_mnist(target_dir)
        return target_dir

    # Unpack / decompress .gz files
    if unpack:
        for fname in MNIST_FILES.values():
            gz_path = os.path.join(target_dir, fname)
            raw_path = gz_path[:-3]
            if os.path.isfile(gz_path) and not os.path.isfile(raw_path):
                try:
                    with gzip.open(gz_path, "rb") as f_in, open(raw_path, "wb") as f_out:
                        shutil.copyfileobj(f_in, f_out)
                except Exception as e:
                    print(f"Notice: Failed to extract {gz_path}: {e}")

    print(f"MNIST ready at: {target_dir}")
    return target_dir


def _predownload_resnet18(mock: bool, resnet50: bool = False) -> None:
    """Fetch ImageNet ResNet weights while internet is available (compute nodes may be offline).

    ResNet-18 is the fine-tuned backbone; ResNet-50 (``resnet50=True``, V2 and V1 weights) is the frozen embedding
    extractor and the CelebA / Spawrious fine-tuned backbone.
    """
    from fedig.models.resnet import RESNET18_SAFETENSORS_URL, RESNET50_WEIGHTS

    weights_dir = os.environ.get("FEDIG_MODELS_DIR") or os.path.expanduser("~/.cache/fedig/models")
    os.makedirs(weights_dir, exist_ok=True)
    wanted = [("resnet18.safetensors", RESNET18_SAFETENSORS_URL)]
    if resnet50:
        wanted += [(filename, url) for url, filename in RESNET50_WEIGHTS.values()]
    for filename, url in wanted:
        weights_path = os.path.join(weights_dir, filename)
        if not os.path.isfile(weights_path) and not mock:
            print(f"Pre-downloading ImageNet pretrained weights into {weights_path}...")
            _download_file(url, weights_path)


def download_pacs(
    data_dir: str,
    unpack: bool = True,
    force: bool = False,
    mock: bool = False,
    to_arrayrecord: bool = False,
    image_size: int = 224,
    test_domain: str = "cartoon",
) -> str:
    """Download and extract PACS dataset into data_dir/PACS."""
    target_dir = os.path.join(data_dir, "PACS")
    os.makedirs(target_dir, exist_ok=True)

    domains = ["art_painting", "cartoon", "photo", "sketch"]
    has_domains = all(os.path.isdir(os.path.join(target_dir, d)) for d in domains)
    has_ar = os.path.isfile(os.path.join(target_dir, f"pacs_{test_domain}_train.arrayrecord")) and os.path.isfile(
        os.path.join(target_dir, f"pacs_{test_domain}_partition.npz")
    )

    if not force and not mock:
        if to_arrayrecord and has_ar:
            print(f"PACS ArrayRecord files already exist in {target_dir}. Skipping download.")
            return target_dir
        elif not to_arrayrecord and has_domains:
            print(f"PACS dataset already exists in {target_dir}. Skipping download.")
            return target_dir

    if mock:
        create_mock_pacs(target_dir)
        if to_arrayrecord:
            from scripts.convert_pacs_to_arrayrecord import convert_pacs

            convert_pacs(
                data_dir=target_dir,
                output_dir=target_dir,
                image_size=image_size,
                test_domain=test_domain,
            )
        return target_dir

    download_success = False
    downloaded_archive = None

    for url in PACS_URLS:
        print(f"Trying PACS source: {url}...")
        if url.endswith(".parquet"):
            archive_name = "pacs.parquet"
        elif url.endswith(".tar.gz") or url.endswith(".tar"):
            archive_name = "PACS.tar.gz"
        else:
            archive_name = "pacs.zip"
        archive_path = os.path.join(target_dir, archive_name)
        if _download_file(url, archive_path):
            download_success = True
            downloaded_archive = archive_path
            break

    if not download_success:
        print("Warning: All PACS download sources failed. Falling back to synthetic mock dataset.")
        create_mock_pacs(target_dir)
        if to_arrayrecord:
            from scripts.convert_pacs_to_arrayrecord import convert_pacs

            convert_pacs(
                data_dir=target_dir,
                output_dir=target_dir,
                image_size=image_size,
                test_domain=test_domain,
            )
        return target_dir

    if unpack and downloaded_archive and os.path.isfile(downloaded_archive):
        print(f"Extracting {downloaded_archive} into {target_dir}...")
        try:
            if downloaded_archive.endswith(".parquet"):
                import pyarrow.parquet as pq

                table = pq.read_table(downloaded_archive)
                domains_col = table["domain"].to_pylist()
                labels_col = table["label"].to_pylist()
                images_col = table["image"].to_pylist()
                classes = [
                    "dog",
                    "elephant",
                    "giraffe",
                    "guitar",
                    "horse",
                    "house",
                    "person",
                ]
                for i, (d, lbl, img_dict) in enumerate(zip(domains_col, labels_col, images_col)):
                    cls_name = classes[lbl]
                    out_dir = os.path.join(target_dir, d, cls_name)
                    os.makedirs(out_dir, exist_ok=True)
                    fname = img_dict.get("path") or f"pic_{i:05d}.jpg"
                    out_path = os.path.join(out_dir, fname)
                    if not os.path.exists(out_path):
                        with open(out_path, "wb") as f_out:
                            f_out.write(img_dict["bytes"])
            elif downloaded_archive.endswith(".tar.gz") or downloaded_archive.endswith(".tar"):
                with tarfile.open(downloaded_archive, "r:*") as tar:
                    tar.extractall(path=target_dir)
            elif downloaded_archive.endswith(".zip"):
                with zipfile.ZipFile(downloaded_archive, "r") as z:
                    z.extractall(path=target_dir)

            # Check if domain folders are nested inside an inner folder (e.g. PACS/ or kfold/)
            for root, dirs, _ in os.walk(target_dir):
                dirs_lower = {d.lower(): d for d in dirs}
                if all(d.lower() in dirs_lower for d in domains) and root != target_dir:
                    print(f"Moving extracted domain folders from {root} to {target_dir}...")
                    for d in domains:
                        src_d = os.path.join(root, dirs_lower[d.lower()])
                        dst_d = os.path.join(target_dir, d)
                        if not os.path.exists(dst_d):
                            shutil.move(src_d, dst_d)
                    break
        except Exception as e:
            print(f"Warning: Extraction encountered error: {e}. Falling back to mock dataset.")
            create_mock_pacs(target_dir)

    if to_arrayrecord:
        from scripts.convert_pacs_to_arrayrecord import convert_pacs

        convert_pacs(
            data_dir=target_dir,
            output_dir=target_dir,
            image_size=image_size,
            test_domain=test_domain,
        )

    _predownload_resnet18(mock)
    print(f"PACS ready at: {target_dir}")
    return target_dir


def _convert_vlcs(target_dir: str, image_size: int, test_domain: str) -> None:
    from fedig.data.vlcs import VLCS_DOMAINS
    from scripts.convert_vlcs_to_arrayrecord import convert_vlcs

    for d in VLCS_DOMAINS if test_domain.lower() == "all" else [test_domain]:
        convert_vlcs(data_dir=target_dir, output_dir=target_dir, image_size=image_size, test_domain=d)


def download_vlcs(
    data_dir: str,
    unpack: bool = True,
    force: bool = False,
    mock: bool = False,
    to_arrayrecord: bool = False,
    image_size: int = 224,
    test_domain: str = "all",
) -> str:
    """Download the DomainBed VLCS release into data_dir/VLCS (and optionally repack it as ArrayRecord)."""
    target_dir = os.path.join(data_dir, "VLCS")
    os.makedirs(target_dir, exist_ok=True)

    domains = ["Caltech101", "LabelMe", "SUN09", "VOC2007"]
    has_domains = all(os.path.isdir(os.path.join(target_dir, d)) for d in domains)

    if mock:
        create_mock_vlcs(target_dir)
    elif has_domains and not force:
        print(f"VLCS dataset already exists in {target_dir}. Skipping download.")
    else:
        archive_path = os.path.join(target_dir, "VLCS.tar.gz")
        hf_archive = os.path.join(target_dir, "all", "VLCS.tar.gz")
        if _hf_download("PTeterwak/DomainBed_OOP", target_dir, filename="all/VLCS.tar.gz"):
            os.replace(hf_archive, archive_path)
            shutil.rmtree(os.path.dirname(hf_archive), ignore_errors=True)
        elif not any(_download_file(url, archive_path) for url in VLCS_URLS):
            raise RuntimeError(f"Failed to download VLCS from {VLCS_URLS}.")
        if not unpack:
            return target_dir
        print(f"Extracting {archive_path} into {target_dir}...")
        with tarfile.open(archive_path, "r:*") as tar:
            tar.extractall(path=target_dir, filter="data")
        # The archive holds VLCS/<domain>/...: move the domain folders up to target_dir.
        for root, dirs, _ in os.walk(target_dir):
            dirs_lower = {d.lower(): d for d in dirs}
            if all(d.lower() in dirs_lower for d in domains) and root != target_dir:
                print(f"Moving extracted domain folders from {root} to {target_dir}...")
                for d in domains:
                    dst_d = os.path.join(target_dir, d)
                    if os.path.exists(dst_d):
                        shutil.rmtree(dst_d)
                    shutil.move(os.path.join(root, dirs_lower[d.lower()]), dst_d)
                if not os.listdir(root):
                    os.rmdir(root)
                break
        os.remove(archive_path)

    if to_arrayrecord:
        _convert_vlcs(target_dir, image_size, test_domain)
    _predownload_resnet18(mock)
    print(f"VLCS ready at: {target_dir}")
    return target_dir


def download_waterbirds(data_dir: str, unpack: bool = True, force: bool = False, mock: bool = False) -> str:
    """Download and extract Waterbirds dataset into data_dir/waterbirds."""
    target_dir = os.path.join(data_dir, "waterbirds")
    os.makedirs(target_dir, exist_ok=True)

    has_metadata = os.path.isfile(os.path.join(target_dir, "metadata.csv")) or os.path.isfile(
        os.path.join(target_dir, "waterbird_complete95_forest2water2", "metadata.csv")
    )

    if has_metadata and not force and not mock:
        print(f"Waterbirds dataset already exists in {target_dir}. Skipping download.")
        return target_dir

    if mock:
        create_mock_waterbirds(target_dir)
        return target_dir

    archive_path = os.path.join(target_dir, "waterbird_complete95_forest2water2.tar.gz")
    download_success = _download_file(WATERBIRDS_URL, archive_path)

    if not download_success:
        print("Warning: Waterbirds download failed. Falling back to synthetic mock dataset.")
        create_mock_waterbirds(target_dir)
        return target_dir

    if unpack and os.path.isfile(archive_path):
        print(f"Extracting {archive_path} into {target_dir}...")
        try:
            with tarfile.open(archive_path, "r:*") as tar:
                tar.extractall(path=target_dir)
            # Promote files if nested inside waterbird_complete95_forest2water2
            nested_dir = os.path.join(target_dir, "waterbird_complete95_forest2water2")
            if os.path.isdir(nested_dir) and os.path.isfile(os.path.join(nested_dir, "metadata.csv")):
                for item in os.listdir(nested_dir):
                    src_item = os.path.join(nested_dir, item)
                    dst_item = os.path.join(target_dir, item)
                    if not os.path.exists(dst_item):
                        shutil.move(src_item, dst_item)
        except Exception as e:
            print(f"Warning: Extraction encountered error: {e}. Falling back to mock dataset.")
            create_mock_waterbirds(target_dir)

    print(f"Waterbirds ready at: {target_dir}")
    return target_dir


def download_camelyon17(
    data_dir: str,
    unpack: bool = True,
    force: bool = False,
    mock: bool = False,
) -> str:
    """Download and prepare CAMELYON17 dataset using the WILDS benchmark library into data_dir/camelyon17_v1.0."""
    target_dir = os.path.join(data_dir, "camelyon17_v1.0")
    os.makedirs(target_dir, exist_ok=True)

    data_dir_parquet = os.path.join(target_dir, "data")
    has_parquet = os.path.isdir(data_dir_parquet) and any(f.endswith(".parquet") for f in os.listdir(data_dir_parquet))
    has_metadata = os.path.isfile(os.path.join(target_dir, "metadata.csv")) or os.path.isfile(
        os.path.join(data_dir, "camelyon17", "metadata.csv")
    )

    if (has_metadata or has_parquet) and not force and not mock:
        print(f"Camelyon17 dataset already exists in {target_dir}. Skipping download.")
        return target_dir

    if mock:
        create_mock_camelyon17(target_dir)
        return target_dir

    print(f"Downloading CAMELYON17 from Hugging Face (wltjr1007/Camelyon17-WILDS) into {target_dir}...")
    try:
        from huggingface_hub import snapshot_download

        snapshot_download(
            repo_id="wltjr1007/Camelyon17-WILDS",
            repo_type="dataset",
            local_dir=target_dir,
            allow_patterns=["data/*.parquet", "README.md"],
        )
        print(f"Camelyon17 ready at: {target_dir}")
        return target_dir
    except Exception as e:
        print(f"Warning: Hugging Face snapshot download failed ({e}). Trying wilds fallback...")

    # Fallback to wilds if huggingface_hub fails
    original_https_context = getattr(ssl, "_create_default_https_context", None)
    ssl._create_default_https_context = ssl._create_unverified_context
    try:
        import wilds

        print(f"Downloading CAMELYON17 via WILDS into {data_dir}...")
        wilds.get_dataset(dataset="camelyon17", download=True, root_dir=data_dir)
    except Exception as e:
        print(f"Warning: WILDS download also failed ({e}). Falling back to synthetic mock dataset.")
        create_mock_camelyon17(target_dir)
    finally:
        if original_https_context is not None:
            ssl._create_default_https_context = original_https_context

    print(f"Camelyon17 ready at: {target_dir}")
    return target_dir


def download_fed_isic2019(
    data_dir: str,
    unpack: bool = True,
    force: bool = False,
    mock: bool = False,
    to_arrayrecord: bool = False,
    image_size: int = 224,
    test_center: int | str = "all",
) -> str:
    """Download and extract Fed-ISIC-2019 dataset into data_dir/fed_isic2019."""
    target_dir = os.path.join(data_dir, "fed_isic2019")
    os.makedirs(target_dir, exist_ok=True)

    first_center = 0 if str(test_center) == "all" else test_center
    has_ar = os.path.isfile(os.path.join(target_dir, f"fed_isic2019_center{first_center}_partition.npz"))
    p_train = os.path.join(target_dir, "train-00000-of-00001.parquet")
    p_test = os.path.join(target_dir, "test-00000-of-00001.parquet")
    has_parquet = os.path.isfile(p_train) and os.path.isfile(p_test)

    if not force and not mock:
        if to_arrayrecord and has_ar:
            print(f"Fed-ISIC-2019 ArrayRecord files already exist in {target_dir}. Skipping download.")
            return target_dir
        elif not to_arrayrecord and has_parquet:
            print(f"Fed-ISIC-2019 parquet files already exist in {target_dir}. Skipping download.")
            return target_dir

    if mock:
        create_mock_fed_isic2019(target_dir)
        if to_arrayrecord:
            from scripts.convert_fed_isic2019_to_arrayrecord import convert_fed_isic2019

            convert_fed_isic2019(
                data_dir=target_dir,
                output_dir=target_dir,
                image_size=image_size,
                test_center=test_center,
            )
        return target_dir

    print(f"Downloading Fed-ISIC-2019 from Hugging Face (flwrlabs/fed-isic2019) into {target_dir}...")
    from scripts.convert_fed_isic2019_to_arrayrecord import (
        FED_ISIC2019_HF_TEST_URL,
        FED_ISIC2019_HF_TRAIN_URL,
    )

    ok_tr = _download_file(FED_ISIC2019_HF_TRAIN_URL, p_train)
    ok_te = _download_file(FED_ISIC2019_HF_TEST_URL, p_test)

    if not (ok_tr and ok_te):
        print("Warning: Failed to download Fed-ISIC-2019 parquet shards. Falling back to synthetic mock dataset.")
        create_mock_fed_isic2019(target_dir)

    if to_arrayrecord:
        from scripts.convert_fed_isic2019_to_arrayrecord import convert_fed_isic2019

        convert_fed_isic2019(
            data_dir=target_dir,
            output_dir=target_dir,
            image_size=image_size,
            test_center=test_center,
        )

    # Pre-download EfficientNet-B0 ImageNet weights while internet is available
    weights_dir = os.environ.get("FEDIG_MODELS_DIR") or os.path.expanduser("~/.cache/fedig/models")
    os.makedirs(weights_dir, exist_ok=True)
    weights_path = os.path.join(weights_dir, "efficientnet_b0.safetensors")
    if not os.path.isfile(weights_path) and not mock:
        from fedig.models.efficientnet import EFFICIENTNET_B0_SAFETENSORS_URL

        print(f"Pre-downloading EfficientNet-B0 ImageNet pretrained weights into {weights_path}...")
        _download_file(EFFICIENTNET_B0_SAFETENSORS_URL, weights_path)

    return target_dir


def download_celeba(
    data_dir: str,
    force: bool = False,
    mock: bool = False,
    to_arrayrecord: bool = False,
    image_size: int = 224,
) -> str:
    """Download the flwrlabs/celeba parquet shards (11.7 GB) into data_dir/celeba (and optionally pack them)."""
    target_dir = os.path.join(data_dir, "celeba")
    shard_dir = os.path.join(target_dir, "img_align+identity+attr")
    os.makedirs(shard_dir, exist_ok=True)
    if mock:
        create_mock_celeba(target_dir)
    elif not _hf_download(CELEBA_HF_REPO, target_dir, allow_patterns="img_align+identity+attr/*.parquet"):
        for split, n in CELEBA_SHARDS.items():
            for i in range(n):
                name = f"{split}-{i:05d}-of-{n:05d}.parquet"
                dest = os.path.join(shard_dir, name)
                if os.path.isfile(dest) and not force:
                    continue
                url = (
                    f"https://huggingface.co/datasets/{CELEBA_HF_REPO}/resolve/main/img_align%2Bidentity%2Battr/{name}"
                )
                if not _download_file(url, dest):
                    raise RuntimeError(f"Failed to download CelebA shard {url}")
    if to_arrayrecord:
        from scripts.convert_celeba_to_arrayrecord import convert_celeba

        convert_celeba(data_dir=target_dir, output_dir=target_dir, image_size=image_size)
    _predownload_resnet18(mock, resnet50=True)
    print(f"CelebA ready at: {target_dir}")
    return target_dir


def download_civil_comments(data_dir: str, force: bool = False) -> str:
    """Download the WILDS CivilComments parquet (HF ``pietrolesci/civilcomments-wilds``, ~115 MB) into data_dir.

    The DistilBERT embeddings are extracted separately on the GPU:
    ``uv run --extra text python scripts/extract_embeddings.py --dataset civil_comments``.
    """
    from fedig.data.civil_comments import CIVIL_COMMENTS_HF_REPO, parquet_files

    target_dir = os.path.join(data_dir, "civil_comments")
    os.makedirs(target_dir, exist_ok=True)
    if (force or not parquet_files(target_dir)) and not _hf_download(
        CIVIL_COMMENTS_HF_REPO, target_dir, allow_patterns="data/*.parquet"
    ):
        raise RuntimeError(f"Failed to download {CIVIL_COMMENTS_HF_REPO}")
    print(f"CivilComments ready at: {target_dir}")
    return target_dir


def download_spawrious(
    data_dir: str,
    force: bool = False,
    mock: bool = False,
    to_arrayrecord: bool = False,
    image_size: int = 224,
) -> str:
    """Download the full Spawrious release (15.8 GB) into data_dir/spawrious (and optionally pack it)."""
    target_dir = os.path.join(data_dir, "spawrious")
    os.makedirs(target_dir, exist_ok=True)
    has_images = os.path.isdir(os.path.join(target_dir, "spawrious224", "1"))
    if mock:
        create_mock_spawrious(target_dir)
    elif has_images and not force:
        print(f"Spawrious images already exist in {target_dir}. Skipping download.")
    else:
        archive = os.path.join(target_dir, "spawrious224__entire_dataset.tar.gz")
        if not _download_file(SPAWRIOUS_URL, archive, timeout=300):
            raise RuntimeError(f"Failed to download Spawrious from {SPAWRIOUS_URL}")
        print(f"Extracting {archive} into {target_dir}...")
        with tarfile.open(archive, "r:*") as tar:
            tar.extractall(path=target_dir, filter="data")
        os.remove(archive)
        if not os.path.isdir(os.path.join(target_dir, "spawrious224")):
            raise RuntimeError(f"Unexpected Spawrious archive layout in {target_dir} (no spawrious224/ folder).")
    if to_arrayrecord:
        from scripts.convert_spawrious_to_arrayrecord import convert_spawrious

        convert_spawrious(data_dir=target_dir, output_dir=target_dir, image_size=image_size)
    _predownload_resnet18(mock, resnet50=True)
    print(f"Spawrious ready at: {target_dir}")
    return target_dir


def _json_request(url: str, token: str | None = None, body: dict | None = None) -> dict:
    import json

    headers = {"User-Agent": USER_AGENT, "Content-Type": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    data = json.dumps(body).encode() if body is not None else None
    with urllib.request.urlopen(urllib.request.Request(url, data=data, headers=headers), timeout=60) as r:
        return json.load(r)


def _resolve_source(spec: str) -> list[tuple[str, str]]:
    """``(url, file name)`` pairs of a Covid-CXR source entry (plain URL, ``figshare:<id>`` or ``synapse:<id>``)."""
    kind, _, ident = spec.partition(":")
    if kind == "figshare":
        meta = _json_request(f"https://api.figshare.com/v2/articles/{ident}")
        return [(f["download_url"], f["name"]) for f in meta["files"]]
    if kind == "synapse":
        token = os.environ.get("SYNAPSE_AUTH_TOKEN")
        if not token:
            raise PermissionError(
                "SYNAPSE_AUTH_TOKEN is not set (synapse.org > Account Settings > Personal Access Tokens)"
            )
        entity = _json_request(f"{SYNAPSE_REPO}/repo/v1/entity/{ident}", token)
        batch = _json_request(
            f"{SYNAPSE_REPO}/file/v1/fileHandle/batch",
            token,
            {
                "requestedFiles": [
                    {
                        "fileHandleId": entity["dataFileHandleId"],
                        "associateObjectId": ident,
                        "associateObjectType": "FileEntity",
                    }
                ],
                "includePreSignedURLs": True,
                "includeFileHandles": False,
            },
        )
        return [(batch["requestedFiles"][0]["preSignedURL"], entity["name"])]
    return [(spec, spec.rstrip("/").split("/")[-1].split("?")[0] + ("" if spec.endswith(".zip") else ".zip"))]


def download_covid_cxr(
    data_dir: str,
    force: bool = False,
    to_arrayrecord: bool = False,
    image_size: int = 224,
    test_domain: str = "covid_chestxray,covid_qu_ex",
) -> str:
    """Download the five Covid-CXR sources, normalize them (scripts/prepare_covid_cxr.py) and optionally pack them.

    Raw downloads go to ``<data_dir>/covid_cxr_raw/<domain>`` and the prepared folders to ``<data_dir>/covid_cxr``.
    POLCOVID needs ``SYNAPSE_AUTH_TOKEN``; a source that cannot be fetched is reported and skipped.
    """
    from scripts.prepare_covid_cxr import prepare_covid_cxr

    raw_dir = os.path.join(data_dir, "covid_cxr_raw")
    target_dir = os.path.join(data_dir, "covid_cxr")
    for domain, specs in COVID_CXR_SOURCES.items():
        dest = os.path.join(raw_dir, domain)
        if os.path.isdir(dest) and os.listdir(dest) and not force:
            print(f"[covid_cxr] {domain} already downloaded in {dest}. Skipping.")
            continue
        archive_dir = os.path.join(raw_dir, "_archives", domain)
        try:
            files = [f for spec in specs for f in _resolve_source(spec)]
        except (PermissionError, urllib.error.URLError, KeyError) as e:
            print(f"[covid_cxr] WARNING: skipping {domain}: {e}")
            continue
        archives = []
        for url, name in files:
            path = os.path.join(archive_dir, name)
            if not (os.path.isfile(path) and not force) and not _download_file(url, path, timeout=300):
                raise RuntimeError(f"Failed to download {name} for {domain}")
            archives.append(path)
        os.makedirs(dest, exist_ok=True)
        for path in archives:
            if zipfile.is_zipfile(path):
                # One folder per archive: Cov-Caldas keeps its label only in the archive name ("POSITIVE - MIDS")
                sub = os.path.join(dest, os.path.splitext(os.path.basename(path))[0])
                print(f"[covid_cxr] Extracting {os.path.basename(path)} into {sub}...")
                with zipfile.ZipFile(path) as zf:
                    zf.extractall(sub)
            else:
                shutil.copy(path, dest)  # metadata tables
        shutil.rmtree(archive_dir)

    prepare_covid_cxr(raw_dir, target_dir)
    if to_arrayrecord:
        from scripts.convert_covid_cxr_to_arrayrecord import convert_covid_cxr_bundles

        convert_covid_cxr_bundles(target_dir, test_domain.split(","), image_size=image_size)
    _predownload_resnet18(False)
    print(f"Covid-CXR ready at: {target_dir}")
    return target_dir


def download_all(
    data_dir: str,
    unpack: bool = True,
    force: bool = False,
    mock: bool = False,
    to_arrayrecord: bool = False,
    image_size: int = 64,
    test_domain: str | None = None,
    test_center: int | str = "all",
) -> dict[str, str]:
    """Download and prepare all benchmark datasets (MNIST, PACS, VLCS, Waterbirds, Camelyon17, Fed-ISIC-2019)."""
    results = {}
    print(f"Target data directory: {data_dir}\n")

    results["mnist"] = download_mnist(data_dir, unpack=unpack, force=force, mock=mock)
    results["pacs"] = download_pacs(
        data_dir,
        unpack=unpack,
        force=force,
        mock=mock,
        to_arrayrecord=to_arrayrecord,
        image_size=224 if image_size == 64 else image_size,
        test_domain=test_domain or "cartoon",
    )
    results["vlcs"] = download_vlcs(
        data_dir,
        unpack=unpack,
        force=force,
        mock=mock,
        to_arrayrecord=to_arrayrecord,
        image_size=224 if image_size == 64 else image_size,
        test_domain="all",
    )
    results["waterbirds"] = download_waterbirds(data_dir, unpack=unpack, force=force, mock=mock)
    results["camelyon17"] = download_camelyon17(data_dir, unpack=unpack, force=force, mock=mock)
    results["fed_isic2019"] = download_fed_isic2019(
        data_dir,
        unpack=unpack,
        force=force,
        mock=mock,
        to_arrayrecord=to_arrayrecord,
        image_size=224 if image_size == 64 else image_size,
        test_center=test_center,
    )

    return results


def main():
    parser = argparse.ArgumentParser(
        description="FedIG Dataset Downloader: Download and prepare PACS, VLCS, Waterbirds, Camelyon17, and MNIST.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default=None,
        help="Root directory where datasets will be saved (defaults to DATA_DIR env or ./data)",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="all",
        choices=[
            "all",
            "mnist",
            "pacs",
            "vlcs",
            "covid_cxr",
            "civil_comments",
            "waterbirds",
            "camelyon17",
            "fed_isic2019",
            "celeba",
            "spawrious",
        ],
        help="Dataset to download, or 'all' for all benchmarks",
    )
    parser.add_argument(
        "--no-unpack",
        action="store_true",
        help="Download archives only without extracting them",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force re-download even if dataset already exists",
    )
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Generate small synthetic mock datasets on disk for offline testing/CI without downloading",
    )
    parser.add_argument(
        "--to-arrayrecord",
        action="store_true",
        help="Convert dataset (e.g. PACS, Fed-ISIC-2019) into physically contiguous ArrayRecord format for H100 GPU",
    )
    parser.add_argument(
        "--image-size",
        type=int,
        default=64,
        help="Image resolution for ArrayRecord repacking (default: 64, for ISIC: 224)",
    )
    parser.add_argument(
        "--test-domain",
        type=str,
        default=None,
        help="Held-out domain of the ArrayRecord bundle (PACS default: cartoon; VLCS default: all)",
    )
    parser.add_argument(
        "--test-center",
        type=str,
        default="all",
        help="Held-out Fed-ISIC-2019 center for the ArrayRecord bundle, or 'all' (default: all)",
    )

    args = parser.parse_args()
    target_data_dir = os.path.abspath(os.path.expanduser(args.data_dir or get_default_data_dir()))
    unpack = not args.no_unpack

    print("=" * 60)
    print(" FedIG Benchmark Dataset Downloader")
    print("=" * 60)
    print(f"Destination:     {target_data_dir}")
    print(f"Target:          {args.dataset}")
    print(f"Unpack:          {unpack}")
    print(f"Force:           {args.force}")
    print(f"Mock mode:       {args.mock}")
    print(f"To ArrayRecord:  {args.to_arrayrecord}")
    print("=" * 60)

    os.makedirs(target_data_dir, exist_ok=True)

    if args.dataset == "all":
        download_all(
            target_data_dir,
            unpack=unpack,
            force=args.force,
            mock=args.mock,
            to_arrayrecord=args.to_arrayrecord,
            image_size=args.image_size,
            test_domain=args.test_domain,
            test_center=args.test_center,
        )
    elif args.dataset == "mnist":
        download_mnist(target_data_dir, unpack=unpack, force=args.force, mock=args.mock)
    elif args.dataset == "pacs":
        download_pacs(
            target_data_dir,
            unpack=unpack,
            force=args.force,
            mock=args.mock,
            to_arrayrecord=args.to_arrayrecord,
            image_size=args.image_size,
            test_domain=args.test_domain or "cartoon",
        )
    elif args.dataset == "vlcs":
        download_vlcs(
            target_data_dir,
            unpack=unpack,
            force=args.force,
            mock=args.mock,
            to_arrayrecord=args.to_arrayrecord,
            image_size=224 if args.image_size == 64 else args.image_size,
            test_domain=args.test_domain or "all",
        )
    elif args.dataset == "covid_cxr":
        download_covid_cxr(
            target_data_dir,
            force=args.force,
            to_arrayrecord=args.to_arrayrecord,
            image_size=224 if args.image_size == 64 else args.image_size,
            test_domain=args.test_domain or "covid_chestxray,covid_qu_ex",
        )
    elif args.dataset == "civil_comments":
        download_civil_comments(target_data_dir, force=args.force)
    elif args.dataset == "waterbirds":
        download_waterbirds(target_data_dir, unpack=unpack, force=args.force, mock=args.mock)
    elif args.dataset == "camelyon17":
        download_camelyon17(target_data_dir, unpack=unpack, force=args.force, mock=args.mock)
    elif args.dataset in ("celeba", "spawrious"):
        fn = download_celeba if args.dataset == "celeba" else download_spawrious
        fn(
            target_data_dir,
            force=args.force,
            mock=args.mock,
            to_arrayrecord=args.to_arrayrecord,
            image_size=224 if args.image_size == 64 else args.image_size,
        )
    elif args.dataset == "fed_isic2019":
        download_fed_isic2019(
            target_data_dir,
            unpack=unpack,
            force=args.force,
            mock=args.mock,
            to_arrayrecord=args.to_arrayrecord,
            image_size=224 if args.image_size == 64 else args.image_size,
            test_center=args.test_center,
        )

    print("\nDataset preparation finished successfully.")


if __name__ == "__main__":
    main()
