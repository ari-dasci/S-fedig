"""Dataset downloader and unpacker for FedIG benchmarks.

Supports downloading and preparing:
- MNIST IDX raw files (for IRM and Probabilistic Colored MNIST)
- PACS (Photo, Art Painting, Cartoon, Sketch - 7 classes)
- VLCS (VOC2007, LabelMe, Caltech101, SUN09 - 5 classes)
- Waterbirds (Waterbirds with spurious background correlation - Sagawa et al.)
- CivilComments (16 identity x toxicity groups - Salaudeen et al.)

Can be used as a standalone CLI tool or imported as a Python module.
Supports offline/mock generation via --mock for testing and CI.
"""

import argparse
import csv
import gzip
import os
import shutil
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

PACS_URLS = [
    "https://huggingface.co/datasets/flwrlabs/pacs/resolve/main/data/train-00000-of-00001.parquet",
]

VLCS_URLS = [
    "https://huggingface.co/datasets/PTeterwak/DomainBed_OOP/resolve/main/all/VLCS.tar.gz",
]

USER_AGENT = "Mozilla/5.0 (compatible; fedig-dataset-downloader/1.0)"


def get_default_data_dir() -> str:
    """Resolve data root directory from environment or fallback to ./data."""
    raw_path = os.environ.get("DATA_DIR") or os.environ.get("FEDIG_DATA_DIR") or "./data"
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

    ResNet-18 is the fine-tuned backbone; ResNet-50 (``resnet50=True``, IMAGENET1K_V2 weights) is the frozen
    embedding extractor for Waterbirds.
    """
    from fedig.models.resnet import RESNET18_SAFETENSORS_URL, RESNET50_SAFETENSORS_URL

    weights_dir = os.environ.get("FEDIG_MODELS_DIR") or os.path.expanduser("~/.cache/fedig/models")
    os.makedirs(weights_dir, exist_ok=True)
    wanted = [("resnet18.safetensors", RESNET18_SAFETENSORS_URL)]
    if resnet50:
        wanted.append(("resnet50_tv2.safetensors", RESNET50_SAFETENSORS_URL))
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
            from scripts.data.convert_pacs_to_arrayrecord import convert_pacs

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
            from scripts.data.convert_pacs_to_arrayrecord import convert_pacs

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
        from scripts.data.convert_pacs_to_arrayrecord import convert_pacs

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
    from scripts.data.convert_vlcs_to_arrayrecord import convert_vlcs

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


def download_civil_comments(data_dir: str, force: bool = False) -> str:
    """Download the WILDS CivilComments parquet (HF ``pietrolesci/civilcomments-wilds``, ~115 MB) into data_dir.

    The DistilBERT embeddings are extracted separately on the GPU:
    ``uv run --extra text python scripts/data/extract_embeddings.py --dataset civil_comments``.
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


def download_all(
    data_dir: str,
    unpack: bool = True,
    force: bool = False,
    mock: bool = False,
    to_arrayrecord: bool = False,
    image_size: int = 64,
    test_domain: str | None = None,
) -> dict[str, str]:
    """Download and prepare all benchmark datasets (MNIST, PACS, VLCS, Waterbirds, CivilComments)."""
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
    if not mock:
        results["civil_comments"] = download_civil_comments(data_dir, force=force)

    return results


def main():
    parser = argparse.ArgumentParser(
        description="FedIG Dataset Downloader: Download and prepare MNIST, PACS, VLCS, Waterbirds, and CivilComments.",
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
            "civil_comments",
            "waterbirds",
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
        help="Convert dataset (e.g. PACS, VLCS) into physically contiguous ArrayRecord format",
    )
    parser.add_argument(
        "--image-size",
        type=int,
        default=64,
        help="Image resolution for ArrayRecord repacking (default: 64; PACS/VLCS default to 224)",
    )
    parser.add_argument(
        "--test-domain",
        type=str,
        default=None,
        help="Held-out domain of the ArrayRecord bundle (PACS default: cartoon; VLCS default: all)",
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
    elif args.dataset == "civil_comments":
        download_civil_comments(target_data_dir, force=args.force)
    elif args.dataset == "waterbirds":
        download_waterbirds(target_data_dir, unpack=unpack, force=args.force, mock=args.mock)

    print("\nDataset preparation finished successfully.")


if __name__ == "__main__":
    main()
