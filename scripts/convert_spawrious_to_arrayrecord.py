"""Pack the whole Spawrious download (``spawrious224/{0,1}/{location}/{class}/*.png``) into one uint8 ArrayRecord.

Writes into ``--output-dir`` (default: the Spawrious directory):
  - spawrious_train.arrayrecord  every image once, label = class index (bulldog, corgi, dachshund, labrador)
  - spawrious_partition.npz      per-record class / location / folder / rank (position in sorted file order)

The six benchmarks and their federated clients are index subsets selected at load time (``fedig.data.spawrious``),
so one bundle serves every benchmark, client partition and seed.
"""

import argparse
import concurrent.futures
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from fedig.data.spawrious import SPAWRIOUS_CLASSES, SPAWRIOUS_LOCATIONS, SPAWRIOUS_PROTOCOL, resolve_spawrious_dir
from fedig.data.spurious import resize_rgb_uint8, write_image_records

IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg")


def list_spawrious_files(root: str) -> list[tuple[str, int, int, int, int]]:
    """``(path, class, location, folder, rank)`` for every image, ordered by folder, location, class, file name."""
    base = os.path.join(root, "spawrious224")
    files = []
    for folder in (0, 1):
        for li, location in enumerate(SPAWRIOUS_LOCATIONS):
            for ci, cls in enumerate(SPAWRIOUS_CLASSES):
                d = os.path.join(base, str(folder), location, cls)
                if not os.path.isdir(d):
                    continue
                names = sorted(f for f in os.listdir(d) if f.lower().endswith(IMAGE_EXTENSIONS))
                files += [(os.path.join(d, f), ci, li, folder, rank) for rank, f in enumerate(names)]
    return files


def convert_spawrious(
    data_dir: str | None = None,
    output_dir: str | None = None,
    image_size: int = 224,
    workers: int = 16,
) -> str:
    """Write the all-images Spawrious bundle; returns the output directory."""
    root = resolve_spawrious_dir(data_dir)
    files = list_spawrious_files(root) if root else []
    if not files:
        raise FileNotFoundError(
            "Spawrious images not found (expected spawrious224/{0,1}/<location>/<class>/*.png). "
            "Run: uv run python scripts/download_datasets.py --dataset spawrious"
        )
    out_dir = output_dir or root
    os.makedirs(out_dir, exist_ok=True)
    print(f"Spawrious -> ArrayRecord ({SPAWRIOUS_PROTOCOL}): {len(files)} images from {root} -> {out_dir}")

    def load(path: str) -> np.ndarray:
        with open(path, "rb") as f:
            return resize_rgb_uint8(f.read(), image_size)

    def records(ex: concurrent.futures.Executor):
        # Chunked so decoded images never get far ahead of the writer (Executor.map submits all tasks at once).
        for start in range(0, len(files), 1024):
            chunk = files[start : start + 1024]
            yield from zip(ex.map(load, [f[0] for f in chunk]), [f[1] for f in chunk])

    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        write_image_records(os.path.join(out_dir, "spawrious_train.arrayrecord"), records(ex))
    cls, loc, folder, rank = (np.array([f[i] for f in files], np.int32) for i in range(1, 5))
    np.savez(
        os.path.join(out_dir, "spawrious_partition.npz"),
        indices=np.arange(len(files), dtype=np.int64),
        offsets=np.array([0, len(files)], dtype=np.int64),
        protocol=SPAWRIOUS_PROTOCOL,
        image_size=image_size,
        cls=cls,
        loc=loc,
        folder=folder,
        rank=rank,
    )
    for f in (0, 1):
        counts = np.bincount(loc[folder == f] * len(SPAWRIOUS_CLASSES) + cls[folder == f], minlength=24)
        print(f"  folder {f}: images per (location, class) = {counts.reshape(6, 4).tolist()}")
    print(f"  Done in {time.perf_counter() - t0:.1f}s. Runs with --dataset spawrious --data-dir {out_dir}")
    return out_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Pack the Spawrious download into one uint8 ArrayRecord file.")
    parser.add_argument("--data-dir", type=str, default=None, help="Spawrious directory (auto-discover).")
    parser.add_argument("--output-dir", type=str, default=None, help="Output directory (defaults to data-dir).")
    parser.add_argument("--image-size", type=int, default=224, help="Spatial resolution (default: 224).")
    parser.add_argument("--workers", type=int, default=16, help="Decode threads.")
    args = parser.parse_args()
    convert_spawrious(args.data_dir, args.output_dir, args.image_size, args.workers)


if __name__ == "__main__":
    main()
