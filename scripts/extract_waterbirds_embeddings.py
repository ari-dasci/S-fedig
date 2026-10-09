"""Extract and cache ImageNet-pretrained ResNet-50 embeddings for Waterbirds.

Follows Sagawa et al. (ICLR 2020) and WILDS benchmark standards:
- ImageNet-pretrained ResNet-50 (2048-dim feature representation)
- Extracts features for train (split=0), val (split=1), and test (split=2)
- Caches features, labels, and group IDs g = 2*y + place into a single .npz file
"""

import argparse
import csv
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torchvision.models as models
import torchvision.transforms as transforms
from PIL import Image
from torch.utils.data import DataLoader, Dataset

# Ensure fedig root is on sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fedig.data.waterbirds import _resolve_image_file, resolve_waterbirds_dir


class WaterbirdsImageDataset(Dataset):
    """PyTorch Dataset for batch feature extraction."""

    def __init__(self, base_dir: str, rows: list[dict], transform):
        self.base_dir = base_dir
        self.rows = rows
        self.transform = transform

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int):
        r = self.rows[idx]
        img_p = _resolve_image_file(self.base_dir, r["img_filename"])
        if img_p is None:
            raise FileNotFoundError(f"Image not found: {r['img_filename']}")
        with Image.open(img_p) as img:
            img = img.convert("RGB")
            tensor = self.transform(img)
        y = int(r["y"])
        place = int(r["place"])
        group = 2 * y + place
        return tensor, y, group


def extract_features(
    model: torch.nn.Module,
    dataloader: DataLoader,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract features, labels, and groups from dataloader."""
    all_features = []
    all_labels = []
    all_groups = []

    model.eval()
    with torch.no_grad():
        for x, y, g in dataloader:
            x = x.to(device)
            feats = model(x)
            all_features.append(feats.cpu().numpy())
            all_labels.append(y.numpy())
            all_groups.append(g.numpy())

    return (
        np.concatenate(all_features, axis=0).astype(np.float32),
        np.concatenate(all_labels, axis=0).astype(np.int32),
        np.concatenate(all_groups, axis=0).astype(np.int32),
    )


def main():
    parser = argparse.ArgumentParser(description="Extract ResNet-50 embeddings for Waterbirds")
    parser.add_argument("--data-dir", type=str, default=None, help="Root directory for Waterbirds")
    parser.add_argument(
        "--output",
        type=str,
        default="data/waterbirds_resnet50.npz",
        help="Output path for cached embeddings (.npz)",
    )
    parser.add_argument("--batch-size", type=int, default=64, help="Batch size for feature extraction")
    parser.add_argument("--num-workers", type=int, default=4, help="DataLoader workers")
    args = parser.parse_args()

    wb_dir = resolve_waterbirds_dir(args.data_dir)
    if wb_dir is None:
        print("Error: Could not resolve Waterbirds directory.", file=sys.stderr)
        sys.exit(1)

    print(f"Loading Waterbirds metadata from: {wb_dir}")
    meta_path = os.path.join(wb_dir, "metadata.csv")
    rows_by_split = {0: [], 1: [], 2: []}
    with open(meta_path, "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            s = int(row["split"])
            if s in rows_by_split:
                rows_by_split[s].append(row)

    print(f"Sample counts: Train={len(rows_by_split[0])}, Val={len(rows_by_split[1])}, Test={len(rows_by_split[2])}")

    # Standard ImageNet transform at 224x224
    transform = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device for feature extraction: {device}")

    print("Loading ImageNet-pretrained ResNet-50...")
    resnet = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
    resnet.fc = torch.nn.Identity()
    resnet = resnet.to(device)

    results = {}
    split_names = {0: "train", 1: "val", 2: "test"}
    for s_id, s_name in split_names.items():
        print(f"\nExtracting features for {s_name} split ({len(rows_by_split[s_id])} samples)...")
        ds = WaterbirdsImageDataset(wb_dir, rows_by_split[s_id], transform)
        dl = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
        feats, labels, groups = extract_features(resnet, dl, device)
        results[f"{s_name}_x"] = feats
        results[f"{s_name}_y"] = labels
        results[f"{s_name}_groups"] = groups
        print(f"  Done: shape={feats.shape}, labels={labels.shape}, groups={groups.shape}")

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"\nSaving cached embeddings to: {out_path}")
    np.savez_compressed(out_path, **results)
    file_size_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"Successfully saved {out_path} ({file_size_mb:.2f} MB)")


if __name__ == "__main__":
    main()
