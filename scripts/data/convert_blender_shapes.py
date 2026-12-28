"""Pack a synth01 Blender render (``scripts/data/render_blender_shapes.py``) into one uint8 ``blender_shapes.npz``.

Usage::

    uv run python scripts/data/convert_blender_shapes.py

Reads ``data/synth01_raw`` and writes ``data/synth01/blender_shapes.npz``; ``y`` is the observed (possibly noisy)
label, ``shape`` the rendered one.
"""

import argparse
import csv
import json
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from fedig.data.blender_shapes import BLENDER_SHAPES_FILE  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--raw-dir", default="data/synth01_raw", help="render output (latents.csv, images/)")
    p.add_argument("--out", default="data/synth01", help="directory for blender_shapes.npz")
    args = p.parse_args()

    with open(os.path.join(args.raw_dir, "meta.json")) as f:
        meta = json.load(f)
    with open(os.path.join(args.raw_dir, "latents.csv"), newline="") as f:
        rows = list(csv.DictReader(f))
    env_names = list(meta["envs"])
    missing = [r["file"] for r in rows if not os.path.isfile(os.path.join(args.raw_dir, r["file"]))]
    if missing:
        raise FileNotFoundError(f"{len(missing)} rendered images are missing (e.g. {missing[0]}); rerun the renderer")

    res = int(meta["res"])
    x = np.empty((len(rows), res, res, 3), dtype=np.uint8)
    for i, r in enumerate(rows):
        with Image.open(os.path.join(args.raw_dir, r["file"])) as img:
            x[i] = np.asarray(img.convert("RGB"), dtype=np.uint8)
        if i % 5000 == 0:
            print(f"  {i}/{len(rows)}", flush=True)

    def col(name: str, dtype: type) -> np.ndarray:
        return np.asarray([dtype(r[name]) for r in rows])

    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, BLENDER_SHAPES_FILE)
    np.savez(
        path,
        x=x,
        y=col("y", int).astype(np.int32),
        shape=np.asarray([int(r.get("shape", r["y"])) for r in rows], dtype=np.int32),
        s=col("s", int).astype(np.int32),
        env=np.asarray([env_names.index(r["env"]) for r in rows], dtype=np.int32),
        env_names=np.asarray(env_names),
        rho=np.asarray([meta["envs"][e]["rho"] for e in env_names], dtype=np.float32),
        shape_ceiling=np.asarray([meta["envs"][e]["shape_ceiling"] for e in env_names], dtype=np.float32),
        meta=np.asarray(json.dumps(meta)),
    )
    print(f"-> {path} ({os.path.getsize(path) / 2**20:.1f} MB, {len(rows)} images, envs {env_names})")


if __name__ == "__main__":
    main()
