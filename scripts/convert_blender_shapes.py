"""Pack a Blender shapes render (``scripts/render_blender_shapes.py``) into one uint8 ``blender_shapes.npz``.

Usage::

    uv run python scripts/convert_blender_shapes.py [--variant occ_partial]

reads ``data/blender_shapes_raw`` (base), ``data/synth01[_l]_raw``, ``data/synth02_raw`` or ``data/blender_shapes_<variant>_raw`` and writes
``blender_shapes.npz`` next to it (without ``_raw``); ``y`` is the observed (possibly noisy) label, ``shape`` the
rendered one.
"""

import argparse
import csv
import json
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fedig.data.blender_shapes import BLENDER_SHAPES_FILE  # noqa: E402


def ceiling(env: dict) -> float:
    if "shape_ceiling" not in env:  # renders from before the variants: full occlusion only
        return 1 - env["p_occ"] / 2
    return float("nan") if env["shape_ceiling"] is None else env["shape_ceiling"]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--variant", default="base", help="render variant (sets the default directories)")
    p.add_argument("--raw-dir", default=None, help="render output (latents.csv, images/)")
    p.add_argument("--out", default=None, help="directory for blender_shapes.npz")
    args = p.parse_args()
    name = {"base": "blender_shapes", "synth01": "synth01", "synth01_l": "synth01_l", "synth02": "synth02"}.get(
        args.variant, f"blender_shapes_{args.variant}"
    )
    args.raw_dir = args.raw_dir or f"data/{name}_raw"
    args.out = args.out or f"data/{name}"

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
        occ_frac=np.asarray([float(r.get("occ_frac", r["occluded"])) for r in rows], dtype=np.float32),
        scale=np.asarray([float(r.get("scale", 1.0)) for r in rows], dtype=np.float32),
        s=col("s", int).astype(np.int32),
        # synth02's object colour (second spurious latent); -1 for the other variants
        c=np.asarray([int(r.get("c") or -1) for r in rows], dtype=np.int32),
        rho_col=np.asarray([meta["envs"][e].get("rho_col", np.nan) for e in env_names], dtype=np.float32),
        occluded=col("occluded", int).astype(np.int8),
        env=np.asarray([env_names.index(r["env"]) for r in rows], dtype=np.int32),
        env_names=np.asarray(env_names),
        rho=np.asarray([meta["envs"][e]["rho"] for e in env_names], dtype=np.float32),
        p_occ=np.asarray([meta["envs"][e]["p_occ"] for e in env_names], dtype=np.float32),
        # shape-only Bayes accuracy; NaN when graded (partial occlusion, object size)
        shape_ceiling=np.asarray([ceiling(meta["envs"][e]) for e in env_names], dtype=np.float32),
        variant=np.asarray(meta.get("variant", "base")),
        meta=np.asarray(json.dumps(meta)),
    )
    print(f"-> {path} ({os.path.getsize(path) / 2**20:.1f} MB, {len(rows)} images, envs {env_names})")


if __name__ == "__main__":
    main()
