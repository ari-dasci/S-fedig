# /// script
# requires-python = ">=3.13"
# dependencies = ["bpy>=5.3"]
# ///
"""Render the synth01 benchmark: a latent-controlled synthetic analogue of Colored MNIST.

  Y (label)      : object shape (cube vs sphere), flipped with probability 0.2 (label noise)
  S (spurious)   : background colour, 0 = warm, 1 = cool, with P(S = Y) = rho_env
  nuisances      : camera jitter, object position / rotation, light energy / azimuth, background jitter

Environments (``ENV_RHO``):
  train_a       : rho = 0.9, training nuisance range  (client 1)
  train_b       : rho = 0.8, training nuisance range  (client 2)
  test_flip     : rho = 0.1, training nuisance range  (reported test split, correlation reversed)
  test_neutral  : rho = 0.5, training nuisance range  (analysis only)
  test_shift    : rho = 0.9, shifted camera / dimmer light (analysis only)

Standalone (no ``fedig`` import) so it also runs inside Blender's own Python:

  # pip bpy in an isolated Python 3.13 env (no Blender install needed)
  uv run --script scripts/data/render_blender_shapes.py --n 5000
  # a Blender binary (system or portable tarball)
  blender -b -P scripts/data/render_blender_shapes.py -- --n 5000
  # check the sampling only (plain Python)
  python3 scripts/data/render_blender_shapes.py --dry-run

Output goes to ``data/synth01_raw`` (or ``data/synth01_probe_raw`` with ``--probe``). Rerunning resumes and skips
images already on disk. Pack the PNGs with ``scripts/data/convert_blender_shapes.py``.
"""

import argparse
import csv
import json
import math
import os
import random
import shutil
import subprocess
import sys
import time

LABEL_NOISE = 0.2
SHAPE_CEILING = 1.0 - LABEL_NOISE
SHAPES = ("cube", "sphere")

# name: (rho = P(S = Y), nuisance_shift)
ENV_RHO = {
    "train_a": (0.9, False),
    "train_b": (0.8, False),
    "test_flip": (0.1, False),
    "test_neutral": (0.5, False),
    "test_shift": (0.9, True),
}
PROBE_ENVS = {"probe_id": False, "probe_shift": True}

BG = {0: (0.85, 0.35, 0.20), 1: (0.20, 0.40, 0.85)}  # warm vs cool background
GREY = (0.6, 0.6, 0.6)


def envs_meta():
    """Per-env settings as stored in meta.json."""
    return {e: dict(rho=r, shift=sh, shape_ceiling=SHAPE_CEILING) for e, (r, sh) in ENV_RHO.items()}


def parse_args(argv=None):
    if argv is None:
        argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else sys.argv[1:]
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default=None, help="default: data/synth01_raw (or data/synth01_probe_raw with --probe)")
    p.add_argument("--n", type=int, default=5000, help="images per environment")
    p.add_argument("--res", type=int, default=64)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--engine", choices=["cycles", "eevee"], default="cycles")
    p.add_argument("--samples", type=int, default=16, help="render samples per image")
    p.add_argument("--no-denoise", action="store_true", help="disable Cycles OpenImageDenoise")
    p.add_argument("--workers", type=int, default=0, help="parallel render processes (0 = auto)")
    p.add_argument("--threads-per-worker", type=int, default=2, help="Cycles threads per CPU worker")
    p.add_argument("--blender", default=None, help="Blender binary to render with (default: bpy module or PATH)")
    p.add_argument("--dry-run", action="store_true", help="sample latents + summary, no rendering")
    p.add_argument(
        "--probe", type=int, default=0, help="render a counterfactual probe set of this many latents per probe env"
    )
    p.add_argument("--worker-id", type=int, default=-1, help=argparse.SUPPRESS)
    p.add_argument("--num-workers", type=int, default=1, help=argparse.SUPPRESS)
    a = p.parse_args(argv)
    if a.out is None:
        a.out = "data/synth01_probe_raw" if a.probe else "data/synth01_raw"
    return a


def sample_latents(env, rho, shift, rng):
    """Draw one image's latents for synth01."""
    shape = rng.randint(0, 1)
    y = 1 - shape if rng.random() < LABEL_NOISE else shape
    s = y if rng.random() < rho else 1 - y  # background follows the observed label, as colour in CMNIST
    if shift:
        cam_az, cam_el = rng.uniform(40, 80), rng.uniform(15, 25)
        light_e, light_az = rng.uniform(1.0, 2.0), rng.uniform(150, 210)
    else:
        cam_az, cam_el = rng.uniform(-20, 20), rng.uniform(25, 40)
        light_e, light_az = rng.uniform(2.5, 4.0), rng.uniform(-60, 60)
    return dict(
        env=env,
        rho=rho,
        shape=shape,
        y=y,
        s=s,
        cam_az=round(cam_az, 3),
        cam_el=round(cam_el, 3),
        cam_dist=round(rng.uniform(5.5, 6.5), 3),
        obj_x=round(rng.uniform(-0.6, 0.6), 3),
        obj_y=round(rng.uniform(-0.6, 0.6), 3),
        obj_rot=round(rng.uniform(0, 90), 3),
        light_energy=round(light_e, 3),
        light_az=round(light_az, 3),
        bg_jitter=round(rng.uniform(-0.08, 0.08), 3),
    )


def sample_rows(n, seed):
    """All latents in render order; file name of row ``i`` of an env is ``images/<env>/<i:05d>.png``."""
    rng = random.Random(seed)
    rows = []
    for env, (rho, shift) in ENV_RHO.items():
        for i in range(n):
            z = sample_latents(env, rho, shift, rng)
            z["file"] = os.path.join("images", env, f"{i:05d}.png")
            rows.append(z)
    return rows


def sample_probe_rows(m, seed):
    """Counterfactual probe set: ``m`` latents per probe env, each rendered four times with (shape, background) set to
    every combination and all other latents fixed. ``y`` is the shape (no label noise)."""
    rng = random.Random(seed + 1000)
    rows = []
    for env, shift in PROBE_ENVS.items():
        for i in range(m):
            z = sample_latents(env, 0.5, shift, rng)
            for shape in (0, 1):
                for s in (0, 1):
                    r = {**z, "pair": i, "shape": shape, "y": shape, "s": s}
                    r["file"] = os.path.join("images", env, f"{i:05d}_{shape}{s}.png")
                    rows.append(r)
    return rows


def rows_of(a):
    return sample_probe_rows(a.probe, a.seed) if a.probe else sample_rows(a.n, a.seed)


def summary(rows):
    print(f"\nsynth01: shape-only ceiling {SHAPE_CEILING:.2f}")
    print(f"{'env':<15}{'n':>6}{'P(S=Y)':>9}{'noise':>7}{'bg-only':>10}")
    for env in ENV_RHO:
        r = [x for x in rows if x["env"] == env]
        if not r:
            continue
        agree = sum(x["s"] == x["y"] for x in r) / len(r)
        noise = sum(x["shape"] != x["y"] for x in r) / len(r)
        print(f"{env:<15}{len(r):>6}{agree:>9.2f}{noise:>7.2f}{agree:>10.2f}")
    print()


# ---------------------------------------------------------------- Blender part
def configure_cycles_device(scene):
    import bpy

    prefs = bpy.context.preferences.addons["cycles"].preferences
    available = {item.identifier for item in prefs.bl_rna.properties["compute_device_type"].enum_items}
    for backend in ("OPTIX", "CUDA", "HIP", "ONEAPI", "METAL"):
        if backend not in available:
            continue
        try:
            prefs.compute_device_type = backend
            prefs.refresh_devices()
        except Exception:
            continue
        if any(d.type != "CPU" for d in prefs.devices):
            for d in prefs.devices:
                d.use = d.type != "CPU"
            scene.cycles.device = "GPU"
            return "GPU"
    scene.cycles.device = "CPU"
    return "CPU"


def build_scene(res, engine, samples=16, denoise=True, threads=0):
    import bpy

    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.resolution_x = scene.render.resolution_y = res
    scene.render.resolution_percentage = 100
    scene.render.film_transparent = False
    scene.render.use_persistent_data = True
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.display_settings.display_device = "sRGB"
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "None"
    scene.view_settings.exposure = 0.0
    scene.view_settings.gamma = 1.0
    if threads > 0:
        scene.render.threads_mode = "FIXED"
        scene.render.threads = threads

    if engine == "cycles":
        scene.render.engine = "CYCLES"
        configure_cycles_device(scene)
        scene.cycles.samples = samples
        scene.cycles.use_adaptive_sampling = False
        scene.cycles.max_bounces = 1
        scene.cycles.diffuse_bounces = 1
        scene.cycles.glossy_bounces = 1
        scene.cycles.transmission_bounces = 0
        scene.cycles.volume_bounces = 0
        scene.cycles.transparent_max_bounces = 0
        scene.cycles.use_denoising = denoise
    else:
        names = bpy.types.RenderSettings.bl_rna.properties["engine"].enum_items.keys()
        scene.render.engine = "BLENDER_EEVEE_NEXT" if "BLENDER_EEVEE_NEXT" in names else "BLENDER_EEVEE"
        try:
            scene.eevee.taa_render_samples = samples
        except AttributeError:
            pass

    def material(name, rgb, rough=0.6):
        m = bpy.data.materials.new(name)
        if m.node_tree is None:
            m.use_nodes = True
        bsdf = m.node_tree.nodes.get("Principled BSDF")
        bsdf.inputs["Base Color"].default_value = (*rgb, 1)
        bsdf.inputs["Roughness"].default_value = rough
        return m

    shape_mat = material("shape", GREY)
    bpy.ops.mesh.primitive_plane_add(size=30)
    bpy.context.object.data.materials.append(material("floor", (0.5, 0.5, 0.5), 0.9))

    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0, 0, 0.5))
    cube = bpy.context.object
    bpy.ops.mesh.primitive_uv_sphere_add(radius=0.55, location=(0, 0, 0.55), segments=48, ring_count=24)
    sphere = bpy.context.object
    bpy.ops.object.shade_smooth()
    for o in (cube, sphere):
        o.data.materials.append(shape_mat)
        o.visible_shadow = False
        o.visible_diffuse = False
        o.visible_glossy = False
        o.visible_transmission = False
        o.visible_volume_scatter = False

    bpy.ops.object.light_add(type="SUN")
    sun = bpy.context.object
    bpy.ops.object.camera_add()
    cam = bpy.context.object
    scene.camera = cam

    world = bpy.data.worlds.new("world")
    scene.world = world
    if world.node_tree is None:
        world.use_nodes = True
    bg_node = world.node_tree.nodes.get("Background")
    shapes = dict(cube=(cube, 0.5), sphere=(sphere, 0.55))
    for o, _ in shapes.values():
        o.hide_render = True
    return dict(scene=scene, shapes=shapes, sun=sun, cam=cam, bg=bg_node)


def render_one(h, z, path):
    import bpy
    from mathutils import Euler, Vector

    shape = int(z["shape"])
    for name, (o, _) in h["shapes"].items():
        o.hide_render = name != SHAPES[shape]
    obj, rest = h["shapes"][SHAPES[shape]]
    obj.location = (z["obj_x"], z["obj_y"], rest)
    obj.rotation_euler = Euler((0, 0, math.radians(z["obj_rot"])))

    az, el, d = math.radians(z["cam_az"]), math.radians(z["cam_el"]), z["cam_dist"]
    target = Vector((z["obj_x"], z["obj_y"], 0.5))
    offset = Vector((d * math.cos(el) * math.sin(az), -d * math.cos(el) * math.cos(az), d * math.sin(el)))
    cam_loc = target + offset
    h["cam"].location = cam_loc
    h["cam"].rotation_euler = (target - cam_loc).to_track_quat("-Z", "Y").to_euler()

    h["sun"].data.energy = z["light_energy"]
    h["sun"].rotation_euler = Euler((math.radians(45), 0, math.radians(z["light_az"])))

    r, g, b = (max(0.0, min(1.0, c + z["bg_jitter"])) for c in BG[z["s"]])
    h["bg"].inputs["Color"].default_value = (r, g, b, 1)
    h["bg"].inputs["Strength"].default_value = 1.0

    tmp = path + ".tmp.png"
    h["scene"].render.filepath = tmp
    bpy.ops.render.render(write_still=True)
    os.replace(tmp, path)


def missing(rows, out):
    return [z for z in rows if not os.path.isfile(os.path.join(out, z["file"]))]


def worker_args(a, num_workers, wid):
    args = ["--out", a.out, "--n", str(a.n), "--res", str(a.res), "--seed", str(a.seed), "--engine", a.engine]
    args += ["--samples", str(a.samples), "--threads-per-worker", str(a.threads_per_worker)]
    args += ["--num-workers", str(num_workers), "--worker-id", str(wid), "--probe", str(a.probe)]
    return args + (["--no-denoise"] if a.no_denoise else [])


def run_workers(launcher, a, rows, num_workers):
    log_dir = os.path.join(a.out, "logs")
    os.makedirs(log_dir, exist_ok=True)
    procs = []
    for wid in range(num_workers):
        log = open(os.path.join(log_dir, f"worker_{wid}.log"), "w")
        procs.append((subprocess.Popen(launcher(worker_args(a, num_workers, wid)), stdout=log, stderr=log), log))
    t0, total = time.perf_counter(), len(rows)
    while any(p.poll() is None for p, _ in procs):
        time.sleep(10)
        left = len(missing(rows, a.out))
        dt = time.perf_counter() - t0
        rate = (total - left) / dt if dt > 0 else 0.0
        eta = left / rate / 60 if rate > 0 else float("nan")
        print(f"[progress] {total - left}/{total} ({rate:.1f} img/s, ETA {eta:.1f} min)", flush=True)
    failed = [(wid, p.returncode) for wid, (p, _) in enumerate(procs) if p.returncode != 0]
    for _, log in procs:
        log.close()
    if failed:
        wid, code = failed[0]
        raise RuntimeError(f"Worker {wid} failed (exit {code}); see {os.path.join(log_dir, f'worker_{wid}.log')}")


def render_shard(a, rows):
    h = build_scene(a.res, a.engine, a.samples, not a.no_denoise, a.threads_per_worker if a.num_workers > 1 else 0)
    shard = missing(rows[a.worker_id :: a.num_workers], a.out)
    for k, z in enumerate(shard):
        render_one(h, z, os.path.abspath(os.path.join(a.out, z["file"])))
        if k % 100 == 0:
            print(f"[worker {a.worker_id}] {k}/{len(shard)} {z['file']}", flush=True)


def write_metadata(a, rows, backend):
    os.makedirs(a.out, exist_ok=True)
    for env in PROBE_ENVS if a.probe else ENV_RHO:
        os.makedirs(os.path.join(a.out, "images", env), exist_ok=True)
    meta_path = os.path.join(a.out, "meta.json")
    meta = dict(
        n=a.n,
        res=a.res,
        seed=a.seed,
        engine=a.engine,
        samples=a.samples,
        denoise=not a.no_denoise,
        label_noise=LABEL_NOISE,
        envs=envs_meta(),
        bg=BG,
        probe=a.probe,
        backend=backend,
    )
    if os.path.isfile(meta_path):
        with open(meta_path) as f:
            old = json.load(f)
        new = json.loads(json.dumps(meta))
        keys = ("n", "res", "seed", "engine", "samples", "denoise", "probe")
        if any(old.get(k, 0 if k == "probe" else None) != new[k] for k in keys):
            raise RuntimeError(f"{a.out} holds a render with different settings ({meta_path}); use another --out")
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)
    with open(os.path.join(a.out, "latents.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main(argv=None):
    a = parse_args(argv)
    a.out = os.path.abspath(a.out)
    rows = rows_of(a)
    if a.dry_run:
        if not a.probe:
            summary(rows)
        print(f"{len(rows)} rows")
        return

    if a.worker_id >= 0:
        render_shard(a, rows)
        return

    try:
        import bpy
    except ImportError:
        bpy = None
    script = os.path.abspath(__file__)

    if a.blender or bpy is None:
        blender = a.blender or shutil.which("blender")
        if not blender:
            raise RuntimeError("No bpy module and no Blender binary: use `uv run --script` or pass --blender PATH")
        argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else sys.argv[1:]
        argv = [x for i, x in enumerate(argv) if x != "--blender" and (i == 0 or argv[i - 1] != "--blender")]
        argv = [x for x in argv if not x.startswith("--blender=")]
        subprocess.run([blender, "-b", "--factory-startup", "-P", script, "--", *argv], check=True)
        return

    in_blender = os.path.basename(bpy.app.binary_path or "").lower().startswith("blender")
    backend = f"blender {bpy.app.version_string}" + ("" if in_blender else " (bpy module)")
    write_metadata(a, rows, backend)
    todo = missing(rows, a.out)
    print(f"{backend}: {len(rows) - len(todo)}/{len(rows)} images already rendered in {a.out}", flush=True)
    t0 = time.perf_counter()
    if todo:
        num_workers = a.workers
        if num_workers <= 0:
            num_workers = 1
            if a.engine == "cycles":
                bpy.ops.wm.read_factory_settings(use_empty=True)
                if configure_cycles_device(bpy.context.scene) == "CPU":
                    num_workers = max(1, (os.cpu_count() or 1) // a.threads_per_worker)
        num_workers = min(num_workers, len(todo))
        print(f"Rendering {len(todo)} images with {num_workers} {a.engine} worker(s)...", flush=True)
        if in_blender:
            launcher = lambda args: [bpy.app.binary_path, "-b", "--factory-startup", "-P", script, "--", *args]  # noqa: E731
        else:
            launcher = lambda args: [sys.executable, script, *args]  # noqa: E731
        run_workers(launcher, a, rows, num_workers)
    left = missing(rows, a.out)
    if left:
        raise RuntimeError(f"{len(left)} images are still missing, e.g. {left[0]['file']}")
    dt = time.perf_counter() - t0
    print(f"{len(rows)} images + latents.csv in {a.out} ({len(todo)} rendered in {dt:.1f}s)")
    if not a.probe:
        summary(rows)


if __name__ == "__main__":
    main()
