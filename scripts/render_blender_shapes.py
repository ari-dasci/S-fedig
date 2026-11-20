# /// script
# requires-python = ">=3.13"
# dependencies = ["bpy>=5.3"]
# ///
"""Render the Blender shapes dataset: a synthetic multi-environment benchmark for accuracy on the (inverse) line.

  Y (label)      : object shape (cube vs sphere, or cube vs rounded cube), optionally flipped (label noise)
  S (spurious)   : background colour, 0 = warm, 1 = cool             P(S = Y) = rho_env
  shape evidence : weakened per ``--variant`` (full / partial occlusion, small objects, similar shapes)
  nuisances      : camera jitter, object position / rotation, light

Variants (``VARIANTS``), each its own render directory and dataset:
  base            : a grey box hides the object with p = 0.4 (shape-only ceiling 0.80), else fully visible
  occ_partial     : a box always present, shifted sideways so it hides a uniform fraction of the object
  synth01         : no occluder, 20% label noise as in Colored MNIST (shape-only ceiling 0.80 on every image)
  synth01_l       : synth01 + a third client train_c (rho 0.85, side light) and a lighting-only test env test_light
  synth02         : synth01 (20% label noise) + a second spurious latent, object colour c (green / magenta). One
                    stratified training pool (P(s = y) = P(c = y) = 0.85, independent given y, exact cell counts) that
                    the loader splits into clients per condition, and test envs reversing each latent
  rounded_partial : cube vs rounded cube (similar shapes) + partial occlusion
  small_objects   : no occluder, object scale uniform in [0.25, 1] (small objects are ambiguous at 64 px)
Train rho 0.9 / 0.8 > every shape-only ceiling, so the background looks better in distribution.

Standalone (no ``fedig`` import) so it also runs inside Blender's own Python. Three ways to run it:

  # pip bpy in an isolated Python 3.13 env (no Blender install needed)
  uv run --script scripts/render_blender_shapes.py --variant occ_partial --n 5000
  # a Blender binary (system or portable tarball)
  blender -b -P scripts/render_blender_shapes.py -- --variant occ_partial --n 5000
  python3 scripts/render_blender_shapes.py --blender /opt/blender-5.2/blender --variant occ_partial --n 5000
  # check the sampling only (plain Python)
  python3 scripts/render_blender_shapes.py --variant synth01 --dry-run

Output goes to ``data/blender_shapes_raw`` (base), ``data/synth01_raw`` or ``data/blender_shapes_<variant>_raw``. CPU Cycles is
parallelised over worker processes (one scene each); rerunning the command resumes, skipping images already on
disk. Then pack the PNGs with ``scripts/convert_blender_shapes.py --variant <variant>``.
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

# name: (rho = P(S = Y), nuisance_shift)
ENV_RHO = {
    "train_a": (0.9, False),
    "train_b": (0.8, False),
    "test_flip": (0.1, False),  # spurious correlation reversed -> inverse line
    "test_neutral": (0.5, False),  # spurious uninformative
    "test_shift": (0.9, True),  # rho unchanged, new camera / light -> control (positive line)
}
# Nuisance modes (the ``shift`` slot): False = training range, True = test_shift (side camera, dim back light),
# "light_side" = training camera, side light over a wide energy range (synth01_l's third client),
# "light_back" = training camera, test_shift's dim back light (lighting shift alone).
# synth01_l (synth01-l): synth01 plus a third client that differs in lighting, and a lighting-only test env. New envs
# are appended, so the first five draw exactly synth01's latents (same images).
VARIANT_ENVS = {
    "synth01_l": {**ENV_RHO, "train_c": (0.85, "light_side"), "test_light": (0.5, "light_back")},
}


# synth02 envs: (P(s = y), P(c = y)). The pool has 8 x --n images with exact cell counts; test envs --n each.
SYNTH02_ENVS = {
    "pool": (0.85, 0.85),
    "test_flip_both": (0.1, 0.1),
    "test_flip_bg": (0.1, 0.5),
    "test_flip_col": (0.5, 0.1),
    "test_neutral": (0.5, 0.5),
}
SYNTH02_POOL_FACTOR = 8


def env_rho(variant):
    if variant == "synth02":
        return {e: (r, False) for e, (r, _) in SYNTH02_ENVS.items()}
    return VARIANT_ENVS.get(variant, ENV_RHO)


# occlusion: "full" (box hides the object with prob. p_occ), "partial" (box always there, hides a uniform fraction),
# "none". shape_ceiling: shape-only Bayes accuracy when it is known in closed form, else None.
VARIANTS = {
    "base": dict(shapes=("cube", "sphere"), occlusion="full", p_occ=0.4, label_noise=0.0, scale=None),
    "occ_partial": dict(shapes=("cube", "sphere"), occlusion="partial", p_occ=0.0, label_noise=0.0, scale=None),
    # synth01 (was "label_noise"): the first synthetic benchmark, latent-controlled inverse line on test_flip
    "synth01": dict(shapes=("cube", "sphere"), occlusion="none", p_occ=0.0, label_noise=0.2, scale=None),
    "synth01_l": dict(shapes=("cube", "sphere"), occlusion="none", p_occ=0.0, label_noise=0.2, scale=None),
    "synth02": dict(shapes=("cube", "sphere"), occlusion="none", p_occ=0.0, label_noise=0.2, scale=None),
    "rounded_partial": dict(
        shapes=("cube", "rounded_cube"), occlusion="partial", p_occ=0.0, label_noise=0.0, scale=None
    ),
    "small_objects": dict(shapes=("cube", "sphere"), occlusion="none", p_occ=0.0, label_noise=0.0, scale=(0.25, 1.0)),
}


def shape_ceiling(variant):
    v = VARIANTS[variant]
    if v["occlusion"] == "full":
        return 1 - v["p_occ"] / 2
    if v["occlusion"] == "none" and v["scale"] is None:
        return 1 - v["label_noise"]
    return None


def envs_of(variant):
    """Per-env settings as stored in meta.json."""
    v = VARIANTS[variant]
    envs = {
        e: dict(rho=r, shift=sh, p_occ=v["p_occ"], shape_ceiling=shape_ceiling(variant))
        for e, (r, sh) in env_rho(variant).items()
    }
    if variant == "synth02":
        for e, (_, rc) in SYNTH02_ENVS.items():
            envs[e]["rho_col"] = rc
    return envs


ENVS = {e: (r, VARIANTS["base"]["p_occ"], sh) for e, (r, sh) in ENV_RHO.items()}  # base variant, as in the toy

BG = {0: (0.85, 0.35, 0.20), 1: (0.20, 0.40, 0.85)}  # warm vs cool background
OBJ = {0: (0.25, 0.65, 0.25), 1: (0.65, 0.25, 0.65)}  # synth02 object colour: green vs magenta (others: grey)
GREY = (0.6, 0.6, 0.6)


def dataset_dir(variant):
    """``blender_shapes`` (base), ``synth01`` or ``blender_shapes_<variant>`` under ``data/``."""
    return {"base": "blender_shapes", "synth01": "synth01", "synth01_l": "synth01_l", "synth02": "synth02"}.get(
        variant, f"blender_shapes_{variant}"
    )


def parse_args(argv=None):
    if argv is None:
        argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else sys.argv[1:]
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--variant", default="base", choices=list(VARIANTS))
    p.add_argument("--out", default=None, help="default: data/<dataset_dir>_raw")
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
        a.out = f"data/{dataset_dir(a.variant)}{'_probe' if a.probe else ''}_raw"
    return a


def sample_latents(env, rho, shift, rng, variant="base", rho_col=0.5, label=None, agree=None):
    """One image's latents. The base variant draws exactly as the original toy script (same rows for a seed).

    synth02 only: ``label`` fixes the observed label (the shape is then flipped with the label-noise probability) and
    ``agree = (s == y, c == y)`` fixes both spurious latents (stratified pool); else they follow ``rho`` / ``rho_col``.
    """
    v = VARIANTS[variant]
    if label is None:
        shape = rng.randint(0, 1)
        y = shape
        if v["label_noise"] > 0 and rng.random() < v["label_noise"]:
            y = 1 - shape
    else:
        y = label
        shape = 1 - y if rng.random() < v["label_noise"] else y
    if agree is None:
        s = y if rng.random() < rho else 1 - y  # the background follows the observed label, as colour in CMNIST
    else:
        s = y if agree[0] else 1 - y
    u = rng.random()
    occ = int(u < v["p_occ"]) if v["occlusion"] == "full" else int(v["occlusion"] == "partial")
    if shift is True:  # different nuisance range: camera from the side, dimmer and lower light
        cam_az, cam_el = rng.uniform(40, 80), rng.uniform(15, 25)
        light_e, light_az = rng.uniform(1.0, 2.0), rng.uniform(150, 210)
    else:
        cam_az, cam_el = rng.uniform(-20, 20), rng.uniform(25, 40)
        if shift == "light_side":  # side light, from dim to well above the training range
            light_e, light_az = rng.uniform(1.0, 6.0), rng.choice((-1, 1)) * rng.uniform(75, 135)
        elif shift == "light_back":  # test_shift's light with the training camera
            light_e, light_az = rng.uniform(1.0, 2.0), rng.uniform(150, 210)
        else:
            light_e, light_az = rng.uniform(2.5, 4.0), rng.uniform(-60, 60)
    z = dict(
        env=env,
        rho=rho,
        y=y,
        s=s,
        occluded=occ,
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
    if variant == "base":
        return z
    z["shape"] = shape
    # fraction of the object hidden by the box (partial: uniform; full: 0 or 1) and the side it comes from
    z["occ_frac"] = round(rng.random(), 3) if v["occlusion"] == "partial" else float(occ)
    z["occ_side"] = rng.choice((-1, 1))
    z["scale"] = round(rng.uniform(*v["scale"]), 3) if v["scale"] else 1.0
    if variant == "synth02":  # object colour, a second spurious latent (follows the observed label, as s)
        z["c"] = (y if agree[1] else 1 - y) if agree is not None else (y if rng.random() < rho_col else 1 - y)
        z["obj_jitter"] = round(rng.uniform(-0.05, 0.05), 3)
    return z


def sample_synth02_rows(n, seed):
    """synth02: stratified pool (8n images, exact counts per (label, s == y, c == y) cell, shuffled), then test envs."""
    rng = random.Random(seed)
    rho_bg, rho_col = SYNTH02_ENVS["pool"]
    pool = []
    n_label = SYNTH02_POOL_FACTOR * n // 2
    for label in (0, 1):
        for a_bg in (True, False):
            for a_col in (True, False):
                k = round((rho_bg if a_bg else 1 - rho_bg) * (rho_col if a_col else 1 - rho_col) * n_label)
                pool += [
                    sample_latents("pool", rho_bg, False, rng, "synth02", rho_col, label, (a_bg, a_col))
                    for _ in range(k)
                ]
    rng.shuffle(pool)
    rows = []
    for i, z in enumerate(pool):
        z["file"] = os.path.join("images", "pool", f"{i:05d}.png")
        rows.append(z)
    for env, (rb, rc) in SYNTH02_ENVS.items():
        if env == "pool":
            continue
        for i in range(n):
            z = sample_latents(env, rb, False, rng, "synth02", rc)
            z["file"] = os.path.join("images", env, f"{i:05d}.png")
            rows.append(z)
    return rows


def sample_rows(n, seed, variant="base"):
    """All latents in render order; the file name of row ``i`` of an env is ``images/<env>/<i:05d>.png``."""
    if variant == "synth02":
        return sample_synth02_rows(n, seed)
    rng = random.Random(seed)
    rows = []
    for env, (rho, shift) in env_rho(variant).items():
        for i in range(n):
            z = sample_latents(env, rho, shift, rng, variant)
            z["file"] = os.path.join("images", env, f"{i:05d}.png")
            rows.append(z)
    return rows


PROBE_ENVS = {"probe_id": False, "probe_shift": True, "probe_light": "light_back", "probe_side": "light_side"}


def probe_envs(variant):
    return {"probe_id": False} if variant == "synth02" else PROBE_ENVS


def sample_probe_rows(m, seed, variant="base"):
    """Counterfactual probe set: ``m`` latents per probe env, each rendered four times with (shape, background) set to
    every combination and all other latents fixed, so a model's response to one latent is measured with the rest held
    constant. ``y`` is the shape (no label noise); files ``images/<env>/<i:05d>_<shape><s>.png``. synth02: eight
    renders (shape x background x object colour), files ``<i:05d>_<shape><s><c>.png``."""
    rng = random.Random(seed + 1000)  # latents disjoint from the dataset's
    rows = []
    colours = (0, 1) if variant == "synth02" else (None,)
    for env, shift in probe_envs(variant).items():
        for i in range(m):
            z = sample_latents(env, 0.5, shift, rng, variant)
            for shape in (0, 1):
                for s in (0, 1):
                    for c in colours:
                        r = {**z, "pair": i, "shape": shape, "y": shape, "s": s}
                        tag = f"{shape}{s}" if c is None else f"{shape}{s}{c}"
                        if c is not None:
                            r["c"] = c
                        r["file"] = os.path.join("images", env, f"{i:05d}_{tag}.png")
                        rows.append(r)
    return rows


def rows_of(a):
    return sample_probe_rows(a.probe, a.seed, a.variant) if a.probe else sample_rows(a.n, a.seed, a.variant)


def summary(rows, variant="base"):
    ceiling = shape_ceiling(variant)
    print(f"\nvariant {variant}: shape-only ceiling {'n/a (graded)' if ceiling is None else f'{ceiling:.2f}'}")
    print(f"{'env':<15}{'n':>6}{'P(S=Y)':>9}{'P(C=Y)':>9}{'occ':>7}{'noise':>7}{'spurious-only':>15}")
    for env in env_rho(variant):
        r = [x for x in rows if x["env"] == env]
        if not r:
            continue
        agree = sum(x["s"] == x["y"] for x in r) / len(r)
        occ = sum(x["occluded"] for x in r) / len(r)
        noise = sum(x.get("shape", x["y"]) != x["y"] for x in r) / len(r)
        agree_c = sum(x["c"] == x["y"] for x in r) / len(r) if "c" in r[0] else float("nan")
        print(f"{env:<15}{len(r):>6}{agree:>9.2f}{agree_c:>9.2f}{occ:>7.2f}{noise:>7.2f}{agree:>15.2f}")
    print("\nspurious-only = accuracy of 'predict Y = S'. An inverse line needs spurious-only > shape-only in")
    print("distribution, and models that differ in how much they lean on the background.\n")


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
    # Fixed colour management: the default view transform (AgX, Filmic) differs between Blender builds and falls
    # back silently when a build's OCIO config does not load, which changes every pixel.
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

    grey = material("obj", GREY)
    shape_mat = material("shape", GREY)  # the object's own material (synth02 recolours it per image)
    bpy.ops.mesh.primitive_plane_add(size=30)
    bpy.context.object.data.materials.append(material("floor", (0.5, 0.5, 0.5), 0.9))

    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0, 0, 0.5))
    cube = bpy.context.object
    bpy.ops.mesh.primitive_uv_sphere_add(radius=0.55, location=(0, 0, 0.55), segments=48, ring_count=24)
    sphere = bpy.context.object
    bpy.ops.object.shade_smooth()
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0, 0, 0.5))
    rounded = bpy.context.object
    bevel = rounded.modifiers.new("bevel", "BEVEL")
    bevel.width, bevel.segments = 0.25, 8
    bpy.ops.object.shade_smooth()
    bpy.ops.mesh.primitive_cube_add(size=0.8)
    occluder = bpy.context.object
    for o in (cube, sphere, rounded):
        o.data.materials.append(shape_mat)
    occluder.data.materials.append(grey)
    # No shadows or indirect light from the shape: otherwise an occluded object leaks its shape.
    for o in (cube, sphere, rounded):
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
    shapes = dict(cube=(cube, 0.5), sphere=(sphere, 0.55), rounded_cube=(rounded, 0.5))  # (object, rest height)
    for o, _ in shapes.values():
        o.hide_render = True
    obj_col = shape_mat.node_tree.nodes.get("Principled BSDF").inputs["Base Color"]
    return dict(scene=scene, shapes=shapes, occ=occluder, sun=sun, cam=cam, bg=bg_node, obj_col=obj_col)


def render_one(h, z, path, variant="base"):
    import bpy
    from mathutils import Euler, Vector

    v = VARIANTS[variant]
    shape = int(z.get("shape", z["y"]))
    k = float(z.get("scale", 1.0))
    for name, (o, _) in h["shapes"].items():
        o.hide_render = name != v["shapes"][shape]
    obj, rest = h["shapes"][v["shapes"][shape]]
    obj.location = (z["obj_x"], z["obj_y"], rest * k)
    obj.scale = (k, k, k)
    obj.rotation_euler = Euler((0, 0, math.radians(z["obj_rot"])))

    az, el, d = math.radians(z["cam_az"]), math.radians(z["cam_el"]), z["cam_dist"]
    target = Vector((z["obj_x"], z["obj_y"], 0.5 * k))
    offset = Vector((d * math.cos(el) * math.sin(az), -d * math.cos(el) * math.cos(az), d * math.sin(el)))
    cam_loc = target + offset
    h["cam"].location = cam_loc
    rot = (target - cam_loc).to_track_quat("-Z", "Y")
    h["cam"].rotation_euler = rot.to_euler()

    # occluder sits halfway along the camera ray, facing the camera. It looks 1.6 wide at the object's depth and
    # the object about 1.2, so a sideways offset of (1.4 - 1.2 f) / 2 (halfway) hides a fraction f of its width.
    h["occ"].hide_render = not z["occluded"]
    side = 0.0
    if v["occlusion"] == "partial":
        side = int(z["occ_side"]) * (1.4 - 1.2 * float(z["occ_frac"])) / 2 * k
    h["occ"].location = cam_loc + 0.5 * (target - cam_loc) + side * (rot @ Vector((1, 0, 0)))
    h["occ"].rotation_euler = h["cam"].rotation_euler

    h["sun"].data.energy = z["light_energy"]
    h["sun"].rotation_euler = Euler((math.radians(45), 0, math.radians(z["light_az"])))

    r, g, b = (max(0.0, min(1.0, c + z["bg_jitter"])) for c in BG[z["s"]])
    h["bg"].inputs["Color"].default_value = (r, g, b, 1)
    h["bg"].inputs["Strength"].default_value = 1.0
    rgb = GREY
    if "c" in z:
        rgb = tuple(max(0.0, min(1.0, x + float(z["obj_jitter"]))) for x in OBJ[int(z["c"])])
    h["obj_col"].default_value = (*rgb, 1)

    tmp = path + ".tmp.png"  # atomic: an interrupted render never leaves a truncated PNG behind
    h["scene"].render.filepath = tmp
    bpy.ops.render.render(write_still=True)
    os.replace(tmp, path)


def missing(rows, out):
    return [z for z in rows if not os.path.isfile(os.path.join(out, z["file"]))]


def worker_args(a, num_workers, wid):
    args = [
        "--variant",
        a.variant,
        "--out",
        a.out,
        "--n",
        str(a.n),
        "--res",
        str(a.res),
        "--seed",
        str(a.seed),
        "--engine",
        a.engine,
    ]
    args += ["--samples", str(a.samples), "--threads-per-worker", str(a.threads_per_worker)]
    args += ["--num-workers", str(num_workers), "--worker-id", str(wid), "--probe", str(a.probe)]
    return args + (["--no-denoise"] if a.no_denoise else [])


def run_workers(launcher, a, rows, num_workers):
    """Render ``rows`` with ``num_workers`` processes started by ``launcher(args)``; progress from files on disk."""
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
    """Worker body (inside Blender / bpy): render this worker's share of the missing images."""
    h = build_scene(a.res, a.engine, a.samples, not a.no_denoise, a.threads_per_worker if a.num_workers > 1 else 0)
    shard = missing(rows[a.worker_id :: a.num_workers], a.out)  # fixed shards: workers may start at different times
    for k, z in enumerate(shard):
        render_one(h, z, os.path.abspath(os.path.join(a.out, z["file"])), a.variant)
        if k % 100 == 0:
            print(f"[worker {a.worker_id}] {k}/{len(shard)} {z['file']}", flush=True)


def write_metadata(a, rows, backend):
    os.makedirs(a.out, exist_ok=True)
    for env in probe_envs(a.variant) if a.probe else env_rho(a.variant):
        os.makedirs(os.path.join(a.out, "images", env), exist_ok=True)
    meta_path = os.path.join(a.out, "meta.json")
    meta = dict(
        n=a.n,
        res=a.res,
        seed=a.seed,
        engine=a.engine,
        samples=a.samples,
        denoise=not a.no_denoise,
        variant=a.variant,
        variant_settings=VARIANTS[a.variant],
        envs=envs_of(a.variant),
        bg=BG,
        obj=OBJ if a.variant == "synth02" else None,
        probe=a.probe,
        backend=backend,
    )
    if os.path.isfile(meta_path):
        with open(meta_path) as f:
            old = json.load(f)
        new = json.loads(json.dumps(meta))
        old.setdefault("variant", "base")  # renders from before the variants
        keys = ("variant", "n", "res", "seed", "engine", "samples", "denoise", "probe")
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
            summary(rows, a.variant)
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

    if a.blender or bpy is None:  # delegate everything to a Blender binary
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
        summary(rows, a.variant)


if __name__ == "__main__":
    main()
