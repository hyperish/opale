"""The Cornell box of crates/opale/examples/cornell, rendered by Blender Cycles (compare.py runs it).

Run:
  Blender -b --factory-startup --python-exit-code 1 --log "render,cycles" --python cycles.py -- \
      --out DIR --width 1280 --height 720 --metalrt ON|OFF --bounces 8 \
      --jobs "spp:seed,spp:seed,..." [--warmup]

ThreeRT is +Y up, metres; Blender is +Z up: (x, y, z) -> (x, -z, y).
Every job is rendered in this process after one warm-up render with the same settings, so that kernel
compilation (and the specialised kernels Cycles swaps in during a first render) stays out of the timed renders.
Writes DIR/cycles-<spp>-<seed>.pfm (linear RGB, bottom-up rows, PF header with scale -1.0) and
DIR/cycles-<spp>-<seed>.json with Cycles' own render time (scene sync and BVH excluded) and the wall time of the
render call.
"""

import argparse
import json
import math
import os
import sys
import time

import bpy

argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--width", type=int, default=1280)
ap.add_argument("--height", type=int, default=720)
ap.add_argument("--metalrt", choices=["ON", "OFF"], default="ON")
ap.add_argument("--bounces", type=int, default=8, help="scattering events, as opale and ThreeRT count them")
ap.add_argument("--jobs", required=True)
args, _ = ap.parse_known_args(argv)
os.makedirs(args.out, exist_ok=True)

bpy.ops.wm.read_factory_settings(use_empty=True)

# Device: Metal only, MetalRT stated, never a silent CPU fallback.
prefs = bpy.context.preferences.addons["cycles"].preferences
prefs.compute_device_type = "METAL"
prefs.refresh_devices()
for d in prefs.devices:
    d.use = d.type == "METAL"
prefs.metalrt = args.metalrt
assert prefs.has_active_device(), "no Metal device"
devices = [d.name for d in prefs.devices if d.use]

scene = bpy.context.scene
scene.render.engine = "CYCLES"
c = scene.cycles
c.device = "GPU"

# Raw track: no denoiser, no adaptive sampling, no clamp, no glossy filter, no time limit.
c.use_denoising = False
c.use_preview_denoising = False
c.use_adaptive_sampling = False
c.sample_clamp_direct = 0.0
c.sample_clamp_indirect = 0.0
c.blur_glossy = 0.0
c.time_limit = 0.0
c.use_animated_seed = False
c.caustics_reflective = True
c.caustics_refractive = True
# Cycles counts bounces after the first hit: 0 is direct light only, which is one scattering event in opale.
b = max(args.bounces - 1, 0)
c.max_bounces = b
c.diffuse_bounces = b
c.glossy_bounces = b
c.transmission_bounces = b
c.volume_bounces = 0
c.transparent_max_bounces = b

r = scene.render
r.resolution_x = args.width
r.resolution_y = args.height
r.resolution_percentage = 100
r.pixel_aspect_x = 1
r.pixel_aspect_y = 1
r.film_transparent = False
c.pixel_filter_type = "BOX"
c.film_exposure = 1.0
r.use_persistent_data = False
s = r.image_settings
s.file_format = "OPEN_EXR"
s.color_depth = "32"
s.exr_codec = "NONE"
s.color_mode = "RGB"

# Black world.
world = bpy.data.worlds.new("black")
world.use_nodes = True
bg = world.node_tree.nodes.get("Background")
bg.inputs["Color"].default_value = (0, 0, 0, 1)
bg.inputs["Strength"].default_value = 0.0
scene.world = world


def lambert(name, rgb):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    d = nt.nodes.new("ShaderNodeBsdfDiffuse")
    d.inputs["Color"].default_value = (*rgb, 1)
    d.inputs["Roughness"].default_value = 0.0  # Lambert, not Oren-Nayar
    nt.links.new(d.outputs["BSDF"], out.inputs["Surface"])
    return m


def to_b(p):
    x, y, z = p
    return (x, -z, y)


def box(name, w, h, d, pos, rot_y, mat):
    """A three.js BoxGeometry(w, h, d) at pos, turned by rot_y about +Y (ThreeRT's axes)."""
    hx, hy, hz = w / 2, h / 2, d / 2
    cs, sn = math.cos(rot_y), math.sin(rot_y)
    corners = []
    for sx in (-1, 1):
        for sy in (-1, 1):
            for sz in (-1, 1):
                x, y, z = sx * hx, sy * hy, sz * hz
                # Rotation about +Y, right-handed: x' = cos x + sin z, z' = -sin x + cos z.
                x, z = cs * x + sn * z, -sn * x + cs * z
                corners.append(to_b((x + pos[0], y + pos[1], z + pos[2])))
    # Index = 4*ix + 2*iy + iz. Faces with outward normals (counterclockwise seen from outside, in ThreeRT axes;
    # the axis swap is a proper rotation, so orientation is kept).
    faces = [
        (4, 6, 7, 5),  # +x
        (0, 1, 3, 2),  # -x
        (2, 3, 7, 6),  # +y
        (0, 4, 5, 1),  # -y
        (1, 5, 7, 3),  # +z
        (0, 2, 6, 4),  # -z
    ]
    me = bpy.data.meshes.new(name)
    me.from_pydata(corners, [], faces)
    me.update()
    ob = bpy.data.objects.new(name, me)
    ob.data.materials.append(mat)
    scene.collection.objects.link(ob)
    return ob


white = lambert("white", (0.73, 0.73, 0.73))
red = lambert("red", (0.63, 0.065, 0.05))
green = lambert("green", (0.14, 0.45, 0.091))
t = 0.2
box("floor", 2 + 2 * t, t, 2 + t, (0, -t / 2, -t / 2), 0, white)
box("ceiling", 2 + 2 * t, t, 2 + t, (0, 2 + t / 2, -t / 2), 0, white)
box("back", 2 + 2 * t, 2, t, (0, 1, -1 - t / 2), 0, white)
box("left", t, 2, 2, (-1 - t / 2, 1, 0), 0, red)
box("right", t, 2, 2, (1 + t / 2, 1, 0), 0, green)
box("tall_box", 0.6, 1.2, 0.6, (-0.33, 0.6, -0.28), 0.28, white)
box("short_box", 0.6, 0.6, 0.6, (0.35, 0.3, 0.32), -0.3, white)

# The light: ThreeRT draws its RectAreaLight as a visible, one-sided emissive card 1 mm below the light, 0.5 m
# along X and 0.4 m along Z, facing -Y, with radiance color x intensity in nits, shown at 2^-EV100 (EV100 8).
# The same card here: emission on the front, black on the back, no BSDF (a path that hits it ends there).
L = [v * 18000.0 / 256.0 for v in (1.0, 0.85, 0.65)]
y = 1.994
quad = [to_b(p) for p in ((-0.25, y, -0.2), (0.25, y, -0.2), (0.25, y, 0.2), (-0.25, y, 0.2))]
me = bpy.data.meshes.new("light")
# In Blender's axes the corners are (-x,+y), (+x,+y), (+x,-y), (-x,-y): clockwise seen from above, so the normal
# is -Z (checked below).
me.from_pydata(quad, [], [(0, 1, 2, 3)])
me.update()
lm = bpy.data.materials.new("light")
lm.use_nodes = True
nt = lm.node_tree
nt.nodes.clear()
out = nt.nodes.new("ShaderNodeOutputMaterial")
em = nt.nodes.new("ShaderNodeEmission")
em.inputs["Color"].default_value = (L[0], L[1], L[2], 1)
em.inputs["Strength"].default_value = 1.0
geo = nt.nodes.new("ShaderNodeNewGeometry")
mix = nt.nodes.new("ShaderNodeMixShader")
dark = nt.nodes.new("ShaderNodeEmission")
dark.inputs["Strength"].default_value = 0.0
nt.links.new(geo.outputs["Backfacing"], mix.inputs["Fac"])
nt.links.new(em.outputs["Emission"], mix.inputs[1])
nt.links.new(dark.outputs["Emission"], mix.inputs[2])
nt.links.new(mix.outputs["Shader"], out.inputs["Surface"])
lm.cycles.emission_sampling = "FRONT"
lo = bpy.data.objects.new("light", me)
lo.data.materials.append(lm)
scene.collection.objects.link(lo)
# Check the card faces down.
n = lo.data.polygons[0].normal
assert n.z < -0.99, f"light normal {tuple(n)}"

# Camera: vertical FOV 39 degrees, at (0, 1, 3.9) looking at (0, 1, 0).
cd = bpy.data.cameras.new("camera")
cd.sensor_fit = "VERTICAL"
cd.angle_y = math.radians(39.0)
cd.clip_start = 0.05
cd.clip_end = 100
cam = bpy.data.objects.new("camera", cd)
cam.location = to_b((0, 1, 3.9))
cam.rotation_euler = (math.radians(90.0), 0.0, 0.0)  # looks along +Y (ThreeRT's -Z), Z up
scene.collection.objects.link(cam)
scene.camera = cam

import numpy  # bundled with Blender

working = getattr(getattr(bpy.data, "colorspace", None), "working_space", "unknown")


def render(spp, seed, name):
    c.samples = spp
    c.seed = seed
    exr = os.path.join(args.out, name + ".exr")
    r.filepath = exr
    t0 = time.perf_counter()
    bpy.ops.render.render(write_still=True)
    wall = time.perf_counter() - t0
    # Cycles' own times: render_time excludes scene sync, BVH and kernel loading.
    img = bpy.data.images.load(exr)
    w, h = img.size
    px = numpy.empty(w * h * 4, dtype=numpy.float32)
    img.pixels.foreach_get(px)  # bottom row first, RGBA, linear: PFM's row order
    bpy.data.images.remove(img)
    return wall, w, h, px


# Cycles logs its own render time at INFO under the "cycles" logger ("Render time (without synchronization)");
# the harness runs Blender with --log "render,cycles" and reads it between the job markers below.
jobs = [tuple(int(v) for v in j.split(":")) for j in args.jobs.split(",") if j]
first = jobs[0]
print(f"CORNELL devices={devices} metalrt={prefs.metalrt} bounces={args.bounces} size={args.width}x{args.height} working={working}", flush=True)
# Warm-up: the first job's settings, rendered once and thrown away.
print("CORNELL warmup begin", flush=True)
render(first[0], first[1] + 1000003, "warmup")
print("CORNELL warmup end", flush=True)
for spp, seed in jobs:
    name = f"cycles-{spp}-{seed}"
    print(f"CORNELL job begin {name}", flush=True)
    wall, w, h, px = render(spp, seed, name)
    a = px.reshape(h, w, 4)[:, :, :3]
    with open(os.path.join(args.out, name + ".pfm"), "wb") as f:
        f.write(f"PF\n{w} {h}\n-1.0\n".encode())
        f.write(a.astype("<f4").tobytes())
    os.remove(os.path.join(args.out, name + ".exr"))
    with open(os.path.join(args.out, name + ".json"), "w") as f:
        json.dump({"spp": spp, "seed": seed, "wall_s": wall, "metalrt": prefs.metalrt, "devices": devices, "bounces": args.bounces}, f)
    print(f"CORNELL job end {name} wall={wall:.4f}", flush=True)
