"""Measures opale, Blender Cycles and ThreeRT on the same Cornell box (docs/05-implementation-plan.md, "단기 목표").

  python3 crates/opale/examples/cornell/compare.py refs     # converged renders: 2 seeds x 4096 spp, 64 bounces
  python3 crates/opale/examples/cornell/compare.py sweep    # 1..1024 spp x 5 seeds, 8 bounces, timed
  python3 crates/opale/examples/cornell/compare.py table    # FLIP against the common reference, time to a target

`opale` renders with opale's defaults: the Sobol sequence, and the adapter's hardware ray tracing where it offers
ray queries. `opale-compute` takes the WebGPU fallback (`--tracing compute`), and `opale-random` independent random
numbers (`--sequence random`). The converged opale renders use the defaults.

Needs, besides `cargo build --release -p opale --example cornell`:
- BLENDER: the Blender executable (tested with 5.3.0, macOS arm64).
- THREERT: a ThreeRT checkout with `renderer/target/release/threert-render` built and `threert/cornell-lambert.ts`
  from this folder copied to its `scenes/` and bundled (`node tools/build-scenes.ts cornell-lambert`).
- OPALE_COMPARE: where images and times go (default `.compare` at the repository root).
- OPALE_COMPARE_REFS: the folder `table` reads the converged renders and `common.pfm` from (default the `refs` folder of
  OPALE_COMPARE), so that a new sweep can be scored against a stored reference without rendering it again.
A renderer whose variable is unset is skipped. Run on a quiet machine: renders run one at a time, and the times are
what each renderer measures of its sampling (opale: first batch to last, scene on the GPU and kernels compiled;
Cycles: "Render time (without synchronization)"; ThreeRT: `trace_ms`).
"""

import array
import json
import math
import os
import re
import statistics
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "../../../.."))
TARGET = os.environ.get("CARGO_TARGET_DIR", os.path.join(ROOT, "target"))
OPALE = os.path.join(TARGET, "release/examples/cornell")
OUT = os.path.abspath(os.environ.get("OPALE_COMPARE", os.path.join(ROOT, ".compare")))
REFS = os.path.abspath(os.environ.get("OPALE_COMPARE_REFS", os.path.join(OUT, "refs")))
BLENDER = os.environ.get("BLENDER")
THREERT = os.environ.get("THREERT")
W, H = 1280, 720
EV100 = 8.0  # ThreeRT's camera exposure; opale and Cycles take the light at 2^-8 of its nits directly

SPPS = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024]
SEEDS = [1, 2, 3, 4, 5]
REF_SPP, REF_SEEDS, REF_BOUNCES, BOUNCES = 4096, [101, 102], 64, 8

# name: (renderer, options); the converged renders come from the first configuration of each renderer.
CONFIGS = {
    "opale": ("opale", {}),
    "opale-compute": ("opale", {"tracing": "compute"}),
    "opale-random": ("opale", {"sequence": "random"}),
    "cycles-metalrt": ("cycles", {"metalrt": "ON"}),
    "cycles-bvh2": ("cycles", {"metalrt": "OFF"}),
    "threert-hwrt": ("threert", {"hwrt": True}),
    "threert-sw": ("threert", {"hwrt": False}),
}


def available(config):
    kind = CONFIGS[config][0]
    return kind == "opale" or (kind == "cycles" and BLENDER) or (kind == "threert" and THREERT)


def env():
    return {k: v for k, v in os.environ.items() if not k.startswith(("THREERT_", "CYCLES_", "OPALE_ADAPTER"))}


def read_pfm(path):
    data = open(path, "rb").read()
    at = 0
    for _ in range(3):
        at = data.index(b"\n", at) + 1
    pixels = array.array("f")
    pixels.frombytes(data[at:])
    return data[:at], pixels


def run_opale(out, jobs, bounces, sequence, tracing):
    cmd = [OPALE, "render", "--out", out, "--width", str(W), "--height", str(H), "--bounces", str(bounces),
           "--jobs", ",".join(f"{s}:{d}" for s, d in jobs)]
    if sequence:
        cmd += ["--sequence", sequence]
    if tracing:
        cmd += ["--tracing", tracing]
    subprocess.run(cmd, check=True, env=env())
    for spp, seed in jobs:
        path = os.path.join(out, f"opale-{spp}-{seed}.json")
        times = json.load(open(path))
        times["time_ms"] = times["sampling_ms"]
        json.dump(times, open(path, "w"))


def run_cycles(out, jobs, bounces, metalrt):
    log = os.path.join(out, f"cycles-{jobs[0][0]}-{jobs[0][1]}.log")
    cmd = [BLENDER, "-b", "--factory-startup", "--python-exit-code", "1", "--log", "render,cycles",
           "--python", os.path.join(HERE, "cycles.py"), "--", "--out", out, "--width", str(W), "--height", str(H),
           "--metalrt", metalrt, "--bounces", str(bounces), "--jobs", ",".join(f"{s}:{d}" for s, d in jobs)]
    with open(log, "w") as f:
        subprocess.run(cmd, check=True, stdout=f, stderr=subprocess.STDOUT, env=env())
    text = open(log).read()
    for spp, seed in jobs:
        name = f"cycles-{spp}-{seed}"
        block = text.split(f"CORNELL job begin {name}\n", 1)[1].split(f"CORNELL job end {name}", 1)[0]
        render = float(re.search(r"Render time \(without synchronization\): ([0-9.]+)", block).group(1))
        total = float(re.search(r"Total render time: ([0-9.]+)", block).group(1))
        path = os.path.join(out, name + ".json")
        times = json.load(open(path))
        times.update({"render_s": render, "total_s": total, "time_ms": render * 1e3})
        json.dump(times, open(path, "w"))


def run_threert(out, jobs, bounces, hwrt):
    binary = os.path.join(THREERT, "renderer/target/release/threert-render")
    bundle = os.path.join(THREERT, "out/bundles/cornell-lambert.js")
    override = json.dumps({"native": {"clampIndirect": 1e30, "maxBounces": bounces}})
    for spp, seed in jobs:
        name = f"threert-{spp}-{seed}"
        e = env()
        e["THREERT_SEED"] = str(seed)
        if not hwrt:
            e["THREERT_HWRT"] = "0"
        raw, stats = os.path.join(out, name + ".raw"), os.path.join(out, name + ".stats.json")
        png = os.path.join(out, name + ".png")
        subprocess.run([binary, "render", bundle, "--assets", THREERT, "--presets", os.path.join(THREERT, "presets"),
                        "-o", png, "--hdr", raw, "--stats", stats, "--spp", str(spp), "--width", str(W),
                        "--height", str(H), "--no-denoise", "--override", override],
                       check=True, cwd=THREERT, env=e, stdout=subprocess.DEVNULL)
        s = json.load(open(stats))
        assert s["denoise"] == "none" and s["hwrt"] == hwrt and s["ev100"] == EV100, s
        pixels = array.array("f")
        pixels.frombytes(open(raw, "rb").read())
        assert len(pixels) == W * H * 3, len(pixels)
        pixels = array.array("f", (v * 2.0 ** -EV100 for v in pixels))
        row = W * 3
        with open(os.path.join(out, name + ".pfm"), "wb") as f:
            f.write(f"PF\n{W} {H}\n-1.0\n".encode())
            for r in range(H - 1, -1, -1):  # ThreeRT writes the top row first, PFM the bottom row
                f.write(pixels[r * row:(r + 1) * row].tobytes())
        os.remove(raw)
        os.remove(png)
        t = s["timings_ms"]
        json.dump({"spp": spp, "seed": seed, "bounces": bounces, "hwrt": s["hwrt"], "adapter": s["adapter"],
                   "trace_ms": t["trace_ms"], "total_ms": t["total_ms"], "time_ms": t["trace_ms"]},
                  open(os.path.join(out, name + ".json"), "w"))


def render(config, jobs, bounces, out):
    os.makedirs(out, exist_ok=True)
    kind, opts = CONFIGS[config]
    if kind == "opale":
        run_opale(out, jobs, bounces, opts.get("sequence"), opts.get("tracing"))
    elif kind == "cycles":
        run_cycles(out, jobs, bounces, opts["metalrt"])
    else:
        run_threert(out, jobs, bounces, opts["hwrt"])


def flips(ref, tests):
    r = subprocess.run([OPALE, "flip", ref, *tests], check=True, capture_output=True, text=True)
    return {line.split("\t")[0]: float(line.split("\t")[1]) for line in r.stdout.splitlines()}


def refs():
    made = []
    for config in ["opale", "cycles-metalrt", "threert-hwrt"]:
        if available(config):
            render(config, [(REF_SPP, s) for s in REF_SEEDS], REF_BOUNCES, os.path.join(OUT, "refs", config))
            made.append(config)
    # The common reference: the mean of every converged render. `table` checks that they agree.
    total = None
    for config in made:
        prefix = CONFIGS[config][0]
        for seed in REF_SEEDS:
            header, pixels = read_pfm(os.path.join(OUT, "refs", config, f"{prefix}-{REF_SPP}-{seed}.pfm"))
            total = pixels if total is None else array.array("f", (a + b for a, b in zip(total, pixels)))
    n = len(made) * len(REF_SEEDS)
    with open(os.path.join(OUT, "refs", "common.pfm"), "wb") as f:
        f.write(header + array.array("f", (v / n for v in total)).tobytes())


def sweep():
    for config in CONFIGS:
        if available(config):
            # Seeds outer, so that a slow drift of the machine spreads over every sample count.
            render(config, [(spp, seed) for seed in SEEDS for spp in SPPS], BOUNCES, os.path.join(OUT, "sweep", config))


def table(targets):
    common = os.path.join(REFS, "common.pfm")
    print(f"Converged renders (4096 spp, 64 bounces) in {REFS}: FLIP between seeds, and against the common reference")
    for config in ["opale", "cycles-metalrt", "threert-hwrt"]:
        d = os.path.join(REFS, config)
        if os.path.isdir(d):
            prefix = CONFIGS[config][0]
            a, b = (os.path.join(d, f"{prefix}-{REF_SPP}-{s}.pfm") for s in REF_SEEDS)
            print(f"  {config}: seeds {flips(a, [b])[b]:.4f}, common {flips(common, [a])[a]:.4f}")
    result = {}
    for config in CONFIGS:
        d = os.path.join(OUT, "sweep", config)
        if not os.path.isdir(d):
            continue
        prefix = CONFIGS[config][0]
        names = [os.path.join(d, f"{prefix}-{spp}-{seed}.pfm") for spp in SPPS for seed in SEEDS]
        f = flips(common, names)
        rows = []
        for spp in SPPS:
            fs = [f[os.path.join(d, f"{prefix}-{spp}-{seed}.pfm")] for seed in SEEDS]
            ts = [json.load(open(os.path.join(d, f"{prefix}-{spp}-{seed}.json")))["time_ms"] for seed in SEEDS]
            rows.append({"spp": spp, "flip": statistics.median(fs), "flip_range": [min(fs), max(fs)],
                         "ms": statistics.median(ts), "ms_range": [min(ts), max(ts)]})
        per = statistics.median([r["ms"] / r["spp"] for r in rows if r["spp"] >= 256])
        reach = {}
        for target in targets:
            reach[target] = None
            for a, b in zip(rows, rows[1:]):
                if a["flip"] > target >= b["flip"]:
                    # Interpolated on log-log axes between the two counts around the target.
                    k = (math.log(target) - math.log(a["flip"])) / (math.log(b["flip"]) - math.log(a["flip"]))
                    spp = math.exp(math.log(a["spp"]) + k * (math.log(b["spp"]) - math.log(a["spp"])))
                    ms = math.exp(math.log(a["ms"]) + k * (math.log(b["ms"]) - math.log(a["ms"])))
                    reach[target] = {"spp": spp, "ms": ms, "samples_ms": spp * per}
                    break
        result[config] = {"rows": rows, "ms_per_spp": per, "reach": reach}
    json.dump({c: {**v, "reach": {str(k): r for k, r in v["reach"].items()}} for c, v in result.items()},
              open(os.path.join(OUT, "table.json"), "w"), indent=1)
    configs = list(result)
    print("\n| spp | " + " | ".join(configs) + " |\n|---:|" + "---:|" * len(configs))
    for i, spp in enumerate(SPPS):
        print(f"| {spp} | " + " | ".join(f"{result[c]['rows'][i]['flip']:.4f} · {result[c]['rows'][i]['ms']:.0f} ms"
                                         for c in configs) + " |")
    print("\n| | " + " | ".join(configs) + " |\n|---|" + "---:|" * len(configs))
    print("| ms per sample | " + " | ".join(f"{result[c]['ms_per_spp']:.2f}" for c in configs) + " |")
    for target in targets:
        cell = lambda r: "not reached" if r is None else f"{r['spp']:.0f} spp · {r['ms']:.0f} ms ({r['samples_ms']:.0f})"
        print(f"| FLIP {target} | " + " | ".join(cell(result[c]["reach"][target]) for c in configs) + " |")


def main():
    if not os.path.exists(OPALE):
        raise SystemExit(f"build it first: cargo build --release -p opale --example cornell ({OPALE})")
    what = sys.argv[1] if len(sys.argv) > 1 else ""
    if what == "refs":
        refs()
    elif what == "sweep":
        sweep()
    elif what == "table":
        table([float(t) for t in sys.argv[2:]] or [0.05, 0.03, 0.02])
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
