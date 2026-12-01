#!/usr/bin/env python3
"""Builds the ocean sample for the browser and serves it on this machine.

    python3 crates/opale/examples/ocean/run.py
    python3 crates/opale/examples/ocean/run.py --port 8377 --no-open

Needs the `wasm32-unknown-unknown` target of Rust and `wasm-bindgen` of the
locked wasm-bindgen version:

    rustup target add wasm32-unknown-unknown
    cargo install wasm-bindgen-cli --version 0.2.130 --locked
"""

import argparse
import functools
import http.server
import pathlib
import shutil
import subprocess
import sys
import webbrowser

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[3]
SITE = ROOT / "target" / "ocean-site"


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--port", type=int, default=8377, help="the port to serve on (8377)")
    parser.add_argument("--no-open", action="store_true", help="do not open a browser")
    parser.add_argument("--build-only", action="store_true", help="build the page and stop")
    options = parser.parse_args()

    if not shutil.which("wasm-bindgen"):
        sys.exit("wasm-bindgen was not found; see the top of this script")
    build = ["cargo", "build", "-p", "opale", "--example", "ocean", "--release", "--locked",
             "--target", "wasm32-unknown-unknown"]
    subprocess.run(build, cwd=ROOT, check=True)
    program = ROOT / "target" / "wasm32-unknown-unknown" / "release" / "examples" / "ocean.wasm"
    SITE.mkdir(parents=True, exist_ok=True)
    bind = ["wasm-bindgen", "--target", "web", "--no-typescript", "--out-dir", str(SITE / "pkg"), str(program)]
    subprocess.run(bind, check=True)
    shutil.copyfile(HERE / "index.html", SITE / "index.html")
    if options.build_only:
        print(f"built {SITE}")
        return

    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(SITE))
    # WebGPU needs a secure context, which a page on this machine's own address is.
    with http.server.ThreadingHTTPServer(("127.0.0.1", options.port), handler) as server:
        address = f"http://127.0.0.1:{options.port}/"
        print(f"the ocean is at {address} (Ctrl+C stops it)")
        if not options.no_open:
            webbrowser.open(address)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
