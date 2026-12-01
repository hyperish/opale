#!/usr/bin/env python3
"""Runs the browser tests and compares what the browser drew.

The tests run as WebAssembly in headless Chrome, where the FLIP metric is not
available. So the page posts each image it renders to a small server in this
script, and a native test compares the posted images with the reference
images afterwards.

    python3 crates/opale/tests/browser/run.py            # SwiftShader, as CI
    python3 crates/opale/tests/browser/run.py --gpu      # the machine's GPU
    python3 crates/opale/tests/browser/run.py --write-references

`--write-references` renders the reference images instead and writes them to
`crates/opale/tests/references/`. Set CHROMEDRIVER if chromedriver is not on
PATH. Needs `wasm-bindgen-test-runner` of the locked wasm-bindgen version.
"""

import argparse
import http.server
import os
import pathlib
import re
import subprocess
import sys
import tempfile
import threading

HERE = pathlib.Path(__file__).resolve().parent
REFERENCES = HERE.parent / "references"
NAME = re.compile(r"^/([a-z]+\.pfm)$")
LARGEST = 64 << 20


def sink(directory):
    """Serves POST /<name>.pfm on a free loopback port, writing to `directory`."""

    class Handler(http.server.BaseHTTPRequestHandler):
        def reply(self, status):
            self.send_response(status)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "*")
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_OPTIONS(self):
            self.reply(204)

        def do_POST(self):
            name = NAME.match(self.path)
            length = int(self.headers.get("Content-Length", "0"))
            if not name or not 0 < length <= LARGEST:
                self.reply(400)
                return
            (directory / name.group(1)).write_bytes(self.rfile.read(length))
            self.reply(204)

        def log_message(self, *_):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--gpu", action="store_true", help="use the machine's GPU instead of SwiftShader")
    parser.add_argument("--write-references", action="store_true", help="render and write the reference images")
    options = parser.parse_args()

    with tempfile.TemporaryDirectory() as temporary:
        images = REFERENCES if options.write_references else pathlib.Path(temporary)
        server = sink(images)
        environment = dict(os.environ)
        environment["OPALE_IMAGE_SINK"] = f"http://127.0.0.1:{server.server_address[1]}"
        environment["OPALE_IMAGE_ROLE"] = "reference" if options.write_references else "test"
        flags = "webdriver-gpu.json" if options.gpu else "webdriver-swiftshader.json"
        environment.setdefault("WASM_BINDGEN_TEST_WEBDRIVER_JSON", str(HERE / flags))
        # The runner gives up on the whole run after this many seconds.
        environment.setdefault("WASM_BINDGEN_TEST_TIMEOUT", "3600")
        browser = ["cargo", "test", "--target", "wasm32-unknown-unknown", "-p", "opale", "--test", "web", "--locked", "--"]
        if options.write_references:
            browser.append("the_reference_scenes_render_in_the_browser")
        browser.append("--nocapture")
        status = subprocess.run(browser, env=environment).returncode
        if status != 0 or options.write_references:
            return status
        environment["OPALE_BROWSER_IMAGES"] = str(images)
        compare = ["cargo", "test", "-p", "opale", "--test", "references", "--locked", "--",
                   "--ignored", "--exact", "the_images_from_the_browser_match_the_reference_images", "--nocapture"]
        return subprocess.run(compare, env=environment).returncode


if __name__ == "__main__":
    sys.exit(main())
