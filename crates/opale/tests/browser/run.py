#!/usr/bin/env python3
"""Runs the browser tests and compares what the browser drew.

The tests run as WebAssembly in a browser, where the FLIP metric is not
available. So the page posts each image it renders to a small server in this
script, and a native test compares the posted images with the reference
images afterwards.

    python3 crates/opale/tests/browser/run.py            # Chrome on SwiftShader, as CI
    python3 crates/opale/tests/browser/run.py --gpu      # Chrome on the machine's GPU
    python3 crates/opale/tests/browser/run.py --browser firefox
    python3 crates/opale/tests/browser/run.py --browser safari
    python3 crates/opale/tests/browser/run.py --write-references
    python3 crates/opale/tests/browser/run.py --gpu -- --include-ignored the_largest

Chrome runs headless. Firefox and Safari open a window and use the machine's
GPU: Firefox 161 on macOS gave no WebGPU adapter when headless, and Safari has
no headless mode. Safari needs "Allow remote automation" turned on once
(`safaridriver --enable`). Set FIREFOX if Firefox is not where the system
installs it. Arguments after `--` go to the browser tests.

`--write-references` renders the reference images instead and writes them to
`crates/opale/tests/references/`; only Chrome on SwiftShader draws them. Set
CHROMEDRIVER, GECKODRIVER or SAFARIDRIVER if the driver is not on PATH. Needs
`wasm-bindgen-test-runner` of the locked wasm-bindgen version.
"""

import argparse
import http.server
import json
import os
import pathlib
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import threading

HERE = pathlib.Path(__file__).resolve().parent
REFERENCES = HERE.parent / "references"
NAME = re.compile(r"^/([a-z]+\.pfm)$")
LARGEST = 64 << 20
# The variable that names each browser's driver, and the driver's file name.
DRIVERS = {
    "chrome": ("CHROMEDRIVER", "chromedriver"),
    "firefox": ("GECKODRIVER", "geckodriver"),
    "safari": ("SAFARIDRIVER", "safaridriver"),
}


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


def firefox_with_a_window(directory):
    """Writes the capabilities that make the driver start Firefox with a window.

    The test runner always asks Firefox to run headless, and headless Firefox
    161 on macOS gave no WebGPU adapter. So the driver starts a wrapper that
    drops the flag.
    """
    installed = "/Applications/Firefox.app/Contents/MacOS/firefox" if sys.platform == "darwin" else shutil.which("firefox")
    firefox = os.environ.get("FIREFOX") or installed
    if not firefox or not os.path.exists(firefox):
        sys.exit("Firefox was not found; set FIREFOX to its program")
    wrapper = directory / "firefox-with-a-window"
    wrapper.write_text(
        "#!/bin/sh\n"
        "for argument do\n"
        "  shift\n"
        '  [ "$argument" = "-headless" ] || [ "$argument" = "--headless" ] || set -- "$@" "$argument"\n'
        "done\n"
        f'exec {shlex.quote(firefox)} "$@"\n'
    )
    wrapper.chmod(0o755)
    capabilities = directory / "webdriver-firefox.json"
    options = {"binary": str(wrapper), "prefs": {"dom.webgpu.enabled": True}}
    capabilities.write_text(json.dumps({"moz:firefoxOptions": options}))
    return capabilities


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--browser", choices=sorted(DRIVERS), default="chrome", help="the browser to run in")
    parser.add_argument("--gpu", action="store_true", help="in Chrome, use the machine's GPU instead of SwiftShader")
    parser.add_argument("--write-references", action="store_true", help="render and write the reference images")
    parser.add_argument("--release", action="store_true", help="build the tests with optimization, for measurements")
    parser.add_argument("tests", nargs="*", help="arguments for the browser tests, after --")
    options = parser.parse_args()
    if options.browser != "chrome" and (options.gpu or options.write_references):
        parser.error("--gpu and --write-references are for Chrome")

    with tempfile.TemporaryDirectory() as temporary, tempfile.TemporaryDirectory() as scratch:
        images = REFERENCES if options.write_references else pathlib.Path(temporary)
        server = sink(images)
        environment = dict(os.environ)
        environment["OPALE_IMAGE_SINK"] = f"http://127.0.0.1:{server.server_address[1]}"
        environment["OPALE_IMAGE_ROLE"] = "reference" if options.write_references else "test"
        # The runner takes the first driver it finds, so leave it only one.
        variable, program = DRIVERS[options.browser]
        driver = environment.get(variable) or shutil.which(program)
        if not driver:
            sys.exit(f"{program} is not on PATH; set {variable}")
        for other, _ in DRIVERS.values():
            environment.pop(other, None)
        environment[variable] = driver
        if options.browser == "chrome":
            flags = HERE / ("webdriver-gpu.json" if options.gpu else "webdriver-swiftshader.json")
            environment.setdefault("WASM_BINDGEN_TEST_WEBDRIVER_JSON", str(flags))
        elif options.browser == "firefox":
            flags = firefox_with_a_window(pathlib.Path(scratch))
            environment["WASM_BINDGEN_TEST_WEBDRIVER_JSON"] = str(flags)
        else:
            environment.pop("WASM_BINDGEN_TEST_WEBDRIVER_JSON", None)
        # The runner gives up on the whole run after this many seconds.
        environment.setdefault("WASM_BINDGEN_TEST_TIMEOUT", "3600")
        browser = ["cargo", "test", "--target", "wasm32-unknown-unknown", "-p", "opale", "--test", "web", "--locked"]
        if options.release:
            browser.append("--release")
        browser.append("--")
        if options.write_references:
            browser.append("the_reference_scenes_render_in_the_browser")
        browser.append("--nocapture")
        browser.extend(options.tests)
        status = subprocess.run(browser, env=environment).returncode
        # A run that picks its own tests may not draw the images to compare.
        if status != 0 or options.write_references or options.tests:
            return status
        environment["OPALE_BROWSER_IMAGES"] = str(images)
        compare = ["cargo", "test", "-p", "opale", "--test", "references", "--locked", "--",
                   "--ignored", "--exact", "the_images_from_the_browser_match_the_reference_images", "--nocapture"]
        return subprocess.run(compare, env=environment).returncode


if __name__ == "__main__":
    sys.exit(main())
