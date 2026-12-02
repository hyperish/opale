// ThreeRT's scenes/cornell-box.ts (https://github.com/meshy-dev/ThreeRT, MIT License, Copyright (c) 2026 Meshy LLC)
// with Lambertian walls (specular 0), so that opale and Cycles can draw exactly the same scene
// (crates/opale/examples/cornell). Everything else is unchanged. Copy it into a ThreeRT checkout's scenes/ and
// bundle it with `node tools/build-scenes.ts cornell-lambert`.
//
// Derived from https://github.com/meshy-dev/ThreeRT/blob/main/scenes/cornell-box.ts under this licence:
//
// MIT License
//
// Copyright (c) 2026 Meshy LLC
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.
import { Scene, PerspectiveCamera, Mesh, BoxGeometry, MeshPhysicalMaterial, RectAreaLight, SkyColor, Color } from "@threert/scene";

export default function build() {
  const scene = new Scene();
  scene.environment = new SkyColor(0x000000, 0);
  const lambert = (name: string, r: number, g: number, b: number) =>
    new MeshPhysicalMaterial({ name, color: new Color().setRGB(r, g, b), roughness: 0.9, specularIntensity: 0 });
  const white = lambert("white", 0.73, 0.73, 0.73);
  const red = lambert("red", 0.63, 0.065, 0.05);
  const green = lambert("green", 0.14, 0.45, 0.091);
  const t = 0.2;
  const wall = (name: string, w: number, h: number, d: number, x: number, y: number, z: number, mat: MeshPhysicalMaterial) => {
    const m = new Mesh(new BoxGeometry(w, h, d), mat);
    m.name = name;
    m.position.set(x, y, z);
    scene.add(m);
    return m;
  };
  wall("floor", 2 + 2 * t, t, 2 + t, 0, -t / 2, -t / 2, white);
  wall("ceiling", 2 + 2 * t, t, 2 + t, 0, 2 + t / 2, -t / 2, white);
  wall("back", 2 + 2 * t, 2, t, 0, 1, -1 - t / 2, white);
  wall("left", t, 2, 2, -1 - t / 2, 1, 0, red);
  wall("right", t, 2, 2, 1 + t / 2, 1, 0, green);
  const tall = wall("tall_box", 0.6, 1.2, 0.6, -0.33, 0.6, -0.28, white);
  tall.rotation.y = 0.28;
  const short = wall("short_box", 0.6, 0.6, 0.6, 0.35, 0.3, 0.32, white);
  short.rotation.y = -0.3;

  const light = new RectAreaLight(new Color().setRGB(1.0, 0.85, 0.65), 18000, 0.5, 0.4);
  light.name = "ceiling_light";
  light.position.set(0, 1.995, 0);
  light.lookAt(0, 0, 0);
  scene.add(light);

  const camera = new PerspectiveCamera(39, 16 / 9, 0.05, 100);
  camera.name = "camera";
  camera.position.set(0, 1, 3.9);
  camera.lookAt(0, 1, 0);
  camera.setManualExposure(8.0);
  scene.add(camera);
  return { scene, camera, options: { name: "cornell-lambert" } };
}
