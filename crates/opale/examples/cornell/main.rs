//! The Cornell box that opale is compared on with Blender Cycles and
//! ThreeRT (`docs/05-implementation-plan.md`, "단기 목표").
//!
//! The scene is ThreeRT's `scenes/cornell-box.ts` with Lambertian walls, so
//! that the three renderers draw the same thing: walls 0.2 m thick, two
//! turned blocks, a visible one-sided light card 0.5 × 0.4 m whose radiance
//! is ThreeRT's 18,000 nits × (1, 0.85, 0.65) shown at EV100 8 (× 2⁻⁸), and a
//! camera with a vertical field of view of 39°.
//!
//! ```sh
//! # Renders, timed after a warm-up; one PFM and one JSON line per job.
//! # `--sequence` is `sobol` or `random`, by default `Settings::default()`'s.
//! # `--tracing` is `hardware` (the default: the adapter's ray tracing where
//! # it offers ray queries) or `compute` (the WebGPU fallback everywhere).
//! cargo run --release -p opale --example cornell -- render \
//!     --out DIR --width 1280 --height 720 --bounces 8 --jobs 1:1,2:1,4:1
//! # The mean FLIP error of each test image against a reference.
//! cargo run --release -p opale --example cornell -- flip REF.pfm TEST.pfm...
//! ```
//!
//! A job's `sampling_ms` runs from its first batch to its last, with the
//! scene already on the GPU and the kernels compiled: what its samples
//! cost. `readback_ms` is the copy of the image back to memory.

#[cfg(not(target_arch = "wasm32"))]
fn main() {
    if let Err(error) = native::run() {
        eprintln!("cornell: {error}");
        std::process::exit(1);
    }
}

#[cfg(target_arch = "wasm32")]
fn main() {}

#[cfg(not(target_arch = "wasm32"))]
mod native {
    use opale::{
        Adapter, AdapterRequest, Camera, Engine, Extent, Image, Light, Mesh, OpenPbr, RenderDesc,
        Sequence, Settings, Tracing, Transform, Version,
    };
    use pollster::block_on;
    use std::path::PathBuf;
    use std::time::Instant;

    type Fallible<T> = Result<T, Box<dyn std::error::Error>>;

    pub fn run() -> Fallible<()> {
        let args: Vec<String> = std::env::args().skip(1).collect();
        match args.first().map(String::as_str) {
            Some("render") => render(&args[1..]),
            Some("flip") => flip(&args[1..]),
            _ => Err(
                "usage: cornell render --out DIR [--width W] [--height H] [--bounces N] \
                      [--sequence sobol|random] [--tracing hardware|compute] \
                      --jobs SPP:SEED,... | \
                      cornell flip REF.pfm TEST.pfm..."
                    .into(),
            ),
        }
    }

    fn flag<'a>(args: &'a [String], name: &str) -> Option<&'a str> {
        args.iter()
            .position(|a| a == name)
            .and_then(|i| args.get(i + 1))
            .map(String::as_str)
    }

    /// A three.js `BoxGeometry(w, h, d)`: eight corners, twelve triangles
    /// facing out.
    fn block(w: f32, h: f32, d: f32) -> Fallible<Mesh> {
        let (x, y, z) = (w / 2.0, h / 2.0, d / 2.0);
        let mut positions = Vec::new();
        for sx in [-x, x] {
            for sy in [-y, y] {
                for sz in [-z, z] {
                    positions.push([sx, sy, sz]);
                }
            }
        }
        // Corner index 4·ix + 2·iy + iz; each face counterclockwise from
        // outside.
        let faces: [[u32; 4]; 6] = [
            [4, 6, 7, 5],
            [0, 1, 3, 2],
            [2, 3, 7, 6],
            [0, 4, 5, 1],
            [1, 5, 7, 3],
            [0, 2, 6, 4],
        ];
        let indices = faces
            .iter()
            .flat_map(|[a, b, c, d]| [*a, *b, *c, *a, *c, *d])
            .collect();
        Ok(Mesh::new(positions, indices)?)
    }

    fn lambert(base_color: [f32; 3]) -> OpenPbr {
        OpenPbr {
            base_color,
            specular_weight: 0.0,
            ..OpenPbr::default()
        }
    }

    /// The scene, in ThreeRT's axes: +Y up, metres.
    fn scene(engine: &Engine) -> Fallible<Version> {
        let mut edit = engine.scene().edit();
        let white = edit.material(lambert([0.73, 0.73, 0.73]));
        let red = edit.material(lambert([0.63, 0.065, 0.05]));
        let green = edit.material(lambert([0.14, 0.45, 0.091]));
        let t = 0.2;
        let mut place = |size: [f32; 3], at: [f32; 3], turn: f32, material| -> Fallible<()> {
            let mesh = edit.mesh(block(size[0], size[1], size[2])?);
            let transform =
                Transform::rotation([0.0, 1.0, 0.0], turn).then(Transform::translation(at));
            edit.instances(mesh, material, &[transform]);
            Ok(())
        };
        place(
            [2.0 + 2.0 * t, t, 2.0 + t],
            [0.0, -t / 2.0, -t / 2.0],
            0.0,
            white,
        )?;
        place(
            [2.0 + 2.0 * t, t, 2.0 + t],
            [0.0, 2.0 + t / 2.0, -t / 2.0],
            0.0,
            white,
        )?;
        place(
            [2.0 + 2.0 * t, 2.0, t],
            [0.0, 1.0, -1.0 - t / 2.0],
            0.0,
            white,
        )?;
        place([t, 2.0, 2.0], [-1.0 - t / 2.0, 1.0, 0.0], 0.0, red)?;
        place([t, 2.0, 2.0], [1.0 + t / 2.0, 1.0, 0.0], 0.0, green)?;
        place([0.6, 1.2, 0.6], [-0.33, 0.6, -0.28], 0.28, white)?;
        place([0.6, 0.6, 0.6], [0.35, 0.3, 0.32], -0.3, white)?;
        // The card faces down: (0.5, 0, 0) × (0, 0, 0.4) = (0, -0.2, 0).
        let scale = 18_000.0 / 256.0;
        edit.light(Light::area(
            [-0.25, 1.994, -0.2],
            [0.5, 0.0, 0.0],
            [0.0, 0.0, 0.4],
            [scale, 0.85 * scale, 0.65 * scale],
        ));
        Ok(edit.commit())
    }

    fn camera() -> Camera {
        Camera {
            position: [0.0, 1.0, 3.9],
            target: [0.0, 1.0, 0.0],
            up: [0.0, 1.0, 0.0],
            vertical_fov: 39f32.to_radians(),
        }
    }

    fn render(args: &[String]) -> Fallible<()> {
        let out = PathBuf::from(flag(args, "--out").ok_or("--out is required")?);
        let width: u32 = flag(args, "--width").unwrap_or("1280").parse()?;
        let height: u32 = flag(args, "--height").unwrap_or("720").parse()?;
        let bounces: u32 = flag(args, "--bounces").unwrap_or("8").parse()?;
        let sequence = match flag(args, "--sequence") {
            None => Settings::default().sequence,
            Some("sobol") => Sequence::Sobol,
            Some("random") => Sequence::Random,
            Some(other) => return Err(format!("--sequence is sobol or random, not {other}").into()),
        };
        let sequence_name = match sequence {
            Sequence::Sobol => "sobol",
            Sequence::Random => "random",
        };
        let jobs: Vec<(u32, u32)> = flag(args, "--jobs")
            .ok_or("--jobs is required")?
            .split(',')
            .map(|job| {
                let (spp, seed) = job.split_once(':').ok_or("a job is SPP:SEED")?;
                Ok((spp.parse()?, seed.parse()?))
            })
            .collect::<Fallible<_>>()?;
        std::fs::create_dir_all(&out)?;

        let tracing = match flag(args, "--tracing") {
            None | Some("hardware") => Tracing::Hardware,
            Some("compute") => Tracing::Compute,
            Some(other) => {
                return Err(format!("--tracing is hardware or compute, not {other}").into());
            }
        };
        let request = AdapterRequest::from(Adapter::platform_default()).tracing(tracing);
        let engine = block_on(Engine::new(request))?;
        let info = engine.adapter();
        let tracing_name = match info.tracing {
            Tracing::Hardware | Tracing::AnyRayQueries => "hardware",
            Tracing::Compute => "compute",
        };
        eprintln!(
            "cornell: {} {} ({}), {width}x{height}, {bounces} bounces, {sequence_name}, \
             {tracing_name} tracing",
            info.adapter, info.name, info.driver
        );
        let version = scene(&engine)?;
        let extent = Extent::new(width, height);
        let desc = |samples, seed| RenderDesc {
            version: version.clone(),
            camera: camera(),
            extent,
            samples,
            settings: Settings {
                max_bounces: bounces,
                seed,
                sequence,
                ..Settings::default()
            },
        };
        // Warm-up: compiles the kernels and puts the scene on the GPU. The
        // job stays alive so that the scene stays there.
        let mut warm = engine.render(desc(2, 0xffff_fff0));
        block_on(warm.advance())?;
        block_on(engine.render(desc(1, 0xffff_fff1)).finish())?;

        for (spp, seed) in jobs {
            let mut job = engine.render(desc(spp, seed));
            let start = Instant::now();
            while job.progress().samples < spp {
                block_on(job.advance())?;
            }
            let sampling = start.elapsed();
            let start = Instant::now();
            let image = block_on(job.finish())?;
            let readback = start.elapsed();
            let name = format!("opale-{spp}-{seed}");
            std::fs::write(out.join(format!("{name}.pfm")), to_pfm(&image))?;
            let line = format!(
                "{{\"spp\":{spp},\"seed\":{seed},\"bounces\":{bounces},\"width\":{width},\
                 \"height\":{height},\"sequence\":\"{sequence_name}\",\
                 \"tracing\":\"{tracing_name}\",\"sampling_ms\":{:.3},\
                 \"readback_ms\":{:.3},\"adapter\":\"{}\"}}",
                sampling.as_secs_f64() * 1e3,
                readback.as_secs_f64() * 1e3,
                info.name
            );
            std::fs::write(out.join(format!("{name}.json")), &line)?;
            println!("{line}");
        }
        drop(warm);
        Ok(())
    }

    fn flip(args: &[String]) -> Fallible<()> {
        let (reference, tests) = args.split_first().ok_or("flip REF.pfm TEST.pfm...")?;
        let reference = from_pfm(&std::fs::read(reference)?)?;
        for test in tests {
            let image = from_pfm(&std::fs::read(test)?)?;
            println!("{test}\t{:.6}", flip_mean(&reference, &image)?);
        }
        Ok(())
    }

    // The three below are copies of `tests/common/mod.rs`, which an example
    // cannot reach.

    fn to_pfm(image: &Image) -> Vec<u8> {
        let (width, height) = (image.extent.width as usize, image.extent.height as usize);
        let mut bytes = format!("PF\n{width} {height}\n-1.0\n").into_bytes();
        for row in (0..height).rev() {
            for pixel in &image.pixels[row * width..(row + 1) * width] {
                for channel in &pixel[..3] {
                    bytes.extend(channel.to_le_bytes());
                }
            }
        }
        bytes
    }

    fn from_pfm(bytes: &[u8]) -> Fallible<Image> {
        let mut rest = bytes;
        let mut line = || -> Fallible<String> {
            let end = rest
                .iter()
                .position(|&byte| byte == b'\n')
                .ok_or("a PFM header line")?;
            let text = std::str::from_utf8(&rest[..end])?.to_owned();
            rest = &rest[end + 1..];
            Ok(text)
        };
        if line()? != "PF" {
            return Err("not an RGB PFM".into());
        }
        let size = line()?;
        let (width, height) = size.split_once(' ').ok_or("a PFM size")?;
        let (width, height): (u32, u32) = (width.parse()?, height.parse()?);
        if line()? != "-1.0" {
            return Err("a PFM must be little-endian with scale 1".into());
        }
        let floats: Vec<f32> = rest
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect();
        if floats.len() != (width * height * 3) as usize {
            return Err("the PFM's size does not match its data".into());
        }
        let pixels = floats
            .chunks_exact(width as usize * 3)
            .rev()
            .flat_map(|row| row.chunks_exact(3).map(|p| [p[0], p[1], p[2], 1.0]))
            .collect();
        Ok(Image {
            extent: Extent::new(width, height),
            pixels,
        })
    }

    fn to_srgb8(image: &Image) -> Vec<u8> {
        let encode = |linear: f32| {
            let linear = if linear.is_finite() {
                linear.clamp(0.0, 1.0)
            } else {
                0.0
            };
            let encoded = if linear <= 0.003_130_8 {
                linear * 12.92
            } else {
                1.055 * linear.powf(1.0 / 2.4) - 0.055
            };
            (encoded * 255.0).round() as u8
        };
        image
            .pixels
            .iter()
            .flat_map(|pixel| [encode(pixel[0]), encode(pixel[1]), encode(pixel[2])])
            .collect()
    }

    fn flip_mean(reference: &Image, test: &Image) -> Fallible<f32> {
        if reference.extent != test.extent {
            return Err("the images differ in size".into());
        }
        let (width, height) = (reference.extent.width, reference.extent.height);
        let reference = nv_flip::FlipImageRgb8::with_data(width, height, &to_srgb8(reference));
        let test = nv_flip::FlipImageRgb8::with_data(width, height, &to_srgb8(test));
        let error = nv_flip::flip(reference, test, nv_flip::DEFAULT_PIXELS_PER_DEGREE);
        Ok(nv_flip::FlipPool::from_image(&error).mean())
    }
}
