//! A sea, simulated and path traced.
//!
//! The waves follow the spectrum of a fully developed sea for the chosen
//! wind, and each wave moves at the speed deep water gives its length
//! (`waves.rs`). Every moment of the simulation becomes a mesh, and opale
//! draws it under a clear sky (`scene.rs`).
//!
//! In a terminal, it renders frames to PNG files with the final render:
//!
//! ```sh
//! cargo run --release -p opale --example ocean
//! cargo run --release -p opale --example ocean -- --help
//! ```
//!
//! In a browser, it runs live with the real-time view:
//!
//! ```sh
//! python3 crates/opale/examples/ocean/run.py
//! ```

mod scene;
mod waves;

#[cfg(not(target_arch = "wasm32"))]
mod png;

/// How bright the developed image is.
const EXPOSURE: f32 = 0.8;

#[cfg(not(target_arch = "wasm32"))]
fn main() {
    if let Err(error) = native::run() {
        eprintln!("ocean: {error}");
        std::process::exit(1);
    }
}

#[cfg(target_arch = "wasm32")]
fn main() {}

#[cfg(not(target_arch = "wasm32"))]
mod native {
    use super::{EXPOSURE, png, scene};
    use opale::{AdapterRequest, Engine, Extent, RenderDesc, Settings};

    /// The width of the sky image. Wide enough for a round sun.
    const SKY: u32 = 2048;
    use std::{path::PathBuf, time::Instant};

    const HELP: &str = "\
Renders a simulated sea to PNG frames.

  --size WIDTHxHEIGHT   image size (960x540)
  --frames N            how many frames (48)
  --fps N               frames per simulated second (24)
  --samples N           samples per pixel in each frame (64)
  --wind SPEED          wind speed in m/s, 3 to 14 (8)
  --sun DEGREES         height of the sun above the horizon (18)
  --grid N              points along the simulated patch, a power of two (256)
  --yaw DEGREES         look this far to the right of downwind (0)
  --pitch DEGREES       look this far above the horizon (-4)
  --out FOLDER          where the frames go (target/ocean)

A machine with a weak GPU can start with: --size 480x270 --samples 8 --grid 128";

    struct Options {
        width: u32,
        height: u32,
        frames: u32,
        fps: f32,
        samples: u32,
        wind: f32,
        sun: f32,
        grid: usize,
        yaw: f32,
        pitch: f32,
        out: PathBuf,
    }

    fn options() -> Result<Option<Options>, String> {
        let mut options = Options {
            width: 960,
            height: 540,
            frames: 48,
            fps: 24.0,
            samples: 64,
            wind: 8.0,
            sun: 18.0,
            grid: 256,
            yaw: 0.0,
            pitch: -4.0,
            out: PathBuf::from("target/ocean"),
        };
        let mut arguments = std::env::args().skip(1);
        while let Some(name) = arguments.next() {
            if name == "--help" || name == "-h" {
                return Ok(None);
            }
            let value = arguments
                .next()
                .ok_or_else(|| format!("{name} needs a value"))?;
            let number = || {
                value
                    .parse::<f32>()
                    .map_err(|_| format!("{name} {value} is not a number"))
            };
            match name.as_str() {
                "--size" => {
                    let (width, height) = value
                        .split_once('x')
                        .ok_or_else(|| format!("--size {value} is not WIDTHxHEIGHT"))?;
                    options.width = width.parse().map_err(|_| "a bad width".to_owned())?;
                    options.height = height.parse().map_err(|_| "a bad height".to_owned())?;
                }
                "--frames" => options.frames = number()? as u32,
                "--fps" => options.fps = number()?,
                "--samples" => options.samples = number()? as u32,
                "--wind" => options.wind = number()?.clamp(3.0, 14.0),
                "--sun" => options.sun = number()?.clamp(1.0, 89.0),
                "--grid" => options.grid = number()? as usize,
                "--yaw" => options.yaw = number()?,
                "--pitch" => options.pitch = number()?,
                "--out" => options.out = PathBuf::from(&value),
                _ => return Err(format!("unknown option {name}; try --help")),
            }
        }
        if !options.grid.is_power_of_two() || !(16..=512).contains(&options.grid) {
            return Err("--grid must be a power of two from 16 to 512".to_owned());
        }
        Ok(Some(options))
    }

    pub fn run() -> Result<(), String> {
        let Some(options) = options()? else {
            println!("{HELP}");
            return Ok(());
        };
        let engine = pollster::block_on(Engine::new(AdapterRequest::default()))
            .map_err(|error| error.to_string())?;
        let info = engine.adapter();
        println!("adapter: {} ({})", info.adapter, info.name);

        let mut world = scene::World::new(&engine, options.grid, options.wind, options.sun, SKY);
        world.sea.advance(0.0);
        println!(
            "sea: wind {} m/s, significant wave height {:.2} m (Pierson-Moskowitz gives {:.2} m), \
             {} triangles in a {} m patch",
            options.wind,
            world.sea.significant_height(),
            world.sea.expected_height(),
            2 * options.grid * options.grid,
            world.sea.length,
        );

        std::fs::create_dir_all(&options.out).map_err(|error| error.to_string())?;
        let camera = scene::camera(options.yaw.to_radians(), options.pitch.to_radians());
        let extent = Extent::new(options.width, options.height);
        let started = Instant::now();
        for frame in 0..options.frames {
            let clock = Instant::now();
            let version = world.advance(&engine, frame as f32 / options.fps);
            let simulated = clock.elapsed();
            let image = pollster::block_on(
                engine
                    .render(RenderDesc {
                        version,
                        camera,
                        extent,
                        samples: options.samples,
                        // Another seed for each frame, or the noise would
                        // stand still on the screen while the sea moves.
                        settings: Settings {
                            seed: frame,
                            ..Settings::default()
                        },
                    })
                    .finish(),
            )
            .map_err(|error| error.to_string())?;
            let path = options.out.join(format!("ocean-{frame:04}.png"));
            png::write(
                &path,
                extent.width,
                extent.height,
                &scene::develop(&image, EXPOSURE),
            )
            .map_err(|error| format!("{}: {error}", path.display()))?;
            println!(
                "frame {:>4}/{}: waves and mesh {:.0?}, {} samples {:.0?}",
                frame + 1,
                options.frames,
                simulated,
                options.samples,
                clock.elapsed() - simulated,
            );
        }
        println!(
            "{} frames in {:.1?}, in {}",
            options.frames,
            started.elapsed(),
            options.out.display()
        );
        println!(
            "to play them: ffmpeg -framerate {} -i {}/ocean-%04d.png -pix_fmt yuv420p ocean.mp4",
            options.fps,
            options.out.display()
        );
        Ok(())
    }
}

#[cfg(target_arch = "wasm32")]
mod web {
    use super::{EXPOSURE, scene};
    use opale::{Adapter, Engine, Extent, Settings, View};

    /// The width of the sky image. The engine prepares the whole sky again
    /// for every scene version, so a wider one would slow each step of the
    /// sea; at this width the sun is a little blocky.
    const SKY: u32 = 1024;
    use std::cell::RefCell;
    use wasm_bindgen::prelude::*;

    struct State {
        engine: Engine,
        world: scene::World,
        view: View,
        extent: Extent,
        angles: (f32, f32),
        /// The simulated time the scene shows, if any.
        shown: Option<f64>,
        /// How many moments of the sea have been drawn.
        steps: u32,
        /// The picture on screen in linear light, for blending frames.
        history: Vec<[f32; 4]>,
        report: String,
    }

    thread_local! {
        static STATE: RefCell<Option<State>> = const { RefCell::new(None) };
    }

    fn failed(error: impl core::fmt::Display) -> JsError {
        JsError::new(&error.to_string())
    }

    /// Opens the WebGPU adapter and builds the scene. Returns the adapter's name.
    #[wasm_bindgen]
    pub async fn open(width: u32, height: u32, grid: u32) -> Result<String, JsError> {
        let engine = Engine::new(Adapter::WebGpu).await.map_err(failed)?;
        let world = scene::World::new(&engine, grid as usize, 8.0, 18.0, SKY);
        let extent = Extent::new(width, height);
        let angles = (0.0, -0.07);
        let view = engine.view(scene::camera(angles.0, angles.1), extent);
        let name = engine.adapter().name.clone();
        STATE.with_borrow_mut(|state| {
            *state = Some(State {
                engine,
                world,
                view,
                extent,
                angles,
                shown: None,
                steps: 0,
                history: Vec::new(),
                report: String::new(),
            });
        });
        Ok(name)
    }

    /// Sets the image size, the wind in m/s, the sun's height in degrees and
    /// where the camera looks, in radians.
    #[wasm_bindgen]
    pub fn configure(width: u32, height: u32, wind: f32, sun: f32, yaw: f32, pitch: f32) {
        STATE.with_borrow_mut(|state| {
            let Some(state) = state else { return };
            let extent = Extent::new(width, height);
            if extent != state.extent {
                state.extent = extent;
                state.view.resize(extent);
                state.history.clear();
            }
            if (yaw, pitch) != state.angles {
                state.angles = (yaw, pitch);
                state.view.set_camera(scene::camera(yaw, pitch));
                state.history.clear();
            }
            if wind != state.world.sea.wind {
                state.world.set_wind(&state.engine, wind);
                state.shown = None;
            }
            state.world.set_sun(&state.engine, sun);
        });
    }

    /// Draws the sea at `seconds` with `samples` more samples and returns the
    /// picture as RGBA bytes. While the time stands still the picture keeps
    /// gathering samples.
    ///
    /// `blend` from 0 to 1 keeps that share of the picture already on screen.
    /// The engine has no denoiser, and a moving sea gets only a few samples a
    /// frame; blending frames trades that noise for a little smear.
    #[wasm_bindgen]
    pub async fn frame(
        seconds: f64,
        samples: u32,
        blend: f32,
    ) -> Result<js_sys::Uint8ClampedArray, JsError> {
        let mut state = STATE
            .with_borrow_mut(Option::take)
            .ok_or_else(|| failed("the last frame is still being drawn, or nothing is open"))?;
        let drawn = draw(&mut state, seconds, samples, blend).await;
        STATE.with_borrow_mut(|slot| *slot = Some(state));
        drawn
    }

    async fn draw(
        state: &mut State,
        seconds: f64,
        samples: u32,
        blend: f32,
    ) -> Result<js_sys::Uint8ClampedArray, JsError> {
        let started = js_sys::Date::now();
        if state.shown != Some(seconds) {
            state.world.advance(&state.engine, seconds as f32);
            state.shown = Some(seconds);
            // A view that starts over draws the same random numbers, which
            // would leave the same noise on the screen at every moment.
            // Another seed for each moment lets blended frames average it out.
            state.steps = state.steps.wrapping_add(1);
            state.view.set_settings(Settings {
                seed: state.steps,
                ..Settings::default()
            });
        }
        let simulated = js_sys::Date::now();
        let mut gathered = 0;
        for _ in 0..samples.max(1) {
            gathered = state.view.frame().await.map_err(failed)?.samples;
        }
        let mut image = state.view.image().await.map_err(failed)?;
        let keep = blend.clamp(0.0, 0.95);
        if state.history.len() == image.pixels.len() && keep > 0.0 {
            for (pixel, old) in image.pixels.iter_mut().zip(&state.history) {
                for channel in 0..3 {
                    pixel[channel] = old[channel] * keep + pixel[channel] * (1.0 - keep);
                }
            }
        }
        state.history.clone_from(&image.pixels);
        let bytes = scene::develop(&image, EXPOSURE);
        state.report = format!(
            "waves and mesh {:.0} ms · render {:.0} ms · {gathered} samples · wave height {:.2} m \
             (Pierson–Moskowitz {:.2} m)",
            simulated - started,
            js_sys::Date::now() - simulated,
            state.world.sea.significant_height(),
            state.world.sea.expected_height(),
        );
        Ok(js_sys::Uint8ClampedArray::from(&bytes[..]))
    }

    /// What the last frame took and what the sea is like.
    #[wasm_bindgen]
    pub fn report() -> String {
        STATE.with_borrow(|state| {
            state
                .as_ref()
                .map_or_else(String::new, |s| s.report.clone())
        })
    }
}
