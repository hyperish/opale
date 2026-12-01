//! A sea, simulated and path traced.
//!
//! The waves follow the spectrum of a fully developed sea for the chosen
//! wind, and each wave moves at the speed deep water gives its length
//! (`waves.rs`). Every moment of the simulation becomes a mesh laid out for
//! the camera (`scene.rs`), and opale draws it under a sky that is worked out
//! from how air scatters sunlight (`air.rs`).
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

mod air;
mod scene;
mod waves;

#[cfg(not(target_arch = "wasm32"))]
mod png;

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
    use super::{png, scene};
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
  --sun-azimuth DEGREES the sun this far to the right of downwind (17)
  --visibility KM       how far one can see through the air (30)
  --exposure STOPS      this many stops brighter than the light meter says (0)
  --air 0               leave out the air between the camera and the water
  --detail LEVEL        how fine the surface is: low, medium or high (medium)
  --yaw DEGREES         look this far to the right of downwind (0)
  --pitch DEGREES       look this far above the horizon (-4)
  --bounces N           the longest path of light, in bounces (8)
  --floats 1            put a few floats on the water
  --out FOLDER          where the frames go (target/ocean)

A machine with a weak GPU can start with: --size 480x270 --samples 8 --detail low";

    struct Options {
        width: u32,
        height: u32,
        frames: u32,
        fps: f32,
        samples: u32,
        wind: f32,
        sun: scene::Sun,
        detail: scene::Detail,
        yaw: f32,
        pitch: f32,
        bounces: u32,
        floats: bool,
        air: bool,
        exposure: f32,
        out: PathBuf,
    }

    /// The surfaces to choose from.
    fn detail(level: &str) -> Option<scene::Detail> {
        let (columns, square_until, waves) = match level {
            "low" => (160, 20.0, 64),
            "medium" => (320, 40.0, 128),
            "high" => (640, 80.0, 128),
            _ => return None,
        };
        Some(scene::Detail {
            columns,
            square_until,
            waves,
        })
    }

    fn options() -> Result<Option<Options>, String> {
        let mut options = Options {
            width: 960,
            height: 540,
            frames: 48,
            fps: 24.0,
            samples: 64,
            wind: 8.0,
            sun: scene::Sun {
                elevation: 18.0,
                azimuth: 17.0,
                visibility: 30.0,
            },
            detail: detail("medium").expect("a level"),
            yaw: 0.0,
            pitch: -4.0,
            bounces: 8,
            floats: false,
            air: true,
            exposure: 0.0,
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
                "--sun" => options.sun.elevation = number()?.clamp(1.0, 89.0),
                "--sun-azimuth" => options.sun.azimuth = number()?,
                "--visibility" => options.sun.visibility = number()?.clamp(1.0, 300.0),
                "--air" => options.air = number()? != 0.0,
                "--exposure" => options.exposure = number()?.clamp(-8.0, 8.0),
                "--detail" => {
                    options.detail = detail(&value)
                        .ok_or_else(|| format!("--detail {value} is not low, medium or high"))?;
                }
                "--yaw" => options.yaw = number()?,
                "--pitch" => options.pitch = number()?.clamp(-45.0, 30.0),
                "--bounces" => options.bounces = number()? as u32,
                "--floats" => options.floats = number()? != 0.0,
                "--out" => options.out = PathBuf::from(&value),
                _ => return Err(format!("unknown option {name}; try --help")),
            }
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

        let mut world = scene::World::new(
            &engine,
            options.detail,
            options.wind,
            options.sun,
            SKY,
            options.floats,
        );
        let look = scene::Look {
            yaw: options.yaw.to_radians(),
            pitch: options.pitch.to_radians(),
            aspect: options.width as f32 / options.height as f32,
        };
        let _ = world.advance(&engine, 0.0, look);
        println!(
            "sea: wind {} m/s, significant wave height {:.2} m (Pierson-Moskowitz gives {:.2} m), \
             {} triangles, GGX alpha {:.3} near and {:.3} far",
            options.wind,
            world.sea.significant_height(),
            world.sea.expected_height(),
            world.triangles(),
            world.alphas.0,
            world.alphas.1,
        );

        std::fs::create_dir_all(&options.out).map_err(|error| error.to_string())?;
        let camera = scene::camera(look);
        let extent = Extent::new(options.width, options.height);
        let started = Instant::now();
        // The first frame is metered, and the rest keep its exposure.
        let mut exposure = None;
        for frame in 0..options.frames {
            let clock = Instant::now();
            let version = world.advance(&engine, frame as f32 / options.fps, look);
            let simulated = clock.elapsed();
            let mut image = pollster::block_on(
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
                            max_bounces: options.bounces,
                            ..Settings::default()
                        },
                    })
                    .finish(),
            )
            .map_err(|error| error.to_string())?;
            if options.air {
                scene::haze(&mut image, &world.air, look);
            }
            let path = options.out.join(format!("ocean-{frame:04}.png"));
            png::write(
                &path,
                extent.width,
                extent.height,
                &scene::develop(
                    &image,
                    *exposure
                        .get_or_insert_with(|| scene::metered(&image) * options.exposure.exp2()),
                ),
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
    use super::scene;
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
        look: scene::Look,
        /// The simulated time the scene shows, if any.
        shown: Option<f64>,
        /// How many moments of the sea have been drawn.
        steps: u32,
        /// The picture on screen in linear light, for blending frames.
        history: Vec<[f32; 4]>,
        /// How much the picture is brightened, following its light meter.
        exposure: f32,
        report: String,
    }

    thread_local! {
        static STATE: RefCell<Option<State>> = const { RefCell::new(None) };
    }

    fn failed(error: impl core::fmt::Display) -> JsError {
        JsError::new(&error.to_string())
    }

    /// Opens the WebGPU adapter and builds the scene. `detail` is 0, 1 or 2,
    /// from the coarsest surface to the finest. Returns the adapter's name.
    #[wasm_bindgen]
    pub async fn open(width: u32, height: u32, detail: u32) -> Result<String, JsError> {
        let engine = Engine::new(Adapter::WebGpu).await.map_err(failed)?;
        let (columns, square_until) =
            [(72, 10.0), (104, 15.0), (160, 20.0)][detail.min(2) as usize];
        let detail = scene::Detail {
            columns,
            square_until,
            waves: 64,
        };
        let sun = scene::Sun {
            elevation: 35.0,
            azimuth: 110.0,
            visibility: 30.0,
        };
        let world = scene::World::new(&engine, detail, 8.0, sun, SKY, false);
        let extent = Extent::new(width, height);
        let look = scene::Look {
            yaw: 0.0,
            pitch: -0.07,
            aspect: width as f32 / height as f32,
        };
        let view = engine.view(scene::camera(look), extent);
        let name = engine.adapter().name.clone();
        STATE.with_borrow_mut(|state| {
            *state = Some(State {
                engine,
                world,
                view,
                extent,
                look,
                shown: None,
                steps: 0,
                history: Vec::new(),
                exposure: 0.0,
                report: String::new(),
            });
        });
        Ok(name)
    }

    /// Sets the image size, the wind in m/s, the sun's height and its angle
    /// to the right of downwind in degrees, and where the camera looks, in
    /// radians.
    #[wasm_bindgen]
    pub fn configure(
        width: u32,
        height: u32,
        wind: f32,
        sun: f32,
        azimuth: f32,
        yaw: f32,
        pitch: f32,
    ) {
        STATE.with_borrow_mut(|state| {
            let Some(state) = state else { return };
            let extent = Extent::new(width, height);
            if extent != state.extent {
                state.extent = extent;
                state.view.resize(extent);
                state.history.clear();
            }
            let look = scene::Look {
                yaw,
                pitch,
                aspect: width as f32 / height as f32,
            };
            if look != state.look {
                state.look = look;
                state.view.set_camera(scene::camera(look));
                state.history.clear();
                // The surface is laid out for the view, so it has to follow.
                state.shown = None;
            }
            if wind != state.world.sea.wind {
                state.world.set_wind(wind);
                state.shown = None;
            }
            state.world.set_sun(
                &state.engine,
                scene::Sun {
                    elevation: sun,
                    azimuth,
                    visibility: 30.0,
                },
            );
        });
    }

    /// Draws the sea at `seconds` with `samples` more samples and returns the
    /// picture as RGBA bytes. While the time stands still the picture keeps
    /// gathering samples.
    ///
    /// `air` puts the air between the camera and the water into the picture.
    /// `blend` from 0 to 1 keeps that share of the picture already on screen.
    /// The engine has no denoiser, and a moving sea gets only a few samples a
    /// frame; blending frames trades that noise for a little smear.
    #[wasm_bindgen]
    pub async fn frame(
        seconds: f64,
        samples: u32,
        blend: f32,
        air: bool,
    ) -> Result<js_sys::Uint8ClampedArray, JsError> {
        let mut state = STATE
            .with_borrow_mut(Option::take)
            .ok_or_else(|| failed("the last frame is still being drawn, or nothing is open"))?;
        let drawn = draw(&mut state, seconds, samples, blend, air).await;
        STATE.with_borrow_mut(|slot| *slot = Some(state));
        drawn
    }

    async fn draw(
        state: &mut State,
        seconds: f64,
        samples: u32,
        blend: f32,
        air: bool,
    ) -> Result<js_sys::Uint8ClampedArray, JsError> {
        let started = js_sys::Date::now();
        if state.shown != Some(seconds) {
            let _ = state
                .world
                .advance(&state.engine, seconds as f32, state.look);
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
        if air {
            scene::haze(&mut image, &state.world.air, state.look);
        }
        let keep = blend.clamp(0.0, 0.95);
        if state.history.len() == image.pixels.len() && keep > 0.0 {
            for (pixel, old) in image.pixels.iter_mut().zip(&state.history) {
                for channel in 0..3 {
                    pixel[channel] = old[channel] * keep + pixel[channel] * (1.0 - keep);
                }
            }
        }
        state.history.clone_from(&image.pixels);
        // The exposure follows the meter slowly, as a camera's would.
        let metered = scene::metered(&image);
        state.exposure = if state.exposure > 0.0 {
            state.exposure * 0.9 + metered * 0.1
        } else {
            metered
        };
        let bytes = scene::develop(&image, state.exposure);
        state.report = format!(
            "waves and mesh {:.0} ms · render {:.0} ms · {gathered} samples · {} triangles · wave height \
             {:.2} m (Pierson–Moskowitz {:.2} m)",
            simulated - started,
            js_sys::Date::now() - simulated,
            state.world.triangles(),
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
