//! The yardstick for efficiency: how long the adapter takes to reach a given
//! quality at the size of a view.
//!
//! Quality is the mean FLIP error against a converged render of the same
//! scene without the path length limit. Renders under test use the default
//! settings, the ones an app gets. The numbers answer two questions that
//! multiply into the time to a quality: how many samples the quality needs,
//! which is the same on every adapter, and what a sample costs here.
//!
//! ```sh
//! cargo test -p opale --release --test yardstick -- --ignored --nocapture
//! ```
//!
//! - `OPALE_YARDSTICK_SIZE=WIDTHxHEIGHT` sets the image size (640x360).
//! - `OPALE_YARDSTICK_SAMPLES` sets the largest sample count under test (1024).
//! - `OPALE_YARDSTICK_REFERENCE` sets the samples of the converged render
//!   (4096); `0` skips it and the quality columns, for an adapter too slow to
//!   converge. The quality at a sample count can then be read from a faster
//!   adapter's table.
#![cfg(not(target_arch = "wasm32"))]

mod common;

use common::{checks, flip_mean, native_engine};
use opale::{Camera, Engine, Extent, Image, RenderDesc, Settings, Version};
use std::time::{Duration, Instant};

fn number(name: &str, default: u32) -> u32 {
    std::env::var(name).map_or(default, |text| {
        text.parse()
            .unwrap_or_else(|_| panic!("{name}={text} is not a number"))
    })
}

fn size() -> Extent {
    let text = std::env::var("OPALE_YARDSTICK_SIZE").unwrap_or_else(|_| "640x360".into());
    let (width, height) = text
        .split_once('x')
        .unwrap_or_else(|| panic!("OPALE_YARDSTICK_SIZE={text} is not WIDTHxHEIGHT"));
    Extent::new(
        width.parse().expect("a width"),
        height.parse().expect("a height"),
    )
}

fn render(
    engine: &Engine,
    scene: &(Version, Camera),
    extent: Extent,
    samples: u32,
    settings: Settings,
) -> (Image, Duration) {
    let started = Instant::now();
    let image = pollster::block_on(
        engine
            .render(RenderDesc {
                version: scene.0.clone(),
                camera: scene.1,
                extent,
                samples,
                settings,
            })
            .finish(),
    )
    .expect("the render finishes");
    (image, started.elapsed())
}

#[test]
#[ignore = "a measurement, not a check; run it with --release --ignored --nocapture"]
fn time_to_quality_at_the_size_of_a_view() {
    let extent = size();
    let most = number("OPALE_YARDSTICK_SAMPLES", 1024);
    let converged = number("OPALE_YARDSTICK_REFERENCE", 4096);
    let pixels = f64::from(extent.width) * f64::from(extent.height);
    for name in checks::REFERENCE_SCENES {
        let engine = native_engine();
        let info = engine.adapter();
        let scene = checks::reference_scene(&engine, name);
        // The first render also builds the trees, uploads the scene and, in
        // the first scene, compiles the kernels.
        let (_, first) = render(&engine, &scene, extent, 1, Settings::default());
        println!(
            "\n{name} at {}x{} on {} ({}): first sample after {first:.1?}",
            extent.width, extent.height, info.adapter, info.name
        );
        let reference = (converged > 0).then(|| {
            let settings = Settings {
                seed: checks::REFERENCE_SEED,
                ..checks::exact()
            };
            let (image, took) = render(&engine, &scene, extent, converged, settings);
            println!("  converged render: {converged} samples in {took:.1?}");
            image
        });
        println!("  samples |      time | million paths/s | mean FLIP");
        let mut samples = 1;
        while samples <= most {
            let settings = Settings {
                seed: checks::TEST_SEED,
                ..Settings::default()
            };
            let (image, took) = render(&engine, &scene, extent, samples, settings);
            let rate = pixels * f64::from(samples) / took.as_secs_f64() / 1.0e6;
            let quality = reference.as_ref().map_or_else(
                || "-".to_owned(),
                |reference| format!("{:.4}", flip_mean(reference, &image)),
            );
            println!(
                "  {samples:>7} | {:>7.1} ms | {rate:>15.2} | {quality}",
                took.as_secs_f64() * 1.0e3
            );
            samples *= 4;
        }
        // What the real-time view shows: one frame is one batch.
        let mut view = engine.view(scene.1, extent);
        let started = Instant::now();
        let mut frames = 0;
        let shown = loop {
            let frame = pollster::block_on(view.frame()).expect("a frame");
            frames += 1;
            if frame.samples >= most.min(16) || frames >= 256 {
                break frame.samples;
            }
        };
        let took = started.elapsed();
        println!(
            "  view: {frames} frames for {shown} samples in {took:.1?}, {:.1} ms a frame",
            took.as_secs_f64() * 1.0e3 / f64::from(frames)
        );
    }
}
