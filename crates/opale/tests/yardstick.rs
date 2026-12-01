//! The yardstick for efficiency: how long the adapter takes to reach a given
//! quality at the size of a view.
//!
//! Quality is the mean FLIP error against a converged render of the same
//! scene without the path length limit. Renders under test use the default
//! settings, the ones an app gets. The numbers answer two questions that
//! multiply into the time to a quality: how many samples the quality needs,
//! which is the same on every adapter, and what a sample costs here.
//!
//! Two rows give the floor of the quality column. No render can read below
//! the first, which compares two converged renders that differ only in their
//! seed. The default settings cannot read below the second, which is what
//! their path length limit costs.
//!
//! Every sample count is rendered several times with different seeds; the
//! table gives the median and the range.
//!
//! ```sh
//! cargo test -p opale --release --test yardstick -- --ignored --nocapture
//! ```
//!
//! - `OPALE_YARDSTICK_SIZE=WIDTHxHEIGHT` sets the image size (640x360).
//! - `OPALE_YARDSTICK_SAMPLES` sets the largest sample count under test (1024).
//! - `OPALE_YARDSTICK_REPEATS` sets how often each count is rendered (5).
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

/// The median, the least and the greatest of some measurements.
fn spread(mut values: Vec<f64>) -> (f64, f64, f64) {
    values.sort_by(f64::total_cmp);
    (
        values[values.len() / 2],
        values[0],
        values[values.len() - 1],
    )
}

#[test]
#[ignore = "a measurement, not a check; run it with --release --ignored --nocapture"]
fn time_to_quality_at_the_size_of_a_view() {
    let extent = size();
    let most = number("OPALE_YARDSTICK_SAMPLES", 1024);
    let repeats = number("OPALE_YARDSTICK_REPEATS", 5).max(1);
    let converged = number("OPALE_YARDSTICK_REFERENCE", 4096);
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
            let exact = |seed| Settings {
                seed,
                ..checks::exact()
            };
            let (image, took) = render(
                &engine,
                &scene,
                extent,
                converged,
                exact(checks::REFERENCE_SEED),
            );
            println!("  converged render: {converged} samples in {took:.1?}");
            let (again, _) = render(
                &engine,
                &scene,
                extent,
                converged,
                exact(checks::REFERENCE_SEED + 1),
            );
            println!(
                "  floor, another seed of the converged render: mean FLIP {:.4}",
                flip_mean(&image, &again)
            );
            let limited = Settings {
                seed: checks::REFERENCE_SEED + 2,
                ..Settings::default()
            };
            let (limited, _) = render(&engine, &scene, extent, converged, limited);
            println!(
                "  floor, the default settings at {converged} samples: mean FLIP {:.4}",
                flip_mean(&image, &limited)
            );
            image
        });
        println!("  samples | time: median (range) ms | mean FLIP: median (range)");
        let mut samples = 1;
        while samples <= most {
            let mut times = Vec::new();
            let mut errors = Vec::new();
            for repeat in 0..repeats {
                let settings = Settings {
                    seed: checks::TEST_SEED + repeat,
                    ..Settings::default()
                };
                let (image, took) = render(&engine, &scene, extent, samples, settings);
                times.push(took.as_secs_f64() * 1.0e3);
                if let Some(reference) = &reference {
                    errors.push(f64::from(flip_mean(reference, &image)));
                }
            }
            let (time, fastest, slowest) = spread(times);
            let quality = if errors.is_empty() {
                "-".to_owned()
            } else {
                let (error, least, greatest) = spread(errors);
                format!("{error:.4} ({least:.4}-{greatest:.4})")
            };
            println!("  {samples:>7} | {time:>8.1} ({fastest:.1}-{slowest:.1}) | {quality}");
            samples *= 4;
        }
        // What the real-time view costs: one frame is one batch.
        let mut view = engine.view(scene.1, extent);
        let mut frames = Vec::new();
        let mut shown = 0;
        while shown < most.min(32) && frames.len() < 256 {
            let started = Instant::now();
            shown = pollster::block_on(view.frame()).expect("a frame").samples;
            frames.push(started.elapsed().as_secs_f64() * 1.0e3);
        }
        let count = frames.len();
        let (frame, fastest, slowest) = spread(frames);
        println!(
            "  view: {count} frames for {shown} samples, {frame:.1} ({fastest:.1}-{slowest:.1}) ms a frame"
        );
    }
}
