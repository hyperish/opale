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
//! cargo test -p opale --release --test yardstick -- --ignored --nocapture --test-threads=1
//! ```
//!
//! One thread, so that the two measurements do not run at once and slow each
//! other.
//!
//! - `OPALE_YARDSTICK_SIZE=WIDTHxHEIGHT` sets the image size (640x360).
//! - `OPALE_YARDSTICK_SAMPLES` sets the largest sample count under test (1024).
//! - `OPALE_YARDSTICK_REPEATS` sets how often each count is rendered (5).
//! - `OPALE_YARDSTICK_REFERENCE` sets the samples of the converged render
//!   (4096); `0` skips it and the quality columns, for an adapter too slow to
//!   converge. The quality at a sample count can then be read from a faster
//!   adapter's table.
//! - `OPALE_YARDSTICK_BASELINE` names a folder that keeps the converged
//!   renders. A render that is there is loaded instead of drawn again, so
//!   that a changed engine is measured against the images of the engine
//!   before the change. Cargo runs the tests in `crates/opale`, so a relative
//!   folder starts there.
//!
//! A second measurement is about a scene that changes before every frame of
//! a view. A changed scene has to be prepared again before it is drawn, and
//! the rows tell what each part of that costs: starting the view over, making
//! the tables of a version, laying out and uploading the triangles, and
//! building the tree of a mesh.
//!
//! - `OPALE_YARDSTICK_VERSIONS` sets how many frames each row times (16);
//!   `0` skips the measurement.
//!
//! The same measurement runs in a browser:
//!
//! ```sh
//! python3 crates/opale/tests/browser/run.py --browser chrome --gpu --release -- \
//!     time_of_a_frame_while_the_scene_changes --include-ignored
//! ```
#![cfg(not(target_arch = "wasm32"))]

mod common;

use common::{checks, flip_mean, from_pfm, native_engine, to_pfm};
use opale::{Camera, Engine, Extent, Image, RenderDesc, Settings, Version};
use std::path::PathBuf;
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

/// Where the converged render of a scene is kept between runs, if anywhere.
fn kept(name: &str, extent: Extent, samples: u32) -> Option<PathBuf> {
    let folder = std::env::var_os("OPALE_YARDSTICK_BASELINE")?;
    Some(PathBuf::from(folder).join(format!(
        "{name}-{}x{}-{samples}-seed{}.pfm",
        extent.width,
        extent.height,
        checks::REFERENCE_SEED
    )))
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
            let kept = kept(name, extent, converged);
            let image = match kept.as_ref().and_then(|path| std::fs::read(path).ok()) {
                Some(bytes) => {
                    let image = from_pfm(&bytes);
                    assert_eq!(image.extent, extent, "the kept render has another size");
                    println!("  converged render: {converged} samples, loaded from a kept file");
                    image
                }
                None => {
                    let (image, took) = render(
                        &engine,
                        &scene,
                        extent,
                        converged,
                        exact(checks::REFERENCE_SEED),
                    );
                    println!("  converged render: {converged} samples in {took:.1?}");
                    if let Some(path) = &kept {
                        let folder = path.parent().expect("a file in a folder");
                        std::fs::create_dir_all(folder).expect("the folder can be made");
                        std::fs::write(path, to_pfm(&image)).expect("the render can be kept");
                        println!("  kept as {}", path.display());
                    }
                    image
                }
            };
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

#[test]
#[ignore = "a measurement, not a check; run it with --release --ignored --nocapture"]
fn time_of_a_frame_while_the_scene_changes() {
    let extent = size();
    let versions = number("OPALE_YARDSTICK_VERSIONS", 16);
    if versions == 0 {
        println!("skipped: OPALE_YARDSTICK_VERSIONS is 0");
        return;
    }
    let start = Instant::now();
    let clock = move || start.elapsed().as_secs_f64() * 1.0e3;
    for grid in [128, 256] {
        for image_sky in [false, true] {
            let engine = native_engine();
            let info = engine.adapter();
            let rows = pollster::block_on(checks::a_changing_scene(
                &engine, grid, image_sky, extent, versions, &clock,
            ));
            let sky = if image_sky {
                let (width, height) = checks::CHANGING_SKY;
                format!("a {width}x{height} sky image")
            } else {
                "a uniform sky".to_owned()
            };
            println!(
                "\n{} triangles under {sky} at {}x{} on {} ({}), {versions} frames a row",
                2 * grid * grid,
                extent.width,
                extent.height,
                info.adapter,
                info.name
            );
            println!("  before each frame          | frame: median (range)    | added");
            print!("{}", checks::changing_scene_report(&rows));
        }
    }
}
