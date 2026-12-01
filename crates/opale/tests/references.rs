//! The reference scenes against the committed reference images.
//!
//! `tests/references/README.md` says how the reference images were made and
//! what the tolerance is based on.
#![cfg(not(target_arch = "wasm32"))]

mod common;

use common::{checks, flip_mean, from_pfm, native_engine};
use opale::Image;
use std::path::{Path, PathBuf};

/// Reads a reference image. `OPALE_REFERENCES` names the folder on a device
/// that does not have the source tree.
fn reference(name: &str) -> Image {
    let folder = std::env::var_os("OPALE_REFERENCES").map_or_else(
        || Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/references"),
        PathBuf::from,
    );
    let path = folder.join(format!("{name}.pfm"));
    let bytes = std::fs::read(&path).unwrap_or_else(|error| {
        panic!("the reference image {} must exist: {error}", path.display())
    });
    from_pfm(&bytes)
}

#[track_caller]
fn assert_matches(name: &str, image: &Image, whose: &str) {
    let error = flip_mean(&reference(name), image);
    println!("{name}: mean FLIP {error:.4} ({whose})");
    assert!(
        error <= checks::FLIP_TOLERANCE,
        "{name} drawn by {whose} has a mean FLIP error of {error:.4}, above {}",
        checks::FLIP_TOLERANCE
    );
}

#[test]
fn the_adapter_matches_the_reference_images() {
    for name in checks::REFERENCE_SCENES {
        let engine = native_engine();
        let scene = checks::reference_scene(&engine, name);
        let started = std::time::Instant::now();
        let image = pollster::block_on(checks::render_reference(
            &engine,
            &scene,
            checks::TEST_SAMPLES,
            opale::Settings {
                seed: checks::TEST_SEED,
                ..checks::exact()
            },
        ));
        println!(
            "{name}: {} samples in {:.1?}",
            checks::TEST_SAMPLES,
            started.elapsed()
        );
        assert_matches(name, &image, &engine.adapter().adapter.to_string());
    }
}

/// The comparison can tell a wrong image from noise: a render that loses the
/// light of every bounce after the second is outside the tolerance.
#[test]
fn a_render_with_two_bounces_is_outside_the_tolerance() {
    for name in checks::REFERENCE_SCENES {
        let engine = native_engine();
        let scene = checks::reference_scene(&engine, name);
        let image = pollster::block_on(checks::render_reference(
            &engine,
            &scene,
            checks::TEST_SAMPLES,
            opale::Settings {
                max_bounces: 2,
                seed: checks::TEST_SEED,
                ..opale::Settings::default()
            },
        ));
        let error = flip_mean(&reference(name), &image);
        println!("{name}: mean FLIP {error:.4} with two bounces");
        assert!(
            error > checks::FLIP_TOLERANCE,
            "{name} with two bounces has a mean FLIP error of {error:.4}, within {}",
            checks::FLIP_TOLERANCE
        );
    }
}

/// Run by `tests/browser/run.py` after the browser tests, with the directory
/// the browser's images were posted to in `OPALE_BROWSER_IMAGES`.
#[test]
#[ignore = "needs the images of a browser run; use tests/browser/run.py"]
fn the_images_from_the_browser_match_the_reference_images() {
    let directory = PathBuf::from(
        std::env::var("OPALE_BROWSER_IMAGES").expect("OPALE_BROWSER_IMAGES names the directory"),
    );
    for name in checks::REFERENCE_SCENES {
        let path = directory.join(format!("{name}.pfm"));
        let bytes = std::fs::read(&path).unwrap_or_else(|error| {
            panic!("the browser must have posted {}: {error}", path.display())
        });
        assert_matches(name, &from_pfm(&bytes), "the browser");
    }
}
