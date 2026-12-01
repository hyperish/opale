//! The path tracer on the native adapters.
//!
//! `OPALE_ADAPTER` names the adapter the run must use, as in `adapters.rs`.
#![cfg(not(target_arch = "wasm32"))]

mod common;

use common::{checks, native_engine as engine};
use opale::Engine;

macro_rules! on_this_adapter {
    ($($name:ident),* $(,)?) => {
        $(
            #[test]
            fn $name() {
                let started = std::time::Instant::now();
                pollster::block_on(checks::$name(&engine()));
                println!("{}: {:.0?}", stringify!($name), started.elapsed());
            }
        )*
    };
}

on_this_adapter!(
    diffuse_sphere_in_uniform_light,
    diffuse_plane_under_uniform_light,
    mirror_metal_in_uniform_light,
    white_dielectric_in_uniform_light,
    rough_metal_in_uniform_light,
    plane_under_a_square_light,
    constant_environment_image_matches_uniform_light,
    half_lit_environment_image_over_a_plane,
    the_three_sampling_modes_agree,
    clear_glass_in_uniform_light,
    absorbing_slab_seen_head_on,
    an_open_sheet_of_glass_is_a_half_space,
    the_three_sampling_modes_agree_through_glass,
    the_same_seed_repeats_the_image,
    a_render_keeps_its_version_through_commits,
    a_view_and_a_final_render_advance_together,
    a_view_accumulates_the_image_a_final_render_draws,
    a_view_recovers_from_a_zero_size,
    a_view_follows_the_latest_version,
    a_version_of_another_scene_renders_as_itself,
    a_lost_device_is_an_error,
    requests_beyond_the_limits_are_errors,
);

#[test]
#[ignore = "builds a scene of 2.8 million triangles; run it with --ignored"]
fn the_largest_scene_fits_one_binding() {
    let started = Instant::now();
    pollster::block_on(checks::the_largest_scene_fits_one_binding(&engine()));
    println!(
        "the largest scene: {} triangles in {:.1?}",
        checks::MOST_TRIANGLES,
        started.elapsed()
    );
}

// The checks below use threads, so they run on the native adapters only. The
// browser runs the interleaved variants above.

use opale::{
    Camera, Environment, Extent, MaterialId, OpenPbr, RenderDesc, Settings, Transform, Version,
};
use std::{
    sync::{
        atomic::{AtomicBool, Ordering},
        mpsc,
    },
    time::{Duration, Instant},
};

fn matte(color: [f32; 3]) -> OpenPbr {
    OpenPbr {
        base_color: color,
        specular_weight: 0.0,
        ..OpenPbr::default()
    }
}

/// A sphere in uniform light, and the material that paints it.
fn painted_sphere(engine: &Engine) -> (Version, MaterialId, Camera) {
    let mut edit = engine.scene().edit();
    let mesh = edit.mesh(common::sphere(24, 48));
    let paint = edit.material(matte([0.8, 0.2, 0.2]));
    edit.instances(mesh, paint, &[Transform::IDENTITY]);
    edit.environment(Environment::Uniform([1.0; 3]));
    let camera = Camera {
        position: [0.0, 0.0, 4.0],
        target: [0.0; 3],
        up: [0.0, 1.0, 0.0],
        vertical_fov: 0.6,
    };
    (edit.commit(), paint, camera)
}

#[test]
fn another_thread_commits_while_a_final_render_keeps_its_version() {
    const SAMPLES: u32 = 64;
    const COMMITS: u64 = 16;
    let engine = engine();
    let (pinned, paint, camera) = painted_sphere(&engine);
    let desc = RenderDesc {
        version: pinned.clone(),
        camera,
        extent: Extent::new(64, 64),
        samples: SAMPLES,
        settings: Settings::default(),
    };
    let alone = pollster::block_on(engine.render(desc.clone()).finish()).expect("the render alone");

    let mut job = engine.render(desc.clone());
    pollster::block_on(job.advance()).expect("the first batch");
    let (committed, commits) = mpsc::channel();
    let editor = {
        let scene = engine.scene().clone();
        std::thread::spawn(move || {
            let mut slowest = Duration::ZERO;
            for step in 0..COMMITS {
                let shade = step as f32 / COMMITS as f32;
                let started = Instant::now();
                let mut edit = scene.edit();
                edit.set_material(paint, matte([shade, 1.0 - shade, 0.5]));
                let version = edit.commit();
                slowest = slowest.max(started.elapsed());
                committed
                    .send(version.id())
                    .expect("the render is still running");
            }
            slowest
        })
    };
    // The render keeps drawing while the other thread commits, and does not
    // draw its second half before every commit is in.
    while job.progress().samples < SAMPLES / 2 {
        pollster::block_on(job.advance()).expect("a batch");
    }
    let seen = commits.iter().take(COMMITS as usize).count() as u64;
    let halfway = job.progress().samples;
    assert!(halfway < SAMPLES, "the render finished before the commits");
    while job.progress().samples < SAMPLES {
        pollster::block_on(job.advance()).expect("a batch");
    }
    let slowest = editor.join().expect("the editing thread");
    let image = pollster::block_on(job.preview()).expect("the image");
    println!("{COMMITS} commits during the render, the slowest took {slowest:.0?}");
    assert_eq!(seen, COMMITS);
    assert_eq!(
        common::largest_difference(&image, &alone),
        0.0,
        "the render drew something other than the version it pinned"
    );

    let latest = engine.scene().latest();
    assert_eq!(latest.id(), pinned.id() + COMMITS);
    let next = RenderDesc {
        version: latest,
        ..desc
    };
    let after = pollster::block_on(engine.render(next).finish()).expect("the next render");
    assert!(
        common::largest_difference(&after, &alone) > 0.1,
        "the next render does not show the new version"
    );
}

#[test]
fn a_view_and_a_final_render_on_two_threads_both_gain_samples() {
    const SAMPLES: u32 = 64;
    /// Generous for a software adapter on a shared CI machine.
    const DEADLINE: Duration = Duration::from_secs(120);
    let engine = engine();
    let (version, _, camera) = painted_sphere(&engine);
    let extent = Extent::new(64, 64);
    let mut live = engine.view(camera, extent);
    pollster::block_on(live.frame()).expect("the first frame");

    let started = Instant::now();
    let finished = std::sync::Arc::new(AtomicBool::new(false));
    // The future moves to the other thread, so it has to be `Send`.
    let rendering = engine
        .render(RenderDesc {
            version,
            camera,
            extent,
            samples: SAMPLES,
            settings: Settings::default(),
        })
        .finish();
    let renderer = {
        let finished = finished.clone();
        std::thread::spawn(move || {
            let image = pollster::block_on(rendering);
            finished.store(true, Ordering::Release);
            image
        })
    };
    let mut frames = 0;
    while !finished.load(Ordering::Acquire) {
        pollster::block_on(live.frame()).expect("a frame");
        frames += 1;
    }
    let image = renderer
        .join()
        .expect("the rendering thread")
        .expect("the final render");
    let elapsed = started.elapsed();
    println!("{SAMPLES} final samples and {frames} view frames in {elapsed:.0?}");
    assert!(elapsed < DEADLINE, "both took {elapsed:.0?}");
    assert!(image.pixels.iter().all(|pixel| pixel[3] == 1.0));
    // The final render takes several batches on any adapter, and the view
    // gets a turn after each.
    assert!(
        frames >= 3,
        "the view drew {frames} frames during {SAMPLES} final samples"
    );
    let seen = pollster::block_on(live.image()).expect("the view image");
    assert!(seen.pixels.iter().all(|pixel| pixel[3] == 1.0));
}
