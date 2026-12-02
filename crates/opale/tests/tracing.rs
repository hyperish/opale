//! Hardware ray tracing against the compute path on the native adapters.
//!
//! `OPALE_ADAPTER` names the adapter the run must use, as in `adapters.rs`.
//! Where the engine takes no ray queries (an adapter without them, or one
//! that runs on the CPU) both engines take the compute path; `adapters.rs`
//! checks that the run expected that. `OPALE_TRACING=ray-queries` takes them
//! on the CPU as well.
#![cfg(not(target_arch = "wasm32"))]

mod common;

use common::{checks, flip_mean, native_engine_tracing, quad};
use opale::{
    Camera, Engine, Environment, Extent, Image, Light, OpenPbr, RenderDesc, Settings, Tracing,
    Transform, Version,
};

const SAMPLES: u32 = 64;

fn render(engine: &Engine, version: &Version, camera: Camera, seed: u32) -> Image {
    pollster::block_on(
        engine
            .render(RenderDesc {
                version: version.clone(),
                camera,
                extent: Extent::new(160, 120),
                samples: SAMPLES,
                settings: Settings {
                    seed,
                    ..Settings::default()
                },
            })
            .finish(),
    )
    .expect("the render finishes")
}

/// A floor lit by two lights of the same size, one right below the other. The
/// lower one hides the upper one from the floor below them, as any surface
/// would: a shadow ray skips the light it aims at and no other.
fn a_light_below_a_light(engine: &Engine) -> (Version, Camera) {
    let mut edit = engine.scene().edit();
    let floor = edit.mesh(quad([-4.0, 0.0, 4.0], [8.0, 0.0, 0.0], [0.0, 0.0, -8.0]));
    let paint = edit.material(OpenPbr {
        base_color: [0.8; 3],
        specular_weight: 0.0,
        ..OpenPbr::default()
    });
    edit.instances(floor, paint, &[Transform::IDENTITY]);
    // `edge_u × edge_v` points down for both.
    for (height, radiance) in [(2.0, [8.0, 2.0, 2.0]), (1.5, [2.0, 2.0, 8.0])] {
        edit.light(Light::area(
            [-0.5, height, -0.5],
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            radiance,
        ));
    }
    edit.environment(Environment::Uniform([0.05; 3]));
    let camera = Camera {
        position: [0.0, 3.0, 4.0],
        target: [0.0, 0.0, 0.0],
        up: [0.0, 1.0, 0.0],
        vertical_fov: 0.9,
    };
    (edit.commit(), camera)
}

/// The same scene, seed and samples draw the same image on both paths, up to
/// the pixels where the two triangle tests part: much closer than two seeds
/// on one path are. On this machine (Apple M5 Pro, 2026-12-02) the two paths
/// were 0.00000 to 0.00011 apart and two seeds 0.013 to 0.078.
#[test]
fn hardware_ray_tracing_draws_what_the_compute_path_draws() {
    let hardware = native_engine_tracing(Tracing::Hardware);
    let compute = native_engine_tracing(Tracing::Compute);
    println!("tracing: {:?}", hardware.adapter().tracing);
    let mut scenes: Vec<(&str, Version, Camera)> = checks::REFERENCE_SCENES
        .iter()
        .map(|&name| {
            // A reference scene starts from an empty scene of its own; a
            // version renders on any engine.
            let builder = native_engine_tracing(Tracing::Compute);
            let (version, camera) = checks::reference_scene(&builder, name);
            (name, version, camera)
        })
        .collect();
    let (version, camera) = a_light_below_a_light(&hardware);
    scenes.push(("a light below a light", version, camera));
    let mut failures = Vec::new();
    for (name, version, camera) in &scenes {
        let on_hardware = render(&hardware, version, *camera, 0);
        let on_compute = render(&compute, version, *camera, 0);
        let other_seed = render(&compute, version, *camera, 1);
        let paths = flip_mean(&on_compute, &on_hardware);
        let seeds = flip_mean(&on_compute, &other_seed);
        println!("{name}: the two paths {paths:.5}, two seeds {seeds:.5}");
        if paths >= seeds / 20.0 {
            failures.push(format!(
                "{name}: the two paths differ by {paths}, two seeds by {seeds}"
            ));
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}

/// A floor of two tiles and a wall, the first tile mesh lit from above.
fn tiles_and_a_wall(engine: &Engine) -> (opale::Edit, opale::MeshId, Camera) {
    let mut edit = engine.scene().edit();
    let paint = edit.material(OpenPbr {
        base_color: [0.7, 0.6, 0.5],
        specular_weight: 0.0,
        ..OpenPbr::default()
    });
    let first = edit.mesh(quad([-3.0, 0.0, 3.0], [3.0, 0.0, 0.0], [0.0, 0.0, -6.0]));
    let wall = edit.mesh(quad([-3.0, 0.0, -3.0], [6.0, 0.0, 0.0], [0.0, 3.0, 0.0]));
    edit.instances(first, paint, &[Transform::IDENTITY]);
    edit.instances(wall, paint, &[Transform::IDENTITY]);
    // `edge_u × edge_v` points down.
    edit.light(Light::area(
        [-0.5, 2.5, -0.5],
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
        [6.0, 6.0, 6.0],
    ));
    edit.environment(Environment::Uniform([0.05; 3]));
    let camera = Camera {
        position: [0.0, 2.5, 6.0],
        target: [0.0, 0.5, 0.0],
        up: [0.0, 1.0, 0.0],
        vertical_fov: 0.9,
    };
    (edit, first, camera)
}

/// A mesh that a new mesh table shares with the last keeps its BLAS on the
/// hardware path, though its triangles move in the table: the first mesh is
/// removed and a new one added while a render of the last version still
/// holds its geometry, which is then let go before the new version renders.
#[test]
fn a_mesh_kept_across_mesh_tables_draws_what_the_compute_path_draws() {
    let hardware = native_engine_tracing(Tracing::Hardware);
    let compute = native_engine_tracing(Tracing::Compute);
    let (edit, first, camera) = tiles_and_a_wall(&hardware);
    let last = edit.commit();
    let desc = |version: &Version| RenderDesc {
        version: version.clone(),
        camera,
        extent: Extent::new(160, 120),
        samples: SAMPLES,
        settings: Settings::default(),
    };
    let mut holding = hardware.render(desc(&last));
    pollster::block_on(holding.advance()).expect("the last version renders");

    let mut edit = hardware.scene().edit();
    edit.remove_mesh(first);
    let paint = edit.material(OpenPbr {
        base_color: [0.4, 0.6, 0.7],
        specular_weight: 0.0,
        ..OpenPbr::default()
    });
    let second = edit.mesh(quad([0.0, 0.0, 3.0], [3.0, 0.0, 0.0], [0.0, 0.0, -6.0]));
    edit.instances(second, paint, &[Transform::IDENTITY]);
    let next = edit.commit();
    let mut drawing = hardware.render(desc(&next));
    pollster::block_on(drawing.advance()).expect("the next version starts");
    drop(holding);
    drop(last);

    let on_hardware = pollster::block_on(drawing.finish()).expect("the render finishes");
    let on_compute = render(&compute, &next, camera, 0);
    let other_seed = render(&compute, &next, camera, 1);
    let paths = flip_mean(&on_compute, &on_hardware);
    let seeds = flip_mean(&on_compute, &other_seed);
    println!(
        "tracing: {:?}; the two paths {paths:.5}, two seeds {seeds:.5}",
        hardware.adapter().tracing
    );
    assert!(
        paths < seeds / 20.0,
        "the two paths differ by {paths}, two seeds by {seeds}"
    );
}
