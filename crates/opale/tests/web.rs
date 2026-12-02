//! The WebGPU adapter in a headless browser: the environment check, the path
//! tracer checks, and the reference scenes.
//!
//! Run with `python3 crates/opale/tests/browser/run.py`, which also compares
//! the images the browser draws with the reference images. `tests/browser/`
//! has the Chrome options for SwiftShader and for the GPU.
#![cfg(target_arch = "wasm32")]

mod common;

use common::checks;
use opale::{Adapter, Engine, Extent};
use wasm_bindgen::JsCast;
use wasm_bindgen_test::{console_log, wasm_bindgen_test, wasm_bindgen_test_configure};

wasm_bindgen_test_configure!(run_in_browser);

macro_rules! on_webgpu {
    ($($name:ident),* $(,)?) => {
        $(
            #[wasm_bindgen_test]
            async fn $name() {
                let engine = engine().await;
                let started = js_sys::Date::now();
                checks::$name(&engine).await;
                console_log!("{}: {:.0} ms", stringify!($name), js_sys::Date::now() - started);
            }
        )*
    };
}

// The same checks as `render.rs` runs on the native adapters. The browser has
// one thread, so the concurrency checks interleave on it.
on_webgpu!(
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

async fn engine() -> Engine {
    let engine = Engine::new(Adapter::WebGpu)
        .await
        .unwrap_or_else(|error| panic!("the WebGPU adapter must open: {error}"));
    assert_eq!(engine.adapter().adapter, Adapter::WebGpu);
    engine
}

#[wasm_bindgen_test]
async fn the_webgpu_adapter_opens_with_default_limits() {
    let engine = engine().await;
    let info = engine.adapter();
    console_log!(
        "adapter: {} | {} | software: {}",
        info.adapter,
        browser_gpu().await,
        info.software
    );
    console_log!(
        "limits of drawing below the default: {:?}",
        common::drawing_limits_below_default(&engine.device().limits(), info.tracing)
    );
    // A browser offers no ray queries, so the engine takes the compute path.
    assert_eq!(info.tracing, opale::Tracing::Compute);
    assert_eq!(engine.device().features(), opale::wgpu::Features::empty());
}

#[wasm_bindgen_test]
async fn the_webgpu_adapter_runs_the_traversal_kernel_and_matches_the_cpu() {
    let engine = engine().await;
    for keys in [1 << 12, 1 << 18] {
        let probe = engine.probe(keys).await.expect("the probe must pass");
        assert_eq!(probe.keys, keys);
        console_log!(
            "probe: {} keys, {} node visits, prepare {:.1} ms, run {:.1} ms, {:.1} M visits/s",
            probe.keys,
            probe.visits,
            probe.prepare_ms,
            probe.run_ms,
            probe.visits as f64 / probe.run_ms.max(0.001) / 1e3,
        );
    }
}

/// The Sobol sequence is a port of `sobol_burley`, and must draw what the
/// crate does, bit for bit.
#[wasm_bindgen_test]
async fn the_webgpu_adapter_draws_the_sobol_sequence_of_sobol_burley() {
    let engine = engine().await;
    let reference = |index, seed| sobol_burley::sample_4d(index, 0, seed);
    engine
        .probe_sequence(1 << 18, reference)
        .await
        .expect("the sequence must match the crate");
}

/// The vendor and architecture the browser reports, which wgpu leaves empty.
async fn browser_gpu() -> String {
    let promise = js_sys::eval(
        "navigator.gpu.requestAdapter().then(a => \
         `${a.info.vendor} ${a.info.architecture} | ${navigator.userAgent}`)",
    )
    .expect("the browser has WebGPU");
    wasm_bindgen_futures::JsFuture::from(js_sys::Promise::from(promise))
        .await
        .ok()
        .and_then(|info| info.as_string())
        .unwrap_or_default()
}

/// Where `tests/browser/run.py` listens for the images, and whether it wants
/// the reference images or the ones to compare with them.
const IMAGE_SINK: Option<&str> = option_env!("OPALE_IMAGE_SINK");
const IMAGE_ROLE: Option<&str> = option_env!("OPALE_IMAGE_ROLE");

#[wasm_bindgen_test]
#[ignore = "builds a scene of 2.8 million triangles; run it with --ignored"]
async fn the_largest_scene_fits_one_binding() {
    let engine = engine().await;
    let started = js_sys::Date::now();
    checks::the_largest_scene_fits_one_binding(&engine).await;
    console_log!(
        "the largest scene: {} triangles in {:.0} ms",
        checks::MOST_TRIANGLES,
        js_sys::Date::now() - started
    );
}

/// How many frames each row of the measurement below times.
const VERSIONS: Option<&str> = option_env!("OPALE_YARDSTICK_VERSIONS");

/// Milliseconds from the page's clock, which is finer than the date's.
fn now() -> f64 {
    let global = js_sys::global();
    js_sys::Reflect::get(&global, &"performance".into())
        .ok()
        .and_then(|performance| {
            let now = js_sys::Reflect::get(&performance, &"now".into()).ok()?;
            let now = now.dyn_into::<js_sys::Function>().ok()?;
            now.call0(&performance).ok()?.as_f64()
        })
        .unwrap_or_else(js_sys::Date::now)
}

/// The measurement of `tests/yardstick.rs` about a changing scene, in the
/// browser. Build it with optimization: `run.py --release`.
#[wasm_bindgen_test]
#[ignore = "a measurement, not a check; run it with --include-ignored"]
async fn time_of_a_frame_while_the_scene_changes() {
    let versions = VERSIONS.map_or(16, |text| text.parse().expect("a number of frames"));
    let extent = Extent::new(640, 360);
    console_log!("measured in: {}", browser_gpu().await);
    for grid in [128, 256] {
        for image_sky in [false, true] {
            let engine = engine().await;
            let rows =
                checks::a_changing_scene(&engine, grid, image_sky, extent, versions, &now).await;
            let sky = if image_sky {
                let (width, height) = checks::CHANGING_SKY;
                format!("a {width}x{height} sky image")
            } else {
                "a uniform sky".to_owned()
            };
            console_log!(
                "{} triangles under {sky} at {}x{}, {versions} frames a row\n{}",
                2 * grid * grid,
                extent.width,
                extent.height,
                checks::changing_scene_report(&rows)
            );
        }
    }
}

/// The FLIP metric does not run in the browser, so the images go to
/// `tests/browser/run.py`, which compares them afterwards. The same test
/// renders the reference images when the script asks for them.
#[wasm_bindgen_test]
async fn the_reference_scenes_render_in_the_browser() {
    let sink = IMAGE_SINK
        .expect("the images need somewhere to go: run python3 crates/opale/tests/browser/run.py");
    // The committed reference images were drawn with independent random
    // numbers, so that is what draws them again.
    let (samples, seed, sequence) = match IMAGE_ROLE {
        Some("reference") => (
            checks::REFERENCE_SAMPLES,
            checks::REFERENCE_SEED,
            opale::Sequence::Random,
        ),
        _ => (
            checks::TEST_SAMPLES,
            checks::TEST_SEED,
            opale::Sequence::default(),
        ),
    };
    console_log!("images drawn by: {}", browser_gpu().await);
    for name in checks::REFERENCE_SCENES {
        let engine = engine().await;
        let scene = checks::reference_scene(&engine, name);
        let started = js_sys::Date::now();
        let settings = opale::Settings {
            seed,
            sequence,
            ..checks::exact()
        };
        let image = checks::render_reference(&engine, &scene, samples, settings).await;
        console_log!(
            "{name}: {samples} samples, seed {seed}, {sequence:?}, {:.0} ms",
            js_sys::Date::now() - started
        );
        assert!(
            image.pixels.iter().all(
                |pixel| pixel[3] == 1.0 && pixel[..3].iter().all(|channel| channel.is_finite())
            ),
            "{name} has a pixel without a finite colour"
        );
        post(&format!("{sink}/{name}.pfm"), &common::to_pfm(&image)).await;
    }
}

/// Sends `bytes` to the image sink and fails unless it took them.
async fn post(url: &str, bytes: &[u8]) {
    let send = js_sys::Function::new_with_args(
        "url, body",
        "return fetch(url, { method: 'POST', body }).then(response => { \
         if (!response.ok) throw new Error(`the sink answered ${response.status}`); })",
    );
    let promise = send
        .call2(
            &wasm_bindgen::JsValue::NULL,
            &url.into(),
            &js_sys::Uint8Array::from(bytes),
        )
        .expect("the browser has fetch");
    wasm_bindgen_futures::JsFuture::from(js_sys::Promise::from(promise))
        .await
        .unwrap_or_else(|error| panic!("the image sink at {url} must take the image: {error:?}"));
}
