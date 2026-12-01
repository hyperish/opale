//! The environment check on the WebGPU adapter, in a headless browser.
//!
//! Run with `cargo test --target wasm32-unknown-unknown -p opale --test web`.
//! `tests/browser/` has the Chrome options for SwiftShader and for the GPU.
#![cfg(target_arch = "wasm32")]

use opale::{Adapter, Engine};
use wasm_bindgen_test::{console_log, wasm_bindgen_test, wasm_bindgen_test_configure};

wasm_bindgen_test_configure!(run_in_browser);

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
    assert_eq!(engine.device().limits(), opale::wgpu::Limits::default());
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
