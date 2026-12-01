//! The environment check on the native adapters.
//!
//! `OPALE_ADAPTER` names the adapter the run must use: `vulkan`, `d3d12` or
//! `metal`. Without it the platform default is used. A missing adapter fails
//! the test; it is never skipped.
#![cfg(not(target_arch = "wasm32"))]

use opale::{Adapter, Engine, Error};

fn requested() -> Adapter {
    match std::env::var("OPALE_ADAPTER").ok().as_deref() {
        None | Some("") => Adapter::platform_default(),
        Some("vulkan") => Adapter::Vulkan,
        Some("d3d12") => Adapter::D3d12,
        Some("metal") => Adapter::Metal,
        Some(other) => panic!("OPALE_ADAPTER={other} is not vulkan, d3d12 or metal"),
    }
}

fn engine() -> Engine {
    let adapter = requested();
    let engine = pollster::block_on(Engine::new(adapter))
        .unwrap_or_else(|error| panic!("the {adapter} adapter must open: {error}"));
    assert_eq!(engine.adapter().adapter, adapter);
    engine
}

#[test]
fn the_requested_adapter_opens_with_webgpu_default_limits() {
    let engine = engine();
    let info = engine.adapter();
    println!(
        "adapter: {} | {} | {} | software: {}",
        info.adapter, info.name, info.driver, info.software
    );
    assert_eq!(engine.device().limits(), opale::wgpu::Limits::default());
    assert_eq!(engine.device().features(), opale::wgpu::Features::empty());
}

#[test]
fn the_adapter_runs_the_traversal_kernel_and_matches_the_cpu() {
    let engine = engine();
    for keys in [1 << 12, 1 << 18] {
        let probe = pollster::block_on(engine.probe(keys)).expect("the probe must pass");
        assert_eq!(probe.keys, keys);
        println!(
            "probe: {} keys, {} node visits, prepare {:.1} ms, run {:.1} ms, {:.1} M visits/s",
            probe.keys,
            probe.visits,
            probe.prepare_ms,
            probe.run_ms,
            probe.visits as f64 / probe.run_ms.max(0.001) / 1e3,
        );
    }
}

#[test]
fn an_adapter_the_platform_lacks_is_an_error_that_names_it() {
    let missing = if cfg!(windows) {
        Adapter::Metal
    } else {
        Adapter::D3d12
    };
    match pollster::block_on(Engine::new(missing)) {
        Err(Error::NoAdapter(tried)) => assert_eq!(tried[0].0, missing),
        other => panic!("expected NoAdapter, got {other:?}"),
    }
}
