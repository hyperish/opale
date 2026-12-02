//! The environment check on the native adapters.
//!
//! `OPALE_ADAPTER` names the adapter the run must use: `vulkan`, `d3d12` or
//! `metal`. Without it the platform default is used. A missing adapter fails
//! the test; it is never skipped.
#![cfg(not(target_arch = "wasm32"))]

mod common;

use common::native_engine as engine;
use opale::{Adapter, Engine, Error};

#[test]
fn the_requested_adapter_opens_with_webgpu_default_limits() {
    let engine = engine();
    let info = engine.adapter();
    println!(
        "adapter: {} | {} | {} | software: {} | tracing: {:?}",
        info.adapter, info.name, info.driver, info.software, info.tracing
    );
    println!(
        "limits of drawing below the default: {:?}",
        common::drawing_limits_below_default(&engine.device().limits(), info.tracing)
    );
    assert_eq!(engine.device().features(), common::features(info.tracing));
}

/// The way the engine traces rays is the one the run expects.
/// `OPALE_EXPECT_TRACING` names it, `hardware` or `compute`, and CI must name
/// it, so an adapter that stops offering ray queries fails the job instead of
/// passing on the other path.
#[test]
fn the_engine_traces_rays_the_way_the_run_expects() {
    let tracing = engine().adapter().tracing;
    println!("tracing: {tracing:?}");
    let expected = match std::env::var("OPALE_EXPECT_TRACING").ok().as_deref() {
        Some("hardware") => opale::Tracing::Hardware,
        Some("compute") => opale::Tracing::Compute,
        None | Some("") => {
            assert!(
                std::env::var_os("CI").is_none(),
                "CI must set OPALE_EXPECT_TRACING to hardware or compute"
            );
            return;
        }
        Some(other) => panic!("OPALE_EXPECT_TRACING={other} is not hardware or compute"),
    };
    assert_eq!(tracing, expected);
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

/// The Sobol sequence is a port of `sobol_burley`, and must draw what the
/// crate does, bit for bit.
#[test]
fn the_adapter_draws_the_sobol_sequence_of_sobol_burley() {
    let engine = engine();
    let reference = |index, seed| sobol_burley::sample_4d(index, 0, seed);
    pollster::block_on(engine.probe_sequence(1 << 18, reference))
        .expect("the sequence must match the crate");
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
