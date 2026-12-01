//! `opale` is a GPU compute rendering engine for the Hyperish family.
//!
//! It runs on four adapters: Vulkan, D3D12, Metal and WebGPU. Every adapter
//! opens its device with the WebGPU default limits, so the same kernels run on
//! all four.
//!
//! The renderer itself is not here yet. This version opens an adapter and
//! checks that it runs the kind of kernel path tracing needs:
//!
//! ```no_run
//! # async fn example() -> Result<(), opale::Error> {
//! let engine = opale::Engine::new(opale::AdapterRequest::default()).await?;
//! println!("{} on {}", engine.adapter().adapter, engine.adapter().name);
//! let probe = engine.probe(1 << 16).await?;
//! println!("{} node visits in {} ms", probe.visits, probe.run_ms);
//! # Ok(())
//! # }
//! ```

mod adapter;
mod engine;
mod error;
mod probe;

pub use adapter::{Adapter, AdapterInfo, AdapterRequest};
pub use engine::Engine;
pub use error::Error;
pub use probe::Probe;
pub use wgpu;
