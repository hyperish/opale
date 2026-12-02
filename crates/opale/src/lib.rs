//! `opale` is a GPU compute rendering engine for the Hyperish family.
//!
//! It path traces a scene on one of four adapters: Vulkan, D3D12, Metal and
//! WebGPU. Every adapter opens its device with the WebGPU default limits, so
//! the same kernels run on all four.
//!
//! A scene is edited in versions from any thread. A final render draws the
//! version it was given; a real-time view follows the latest one and
//! accumulates the same path tracer between frames.
//!
//! ```no_run
//! # async fn example() -> Result<(), opale::Error> {
//! use opale::{Camera, Engine, Environment, Extent, Mesh, OpenPbr, RenderDesc, Settings, Transform};
//!
//! let engine = Engine::new(opale::AdapterRequest::default()).await?;
//!
//! let mut edit = engine.scene().edit();
//! let triangle = Mesh::new(
//!     vec![[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.5, 0.0]],
//!     vec![0, 1, 2],
//! )?;
//! let mesh = edit.mesh(triangle);
//! let paint = edit.material(OpenPbr::default());
//! edit.instances(mesh, paint, &[Transform::IDENTITY]);
//! edit.environment(Environment::Uniform([1.0; 3]));
//! let version = edit.commit();
//!
//! let camera = Camera {
//!     position: [0.0, 0.5, 4.0],
//!     target: [0.0, 0.5, 0.0],
//!     up: [0.0, 1.0, 0.0],
//!     vertical_fov: 0.6,
//! };
//! let extent = Extent::new(256, 256);
//!
//! // A view adds one sample of the latest version with every frame.
//! let mut view = engine.view(camera, extent);
//! view.frame().await?;
//!
//! // A final render draws while it is awaited.
//! let job = engine.render(RenderDesc {
//!     version,
//!     camera,
//!     extent,
//!     samples: 64,
//!     settings: Settings::default(),
//! });
//! let image = job.finish().await?;
//! assert_eq!(image.pixels.len(), 256 * 256);
//! # Ok(())
//! # }
//! ```

mod adapter;
mod bvh;
mod engine;
mod error;
mod math;
mod probe;
mod render;
mod resident;
mod scene;
#[cfg(test)]
mod sequence;
mod tracer;

pub use adapter::{Adapter, AdapterInfo, AdapterRequest};
pub use engine::Engine;
pub use error::Error;
pub use math::{Transform, Vec3};
pub use probe::Probe;
pub use render::{Frame, Image, Job, Progress, RenderDesc, Sampling, Sequence, Settings, View};
pub use scene::{
    Camera, Edit, Environment, EnvironmentImage, Extent, InstancesId, Light, LightId, MaterialId,
    Mesh, MeshId, OpenPbr, Scene, Version,
};
pub use wgpu;
