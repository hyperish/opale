//! The path tracing pipelines and the GPU state of one render target.

use crate::{
    Engine, Error, Tracing,
    math::{cross, normalize, scale, sub},
    render::Settings,
    resident::{Resident, Structure, Trees},
    scene::{Camera, Extent},
};
use bytemuck::{Pod, Zeroable};
use std::{num::NonZeroU64, sync::Arc};

/// How many paths one batch may carry. Their state takes 128 bytes each.
pub(crate) const MAX_PATHS: u32 = 1 << 18;
/// The WebGPU default for one storage buffer binding.
const BINDING_LIMIT: u64 = 128 << 20;
const GROUP: u32 = 64;
const PATH_BYTES: u64 = 128;
/// Uniform offsets must be multiples of 256 by default.
const SEGMENT_STRIDE: u64 = 256;

const FRAME: u32 = 0;
const SEGMENT: u32 = 1;
const SCENE: u32 = 2;
const PATHS: u32 = 3;
const QUEUES: u32 = 4;
const ACCUM: u32 = 5;
/// The instance tree, or with hardware ray tracing the scene's TLAS.
const TLAS: u32 = 6;
/// The mesh trees. Hardware ray tracing has none.
const BLAS: u32 = 7;
const POSITIONS: u32 = 8;
const NORMALS: u32 = 9;
const INSTANCES: u32 = 10;
const MATERIALS: u32 = 11;
const LIGHTS: u32 = 12;
const DISPATCH: u32 = 13;

/// The kernels in the order a batch runs them, with the bindings each one
/// uses. No kernel has more than eight storage buffers.
const KERNELS: [(&str, &[u32]); 6] = [
    ("generate", &[FRAME, PATHS, QUEUES]),
    (
        "intersect",
        &[
            FRAME, SEGMENT, SCENE, PATHS, QUEUES, TLAS, BLAS, POSITIONS, INSTANCES,
        ],
    ),
    (
        "shade",
        &[
            FRAME, SEGMENT, SCENE, PATHS, QUEUES, POSITIONS, NORMALS, INSTANCES, MATERIALS, LIGHTS,
        ],
    ),
    (
        "shadow",
        &[
            FRAME, SEGMENT, PATHS, QUEUES, TLAS, BLAS, POSITIONS, INSTANCES,
        ],
    ),
    ("resolve", &[FRAME, PATHS, ACCUM]),
    ("plan", &[SEGMENT, QUEUES, DISPATCH]),
];
const GENERATE: usize = 0;
const INTERSECT: usize = 1;
const SHADE: usize = 2;
const SHADOW: usize = 3;
const RESOLVE: usize = 4;
const PLAN: usize = 5;

#[derive(Debug)]
struct Kernel {
    pipeline: wgpu::ComputePipeline,
    layout: wgpu::BindGroupLayout,
}

/// The compiled kernels of one engine.
#[derive(Debug)]
pub(crate) struct Tracer {
    kernels: [Kernel; 6],
    tracing: Tracing,
}

/// The kernels' source for one way of finding where rays hit.
fn source(tracing: Tracing) -> &'static str {
    match tracing {
        // An engine reports `AnyRayQueries` as `Hardware`; it never gets here.
        Tracing::Hardware | Tracing::AnyRayQueries => concat!(
            "enable wgpu_ray_query;\n",
            include_str!("kernels.wgsl"),
            include_str!("trace_hardware.wgsl"),
            include_str!("sequence.wgsl"),
        ),
        Tracing::Compute => concat!(
            include_str!("kernels.wgsl"),
            include_str!("trace_compute.wgsl"),
            include_str!("sequence.wgsl"),
        ),
    }
}

/// The bindings `kernel` declares with `tracing`.
fn bindings(kernel: &'static [u32], tracing: Tracing) -> impl Iterator<Item = u32> {
    kernel
        .iter()
        .copied()
        .filter(move |&binding| tracing == Tracing::Compute || binding != BLAS)
}

impl Tracer {
    pub fn new(device: &wgpu::Device, tracing: Tracing) -> Self {
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("opale kernels"),
            source: wgpu::ShaderSource::Wgsl(source(tracing).into()),
        });
        let kernels = KERNELS.map(|(entry_point, kernel)| {
            let entries: Vec<wgpu::BindGroupLayoutEntry> = bindings(kernel, tracing)
                .map(|binding| wgpu::BindGroupLayoutEntry {
                    binding,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: if tracing == Tracing::Hardware && binding == TLAS {
                        wgpu::BindingType::AccelerationStructure {
                            vertex_return: false,
                        }
                    } else {
                        wgpu::BindingType::Buffer {
                            ty: match binding {
                                FRAME | SEGMENT | SCENE => wgpu::BufferBindingType::Uniform,
                                PATHS | QUEUES | ACCUM | DISPATCH => {
                                    wgpu::BufferBindingType::Storage { read_only: false }
                                }
                                _ => wgpu::BufferBindingType::Storage { read_only: true },
                            },
                            has_dynamic_offset: binding == SEGMENT,
                            min_binding_size: None,
                        }
                    },
                    count: None,
                })
                .collect();
            let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some(entry_point),
                entries: &entries,
            });
            let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(entry_point),
                bind_group_layouts: &[Some(&layout)],
                immediate_size: 0,
            });
            let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry_point),
                layout: Some(&pipeline_layout),
                module: &module,
                entry_point: Some(entry_point),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: None,
            });
            Kernel { pipeline, layout }
        });
        Self { kernels, tracing }
    }
}

#[derive(Clone, Copy, Pod, Zeroable)]
#[repr(C)]
struct Frame {
    cam_origin: [f32; 3],
    width: u32,
    cam_right: [f32; 3],
    height: u32,
    cam_up: [f32; 3],
    tile_start: u32,
    cam_forward: [f32; 3],
    tile_count: u32,
    sample_index: u32,
    seed: u32,
    max_bounces: u32,
    sampling: u32,
    capacity: u32,
    sequence: u32,
    pad: [u32; 2],
}

/// A run of paths. Paths follow the pixels in order, one sample after the
/// other, so a run may end one sample and start the next.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Batch {
    pub camera: Camera,
    /// The sample of the first path.
    pub sample: u32,
    /// The pixel of the first path.
    pub first_pixel: u32,
    /// How many paths, at most [`Target::capacity`].
    pub paths: u32,
}

/// The buffers one image is rendered with.
#[derive(Debug)]
pub(crate) struct Target {
    pub extent: Extent,
    /// The most pixels one batch may cover.
    pub capacity: u32,
    settings: Settings,
    frame: wgpu::Buffer,
    segments: wgpu::Buffer,
    paths: wgpu::Buffer,
    queues: wgpu::Buffer,
    pub accum: wgpu::Buffer,
    /// Whether the accumulation still holds samples to forget.
    stale: bool,
    /// The workgroup counts `plan` writes for the dispatches of a segment.
    dispatch: wgpu::Buffer,
    /// The scene the bind groups were made for.
    bound: Option<(Arc<Resident>, [wgpu::BindGroup; 6])>,
}

impl Target {
    /// # Errors
    ///
    /// [`Error::Limit`] if the image does not fit one storage binding or asks
    /// for more path segments than the baseline path runs.
    pub fn new(
        engine: &Engine,
        extent: Extent,
        settings: Settings,
        capacity: u32,
    ) -> Result<Self, Error> {
        let device = engine.device();
        let pixels = extent.pixels();
        if pixels * 16 > BINDING_LIMIT {
            return Err(Error::Limit(format!(
                "a {}×{} image has more than {} pixels",
                extent.width,
                extent.height,
                BINDING_LIMIT / 16
            )));
        }
        if settings.max_bounces > Settings::MAX_BOUNCES {
            return Err(Error::Limit(format!(
                "{} bounces are more than {}",
                settings.max_bounces,
                Settings::MAX_BOUNCES
            )));
        }
        let capacity = capacity.clamp(1, MAX_PATHS);
        let buffer = |label, size: u64, usage| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage,
                mapped_at_creation: false,
            })
        };
        let segments = u64::from(settings.max_bounces) + 1;
        let segment_bytes: Vec<u8> = (0..segments)
            .flat_map(|bounce| {
                let mut entry = [0u8; SEGMENT_STRIDE as usize];
                entry[..8].copy_from_slice(&bounce.to_le_bytes());
                entry
            })
            .collect();
        let segments = engine.upload(
            "opale segments",
            &segment_bytes,
            wgpu::BufferUsages::UNIFORM,
        );
        Ok(Self {
            extent,
            capacity,
            settings,
            frame: buffer(
                "opale frame",
                size_of::<Frame>() as u64,
                wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            ),
            segments,
            paths: buffer(
                "opale paths",
                u64::from(capacity) * PATH_BYTES,
                wgpu::BufferUsages::STORAGE,
            ),
            queues: buffer(
                "opale queues",
                16 + u64::from(capacity) * 8,
                wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            ),
            accum: buffer(
                "opale accumulation",
                pixels.max(1) * 16,
                wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::COPY_DST,
            ),
            dispatch: buffer(
                "opale dispatch",
                16,
                if engine.indirect() {
                    wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::INDIRECT
                } else {
                    wgpu::BufferUsages::STORAGE
                },
            ),
            stale: true,
            bound: None,
        })
    }

    /// Forgets every sample accumulated so far, as part of the next batch.
    pub fn clear(&mut self) {
        self.stale = true;
    }

    /// Submits one batch. The caller waits for it with `Engine::settle`.
    pub fn submit(
        &mut self,
        engine: &Engine,
        tracer: &Tracer,
        scene: &Arc<Resident>,
        batch: Batch,
    ) {
        let device = engine.device();
        if self
            .bound
            .as_ref()
            .is_none_or(|(bound, _)| !Arc::ptr_eq(bound, scene))
        {
            self.bound = Some((scene.clone(), self.bind(device, tracer, scene)));
        }
        let (_, groups) = self.bound.as_ref().expect("bound above");

        let Camera {
            position,
            target,
            up,
            vertical_fov,
        } = batch.camera;
        let forward = normalize(sub(target, position));
        let right = normalize(cross(forward, up));
        let half_height = (vertical_fov * 0.5).tan();
        #[allow(clippy::cast_precision_loss)]
        let aspect = self.extent.width as f32 / self.extent.height.max(1) as f32;
        let frame = Frame {
            cam_origin: position,
            width: self.extent.width,
            cam_right: scale(right, half_height * aspect),
            height: self.extent.height,
            cam_up: scale(cross(right, forward), half_height),
            tile_start: batch.first_pixel,
            cam_forward: forward,
            tile_count: batch.paths,
            sample_index: batch.sample,
            seed: self.settings.seed,
            max_bounces: self.settings.max_bounces,
            sampling: self.settings.sampling as u32,
            capacity: self.capacity,
            sequence: self.settings.sequence as u32,
            pad: [0; 2],
        };
        engine
            .queue()
            .write_buffer(&self.frame, 0, bytemuck::bytes_of(&frame));
        // Queue 0 starts with every path of the batch; `generate` fills it.
        engine.queue().write_buffer(
            &self.queues,
            0,
            bytemuck::cast_slice(&[batch.paths, 0, 0, 0]),
        );

        let workgroups = batch.paths.div_ceil(GROUP);
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        if std::mem::take(&mut self.stale) {
            encoder.clear_buffer(&self.accum, 0, None);
        }
        let select = |pass: &mut wgpu::ComputePass<'_>, kernel: usize, offsets: &[u32]| {
            pass.set_pipeline(&tracer.kernels[kernel].pipeline);
            pass.set_bind_group(0, &groups[kernel], offsets);
        };
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            select(&mut pass, GENERATE, &[]);
            pass.dispatch_workgroups(workgroups, 1, 1);
        }
        for bounce in 0..=self.settings.max_bounces {
            // The queue this segment fills starts empty.
            let next = u64::from(1 - bounce % 2);
            encoder.clear_buffer(&self.queues, next * 4, Some(4));
            let offset = [bounce * SEGMENT_STRIDE as u32];
            // Only as many workgroups as the paths that reached this segment,
            // where the device can size a dispatch from a buffer. Elsewhere
            // every kernel covers the batch and leaves at the end of the queue,
            // which draws the same image.
            let indirect = engine.indirect();
            if indirect {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
                select(&mut pass, PLAN, &offset);
                pass.dispatch_workgroups(1, 1, 1);
            }
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            let kernels = if bounce < self.settings.max_bounces {
                &[INTERSECT, SHADE, SHADOW][..]
            } else {
                &[INTERSECT, SHADE][..]
            };
            for &kernel in kernels {
                select(&mut pass, kernel, &offset);
                if indirect {
                    pass.dispatch_workgroups_indirect(&self.dispatch, 0);
                } else {
                    pass.dispatch_workgroups(workgroups, 1, 1);
                }
            }
        }
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            select(&mut pass, RESOLVE, &[]);
            pass.dispatch_workgroups(workgroups, 1, 1);
        }
        engine.queue().submit([encoder.finish()]);
    }

    fn bind(
        &self,
        device: &wgpu::Device,
        tracer: &Tracer,
        scene: &Resident,
    ) -> [wgpu::BindGroup; 6] {
        let buffer = |binding: u32| match binding {
            FRAME => &self.frame,
            SEGMENT => &self.segments,
            SCENE => &scene.params,
            PATHS => &self.paths,
            QUEUES => &self.queues,
            ACCUM => &self.accum,
            POSITIONS => &scene.geometry.positions,
            NORMALS => &scene.geometry.normals,
            INSTANCES => &scene.instances,
            MATERIALS => &scene.materials,
            DISPATCH => &self.dispatch,
            _ => &scene.lights,
        };
        let resource = |binding: u32| match (binding, &scene.structure, &scene.geometry.trees) {
            (TLAS, Structure::Hardware(tlas), _) => {
                wgpu::BindingResource::AccelerationStructure(tlas)
            }
            (TLAS, Structure::Compute(nodes), _) | (BLAS, _, Trees::Compute(nodes)) => {
                nodes.as_entire_binding()
            }
            _ => wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                buffer: buffer(binding),
                offset: 0,
                // One segment at a time; everything else whole.
                size: (binding == SEGMENT).then_some(NonZeroU64::new(16).expect("16 > 0")),
            }),
        };
        let mut index = 0;
        KERNELS.map(|(label, kernel)| {
            let entries: Vec<wgpu::BindGroupEntry<'_>> = bindings(kernel, tracer.tracing)
                .map(|binding| wgpu::BindGroupEntry {
                    binding,
                    resource: resource(binding),
                })
                .collect();
            let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout: &tracer.kernels[index].layout,
                entries: &entries,
            });
            index += 1;
            group
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_frame_uniform_has_the_size_the_kernels_declare() {
        assert_eq!(size_of::<Frame>(), 96);
    }

    #[test]
    fn no_kernel_binds_more_than_eight_storage_buffers() {
        for (name, kernel) in KERNELS {
            let storage = bindings(kernel, Tracing::Compute)
                .filter(|&binding| binding >= PATHS)
                .count();
            assert!(storage <= 8, "{name} binds {storage} storage buffers");
        }
    }

    #[test]
    fn hardware_ray_tracing_binds_the_tlas_in_place_of_both_trees() {
        for (name, kernel) in KERNELS {
            let compute: Vec<u32> = bindings(kernel, Tracing::Compute).collect();
            let hardware: Vec<u32> = bindings(kernel, Tracing::Hardware).collect();
            let expected: Vec<u32> = compute.iter().copied().filter(|&b| b != BLAS).collect();
            assert_eq!(hardware, expected, "{name}");
        }
    }
}
