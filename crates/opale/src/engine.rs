//! Opening an adapter and waiting on its GPU work.

use crate::{Adapter, AdapterInfo, AdapterRequest, Error, Tracing};
use std::{
    future::Future,
    pin::Pin,
    sync::{Arc, Mutex, OnceLock},
    task::{Context, Poll, Waker},
};

/// A rendering engine on one GPU device.
///
/// Cloning gives another handle to the same engine.
#[derive(Debug, Clone)]
pub struct Engine {
    pub(crate) inner: Arc<Inner>,
}

#[derive(Debug)]
pub(crate) struct Inner {
    device: wgpu::Device,
    queue: wgpu::Queue,
    info: AdapterInfo,
    /// Why the device stopped working, once it has.
    lost: Arc<OnceLock<String>>,
    /// Whether the device runs a dispatch whose size a buffer holds.
    indirect: bool,
    pub scene: crate::Scene,
    pub tracer: Mutex<Option<Arc<crate::tracer::Tracer>>>,
    pub cache: Mutex<crate::render::Cache>,
    pub turns: Mutex<crate::render::Turns>,
}

impl Engine {
    /// Opens the first adapter of the request that works.
    ///
    /// The device has the WebGPU default limits. With [`Tracing::Compute`],
    /// or where the adapter is no GPU that offers ray queries, it has no
    /// optional features either, so a kernel that runs here runs on all four.
    /// With [`Tracing::Hardware`] on a GPU that offers ray queries, it also
    /// has them and the acceleration structure limits `wgpu` guarantees for
    /// them. Only the limits of drawing, which the engine never uses, follow
    /// the adapter.
    ///
    /// # Errors
    ///
    /// [`Error::NoAdapter`] lists why each requested adapter was not opened.
    pub async fn new(request: impl Into<AdapterRequest>) -> Result<Self, Error> {
        let request = request.into();
        let mut tried = Vec::new();
        for adapter in request.order() {
            let tracing = request.wanted_tracing();
            match open(adapter, tracing, request.wants_ray_queries_on_the_cpu()).await {
                Ok(inner) => {
                    return Ok(Self {
                        inner: Arc::new(inner),
                    });
                }
                Err(reason) => tried.push((adapter, reason)),
            }
        }
        Err(Error::NoAdapter(tried))
    }

    /// The adapter this engine opened.
    #[must_use]
    pub fn adapter(&self) -> &AdapterInfo {
        &self.inner.info
    }

    /// The GPU device, for hosts that composite on the same device.
    #[must_use]
    pub fn device(&self) -> &wgpu::Device {
        &self.inner.device
    }

    /// Whether the device sizes a dispatch from a buffer. A device that does
    /// not runs every kernel over the whole batch instead.
    pub(crate) fn indirect(&self) -> bool {
        self.inner.indirect
    }

    /// How the engine finds where rays hit.
    pub(crate) fn tracing(&self) -> Tracing {
        self.inner.info.tracing
    }

    /// The queue of [`Engine::device`].
    #[must_use]
    pub fn queue(&self) -> &wgpu::Queue {
        &self.inner.queue
    }

    /// An error once the device is lost. A lost device ignores commands
    /// without complaint, so every wait on it asks this first and after.
    fn alive(&self) -> Result<(), Error> {
        match self.inner.lost.get() {
            Some(reason) => Err(Error::Device(reason.clone())),
            None => Ok(()),
        }
    }

    /// Runs `work` and reports a validation or out-of-memory error it caused.
    pub(crate) async fn checked<T>(&self, work: impl FnOnce() -> T) -> Result<T, Error> {
        self.alive()?;
        let device = self.device();
        // The guards are not `Send`, so they end before the first await.
        let (value, memory, validation) = {
            let memory = device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
            let validation = device.push_error_scope(wgpu::ErrorFilter::Validation);
            let value = work();
            let validation = validation.pop();
            (value, memory.pop(), validation)
        };
        if let Some(error) = validation.await {
            return Err(Error::Device(error.to_string()));
        }
        if let Some(error) = memory.await {
            return Err(Error::Device(error.to_string()));
        }
        self.alive()?;
        Ok(value)
    }

    /// Creates a buffer that holds `bytes`.
    ///
    /// `create_buffer_init` of wgpu panics on a lost device; this leaves an
    /// error for [`Engine::checked`] instead.
    pub(crate) fn upload(
        &self,
        label: &'static str,
        bytes: &[u8],
        usage: wgpu::BufferUsages,
    ) -> wgpu::Buffer {
        let buffer = self.device().create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: bytes.len() as u64,
            usage: usage | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.queue().write_buffer(&buffer, 0, bytes);
        buffer
    }

    /// Waits until the GPU has run everything submitted so far.
    pub(crate) async fn settle(&self) -> Result<(), Error> {
        let (set, done) = signal();
        self.queue().on_submitted_work_done(move || set.set(()));
        self.pump()?;
        done.await;
        self.alive()
    }

    /// Copies `size` bytes of `buffer` back to the CPU.
    pub(crate) async fn read(&self, buffer: &wgpu::Buffer, size: u64) -> Result<Vec<u8>, Error> {
        let device = self.device();
        let (staging, mapped) = self
            .checked(|| {
                let staging = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("opale readback"),
                    size,
                    usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                let mut encoder =
                    device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
                encoder.copy_buffer_to_buffer(buffer, 0, &staging, 0, size);
                self.queue().submit([encoder.finish()]);
                let (set, mapped) = signal();
                staging.map_async(wgpu::MapMode::Read, .., move |result| set.set(result));
                (staging, mapped)
            })
            .await?;
        self.pump()?;
        mapped
            .await
            .map_err(|error| Error::Device(error.to_string()))?;
        let bytes = staging
            .get_mapped_range(..)
            .map_err(|error| Error::Device(error.to_string()))?
            .to_vec();
        staging.unmap();
        Ok(bytes)
    }

    /// Blocks until the GPU has run `submission`. Only hardware ray tracing,
    /// which runs on the native adapters alone, needs it.
    pub(crate) fn wait_for(&self, submission: wgpu::SubmissionIndex) -> Result<(), Error> {
        #[cfg(not(target_arch = "wasm32"))]
        self.device()
            .poll(wgpu::PollType::Wait {
                submission_index: Some(submission),
                timeout: None,
            })
            .map_err(|error| Error::Device(error.to_string()))?;
        #[cfg(target_arch = "wasm32")]
        let _ = submission;
        Ok(())
    }

    /// Lets the device run callbacks. Browsers run them from their event loop.
    fn pump(&self) -> Result<(), Error> {
        #[cfg(not(target_arch = "wasm32"))]
        self.device()
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(|error| Error::Device(error.to_string()))?;
        Ok(())
    }
}

/// The limits the engine asks a device for: the WebGPU defaults, except the
/// limits of drawing. The engine makes no render pipeline and begins no render
/// pass, so it takes those as the adapter offers them, and an adapter that
/// offers less than the default there still opens.
fn baseline(offered: &wgpu::Limits) -> wgpu::Limits {
    let default = wgpu::Limits::default();
    wgpu::Limits {
        max_vertex_buffers: default.max_vertex_buffers.min(offered.max_vertex_buffers),
        max_vertex_attributes: default
            .max_vertex_attributes
            .min(offered.max_vertex_attributes),
        max_vertex_buffer_array_stride: default
            .max_vertex_buffer_array_stride
            .min(offered.max_vertex_buffer_array_stride),
        max_bind_groups_plus_vertex_buffers: default
            .max_bind_groups_plus_vertex_buffers
            .min(offered.max_bind_groups_plus_vertex_buffers),
        max_inter_stage_shader_variables: default
            .max_inter_stage_shader_variables
            .min(offered.max_inter_stage_shader_variables),
        max_color_attachments: default
            .max_color_attachments
            .min(offered.max_color_attachments),
        max_color_attachment_bytes_per_sample: default
            .max_color_attachment_bytes_per_sample
            .min(offered.max_color_attachment_bytes_per_sample),
        ..default
    }
}

/// The instance flags the engine asks for: what `wgpu` chooses for the build,
/// without `DEBUG`.
///
/// `wgpu` sets `DEBUG` in unoptimized builds. On Vulkan it writes debug
/// information into the SPIR-V, with WGSL as the source language, and the
/// Android emulator's renderer ended when it met that. The same flag asks
/// for `VK_EXT_debug_utils`, so without it object names do not reach
/// debugging tools and validation layer messages do not reach `wgpu`'s log.
/// On Direct3D 12 it compiles shaders unoptimized and with debug
/// information. Metal does not read it. (`wgpu` 30.0.2.)
fn instance_flags() -> wgpu::InstanceFlags {
    wgpu::InstanceFlags::default().difference(wgpu::InstanceFlags::DEBUG)
}

/// What the engine asks a device for. With `hardware`, the ray queries and
/// the acceleration structure limits `wgpu` guarantees for them on top of
/// `limits`.
fn device_descriptor(limits: wgpu::Limits, hardware: bool) -> wgpu::DeviceDescriptor<'static> {
    if !hardware {
        return wgpu::DeviceDescriptor {
            label: Some("opale"),
            required_features: wgpu::Features::empty(),
            required_limits: limits,
            ..Default::default()
        };
    }
    // SAFETY: `wgpu` 30.0.2 marks its ray queries experimental, and this token
    // is the caller's acknowledgement that experimental APIs may hold bugs
    // with undefined behaviour that otherwise safe calls can reach, and the
    // promise to report such bugs. The engine takes that only where the app
    // asked for `Tracing::Hardware` (the default) on a GPU, or on the CPU
    // where the tests ask for it, and uses only what the hardware path needs:
    // triangle BLASes over its own buffers, whose sizes it computes from the
    // triangles it uploaded; one TLAS per scene version; and ray queries on
    // opaque geometry in compute kernels, which `naga` validates. It uses no
    // other experimental feature. The tests compare the images with the
    // compute path wherever the engine takes ray queries; as of 2026-12-02
    // that has run on Metal (Apple M5 Pro) and, asked for by name, on x86-64
    // lavapipe in CI, but on no Vulkan or D3D12 GPU. `Tracing::Compute` never
    // creates this token.
    #[allow(unsafe_code)]
    let experimental = unsafe { wgpu::ExperimentalFeatures::enabled() };
    wgpu::DeviceDescriptor {
        label: Some("opale"),
        required_features: wgpu::Features::EXPERIMENTAL_RAY_QUERY,
        required_limits: limits.using_minimum_supported_acceleration_structure_values(),
        experimental_features: experimental,
        ..Default::default()
    }
}

async fn open(
    adapter: Adapter,
    tracing: Tracing,
    ray_queries_on_the_cpu: bool,
) -> Result<Inner, String> {
    let mut descriptor = wgpu::InstanceDescriptor::new_without_display_handle();
    descriptor.backends = adapter.backends();
    descriptor.flags = instance_flags();
    let instance = wgpu::Instance::new(descriptor);
    let found = pick(&instance, adapter).await?;
    let info = found.get_info();
    if Adapter::from_backend(info.backend) != Some(adapter) {
        return Err(format!("the instance returned a {} adapter", info.backend));
    }
    let indirect = found
        .get_downlevel_capabilities()
        .flags
        .contains(wgpu::DownlevelFlags::INDIRECT_EXECUTION);
    let offered = found.limits();
    let limits = baseline(&offered);
    let mut short = Vec::new();
    limits.check_limits_with_fail_fn(&offered, false, |name, wanted, offered| {
        short.push(format!("{name} {offered} (the default is {wanted})"));
    });
    if !short.is_empty() {
        return Err(format!(
            "the adapter offers less than the WebGPU default limits the kernels rely on: {}",
            short.join(", ")
        ));
    }
    // Hardware ray tracing where a GPU offers ray queries with the limits the
    // engine asks for them, and the compute path elsewhere. On lavapipe
    // (Mesa 25.2.8) ray queries made a frame 1.9 to 2.5 times as long as the
    // compute path, and on arm64 its acceleration structure builds crash
    // (docs/05-implementation-plan.md, "하드웨어 레이 트레이싱").
    let on_the_cpu = info.device_type == wgpu::DeviceType::Cpu;
    let wanted = tracing == Tracing::Hardware && (ray_queries_on_the_cpu || !on_the_cpu);
    let hardware = wanted
        && found
            .features()
            .contains(wgpu::Features::EXPERIMENTAL_RAY_QUERY)
        && device_descriptor(limits.clone(), true)
            .required_limits
            .check_limits(&offered);
    let tracing = if hardware {
        Tracing::Hardware
    } else {
        Tracing::Compute
    };
    let (device, queue) = found
        .request_device(&device_descriptor(limits, hardware))
        .await
        .map_err(|error| error.to_string())?;
    let lost = Arc::new(OnceLock::new());
    {
        let lost = lost.clone();
        device.set_device_lost_callback(move |reason, message| {
            let detail = if message.is_empty() {
                format!("{reason:?}").to_lowercase()
            } else {
                message
            };
            let _ = lost.set(format!("the device was lost: {detail}"));
        });
    }
    Ok(Inner {
        device,
        queue,
        lost,
        indirect,
        scene: crate::Scene::new(),
        tracer: Mutex::default(),
        cache: Mutex::default(),
        turns: Mutex::default(),
        info: AdapterInfo {
            adapter,
            name: info.name,
            driver: [info.driver, info.driver_info]
                .into_iter()
                .filter(|part| !part.is_empty())
                .collect::<Vec<_>>()
                .join(" "),
            software: info.device_type == wgpu::DeviceType::Cpu,
            tracing,
        },
    })
}

/// Picks hardware over a software implementation of the same API.
#[cfg(not(target_arch = "wasm32"))]
async fn pick(instance: &wgpu::Instance, adapter: Adapter) -> Result<wgpu::Adapter, String> {
    let rank = |found: &wgpu::Adapter| match found.get_info().device_type {
        wgpu::DeviceType::DiscreteGpu => 0,
        wgpu::DeviceType::IntegratedGpu => 1,
        wgpu::DeviceType::VirtualGpu => 2,
        wgpu::DeviceType::Other => 3,
        wgpu::DeviceType::Cpu => 4,
    };
    instance
        .enumerate_adapters(adapter.backends())
        .await
        .into_iter()
        .min_by_key(rank)
        .ok_or_else(|| "the system has no such adapter".to_owned())
}

#[cfg(target_arch = "wasm32")]
async fn pick(instance: &wgpu::Instance, _: Adapter) -> Result<wgpu::Adapter, String> {
    instance
        .request_adapter(&wgpu::RequestAdapterOptions::default())
        .await
        .map_err(|error| error.to_string())
}

/// A value set once from a GPU callback and awaited once.
fn signal<T>() -> (Set<T>, Signal<T>) {
    let shared = Arc::new(Mutex::new((None, None)));
    (Set(shared.clone()), Signal(shared))
}

type Shared<T> = Arc<Mutex<(Option<T>, Option<Waker>)>>;

struct Set<T>(Shared<T>);

impl<T> Set<T> {
    fn set(self, value: T) {
        let waker = {
            let mut shared = self
                .0
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            shared.0 = Some(value);
            shared.1.take()
        };
        if let Some(waker) = waker {
            waker.wake();
        }
    }
}

struct Signal<T>(Shared<T>);

impl<T> Future for Signal<T> {
    type Output = T;

    fn poll(self: Pin<&mut Self>, context: &mut Context<'_>) -> Poll<T> {
        let mut shared = self
            .0
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        match shared.0.take() {
            Some(value) => Poll::Ready(value),
            None => {
                shared.1 = Some(context.waker().clone());
                Poll::Pending
            }
        }
    }
}

/// Milliseconds on a monotonic-enough clock that also exists in browsers.
pub(crate) fn now_ms() -> f64 {
    #[cfg(target_arch = "wasm32")]
    {
        // `performance.now()` exists in windows and workers alike.
        let global = js_sys::global();
        js_sys::Reflect::get(&global, &"performance".into())
            .ok()
            .and_then(|performance| {
                let now = js_sys::Reflect::get(&performance, &"now".into()).ok()?;
                let now: js_sys::Function = now.into();
                now.call0(&performance).ok()?.as_f64()
            })
            .unwrap_or_else(js_sys::Date::now)
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        use std::{sync::OnceLock, time::Instant};
        static START: OnceLock<Instant> = OnceLock::new();
        START.get_or_init(Instant::now).elapsed().as_secs_f64() * 1e3
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn the_engine_can_be_shared_between_threads() {
        fn shared<T: Send + Sync>() {}
        shared::<super::Engine>();
    }

    #[test]
    fn no_build_asks_for_debug_information_in_shaders() {
        let flags = super::instance_flags();
        assert!(!flags.contains(wgpu::InstanceFlags::DEBUG));
        // Everything else stays as `wgpu` chooses it for the build.
        let chosen = wgpu::InstanceFlags::default();
        assert_eq!(
            flags | wgpu::InstanceFlags::DEBUG,
            chosen | wgpu::InstanceFlags::DEBUG
        );
    }

    #[test]
    fn only_the_limits_of_drawing_follow_the_adapter() {
        let default = wgpu::Limits::default();
        // An adapter that offers more than the default everywhere.
        let generous = default.clone().or_better_values_from(&wgpu::Limits {
            max_inter_stage_shader_variables: 31,
            max_storage_buffer_binding_size: 1 << 30,
            ..default.clone()
        });
        assert_eq!(super::baseline(&generous), default);
        // The iOS simulator offers 15 inter-stage variables where the default is 16.
        let simulator = wgpu::Limits {
            max_inter_stage_shader_variables: 15,
            ..default.clone()
        };
        let asked = super::baseline(&simulator);
        assert_eq!(asked.max_inter_stage_shader_variables, 15);
        assert!(asked.check_limits(&simulator));
        assert_eq!(
            wgpu::Limits {
                max_inter_stage_shader_variables: 16,
                ..asked
            },
            default
        );
        // A limit the kernels rely on is not lowered, so the check fails.
        let small = wgpu::Limits {
            max_storage_buffer_binding_size: 64 << 20,
            ..default.clone()
        };
        assert_eq!(super::baseline(&small), default);
        assert!(!super::baseline(&small).check_limits(&small));
    }
}
