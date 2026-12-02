//! The four graphics APIs opale runs on.

/// One of the four adapters.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Adapter {
    /// Khronos Vulkan (Linux, Android, Windows).
    Vulkan,
    /// Direct3D 12 (Windows).
    D3d12,
    /// Apple Metal (macOS, iOS).
    Metal,
    /// WebGPU in a browser.
    WebGpu,
}

impl Adapter {
    /// The adapter this platform uses when the app does not ask for one.
    #[must_use]
    pub const fn platform_default() -> Self {
        if cfg!(target_arch = "wasm32") {
            Self::WebGpu
        } else if cfg!(windows) {
            Self::D3d12
        } else if cfg!(target_vendor = "apple") {
            Self::Metal
        } else {
            Self::Vulkan
        }
    }

    pub(crate) const fn backends(self) -> wgpu::Backends {
        match self {
            Self::Vulkan => wgpu::Backends::VULKAN,
            Self::D3d12 => wgpu::Backends::DX12,
            Self::Metal => wgpu::Backends::METAL,
            Self::WebGpu => wgpu::Backends::BROWSER_WEBGPU,
        }
    }

    pub(crate) const fn from_backend(backend: wgpu::Backend) -> Option<Self> {
        match backend {
            wgpu::Backend::Vulkan => Some(Self::Vulkan),
            wgpu::Backend::Dx12 => Some(Self::D3d12),
            wgpu::Backend::Metal => Some(Self::Metal),
            wgpu::Backend::BrowserWebGpu => Some(Self::WebGpu),
            _ => None,
        }
    }
}

impl core::fmt::Display for Adapter {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(match self {
            Self::Vulkan => "Vulkan",
            Self::D3d12 => "D3D12",
            Self::Metal => "Metal",
            Self::WebGpu => "WebGPU",
        })
    }
}

/// How an [`Engine`](crate::Engine) finds where rays hit.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum Tracing {
    /// The adapter's hardware ray tracing, where a GPU offers ray queries,
    /// and [`Tracing::Compute`] elsewhere. An API implemented on the CPU
    /// (lavapipe, WARP, SwiftShader) takes the compute path even where it
    /// offers ray queries: they run on the CPU there, and on lavapipe they
    /// made a frame take longer.
    #[default]
    Hardware,
    /// Compute kernels that walk the engine's own trees within the WebGPU
    /// default limits, on every adapter. It draws the reference images.
    Compute,
}

/// Which adapters an [`Engine`](crate::Engine) may open, in order of preference.
///
/// The default asks for [`Adapter::platform_default`] only, with
/// [`Tracing::Hardware`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct AdapterRequest {
    order: Vec<Adapter>,
    tracing: Tracing,
    ray_queries_on_the_cpu: bool,
}

impl AdapterRequest {
    /// Tries the given adapters in order and opens the first that works.
    #[must_use]
    pub fn new(order: impl IntoIterator<Item = Adapter>) -> Self {
        Self {
            order: order.into_iter().collect(),
            tracing: Tracing::default(),
            ray_queries_on_the_cpu: false,
        }
    }

    /// How the engine finds where rays hit. The engine settles it when it
    /// opens the device and reports it in [`AdapterInfo::tracing`].
    #[must_use]
    pub const fn tracing(mut self, tracing: Tracing) -> Self {
        self.tracing = tracing;
        self
    }

    /// With [`Tracing::Hardware`], takes ray queries on an API implemented
    /// on the CPU as well. Only for testing the hardware path on machines
    /// without a GPU.
    #[doc(hidden)]
    #[must_use]
    pub const fn ray_queries_on_the_cpu(mut self) -> Self {
        self.ray_queries_on_the_cpu = true;
        self
    }

    pub(crate) const fn wanted_tracing(&self) -> Tracing {
        self.tracing
    }

    pub(crate) const fn wants_ray_queries_on_the_cpu(&self) -> bool {
        self.ray_queries_on_the_cpu
    }

    pub(crate) fn order(&self) -> Vec<Adapter> {
        if self.order.is_empty() {
            vec![Adapter::platform_default()]
        } else {
            self.order.clone()
        }
    }
}

impl From<Adapter> for AdapterRequest {
    fn from(adapter: Adapter) -> Self {
        Self::new([adapter])
    }
}

/// The adapter an [`Engine`](crate::Engine) opened.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AdapterInfo {
    /// Which of the four adapters this is.
    pub adapter: Adapter,
    /// The device name the driver reports.
    pub name: String,
    /// The driver name and version, when the API reports one.
    pub driver: String,
    /// Whether the API runs on the CPU (SwiftShader, lavapipe, WARP).
    pub software: bool,
    /// How the engine finds where rays hit on this adapter.
    pub tracing: Tracing,
}
