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

/// Which adapters an [`Engine`](crate::Engine) may open, in order of preference.
///
/// The default asks for [`Adapter::platform_default`] only.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct AdapterRequest {
    order: Vec<Adapter>,
}

impl AdapterRequest {
    /// Tries the given adapters in order and opens the first that works.
    #[must_use]
    pub fn new(order: impl IntoIterator<Item = Adapter>) -> Self {
        Self {
            order: order.into_iter().collect(),
        }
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
}
