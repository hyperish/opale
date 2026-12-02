//! Shapes, scenes and image helpers shared by the native and browser tests.
#![allow(dead_code)]

pub mod checks;

use opale::{Image, Mesh, Vec3};

/// A sphere of radius 1 around the origin with smooth normals.
pub fn sphere(rings: u32, segments: u32) -> Mesh {
    let mut positions = Vec::new();
    let mut indices = Vec::new();
    for ring in 0..=rings {
        let theta = core::f32::consts::PI * ring as f32 / rings as f32;
        for segment in 0..=segments {
            let phi = 2.0 * core::f32::consts::PI * segment as f32 / segments as f32;
            positions.push([
                theta.sin() * phi.cos(),
                theta.cos(),
                theta.sin() * phi.sin(),
            ]);
        }
    }
    let row = segments + 1;
    for ring in 0..rings {
        for segment in 0..segments {
            let a = ring * row + segment;
            let b = a + row;
            if ring > 0 {
                indices.extend([a, a + 1, b]);
            }
            if ring + 1 < rings {
                indices.extend([a + 1, b + 1, b]);
            }
        }
    }
    Mesh::new(positions.clone(), indices)
        .and_then(|mesh| mesh.with_normals(positions))
        .expect("a valid sphere")
}

/// A flat parallelogram with corners `origin`, `origin + u`, `origin + u + v`
/// and `origin + v`. Its front faces `u × v`.
pub fn quad(origin: Vec3, u: Vec3, v: Vec3) -> Mesh {
    let add = |a: Vec3, b: Vec3| [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
    Mesh::new(
        vec![
            origin,
            add(origin, u),
            add(add(origin, u), v),
            add(origin, v),
        ],
        vec![0, 1, 2, 0, 2, 3],
    )
    .expect("a valid quad")
}

/// The mean colour of the pixels inside a centred box that covers `fraction`
/// of each side.
pub fn centre_mean(image: &Image, fraction: f32) -> [f32; 3] {
    let (width, height) = (image.extent.width as usize, image.extent.height as usize);
    let margin = |side: usize| ((side as f32) * (1.0 - fraction) * 0.5) as usize;
    let (mx, my) = (margin(width), margin(height));
    let mut sum = [0.0f64; 3];
    let mut count = 0.0;
    for y in my..height - my {
        for x in mx..width - mx {
            let pixel = image.pixels[y * width + x];
            for channel in 0..3 {
                sum[channel] += f64::from(pixel[channel]);
            }
            count += 1.0;
        }
    }
    sum.map(|total| (total / count) as f32)
}

/// A box from `min` to `max` whose faces point outwards.
pub fn cuboid(min: Vec3, max: Vec3) -> Mesh {
    let corner = |index: u32| {
        [0, 1, 2].map(|axis| {
            if index >> axis & 1 == 0 {
                min[axis]
            } else {
                max[axis]
            }
        })
    };
    // Each face lists its corners counterclockwise seen from outside.
    let faces = [
        [0, 4, 6, 2],
        [1, 3, 7, 5],
        [0, 1, 5, 4],
        [2, 6, 7, 3],
        [0, 2, 3, 1],
        [4, 5, 7, 6],
    ];
    let mut positions = Vec::new();
    let mut indices = Vec::new();
    for face in faces {
        let base = positions.len() as u32;
        positions.extend(face.map(corner));
        indices.extend([base, base + 1, base + 2, base, base + 2, base + 3]);
    }
    Mesh::new(positions, indices).expect("a valid box")
}

/// The largest difference between two images in any channel.
pub fn largest_difference(a: &Image, b: &Image) -> f32 {
    assert_eq!(a.extent, b.extent);
    a.pixels
        .iter()
        .zip(&b.pixels)
        .flat_map(|(a, b)| (0..4).map(move |channel| (a[channel] - b[channel]).abs()))
        .fold(0.0, f32::max)
}

/// The mean colour of each cell of a `cells × cells` grid over the image.
pub fn grid_means(image: &Image, cells: usize) -> Vec<[f32; 3]> {
    let (width, height) = (image.extent.width as usize, image.extent.height as usize);
    let mut sums = vec![([0.0f64; 3], 0.0f64); cells * cells];
    for y in 0..height {
        for x in 0..width {
            let cell = &mut sums[(y * cells / height) * cells + x * cells / width];
            for channel in 0..3 {
                cell.0[channel] += f64::from(image.pixels[y * width + x][channel]);
            }
            cell.1 += 1.0;
        }
    }
    sums.into_iter()
        .map(|(sum, count)| sum.map(|total| (total / count) as f32))
        .collect()
}

/// Encodes an image as a Portable FloatMap: a text header and the rows from
/// the bottom up as little-endian RGB floats.
pub fn to_pfm(image: &Image) -> Vec<u8> {
    let (width, height) = (image.extent.width as usize, image.extent.height as usize);
    let mut bytes = format!("PF\n{width} {height}\n-1.0\n").into_bytes();
    for row in (0..height).rev() {
        for pixel in &image.pixels[row * width..(row + 1) * width] {
            for channel in &pixel[..3] {
                bytes.extend(channel.to_le_bytes());
            }
        }
    }
    bytes
}

/// Decodes what [`to_pfm`] wrote.
pub fn from_pfm(bytes: &[u8]) -> Image {
    let mut rest = bytes;
    let mut line = || {
        let end = rest
            .iter()
            .position(|&byte| byte == b'\n')
            .expect("a header line");
        let text = std::str::from_utf8(&rest[..end])
            .expect("a text header")
            .to_owned();
        rest = &rest[end + 1..];
        text
    };
    assert_eq!(line(), "PF");
    let size = line();
    let mut size = size
        .split(' ')
        .map(|side| side.parse::<u32>().expect("a size"));
    let (width, height) = (
        size.next().expect("a width"),
        size.next().expect("a height"),
    );
    assert_eq!(line(), "-1.0");
    let floats: Vec<f32> = rest
        .chunks_exact(4)
        .map(|bytes| f32::from_le_bytes(bytes.try_into().expect("four bytes")))
        .collect();
    assert_eq!(floats.len(), (width * height * 3) as usize);
    let row = width as usize * 3;
    let pixels = floats
        .chunks_exact(row)
        .rev()
        .flat_map(|row| row.chunks_exact(3).map(|rgb| [rgb[0], rgb[1], rgb[2], 1.0]))
        .collect();
    Image {
        extent: opale::Extent::new(width, height),
        pixels,
    }
}

/// Runs two futures on one thread, switching whenever one has to wait.
pub async fn together<A, B>(a: A, b: B) -> (A::Output, B::Output)
where
    A: std::future::Future,
    B: std::future::Future,
{
    use std::{pin::pin, task::Poll};
    let (mut a, mut b) = (pin!(a), pin!(b));
    let (mut first, mut second) = (None, None);
    std::future::poll_fn(move |context| {
        if first.is_none() {
            if let Poll::Ready(value) = a.as_mut().poll(context) {
                first = Some(value);
            }
        }
        if second.is_none() {
            if let Poll::Ready(value) = b.as_mut().poll(context) {
                second = Some(value);
            }
        }
        if first.is_some() && second.is_some() {
            Poll::Ready((first.take().expect("set"), second.take().expect("set")))
        } else {
            Poll::Pending
        }
    })
    .await
}

/// The image as 8-bit sRGB at exposure 1, the form the FLIP metric compares.
pub fn to_srgb8(image: &Image) -> Vec<u8> {
    let encode = |linear: f32| {
        let linear = if linear.is_finite() {
            linear.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let encoded = if linear <= 0.003_130_8 {
            linear * 12.92
        } else {
            1.055 * linear.powf(1.0 / 2.4) - 0.055
        };
        (encoded * 255.0).round() as u8
    };
    image
        .pixels
        .iter()
        .flat_map(|pixel| [encode(pixel[0]), encode(pixel[1]), encode(pixel[2])])
        .collect()
}

/// Checks the limits of an engine's device and returns the limits of drawing
/// that are below the WebGPU default. Every limit the kernels rely on must be
/// exactly the default, and with hardware ray tracing the acceleration
/// structure limits `wgpu` guarantees for ray queries; the engine never
/// draws, so it takes the limits of drawing as the adapter offers them.
pub fn drawing_limits_below_default(
    limits: &opale::wgpu::Limits,
    tracing: opale::Tracing,
) -> Vec<String> {
    let default = match tracing {
        opale::Tracing::Hardware => {
            opale::wgpu::Limits::default().using_minimum_supported_acceleration_structure_values()
        }
        opale::Tracing::Compute => opale::wgpu::Limits::default(),
    };
    let drawing = [
        (
            "max_vertex_buffers",
            limits.max_vertex_buffers,
            default.max_vertex_buffers,
        ),
        (
            "max_vertex_attributes",
            limits.max_vertex_attributes,
            default.max_vertex_attributes,
        ),
        (
            "max_vertex_buffer_array_stride",
            limits.max_vertex_buffer_array_stride,
            default.max_vertex_buffer_array_stride,
        ),
        (
            "max_bind_groups_plus_vertex_buffers",
            limits.max_bind_groups_plus_vertex_buffers,
            default.max_bind_groups_plus_vertex_buffers,
        ),
        (
            "max_inter_stage_shader_variables",
            limits.max_inter_stage_shader_variables,
            default.max_inter_stage_shader_variables,
        ),
        (
            "max_color_attachments",
            limits.max_color_attachments,
            default.max_color_attachments,
        ),
        (
            "max_color_attachment_bytes_per_sample",
            limits.max_color_attachment_bytes_per_sample,
            default.max_color_attachment_bytes_per_sample,
        ),
    ];
    let the_rest = opale::wgpu::Limits {
        max_vertex_buffers: default.max_vertex_buffers,
        max_vertex_attributes: default.max_vertex_attributes,
        max_vertex_buffer_array_stride: default.max_vertex_buffer_array_stride,
        max_bind_groups_plus_vertex_buffers: default.max_bind_groups_plus_vertex_buffers,
        max_inter_stage_shader_variables: default.max_inter_stage_shader_variables,
        max_color_attachments: default.max_color_attachments,
        max_color_attachment_bytes_per_sample: default.max_color_attachment_bytes_per_sample,
        ..limits.clone()
    };
    assert_eq!(
        the_rest, default,
        "the limits the kernels rely on are the WebGPU defaults"
    );
    drawing
        .into_iter()
        .filter(|(name, device, default)| {
            assert!(device <= default, "{name} is above the default");
            device < default
        })
        .map(|(name, device, default)| format!("{name} {device} (the default is {default})"))
        .collect()
}

/// The features a device has with `tracing`.
pub fn features(tracing: opale::Tracing) -> opale::wgpu::Features {
    match tracing {
        opale::Tracing::Hardware => opale::wgpu::Features::EXPERIMENTAL_RAY_QUERY,
        opale::Tracing::Compute => opale::wgpu::Features::empty(),
    }
}

/// How the run asks to trace rays. `OPALE_TRACING` names it: `hardware`
/// (the default), `compute`, or `ray-queries`, which is `hardware` that takes
/// ray queries on an API implemented on the CPU as well.
#[cfg(not(target_arch = "wasm32"))]
pub fn requested_tracing() -> opale::Tracing {
    match std::env::var("OPALE_TRACING").ok().as_deref() {
        None | Some("" | "hardware" | "ray-queries") => opale::Tracing::Hardware,
        Some("compute") => opale::Tracing::Compute,
        Some(other) => panic!("OPALE_TRACING={other} is not hardware, compute or ray-queries"),
    }
}

/// Whether `OPALE_TRACING=ray-queries` asks for ray queries on the CPU.
#[cfg(not(target_arch = "wasm32"))]
fn ray_queries_on_the_cpu() -> bool {
    std::env::var("OPALE_TRACING").ok().as_deref() == Some("ray-queries")
}

/// Opens the adapter the run must use, tracing as `OPALE_TRACING` asks.
/// `OPALE_ADAPTER` names the adapter: `vulkan`, `d3d12` or `metal`. Without
/// it the platform default is used. A missing adapter fails the test; it is
/// never skipped.
#[cfg(not(target_arch = "wasm32"))]
pub fn native_engine() -> opale::Engine {
    native_engine_tracing(requested_tracing())
}

/// Opens the adapter the run must use, asking for `tracing`.
#[cfg(not(target_arch = "wasm32"))]
pub fn native_engine_tracing(tracing: opale::Tracing) -> opale::Engine {
    use opale::Adapter;
    let adapter = match std::env::var("OPALE_ADAPTER").ok().as_deref() {
        None | Some("") => Adapter::platform_default(),
        Some("vulkan") => Adapter::Vulkan,
        Some("d3d12") => Adapter::D3d12,
        Some("metal") => Adapter::Metal,
        Some(other) => panic!("OPALE_ADAPTER={other} is not vulkan, d3d12 or metal"),
    };
    let mut request = opale::AdapterRequest::from(adapter).tracing(tracing);
    if ray_queries_on_the_cpu() {
        request = request.ray_queries_on_the_cpu();
    }
    let engine = pollster::block_on(opale::Engine::new(request))
        .unwrap_or_else(|error| panic!("the {adapter} adapter must open: {error}"));
    assert_eq!(engine.adapter().adapter, adapter);
    if tracing == opale::Tracing::Compute {
        assert_eq!(engine.adapter().tracing, opale::Tracing::Compute);
    }
    engine
}

/// The mean FLIP error between a reference and a test image, from 0 for
/// equal images to 1. Both are compared as 8-bit sRGB at exposure 1.
#[cfg(not(target_arch = "wasm32"))]
pub fn flip_mean(reference: &Image, test: &Image) -> f32 {
    assert_eq!(reference.extent, test.extent);
    let (width, height) = (reference.extent.width, reference.extent.height);
    let reference = nv_flip::FlipImageRgb8::with_data(width, height, &to_srgb8(reference));
    let test = nv_flip::FlipImageRgb8::with_data(width, height, &to_srgb8(test));
    let error = nv_flip::flip(reference, test, nv_flip::DEFAULT_PIXELS_PER_DEGREE);
    nv_flip::FlipPool::from_image(&error).mean()
}
