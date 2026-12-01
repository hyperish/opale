//! Scene versions on the GPU.
//!
//! [`Geometry`] holds the mesh trees and triangles and is shared by every
//! version with the same mesh table. A [`Resident`] adds what a version has
//! of its own: instances with their tree, materials and lights.

use crate::{
    Engine, Error,
    bvh::{Aabb, Bvh, Node},
    math::{Transform, Vec3, add, cross, dot, length, normalize, scale, sub},
    scene::{Environment, Light, MeshData, MeshId, OpenPbr, SceneData, Version},
};
use bytemuck::{Pod, Zeroable};
use std::{collections::BTreeMap, sync::Arc};

/// The WebGPU default for one storage buffer binding.
const BINDING_LIMIT: usize = 128 << 20;
const ALBEDO_STEPS: usize = 32;

#[derive(Clone, Copy, Pod, Zeroable)]
#[repr(C)]
struct Triangle([[f32; 4]; 3]);

#[derive(Clone, Copy, Pod, Zeroable)]
#[repr(C)]
struct Instance {
    to_object: [[f32; 4]; 3],
    root: u32,
    material: u32,
    /// Light index + 1, or 0 for a surface.
    light: u32,
    pad: u32,
}

#[derive(Clone, Copy, Pod, Zeroable)]
#[repr(C)]
struct Material {
    base: [f32; 4],
    specular: [f32; 4],
    surface: [f32; 4],
    emission: [f32; 4],
    /// rgb: what a refraction through the surface is multiplied by.
    /// a: transmission_weight.
    transmission: [f32; 4],
    /// rgb: absorption per unit of distance inside. a: unused.
    absorption: [f32; 4],
    albedo: [f32; ALBEDO_STEPS],
}

#[derive(Clone, Copy, Pod, Zeroable)]
#[repr(C)]
struct SceneParams {
    env_color: [f32; 3],
    env_kind: u32,
    env_width: u32,
    env_height: u32,
    env_marginal: u32,
    env_conditional: u32,
    env_pixels: u32,
    quad_count: u32,
    instance_count: u32,
    env_select: f32,
}

const ENV_NONE: u32 = 0;
const ENV_UNIFORM: u32 = 1;
const ENV_IMAGE: u32 = 2;

/// Where one mesh sits in the shared buffers.
#[derive(Debug, Clone, Copy)]
struct Slot {
    root: u32,
    bounds: Aabb,
}

/// Mesh trees and triangles for one mesh table.
#[derive(Debug)]
pub(crate) struct Geometry {
    meshes: Arc<BTreeMap<MeshId, Arc<MeshData>>>,
    slots: BTreeMap<MeshId, Slot>,
    /// A unit square in the XY plane, which every area light instances.
    quad: Slot,
    pub blas: wgpu::Buffer,
    pub positions: wgpu::Buffer,
    pub normals: wgpu::Buffer,
}

impl Geometry {
    /// Whether this geometry was built from exactly this mesh table.
    pub fn matches(&self, data: &SceneData) -> bool {
        Arc::ptr_eq(&self.meshes, &data.meshes)
    }

    pub fn build(engine: &Engine, data: &SceneData) -> Result<Self, Error> {
        let mut nodes: Vec<Node> = Vec::new();
        let mut positions: Vec<Triangle> = Vec::new();
        let mut normals: Vec<Triangle> = Vec::new();
        let mut append = |corners: &[Vec3], shading: &[Vec3], indices: &[u32], bvh: &Bvh| {
            let node_base = count(nodes.len());
            let triangle_base = count(positions.len());
            nodes.extend(bvh.nodes.iter().map(|node| Node {
                first: node.first
                    + if node.count == 0 {
                        node_base
                    } else {
                        triangle_base
                    },
                ..*node
            }));
            for &triangle in &bvh.order {
                let at = triangle as usize * 3;
                let index = [indices[at], indices[at + 1], indices[at + 2]].map(|i| i as usize);
                let [a, b, c] = index.map(|i| corners[i]);
                positions.push(Triangle([a, b, c].map(|p| [p[0], p[1], p[2], 0.0])));
                let flat = normalize(cross(sub(b, a), sub(c, a)));
                normals.push(Triangle(index.map(|i| {
                    let n = shading.get(i).copied().unwrap_or(flat);
                    [n[0], n[1], n[2], 0.0]
                })));
            }
            Slot {
                root: node_base,
                bounds: Aabb::of(corners),
            }
        };

        let mut slots = BTreeMap::new();
        for (&id, data) in data.meshes.iter() {
            let mesh = &data.mesh;
            let bvh = data
                .bvh
                .get_or_init(|| tree(&mesh.positions, &mesh.indices));
            slots.insert(
                id,
                append(&mesh.positions, &mesh.normals, &mesh.indices, bvh),
            );
        }
        let corners = [[0.0; 3], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]];
        let indices = [0, 1, 2, 0, 2, 3];
        let quad = append(&corners, &[], &indices, &tree(&corners, &indices));

        Ok(Self {
            meshes: data.meshes.clone(),
            slots,
            quad,
            blas: storage(engine, "opale mesh trees", bytemuck::cast_slice(&nodes))?,
            positions: storage(engine, "opale positions", bytemuck::cast_slice(&positions))?,
            normals: storage(engine, "opale normals", bytemuck::cast_slice(&normals))?,
        })
    }
}

fn tree(positions: &[Vec3], indices: &[u32]) -> Bvh {
    let bounds: Vec<Aabb> = indices
        .chunks_exact(3)
        .map(|triangle| Aabb::of(&[0, 1, 2].map(|corner| positions[triangle[corner] as usize])))
        .collect();
    Bvh::build(&bounds, 4)
}

/// One scene version on the GPU.
#[derive(Debug)]
pub(crate) struct Resident {
    /// The version this is a copy of. Two versions are the same only if they
    /// are the same commit of the same scene, whichever engine made them.
    pub version: Version,
    pub geometry: Arc<Geometry>,
    pub tlas: wgpu::Buffer,
    pub instances: wgpu::Buffer,
    pub materials: wgpu::Buffer,
    pub lights: wgpu::Buffer,
    pub params: wgpu::Buffer,
}

impl Resident {
    pub fn build(
        engine: &Engine,
        version: &Version,
        geometry: Arc<Geometry>,
    ) -> Result<Self, Error> {
        let data: &SceneData = &version.0;
        let mut materials: Vec<Material> = Vec::new();
        let mut material_index = BTreeMap::new();
        for (&id, material) in data.materials.iter() {
            material_index.insert(id, count(materials.len()));
            materials.push(surface(material));
        }

        let mut instances: Vec<Instance> = Vec::new();
        let mut bounds: Vec<Aabb> = Vec::new();
        let mut place = |transform: Transform, slot: Slot, material: u32, light: u32| {
            // A transform that flattens space has no surface to hit.
            let Some(inverse) = transform.inverse() else {
                return false;
            };
            let Aabb { min, max } = slot.bounds;
            let corners: Vec<Vec3> = (0..8)
                .map(|corner| {
                    let pick = |axis: usize| {
                        if corner >> axis & 1 == 0 {
                            min[axis]
                        } else {
                            max[axis]
                        }
                    };
                    transform.point([pick(0), pick(1), pick(2)])
                })
                .collect();
            bounds.push(Aabb::of(&corners));
            instances.push(Instance {
                to_object: inverse.0,
                root: slot.root,
                material,
                light,
                pad: 0,
            });
            true
        };
        for group in data.groups.values() {
            let (Some(&slot), Some(&material)) = (
                geometry.slots.get(&group.mesh),
                material_index.get(&group.material),
            ) else {
                continue;
            };
            for &transform in group.transforms.iter() {
                place(transform, slot, material, 0);
            }
        }

        let mut lights: Vec<f32> = Vec::new();
        let mut quads = 0u32;
        for light in data.lights.values() {
            let Light::Area {
                origin,
                edge_u,
                edge_v,
                radiance,
            } = *light;
            let normal = cross(edge_u, edge_v);
            let area = length(normal);
            if !(area.is_finite() && area > 0.0) {
                continue;
            }
            // The unit square maps onto the light; the third axis only has to
            // keep the transform invertible.
            let out = scale(normal, area.sqrt() / area);
            let transform =
                Transform([0, 1, 2].map(|row| [edge_u[row], edge_v[row], out[row], origin[row]]));
            let material = count(materials.len());
            if !place(transform, geometry.quad, material, quads + 1) {
                continue;
            }
            #[allow(clippy::cast_precision_loss)]
            let tag = (quads + 1) as f32;
            materials.push(Material {
                surface: [1.0, 1.0, tag, 0.0],
                emission: [radiance[0], radiance[1], radiance[2], 0.0],
                ..Material::zeroed()
            });
            for (vector, last) in [
                (origin, area),
                (edge_u, 0.0),
                (edge_v, 0.0),
                (radiance, 0.0),
            ] {
                lights.extend([vector[0], vector[1], vector[2], last]);
            }
            quads += 1;
        }

        let mut params = SceneParams {
            quad_count: quads,
            instance_count: count(instances.len()),
            ..SceneParams::zeroed()
        };
        match &data.environment {
            Environment::Uniform(color) => {
                if color.iter().any(|&channel| channel > 0.0) {
                    params.env_kind = ENV_UNIFORM;
                    params.env_color = *color;
                }
            }
            Environment::Image(image) => {
                if let Some(table) = distribution(image.width, image.height, &image.pixels) {
                    params.env_kind = ENV_IMAGE;
                    params.env_width = image.width;
                    params.env_height = image.height;
                    params.env_marginal = count(lights.len());
                    lights.extend(&table.marginal);
                    params.env_conditional = count(lights.len());
                    lights.extend(&table.conditional);
                    params.env_pixels = count(lights.len());
                    lights.extend(image.pixels.iter().flatten());
                }
            }
        }
        params.env_select = match (params.env_kind != ENV_NONE, quads > 0) {
            (true, true) => 0.5,
            (true, false) => 1.0,
            (false, _) => 0.0,
        };

        let tree = Bvh::build(&bounds, 1);
        let mut ordered: Vec<Instance> = tree
            .order
            .iter()
            .map(|&index| instances[index as usize])
            .collect();
        // Bindings may not be empty.
        if ordered.is_empty() {
            ordered.push(Instance::zeroed());
        }
        if materials.is_empty() {
            materials.push(Material::zeroed());
        }
        lights.resize(lights.len().max(16), 0.0);

        Ok(Self {
            version: version.clone(),
            tlas: storage(
                engine,
                "opale instance tree",
                bytemuck::cast_slice(&tree.nodes),
            )?,
            instances: storage(engine, "opale instances", bytemuck::cast_slice(&ordered))?,
            materials: storage(engine, "opale materials", bytemuck::cast_slice(&materials))?,
            lights: storage(engine, "opale lights", bytemuck::cast_slice(&lights))?,
            params: engine.upload(
                "opale scene",
                bytemuck::bytes_of(&params),
                wgpu::BufferUsages::UNIFORM,
            ),
            geometry,
        })
    }
}

fn count(length: usize) -> u32 {
    u32::try_from(length).expect("the binding limit keeps counts below 2^32")
}

fn storage(engine: &Engine, label: &'static str, bytes: &[u8]) -> Result<wgpu::Buffer, Error> {
    if bytes.len() > BINDING_LIMIT {
        return Err(Error::Limit(format!(
            "{label} need {} bytes, more than one {BINDING_LIMIT}-byte storage binding",
            bytes.len()
        )));
    }
    Ok(engine.upload(label, bytes, wgpu::BufferUsages::STORAGE))
}

// --------------------------------------------------------------- materials

fn surface(material: &OpenPbr) -> Material {
    let unit = |value: f32| {
        if value.is_finite() {
            value.clamp(0.0, 1.0)
        } else {
            0.0
        }
    };
    let color = |color: Vec3| color.map(unit);
    let base = scale(color(material.base_color), unit(material.base_weight));
    let tint = color(material.specular_color);
    let weight = unit(material.specular_weight);
    let roughness = unit(material.specular_roughness);
    // A mirror is a very narrow lobe, so every surface can be sampled the same way.
    let alpha = (roughness * roughness).max(1.0e-3);
    let eta = modulated_ior(material.specular_ior, weight);
    let (through, absorption) = medium(
        color(material.transmission_color),
        material.transmission_depth,
    );
    Material {
        base: [base[0], base[1], base[2], unit(material.base_metalness)],
        specular: [tint[0], tint[1], tint[2], weight],
        surface: [alpha, eta, 0.0, 0.0],
        emission: [0.0; 4],
        transmission: [
            through[0],
            through[1],
            through[2],
            unit(material.transmission_weight),
        ],
        absorption: [absorption[0], absorption[1], absorption[2], 0.0],
        albedo: dielectric_albedo(alpha, eta),
    }
}

/// What `transmission_color` and `transmission_depth` mean (OpenPBR,
/// "Translucent base"): the tint of a refraction and the absorption per unit
/// of distance.
///
/// With a depth, the medium leaves `color` of the light after that distance
/// and the surface does not tint. Without one there is no medium and every
/// refraction is tinted.
fn medium(color: Vec3, depth: f32) -> (Vec3, Vec3) {
    if depth.is_finite() && depth > 0.0 {
        // A channel of 0 would absorb everything at once, and the kernels
        // would then multiply an infinite coefficient by a distance of 0.
        let absorption = color.map(|channel| -channel.max(1.0e-6).ln() / depth);
        ([1.0; 3], absorption)
    } else {
        (color, [0.0; 3])
    }
}

/// The index of refraction whose reflectivity at normal incidence is
/// `specular_weight` times that of `ior` (OpenPBR, "modulated IOR").
fn modulated_ior(ior: f32, weight: f32) -> f32 {
    let ior = if ior.is_finite() {
        ior.clamp(0.05, 20.0)
    } else {
        1.5
    };
    let reflectivity = ((1.0 - ior) / (1.0 + ior)).powi(2);
    let epsilon = (ior - 1.0).signum() * (weight * reflectivity).sqrt().min(0.999);
    (1.0 + epsilon) / (1.0 - epsilon)
}

fn fresnel_dielectric(cosine: f32, eta: f32) -> f32 {
    let c = cosine.clamp(0.0, 1.0);
    let sin2 = (1.0 - c * c) / (eta * eta);
    if sin2 >= 1.0 {
        return 1.0;
    }
    let ct = (1.0 - sin2).sqrt();
    let rs = (c - eta * ct) / (c + eta * ct);
    let rp = (eta * c - ct) / (eta * c + ct);
    0.5 * (rs * rs + rp * rp)
}

fn smith_lambda(w: Vec3, alpha: f32) -> f32 {
    let c2 = w[2] * w[2];
    let tan2 = (1.0 - c2).max(0.0) / c2.max(1.0e-12);
    0.5 * ((1.0 + alpha * alpha * tan2).sqrt() - 1.0)
}

/// The fraction of light the dielectric specular lobe reflects, per viewing
/// cosine `(i + 0.5) / 32`. The diffuse base gets the rest (OpenPBR,
/// non-reciprocal albedo scaling). The kernels use the same lobe.
fn dielectric_albedo(alpha: f32, eta: f32) -> [f32; ALBEDO_STEPS] {
    const GRID: usize = 32;
    let mut table = [0.0; ALBEDO_STEPS];
    #[allow(clippy::cast_precision_loss)]
    for (step, entry) in table.iter_mut().enumerate() {
        let mu = (step as f32 + 0.5) / ALBEDO_STEPS as f32;
        let wo = [(1.0 - mu * mu).sqrt(), 0.0, mu];
        let lambda_o = smith_lambda(wo, alpha);
        let stretched = normalize([wo[0] * alpha, wo[1] * alpha, wo[2]]);
        let mut total = 0.0;
        for cell in 0..GRID * GRID {
            let u = [
                ((cell % GRID) as f32 + 0.5) / GRID as f32,
                ((cell / GRID) as f32 + 0.5) / GRID as f32,
            ];
            let phi = 2.0 * core::f32::consts::PI * u[0];
            let z = (1.0 - u[1]) * (1.0 + stretched[2]) - stretched[2];
            let ring = (1.0 - z * z).clamp(0.0, 1.0).sqrt();
            let cap = add([ring * phi.cos(), ring * phi.sin(), z], stretched);
            let h = normalize([cap[0] * alpha, cap[1] * alpha, cap[2].max(1.0e-6)]);
            let cosine = dot(wo, h);
            let wi = sub(scale(h, 2.0 * cosine), wo);
            if wi[2] > 0.0 {
                let visible = (1.0 + lambda_o) / (1.0 + lambda_o + smith_lambda(wi, alpha));
                total += fresnel_dielectric(cosine, eta) * visible;
            }
        }
        *entry = total / (GRID * GRID) as f32;
    }
    table
}

// ------------------------------------------------------------- environment

struct Distribution {
    /// `height + 1` cumulative row probabilities.
    marginal: Vec<f32>,
    /// For each row, `width + 1` cumulative column probabilities.
    conditional: Vec<f32>,
}

/// Tabulates luminance times the solid angle of each cell, or `None` if the
/// image is black.
fn distribution(width: u32, height: u32, pixels: &[Vec3]) -> Option<Distribution> {
    let (width, height) = (width as usize, height as usize);
    let mut conditional = Vec::with_capacity(height * (width + 1));
    let mut rows = Vec::with_capacity(height);
    for row in 0..height {
        #[allow(clippy::cast_precision_loss)]
        let ring = (core::f64::consts::PI * (row as f64 + 0.5) / height as f64).sin();
        let weights: Vec<f64> = pixels[row * width..(row + 1) * width]
            .iter()
            .map(|pixel| f64::from(pixel[0] + pixel[1] + pixel[2]) * ring)
            .collect();
        let total: f64 = weights.iter().sum();
        rows.push(total);
        cumulative(&weights, total, &mut conditional);
    }
    let total: f64 = rows.iter().sum();
    if total <= 0.0 {
        return None;
    }
    let mut marginal = Vec::with_capacity(height + 1);
    cumulative(&rows, total, &mut marginal);
    Some(Distribution {
        marginal,
        conditional,
    })
}

/// Appends `weights.len() + 1` cumulative values from 0 to 1. Without any
/// weight the steps are even, so the table stays ascending.
fn cumulative(weights: &[f64], total: f64, out: &mut Vec<f32>) {
    let mut running = 0.0;
    out.push(0.0);
    #[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
    for (index, weight) in weights.iter().enumerate() {
        running += weight;
        let value = if total > 0.0 {
            running / total
        } else {
            (index + 1) as f64 / weights.len() as f64
        };
        out.push(if index + 1 == weights.len() {
            1.0
        } else {
            value as f32
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_gpu_records_have_the_sizes_the_kernels_declare() {
        assert_eq!(size_of::<Triangle>(), 48);
        assert_eq!(size_of::<Instance>(), 64);
        assert_eq!(size_of::<Material>(), 224);
        assert_eq!(size_of::<SceneParams>(), 48);
        assert_eq!(size_of::<Node>(), 32);
    }

    #[test]
    fn specular_weight_scales_the_reflectivity_at_normal_incidence() {
        let full = fresnel_dielectric(1.0, modulated_ior(1.5, 1.0));
        assert!((full - 0.04).abs() < 1e-6);
        let half = fresnel_dielectric(1.0, modulated_ior(1.5, 0.5));
        assert!((half - 0.02).abs() < 1e-6);
        // Without specular weight the interface vanishes, up to rounding.
        assert!(fresnel_dielectric(0.3, modulated_ior(1.5, 0.0)) < 1e-9);
    }

    #[test]
    fn the_specular_albedo_is_a_fraction_that_grows_towards_grazing() {
        let table = dielectric_albedo(0.09, 1.5);
        assert!(table.iter().all(|&value| (0.0..=1.0).contains(&value)));
        assert!(table[0] > table[31]);
        // Facing the surface, a smooth dielectric reflects close to F0 = 4%.
        assert!((table[31] - 0.04).abs() < 0.01, "{}", table[31]);
        assert!(
            dielectric_albedo(0.09, 1.0)
                .iter()
                .all(|&value| value < 1e-9)
        );
    }

    #[test]
    fn the_environment_table_follows_luminance_and_row_height() {
        // Two rows of two pixels: only the top-left and bottom-right are lit,
        // the latter three times brighter.
        let pixels = [[1.0; 3], [0.0; 3], [0.0; 3], [3.0; 3]];
        let table = distribution(2, 2, &pixels).unwrap();
        assert_eq!(table.marginal, [0.0, 0.25, 1.0]);
        assert_eq!(table.conditional, [0.0, 1.0, 1.0, 0.0, 0.0, 1.0]);
        assert!(distribution(2, 2, &[[0.0; 3]; 4]).is_none());
    }

    #[test]
    fn a_black_row_keeps_an_ascending_table() {
        let pixels = [[0.0; 3], [0.0; 3], [1.0; 3], [1.0; 3]];
        let table = distribution(2, 2, &pixels).unwrap();
        assert_eq!(table.marginal, [0.0, 0.0, 1.0]);
        assert_eq!(table.conditional, [0.0, 0.5, 1.0, 0.0, 0.5, 1.0]);
    }
}
