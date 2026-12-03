//! Scene versions on the GPU.
//!
//! [`Geometry`] holds the mesh trees and triangles and is shared by every
//! version with the same mesh table. A [`Resident`] adds what a version has
//! of its own: instances with their tree, materials and lights.
//!
//! With hardware ray tracing the trees are the adapter's acceleration
//! structures: a BLAS for each mesh, built from the mesh's run of the
//! triangle table, and a TLAS for each version. Without it they are the
//! engine's own BVHs, which the compute kernels walk.

use crate::{
    Adapter, Engine, Error, Tracing,
    bvh::{Aabb, Bvh, Node},
    math::{Transform, Vec3, add, cross, dot, length, normalize, scale, sub},
    scene::{Environment, Light, MeshData, MeshId, OpenPbr, SceneData, Version},
};
use bytemuck::{Pod, Zeroable};
use std::{
    collections::{BTreeMap, HashMap},
    sync::Arc,
};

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
    /// The mesh's first triangle in the triangle table.
    first: u32,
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
    /// Its tree's root node, on the compute path.
    root: u32,
    /// Its first triangle in the triangle table.
    first: u32,
    /// How many triangles it has.
    count: u32,
    bounds: Aabb,
    /// Its BLAS in [`Trees::Hardware`], unless it has no triangles.
    blas: Option<usize>,
}

/// The mesh trees of one mesh table.
#[derive(Debug)]
pub(crate) enum Trees {
    /// Every mesh's BVH nodes, for the compute kernels.
    Compute(wgpu::Buffer),
    /// A BLAS for each mesh with triangles.
    Hardware(Vec<wgpu::Blas>),
}

/// The instance tree of one scene version.
#[derive(Debug)]
pub(crate) enum Structure {
    /// The BVH nodes over the instances, for the compute kernels.
    Compute(wgpu::Buffer),
    /// The TLAS.
    Hardware(wgpu::Tlas),
}

/// Mesh trees and triangles for one mesh table.
#[derive(Debug)]
pub(crate) struct Geometry {
    meshes: Arc<BTreeMap<MeshId, Arc<MeshData>>>,
    slots: BTreeMap<MeshId, Slot>,
    /// A unit square in the XY plane, which every area light instances.
    quad: Slot,
    pub trees: Trees,
    pub positions: wgpu::Buffer,
    pub normals: wgpu::Buffer,
}

impl Geometry {
    /// Whether this geometry was built from exactly this mesh table.
    pub fn matches(&self, data: &SceneData) -> bool {
        Arc::ptr_eq(&self.meshes, &data.meshes)
    }

    /// Builds the geometry of `data`'s mesh table. With hardware ray tracing,
    /// a mesh whose data `last` also has keeps the BLAS `last` built for it.
    pub fn build(engine: &Engine, data: &SceneData, last: Option<&Self>) -> Result<Self, Error> {
        let hardware = engine.tracing() == Tracing::Hardware;
        let mut nodes: Vec<Node> = Vec::new();
        let mut positions: Vec<Triangle> = Vec::new();
        let mut normals: Vec<Triangle> = Vec::new();
        // A mesh's triangles go in its tree's order on the compute path, and
        // in their own order with hardware ray tracing, which has no tree.
        let mut append =
            |corners: &[Vec3], shading: &[Vec3], indices: &[u32], bvh: Option<&Bvh>| {
                let node_base = count(nodes.len());
                let triangle_base = count(positions.len());
                let identity: Vec<u32>;
                let order = match bvh {
                    Some(bvh) => {
                        nodes.extend(bvh.nodes.iter().map(|node| Node {
                            first: node.first
                                + if node.count == 0 {
                                    node_base
                                } else {
                                    triangle_base
                                },
                            ..*node
                        }));
                        &bvh.order
                    }
                    None => {
                        identity = (0..count(indices.len() / 3)).collect();
                        &identity
                    }
                };
                for &triangle in order {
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
                    first: triangle_base,
                    count: count(positions.len()) - triangle_base,
                    bounds: Aabb::of(corners),
                    blas: None,
                }
            };

        let mut slots = BTreeMap::new();
        for (&id, data) in data.meshes.iter() {
            let mesh = &data.mesh;
            let bvh = (!hardware).then(|| {
                data.bvh
                    .get_or_init(|| tree(&mesh.positions, &mesh.indices))
            });
            slots.insert(
                id,
                append(&mesh.positions, &mesh.normals, &mesh.indices, bvh),
            );
        }
        let corners = [[0.0; 3], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]];
        let indices = [0, 1, 2, 0, 2, 3];
        let quad_tree = tree(&corners, &indices);
        let mut quad = append(&corners, &[], &indices, (!hardware).then_some(&quad_tree));

        let triangles = bytemuck::cast_slice(&positions);
        let (positions, trees) = if hardware {
            let positions = storage_for(
                engine,
                "opale positions",
                triangles,
                wgpu::BufferUsages::BLAS_INPUT,
            )?;
            // A BLAS keeps no reference to the vertices it was built from, so
            // a mesh whose data did not change keeps its BLAS wherever its
            // triangles now sit in the table.
            let kept = last.map(Self::blases).unwrap_or_default();
            let mut wanted: Vec<(&mut Slot, Option<wgpu::Blas>)> = slots
                .iter_mut()
                .map(|(id, slot)| {
                    let key = Some(Arc::as_ptr(&data.meshes[id]));
                    (slot, kept.get(&key).cloned())
                })
                .collect();
            wanted.push((&mut quad, kept.get(&None).cloned()));
            let blases = build_blases(engine, &positions, wanted)?;
            (positions, Trees::Hardware(blases))
        } else {
            let positions = storage(engine, "opale positions", triangles)?;
            let nodes = storage(engine, "opale mesh trees", bytemuck::cast_slice(&nodes))?;
            (positions, Trees::Compute(nodes))
        };

        Ok(Self {
            meshes: data.meshes.clone(),
            slots,
            quad,
            trees,
            positions,
            normals: storage(engine, "opale normals", bytemuck::cast_slice(&normals))?,
        })
    }

    /// The BLAS of each mesh, by the address of its data, and of the unit
    /// square under `None`. Empty on the compute path.
    fn blases(&self) -> HashMap<Option<*const MeshData>, wgpu::Blas> {
        let Trees::Hardware(blases) = &self.trees else {
            return HashMap::new();
        };
        let mut kept: HashMap<_, _> = self
            .slots
            .iter()
            .filter_map(|(id, slot)| {
                let blas = blases[slot.blas?].clone();
                Some((Some(Arc::as_ptr(&self.meshes[id])), blas))
            })
            .collect();
        if let Some(at) = self.quad.blas {
            kept.insert(None, blases[at].clone());
        }
        kept
    }
}

/// The bytes of one corner in the triangle table: three coordinates and a
/// fourth that only pads.
const CORNER_STRIDE: wgpu::BufferAddress = 16;

/// Waits for a submission that builds acceleration structures, on Metal.
///
/// A TLAS on Metal names its BLASes by resource ID, and Metal orders work
/// only by the resources an encoder binds, so nothing makes a TLAS build or
/// a kernel that walks the TLAS wait for the BLAS builds. `wgpu-hal` 30.0.2
/// leaves the barrier that would (`place_acceleration_structure_barrier` in
/// `metal/command.rs`) empty. Without this wait, renders that followed a
/// build on this machine (Apple M5 Pro) missed every instance but the first
/// in some renders and not in others, and Metal's API validation, which
/// slows the GPU down, hid it. The Vulkan and Direct3D 12 backends place the
/// barrier. Upstream this is gfx-rs/wgpu#9215. Its open fix orders builds
/// within one command buffer only, and a wgpu-only program still missed
/// every instance there when the TLAS was built in a later submission than
/// its BLASes (see "업스트림 보고" in docs/05-implementation-plan.md).
fn settle_builds(engine: &Engine, submission: wgpu::SubmissionIndex) -> Result<(), Error> {
    if engine.adapter().adapter == Adapter::Metal {
        engine.wait_for(submission)?;
    }
    Ok(())
}

/// Gives each slot with triangles a BLAS, the one paired with it or one
/// built from its run of `positions`, records it in the slot, and submits the
/// builds, if any.
fn build_blases<'a>(
    engine: &Engine,
    positions: &wgpu::Buffer,
    slots: impl IntoIterator<Item = (&'a mut Slot, Option<wgpu::Blas>)>,
) -> Result<Vec<wgpu::Blas>, Error> {
    let device = engine.device();
    let mut blases = Vec::new();
    let mut runs = Vec::new();
    for (slot, kept) in slots {
        if slot.count == 0 {
            continue;
        }
        if let Some(blas) = kept {
            blases.push(blas);
            slot.blas = Some(blases.len() - 1);
            continue;
        }
        let size = wgpu::BlasTriangleGeometrySizeDescriptor {
            vertex_format: wgpu::VertexFormat::Float32x3,
            vertex_count: slot.count * 3,
            index_format: None,
            index_count: None,
            flags: wgpu::AccelerationStructureGeometryFlags::OPAQUE,
        };
        blases.push(device.create_blas(
            &wgpu::CreateBlasDescriptor {
                label: Some("opale mesh"),
                flags: wgpu::AccelerationStructureFlags::PREFER_FAST_TRACE,
                update_mode: wgpu::AccelerationStructureUpdateMode::Build,
            },
            wgpu::BlasGeometrySizeDescriptors::Triangles {
                descriptors: vec![size.clone()],
            },
        ));
        slot.blas = Some(blases.len() - 1);
        runs.push((blases.len() - 1, size, slot.first * 3));
    }
    if runs.is_empty() {
        return Ok(blases);
    }
    let entries: Vec<wgpu::BlasBuildEntry<'_>> = runs
        .iter()
        .map(|(at, size, first_vertex)| wgpu::BlasBuildEntry {
            blas: &blases[*at],
            geometry: wgpu::BlasGeometries::TriangleGeometries(vec![wgpu::BlasTriangleGeometry {
                size,
                vertex_buffer: positions,
                first_vertex: *first_vertex,
                vertex_stride: CORNER_STRIDE,
                index_buffer: None,
                first_index: None,
                transform_buffer: None,
                transform_buffer_offset: None,
            }]),
        })
        .collect();
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    encoder.build_acceleration_structures(&entries, std::iter::empty());
    settle_builds(engine, engine.queue().submit([encoder.finish()]))?;
    Ok(blases)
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
    pub structure: Structure,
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
        // What a TLAS instance needs besides the record: the mesh's BLAS and
        // the object-to-world transform.
        let mut placed: Vec<(Option<usize>, Transform)> = Vec::new();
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
            placed.push((slot.blas, transform));
            instances.push(Instance {
                to_object: inverse.0,
                root: slot.root,
                material,
                light,
                first: slot.first,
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

        let structure;
        let mut ordered: Vec<Instance> = match &geometry.trees {
            Trees::Compute(_) => {
                let tree = Bvh::build(&bounds, 1);
                structure = Structure::Compute(storage(
                    engine,
                    "opale instance tree",
                    bytemuck::cast_slice(&tree.nodes),
                )?);
                tree.order
                    .iter()
                    .map(|&index| instances[index as usize])
                    .collect()
            }
            Trees::Hardware(blases) => {
                structure = Structure::Hardware(build_tlas(engine, blases, &placed)?);
                instances
            }
        };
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
            structure,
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

/// Builds the TLAS of a version and submits the build. Instance `i` carries
/// `i` as its custom data, the index of its record in the instance table, and
/// an instance whose mesh has no triangles has no TLAS instance. The custom
/// data has 24 bits; the instance table's binding holds fewer records than
/// that (2^21 of 64 bytes).
fn build_tlas(
    engine: &Engine,
    blases: &[wgpu::Blas],
    placed: &[(Option<usize>, Transform)],
) -> Result<wgpu::Tlas, Error> {
    let device = engine.device();
    let mut tlas = device.create_tlas(&wgpu::CreateTlasDescriptor {
        label: Some("opale instances"),
        max_instances: count(placed.len().max(1)),
        flags: wgpu::AccelerationStructureFlags::PREFER_FAST_TRACE,
        update_mode: wgpu::AccelerationStructureUpdateMode::Build,
    });
    for (index, (blas, transform)) in placed.iter().enumerate() {
        if let Some(blas) = blas {
            let rows = transform.0;
            let flat = [rows[0], rows[1], rows[2]].concat();
            tlas[index] = Some(wgpu::TlasInstance::new(
                &blases[*blas],
                flat.try_into().expect("three rows of four"),
                count(index),
                0xff,
            ));
        }
    }
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    encoder.build_acceleration_structures(std::iter::empty(), [&tlas]);
    settle_builds(engine, engine.queue().submit([encoder.finish()]))?;
    Ok(tlas)
}

fn count(length: usize) -> u32 {
    u32::try_from(length).expect("the binding limit keeps counts below 2^32")
}

fn storage(engine: &Engine, label: &'static str, bytes: &[u8]) -> Result<wgpu::Buffer, Error> {
    storage_for(engine, label, bytes, wgpu::BufferUsages::empty())
}

/// A storage buffer that also serves `also`.
fn storage_for(
    engine: &Engine,
    label: &'static str,
    bytes: &[u8],
    also: wgpu::BufferUsages,
) -> Result<wgpu::Buffer, Error> {
    if bytes.len() > BINDING_LIMIT {
        return Err(Error::Limit(format!(
            "{label} need {} bytes, more than one {BINDING_LIMIT}-byte storage binding",
            bytes.len()
        )));
    }
    Ok(engine.upload(label, bytes, wgpu::BufferUsages::STORAGE | also))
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
