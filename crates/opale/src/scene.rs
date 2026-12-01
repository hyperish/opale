//! Scene versions.
//!
//! An [`Edit`] collects changes and commits them as a new immutable
//! [`Version`]. A render pins the version it started with, so editing never
//! waits for rendering and rendering never sees half an edit.

use crate::{
    Error,
    bvh::Bvh,
    math::{Transform, Vec3},
};
use std::{
    collections::BTreeMap,
    sync::{
        Arc, Mutex, OnceLock,
        atomic::{AtomicU64, Ordering},
    },
};

macro_rules! id {
    ($(#[$doc:meta] $name:ident),+ $(,)?) => {$(
        #[$doc]
        #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
        pub struct $name(u64);
    )+};
}

id! {
    /// Names a mesh in a [`Scene`].
    MeshId,
    /// Names a material in a [`Scene`].
    MaterialId,
    /// Names a group of instances in a [`Scene`].
    InstancesId,
    /// Names a light in a [`Scene`].
    LightId,
}

/// An indexed triangle mesh in object space.
#[derive(Debug, Clone, PartialEq)]
pub struct Mesh {
    pub(crate) positions: Vec<Vec3>,
    pub(crate) normals: Vec<Vec3>,
    pub(crate) indices: Vec<u32>,
}

impl Mesh {
    /// A mesh with flat shading. Three indices make a triangle; its front is
    /// the side that sees them counterclockwise.
    ///
    /// # Errors
    ///
    /// [`Error::Invalid`] if the index count is not a multiple of three, an
    /// index is out of range, or a position is not finite.
    pub fn new(positions: Vec<Vec3>, indices: Vec<u32>) -> Result<Self, Error> {
        if indices.is_empty() || !indices.len().is_multiple_of(3) {
            return Err(Error::Invalid(format!(
                "a mesh needs a positive multiple of three indices, got {}",
                indices.len()
            )));
        }
        if let Some(index) = indices
            .iter()
            .find(|&&index| index as usize >= positions.len())
        {
            return Err(Error::Invalid(format!(
                "index {index} is outside the {} positions",
                positions.len()
            )));
        }
        if positions.iter().flatten().any(|value| !value.is_finite()) {
            return Err(Error::Invalid("a mesh position is not finite".to_owned()));
        }
        Ok(Self {
            positions,
            normals: Vec::new(),
            indices,
        })
    }

    /// Shades with one normal per position instead of flat triangles.
    ///
    /// # Errors
    ///
    /// [`Error::Invalid`] if there is not exactly one normal per position.
    pub fn with_normals(mut self, normals: Vec<Vec3>) -> Result<Self, Error> {
        if normals.len() != self.positions.len() {
            return Err(Error::Invalid(format!(
                "{} normals for {} positions",
                normals.len(),
                self.positions.len()
            )));
        }
        self.normals = normals;
        Ok(self)
    }
}

/// A mesh as a version holds it, with the tree built on first use.
#[derive(Debug)]
pub(crate) struct MeshData {
    pub mesh: Mesh,
    pub bvh: OnceLock<Bvh>,
}

/// The part of the OpenPBR Surface model that the engine renders.
///
/// The field names and defaults are those of OpenPBR Surface 1.1.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OpenPbr {
    /// Scales the base color.
    pub base_weight: f32,
    /// Diffuse albedo of the dielectric base, and reflectivity of the metal.
    pub base_color: Vec3,
    /// Mixes between a dielectric (0) and a metal (1).
    pub base_metalness: f32,
    /// Scales the specular reflection.
    pub specular_weight: f32,
    /// Tints the specular reflection, and the edge of a metal.
    pub specular_color: Vec3,
    /// Roughness of the specular reflection, from mirror (0) to rough (1).
    pub specular_roughness: f32,
    /// Index of refraction of the dielectric.
    pub specular_ior: f32,
    /// Mixes between the opaque base (0) and a base that light passes
    /// through (1). The front of a triangle, where its corners run
    /// counterclockwise, is then the outside.
    pub transmission_weight: f32,
    /// The colour of light that has passed through the medium.
    pub transmission_color: Vec3,
    /// The distance, in the units of the scene, after which
    /// `transmission_color` of the light is left. At 0 the colour is a tint
    /// on every refraction instead, whatever the distance.
    pub transmission_depth: f32,
}

impl Default for OpenPbr {
    fn default() -> Self {
        Self {
            base_weight: 1.0,
            base_color: [0.8; 3],
            base_metalness: 0.0,
            specular_weight: 1.0,
            specular_color: [1.0; 3],
            specular_roughness: 0.3,
            specular_ior: 1.5,
            transmission_weight: 0.0,
            transmission_color: [1.0; 3],
            transmission_depth: 0.0,
        }
    }
}

/// A light source.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub enum Light {
    /// A parallelogram that emits from the side its normal `edge_u × edge_v`
    /// points to. The other side is black.
    Area {
        /// One corner.
        origin: Vec3,
        /// The edge from `origin` to the next corner.
        edge_u: Vec3,
        /// The edge from `origin` to the previous corner.
        edge_v: Vec3,
        /// Emitted radiance, linear RGB.
        radiance: Vec3,
    },
}

impl Light {
    /// An area light. See [`Light::Area`].
    #[must_use]
    pub const fn area(origin: Vec3, edge_u: Vec3, edge_v: Vec3, radiance: Vec3) -> Self {
        Self::Area {
            origin,
            edge_u,
            edge_v,
            radiance,
        }
    }
}

/// Light arriving from infinitely far away in every direction.
#[derive(Debug, Clone, PartialEq)]
pub enum Environment {
    /// The same radiance from every direction.
    Uniform(Vec3),
    /// A latitude-longitude image. See [`Environment::image`].
    Image(Arc<EnvironmentImage>),
}

impl Default for Environment {
    fn default() -> Self {
        Self::Uniform([0.0; 3])
    }
}

impl Environment {
    /// The most pixels an environment image may have, so that it fits one
    /// storage buffer binding of the baseline path. 2048×1024 is the largest
    /// 2:1 image.
    pub const MAX_PIXELS: u64 = 1 << 21;

    /// A latitude-longitude image of linear RGB radiance, row by row.
    ///
    /// The top row is straight up (+Y). Each row runs once around the Y axis,
    /// and its middle faces +X.
    ///
    /// # Errors
    ///
    /// [`Error::Invalid`] if the pixel count is not `width × height`, a side
    /// is zero or larger than 4096, or a value is negative or not finite.
    /// [`Error::Limit`] if the image has more than [`Environment::MAX_PIXELS`]
    /// pixels.
    pub fn image(width: u32, height: u32, pixels: Vec<Vec3>) -> Result<Self, Error> {
        if width == 0 || height == 0 || width > 4096 || height > 4096 {
            return Err(Error::Invalid(format!(
                "an environment image must be 1 to 4096 pixels on each side, got {width}×{height}"
            )));
        }
        if u64::from(width) * u64::from(height) > Self::MAX_PIXELS {
            return Err(Error::Limit(format!(
                "a {width}×{height} environment image has more than {} pixels",
                Self::MAX_PIXELS
            )));
        }
        if pixels.len() as u64 != u64::from(width) * u64::from(height) {
            return Err(Error::Invalid(format!(
                "{} pixels for a {width}×{height} environment image",
                pixels.len()
            )));
        }
        if pixels
            .iter()
            .flatten()
            .any(|value| !(value.is_finite() && *value >= 0.0))
        {
            return Err(Error::Invalid(
                "an environment pixel is negative or not finite".to_owned(),
            ));
        }
        Ok(Self::Image(Arc::new(EnvironmentImage {
            width,
            height,
            pixels,
        })))
    }
}

/// The pixels of an [`Environment::Image`].
#[derive(Debug, Clone, PartialEq)]
pub struct EnvironmentImage {
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) pixels: Vec<Vec3>,
}

/// A pinhole camera.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Camera {
    /// Where the camera is.
    pub position: Vec3,
    /// A point the camera looks at.
    pub target: Vec3,
    /// Which way is up in the image.
    pub up: Vec3,
    /// The vertical field of view in radians.
    pub vertical_fov: f32,
}

/// An image size in pixels.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Extent {
    /// Pixels per row.
    pub width: u32,
    /// Number of rows.
    pub height: u32,
}

impl Extent {
    /// An image `width` pixels wide and `height` pixels tall.
    #[must_use]
    pub const fn new(width: u32, height: u32) -> Self {
        Self { width, height }
    }

    pub(crate) const fn pixels(self) -> u64 {
        self.width as u64 * self.height as u64
    }
}

/// Instances of one mesh that share a material.
#[derive(Debug, Clone)]
pub(crate) struct Group {
    pub mesh: MeshId,
    pub material: MaterialId,
    pub transforms: Arc<[Transform]>,
}

/// Everything one version of a scene holds. Tables are shared between
/// versions until an edit touches them.
#[derive(Debug, Clone, Default)]
pub(crate) struct SceneData {
    pub id: u64,
    pub meshes: Arc<BTreeMap<MeshId, Arc<MeshData>>>,
    pub materials: Arc<BTreeMap<MaterialId, OpenPbr>>,
    pub groups: Arc<BTreeMap<InstancesId, Group>>,
    pub lights: Arc<BTreeMap<LightId, Light>>,
    pub environment: Environment,
}

/// One immutable state of a [`Scene`].
#[derive(Debug, Clone)]
pub struct Version(pub(crate) Arc<SceneData>);

impl Version {
    /// A number that grows with every commit to the scene.
    #[must_use]
    pub fn id(&self) -> u64 {
        self.0.id
    }
}

impl PartialEq for Version {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}

/// A scene that can be edited from any thread.
///
/// Cloning gives another handle to the same scene.
#[derive(Debug, Clone, Default)]
pub struct Scene {
    shared: Arc<Shared>,
}

#[derive(Debug, Default)]
struct Shared {
    latest: Mutex<Arc<SceneData>>,
    next_id: AtomicU64,
}

impl Scene {
    /// An empty scene.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Starts an edit. It does not wait for other edits or for renders.
    #[must_use]
    pub fn edit(&self) -> Edit {
        Edit {
            scene: self.clone(),
            changes: Vec::new(),
        }
    }

    /// The most recently committed version.
    #[must_use]
    pub fn latest(&self) -> Version {
        Version(self.lock().clone())
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, Arc<SceneData>> {
        // A panic while committing leaves the previous version in place.
        self.shared
            .latest
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    fn id(&self) -> u64 {
        self.shared.next_id.fetch_add(1, Ordering::Relaxed)
    }
}

#[derive(Debug)]
enum Change {
    Mesh(MeshId, Option<Arc<MeshData>>),
    Material(MaterialId, Option<OpenPbr>),
    Group(InstancesId, Option<Group>),
    Transforms(InstancesId, Arc<[Transform]>),
    Light(LightId, Option<Light>),
    Environment(Environment),
}

/// A set of changes that become visible together on [`Edit::commit`].
///
/// Ids are valid as soon as they are returned. Removing something an instance
/// group still uses hides that group until the missing part is set again.
#[derive(Debug)]
pub struct Edit {
    scene: Scene,
    changes: Vec<Change>,
}

impl Edit {
    /// Adds a mesh.
    pub fn mesh(&mut self, mesh: Mesh) -> MeshId {
        let id = MeshId(self.scene.id());
        let data = MeshData {
            mesh,
            bvh: OnceLock::new(),
        };
        self.changes.push(Change::Mesh(id, Some(Arc::new(data))));
        id
    }

    /// Removes a mesh.
    pub fn remove_mesh(&mut self, id: MeshId) {
        self.changes.push(Change::Mesh(id, None));
    }

    /// Adds a material.
    pub fn material(&mut self, material: OpenPbr) -> MaterialId {
        let id = MaterialId(self.scene.id());
        self.changes.push(Change::Material(id, Some(material)));
        id
    }

    /// Replaces a material.
    pub fn set_material(&mut self, id: MaterialId, material: OpenPbr) {
        self.changes.push(Change::Material(id, Some(material)));
    }

    /// Removes a material.
    pub fn remove_material(&mut self, id: MaterialId) {
        self.changes.push(Change::Material(id, None));
    }

    /// Places one instance of `mesh` per transform, all with `material`.
    pub fn instances(
        &mut self,
        mesh: MeshId,
        material: MaterialId,
        transforms: &[Transform],
    ) -> InstancesId {
        let id = InstancesId(self.scene.id());
        let group = Group {
            mesh,
            material,
            transforms: transforms.into(),
        };
        self.changes.push(Change::Group(id, Some(group)));
        id
    }

    /// Replaces the transforms of an instance group. The count may change.
    pub fn set_transforms(&mut self, id: InstancesId, transforms: &[Transform]) {
        self.changes.push(Change::Transforms(id, transforms.into()));
    }

    /// Removes an instance group.
    pub fn remove_instances(&mut self, id: InstancesId) {
        self.changes.push(Change::Group(id, None));
    }

    /// Adds a light.
    pub fn light(&mut self, light: Light) -> LightId {
        let id = LightId(self.scene.id());
        self.changes.push(Change::Light(id, Some(light)));
        id
    }

    /// Replaces a light.
    pub fn set_light(&mut self, id: LightId, light: Light) {
        self.changes.push(Change::Light(id, Some(light)));
    }

    /// Removes a light.
    pub fn remove_light(&mut self, id: LightId) {
        self.changes.push(Change::Light(id, None));
    }

    /// Replaces the environment light.
    pub fn environment(&mut self, environment: Environment) {
        self.changes.push(Change::Environment(environment));
    }

    /// Makes the changes the latest version and returns it.
    ///
    /// Commits apply in the order they arrive. When two edits changed the same
    /// item, the later commit's value stays; changes to different items all
    /// survive.
    #[must_use = "a render pins the version it is given"]
    pub fn commit(self) -> Version {
        fn set<K: Ord + Clone, V: Clone>(
            table: &mut Arc<BTreeMap<K, V>>,
            key: K,
            value: Option<V>,
        ) {
            let table = Arc::make_mut(table);
            match value {
                Some(value) => table.insert(key, value),
                None => table.remove(&key),
            };
        }
        let mut latest = self.scene.lock();
        let mut data = SceneData::clone(&latest);
        data.id += 1;
        for change in self.changes {
            match change {
                Change::Mesh(id, mesh) => set(&mut data.meshes, id, mesh),
                Change::Material(id, material) => set(&mut data.materials, id, material),
                Change::Group(id, group) => set(&mut data.groups, id, group),
                Change::Transforms(id, transforms) => {
                    if let Some(group) = Arc::make_mut(&mut data.groups).get_mut(&id) {
                        group.transforms = transforms;
                    }
                }
                Change::Light(id, light) => set(&mut data.lights, id, light),
                Change::Environment(environment) => data.environment = environment,
            }
        }
        *latest = Arc::new(data);
        Version(latest.clone())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn triangle() -> Mesh {
        Mesh::new(
            vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            vec![0, 1, 2],
        )
        .unwrap()
    }

    #[test]
    fn a_mesh_rejects_bad_indices_and_attribute_counts() {
        let positions = vec![[0.0; 3], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
        assert!(matches!(
            Mesh::new(positions.clone(), vec![0, 1]),
            Err(Error::Invalid(_))
        ));
        assert!(matches!(
            Mesh::new(positions.clone(), vec![0, 1, 3]),
            Err(Error::Invalid(_))
        ));
        assert!(matches!(
            triangle().with_normals(vec![[0.0, 0.0, 1.0]]),
            Err(Error::Invalid(_))
        ));
        assert!(matches!(
            Mesh::new(vec![[f32::NAN; 3]; 3], vec![0, 1, 2]),
            Err(Error::Invalid(_))
        ));
    }

    #[test]
    fn a_version_keeps_its_contents_after_later_commits() {
        let scene = Scene::new();
        let mut edit = scene.edit();
        let paint = edit.material(OpenPbr::default());
        let first = edit.commit();

        let mut edit = scene.edit();
        edit.set_material(
            paint,
            OpenPbr {
                base_metalness: 1.0,
                ..OpenPbr::default()
            },
        );
        let second = edit.commit();

        assert!(second.id() > first.id());
        assert_eq!(first.0.materials[&paint].base_metalness, 0.0);
        assert_eq!(second.0.materials[&paint].base_metalness, 1.0);
        assert_eq!(scene.latest(), second);
    }

    #[test]
    fn an_edit_is_invisible_until_it_commits() {
        let scene = Scene::new();
        let mut edit = scene.edit();
        let mesh = edit.mesh(triangle());
        assert!(scene.latest().0.meshes.is_empty());
        let version = edit.commit();
        assert!(version.0.meshes.contains_key(&mesh));
    }

    #[test]
    fn commits_from_many_threads_all_survive_and_the_later_value_stays() {
        let scene = Scene::new();
        let mut edit = scene.edit();
        let shared = edit.material(OpenPbr::default());
        let _ = edit.commit();

        let ids: Vec<(MaterialId, u64)> = std::thread::scope(|scope| {
            let workers: Vec<_> = (0u8..8)
                .map(|worker| {
                    let scene = scene.clone();
                    scope.spawn(move || {
                        let mut edit = scene.edit();
                        let own = edit.material(OpenPbr::default());
                        edit.set_material(
                            shared,
                            OpenPbr {
                                specular_ior: 1.0 + f32::from(worker),
                                ..OpenPbr::default()
                            },
                        );
                        (own, edit.commit().id())
                    })
                })
                .collect();
            workers
                .into_iter()
                .map(|worker| worker.join().unwrap())
                .collect()
        });

        let latest = scene.latest();
        assert_eq!(latest.id(), 9);
        assert!(
            ids.iter()
                .all(|(own, _)| latest.0.materials.contains_key(own))
        );
        let last = ids.iter().position(|&(_, version)| version == 9).unwrap();
        #[allow(clippy::cast_precision_loss)]
        let expected = 1.0 + last as f32;
        assert_eq!(latest.0.materials[&shared].specular_ior, expected);
    }

    #[test]
    fn tables_an_edit_does_not_touch_are_shared_between_versions() {
        let scene = Scene::new();
        let mut edit = scene.edit();
        let mesh = edit.mesh(triangle());
        let paint = edit.material(OpenPbr::default());
        let group = edit.instances(mesh, paint, &[Transform::IDENTITY]);
        let first = edit.commit();

        let mut edit = scene.edit();
        edit.set_transforms(group, &[Transform::translation([1.0, 0.0, 0.0]); 2]);
        let second = edit.commit();

        assert!(Arc::ptr_eq(&first.0.meshes, &second.0.meshes));
        assert!(Arc::ptr_eq(&first.0.materials, &second.0.materials));
        assert_eq!(first.0.groups[&group].transforms.len(), 1);
        assert_eq!(second.0.groups[&group].transforms.len(), 2);
    }
}
