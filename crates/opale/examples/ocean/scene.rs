//! What the renderer draws: the sea's surface, the sky, the water and a few
//! floats that ride the waves.

use crate::waves::Sea;
use core::f32::consts::{PI, TAU};
use opale::{
    Camera, Engine, Environment, Image, InstancesId, MaterialId, Mesh, MeshId, OpenPbr, Transform,
    Vec3, Version,
};

/// How many copies of the patch lie along each side of the sea. The patch
/// repeats, so the copies join without a seam and reach the horizon.
const COPIES: i32 = 33;
/// Where the floats are, in metres from the camera along the wind and across.
const FLOATS: [[f32; 2]; 4] = [[16.0, 3.0], [27.0, -8.0], [41.0, 11.0], [70.0, -20.0]];
const FLOAT_RADIUS: f32 = 0.7;
/// The camera's height above the mean water level in metres.
const EYE_HEIGHT: f32 = 6.0;

/// The sea and everything around it, as one scene of an engine.
pub struct World {
    /// The simulated surface.
    pub sea: Sea,
    water: MaterialId,
    surface: Option<(MeshId, InstancesId)>,
    floats: InstancesId,
    #[cfg_attr(
        not(target_arch = "wasm32"),
        expect(dead_code, reason = "only the browser moves the sun")
    )]
    sun_elevation: f32,
    #[cfg_attr(
        not(target_arch = "wasm32"),
        expect(dead_code, reason = "only the browser moves the sun")
    )]
    sky_width: u32,
}

impl World {
    /// Builds the sky, the water and the floats in the engine's scene. The
    /// surface itself arrives with the first [`World::advance`].
    ///
    /// `sky_width` is the width of the sky image in pixels.
    pub fn new(
        engine: &Engine,
        grid: usize,
        wind: f32,
        sun_elevation: f32,
        sky_width: u32,
    ) -> Self {
        let sea = Sea::new(grid, 256.0, wind);
        let mut edit = engine.scene().edit();
        let water = edit.material(water(&sea));
        let paint = edit.material(OpenPbr {
            base_color: [0.85, 0.1, 0.04],
            specular_roughness: 0.3,
            ..OpenPbr::default()
        });
        let float = edit.mesh(sphere(16, 32));
        let floats = edit.instances(float, paint, &[Transform::IDENTITY; FLOATS.len()]);
        edit.environment(sky(sun_elevation, sky_width));
        let _ = edit.commit();
        Self {
            sea,
            water,
            surface: None,
            floats,
            sun_elevation,
            sky_width,
        }
    }

    /// Raises the sea a steady wind of this speed makes, in m/s.
    #[cfg(target_arch = "wasm32")]
    pub fn set_wind(&mut self, engine: &Engine, wind: f32) {
        if wind == self.sea.wind {
            return;
        }
        self.sea.set_wind(wind);
        let mut edit = engine.scene().edit();
        edit.set_material(self.water, water(&self.sea));
        let _ = edit.commit();
    }

    /// Moves the sun to this many degrees above the horizon.
    #[cfg(target_arch = "wasm32")]
    pub fn set_sun(&mut self, engine: &Engine, elevation: f32) {
        if elevation == self.sun_elevation {
            return;
        }
        self.sun_elevation = elevation;
        let mut edit = engine.scene().edit();
        edit.environment(sky(elevation, self.sky_width));
        let _ = edit.commit();
    }

    /// Simulates the sea at `seconds` and commits it as a new scene version.
    pub fn advance(&mut self, engine: &Engine, seconds: f32) -> Version {
        self.sea.advance(seconds);
        let length = self.sea.length;
        let mut edit = engine.scene().edit();
        if let Some((mesh, instances)) = self.surface.take() {
            edit.remove_instances(instances);
            edit.remove_mesh(mesh);
        }
        let mesh = edit.mesh(surface(&self.sea));
        let middle = COPIES as f32 / 2.0;
        let places: Vec<Transform> = (0..COPIES * COPIES)
            .map(|copy| {
                let (column, row) = ((copy % COPIES) as f32, (copy / COPIES) as f32);
                Transform::translation([(column - middle) * length, 0.0, (row - middle) * length])
            })
            .collect();
        self.surface = Some((mesh, edit.instances(mesh, self.water, &places)));
        // The copy under the camera starts half a patch behind it. A float
        // follows the height of the water under it; it does not drift or tilt.
        let floats = FLOATS.map(|[x, z]| {
            let height = self.sea.height_at(x + length / 2.0, z + length / 2.0);
            Transform::scaling([FLOAT_RADIUS; 3]).then(Transform::translation([
                x,
                height + 0.2 * FLOAT_RADIUS,
                z,
            ]))
        });
        edit.set_transforms(self.floats, &floats);
        edit.commit()
    }
}

/// A camera above the water that looks `yaw` radians away from downwind and
/// `pitch` radians above the horizon.
pub fn camera(yaw: f32, pitch: f32) -> Camera {
    let position = [0.0, EYE_HEIGHT, 0.0];
    let ahead = [
        pitch.cos() * yaw.cos(),
        pitch.sin(),
        pitch.cos() * yaw.sin(),
    ];
    Camera {
        position,
        target: [
            position[0] + ahead[0],
            position[1] + ahead[1],
            position[2] + ahead[2],
        ],
        up: [0.0, 1.0, 0.0],
        vertical_fov: 0.9,
    }
}

/// Sea water: a clear dielectric over the dim blue that comes back out of
/// deep water. The engine has no transmission yet, so the light that enters
/// the water is not followed; the base colour stands in for it.
fn water(sea: &Sea) -> OpenPbr {
    OpenPbr {
        base_color: [0.008, 0.045, 0.075],
        specular_ior: 1.34,
        specular_roughness: sea.hidden_roughness(),
        ..OpenPbr::default()
    }
}

/// One patch of the surface as a mesh. The last row and column repeat the
/// first, moved by the patch length, so that copies meet exactly.
fn surface(sea: &Sea) -> Mesh {
    let size = sea.size;
    let cell = sea.length / size as f32;
    let point = |column: i64, row: i64| -> Vec3 {
        let wrap = |index: i64| index.rem_euclid(size as i64) as usize;
        let at = wrap(row) * size + wrap(column);
        [
            column as f32 * cell + sea.shifts[at][0],
            sea.heights[at],
            row as f32 * cell + sea.shifts[at][1],
        ]
    };
    let side = size + 1;
    let mut positions = Vec::with_capacity(side * side);
    let mut normals = Vec::with_capacity(side * side);
    for row in 0..side as i64 {
        for column in 0..side as i64 {
            positions.push(point(column, row));
            let across = subtract(point(column + 1, row), point(column - 1, row));
            let along = subtract(point(column, row + 1), point(column, row - 1));
            normals.push(normalize(cross(along, across)));
        }
    }
    let mut indices = Vec::with_capacity(size * size * 6);
    for row in 0..size {
        for column in 0..size {
            let corner = (row * side + column) as u32;
            let below = corner + side as u32;
            indices.extend([corner, below, corner + 1, corner + 1, below, below + 1]);
        }
    }
    Mesh::new(positions, indices)
        .and_then(|mesh| mesh.with_normals(normals))
        .expect("a valid surface")
}

/// A clear sky with the sun `elevation` degrees up, ahead and a little to
/// the right of the camera, as a latitude-longitude image.
fn sky(elevation: f32, width: u32) -> Environment {
    /// The sun is drawn 0.8° across its radius, about three times its real
    /// size, so that it covers several pixels of the image.
    const SUN_RADIUS: f32 = 0.014;
    let height = width / 2;
    // The engine reads the image without blending its pixels.
    let pixel = PI / height as f32;
    let elevation = elevation.to_radians();
    let azimuth = 0.3;
    let sun = [
        elevation.cos() * f32::cos(azimuth),
        elevation.sin(),
        elevation.cos() * f32::sin(azimuth),
    ];
    // The lower the sun, the more air its light crosses and the redder it is.
    let air = 1.0 / (elevation.sin() + 0.05);
    let sunlight = [0.05, 0.11, 0.26].map(|thickness: f32| (-thickness * air).exp());
    let daylight = 0.2 + 0.8 * elevation.sin();
    let disc = 5.0 / (PI * SUN_RADIUS * SUN_RADIUS);

    let mut pixels = Vec::with_capacity((width * height) as usize);
    for row in 0..height {
        let theta = PI * (row as f32 + 0.5) / height as f32;
        for column in 0..width {
            let phi = TAU * ((column as f32 + 0.5) / width as f32 - 0.5);
            let direction = [
                theta.sin() * phi.cos(),
                theta.cos(),
                theta.sin() * phi.sin(),
            ];
            let up = direction[1];
            let towards = dot(direction, sun).clamp(-1.0, 1.0);
            let angle = towards.acos();
            // Deep blue overhead, pale at the horizon, warm around a low sun.
            let climb = up.max(0.0).powf(0.4);
            let glow = towards.max(0.0).powi(8) * (1.0 - elevation.sin()).powi(2);
            let mut colour = [0, 1, 2].map(|channel| {
                let zenith = [0.07, 0.2, 0.6][channel];
                let horizon = [0.52, 0.66, 0.84][channel];
                let clear = horizon + (zenith - horizon) * climb;
                daylight * (clear + (sunlight[channel] * 0.9 - clear) * 0.7 * glow)
            });
            if up < 0.0 {
                // Below the horizon lies more sea, far away and dim.
                colour = colour.map(|value| value * 0.25);
            } else {
                let halo = 0.5 * (-angle / 0.05).exp();
                // The rim fades over a pixel so the disc is round.
                let rim = ((SUN_RADIUS - angle) / pixel + 0.5).clamp(0.0, 1.0);
                let direct = disc * rim;
                for channel in 0..3 {
                    colour[channel] += sunlight[channel] * (halo + direct);
                }
            }
            pixels.push(colour);
        }
    }
    Environment::image(width, height, pixels).expect("a valid sky")
}

/// Turns a linear image into 8-bit sRGB with a filmic curve, as RGBA bytes.
pub fn develop(image: &Image, exposure: f32) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(image.pixels.len() * 4);
    for pixel in &image.pixels {
        for value in &pixel[..3] {
            let light = (value * exposure).max(0.0);
            // The ACES curve as fitted by Narkowicz.
            let toned = (light * (2.51 * light + 0.03)) / (light * (2.43 * light + 0.59) + 0.14);
            let toned = toned.clamp(0.0, 1.0);
            let encoded = if toned <= 0.003_130_8 {
                12.92 * toned
            } else {
                1.055 * toned.powf(1.0 / 2.4) - 0.055
            };
            bytes.push((encoded * 255.0 + 0.5) as u8);
        }
        bytes.push(255);
    }
    bytes
}

fn sphere(rings: u32, segments: u32) -> Mesh {
    let mut positions = Vec::new();
    let mut indices = Vec::new();
    for ring in 0..=rings {
        let theta = PI * ring as f32 / rings as f32;
        for segment in 0..=segments {
            let phi = TAU * segment as f32 / segments as f32;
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

fn subtract(a: Vec3, b: Vec3) -> Vec3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn dot(a: Vec3, b: Vec3) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross(a: Vec3, b: Vec3) -> Vec3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn normalize(a: Vec3) -> Vec3 {
    let length = dot(a, a).sqrt();
    [a[0] / length, a[1] / length, a[2] / length]
}
