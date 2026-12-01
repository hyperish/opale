//! What the renderer draws: the sea's surface, the sky and the water.
//!
//! The surface is a fan of rows and columns around the point under the
//! camera, as wide as the view. Its rows lie closer together near the camera,
//! so that a cell of the mesh covers about as much of the picture everywhere.
//! Each place gets the waves its cells can hold; the waves they cannot hold
//! become the roughness of the water there.

use crate::air::Air;
use crate::waves::{BANDS, Sea};
use core::f32::consts::{PI, TAU};
use opale::{
    Camera, Engine, Environment, Image, InstancesId, MaterialId, Mesh, MeshId, OpenPbr, Transform,
    Vec3, Version,
};

/// The camera's height above the mean water level in metres.
const EYE_HEIGHT: f32 = 6.0;
/// The camera's vertical field of view in radians.
const VERTICAL_FOV: f32 = 0.9;
/// How far the surface reaches, in metres. Its edge is then a quarter of a
/// pixel under the horizon.
const FARTHEST: f32 = 20_000.0;
/// How many pieces the surface is cut into along its rows. The engine has one
/// roughness for a material, so each piece has its own.
const STRIPS: usize = 32;
/// The most triangles the surface may have. The engine holds 2.8 million in
/// one scene.
const MOST_TRIANGLES: usize = 2_400_000;
/// Where the floats are, in metres from the camera along the wind and across.
const FLOATS: [[f32; 2]; 3] = [[27.0, -8.0], [41.0, 11.0], [70.0, -20.0]];
const FLOAT_RADIUS: f32 = 0.5;

/// How fine the surface is.
#[derive(Debug, Clone, Copy)]
pub struct Detail {
    /// Columns of points across the view.
    pub columns: usize,
    /// Up to this distance in metres the cells of the surface are square.
    /// Beyond it they grow longer away from the camera, as fast as a pixel's
    /// footprint does.
    pub square_until: f32,
    /// Points along the patch of each band of waves. A power of two.
    pub waves: usize,
}

/// Where the camera looks.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Look {
    /// Radians to the right of downwind.
    pub yaw: f32,
    /// Radians above the horizon.
    pub pitch: f32,
    /// The width of the picture over its height.
    pub aspect: f32,
}

/// The day's weather above the water.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Sun {
    /// The sun's height above the horizon in degrees.
    pub elevation: f32,
    /// The sun this many degrees to the right of downwind.
    pub azimuth: f32,
    /// How far one can see through the air, in kilometres.
    pub visibility: f32,
}

/// The sea and everything around it, as one scene of an engine.
pub struct World {
    /// The simulated surface.
    pub sea: Sea,
    /// The GGX alpha of the nearest and of the farthest water, as last drawn.
    pub alphas: (f32, f32),
    /// The air above the water.
    pub air: Air,
    detail: Detail,
    triangles: usize,
    water: Vec<MaterialId>,
    strips: Vec<(MeshId, InstancesId)>,
    floats: Option<InstancesId>,
    #[cfg_attr(
        not(target_arch = "wasm32"),
        expect(dead_code, reason = "only the browser moves the sun")
    )]
    sun: Sun,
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
        detail: Detail,
        wind: f32,
        sun: Sun,
        sky_width: u32,
        floats: bool,
    ) -> Self {
        let sea = Sea::new(detail.waves, wind);
        let mut edit = engine.scene().edit();
        let water = (0..STRIPS).map(|_| edit.material(water(0.1))).collect();
        let floats = floats.then(|| {
            let paint = edit.material(OpenPbr {
                base_color: [0.85, 0.1, 0.04],
                specular_roughness: 0.3,
                ..OpenPbr::default()
            });
            let float = edit.mesh(sphere(16, 32));
            edit.instances(float, paint, &[Transform::IDENTITY; FLOATS.len()])
        });
        let air = Air::new(sun.elevation, sun.azimuth, sun.visibility);
        edit.environment(sky(&air, sky_width));
        let _ = edit.commit();
        Self {
            sea,
            alphas: (0.0, 0.0),
            air,
            detail,
            triangles: 0,
            water,
            strips: Vec::new(),
            floats,
            sun,
            sky_width,
        }
    }

    /// How many triangles the surface had when it was last laid out.
    pub fn triangles(&self) -> usize {
        self.triangles
    }

    /// Raises the sea a steady wind of this speed makes, in m/s.
    #[cfg(target_arch = "wasm32")]
    pub fn set_wind(&mut self, wind: f32) {
        if wind != self.sea.wind {
            self.sea.set_wind(wind);
        }
    }

    /// Moves the sun.
    #[cfg(target_arch = "wasm32")]
    pub fn set_sun(&mut self, engine: &Engine, sun: Sun) {
        if sun == self.sun {
            return;
        }
        self.sun = sun;
        self.air = Air::new(sun.elevation, sun.azimuth, sun.visibility);
        let mut edit = engine.scene().edit();
        edit.environment(sky(&self.air, self.sky_width));
        let _ = edit.commit();
    }

    /// Simulates the sea at `seconds`, lays the surface out for a camera that
    /// looks along `look`, and commits it as a new scene version.
    pub fn advance(&mut self, engine: &Engine, seconds: f32, look: Look) -> Version {
        self.sea.advance(seconds);
        let columns = self.detail.columns;
        // The nearest water in view lies where the lower edge of the picture
        // meets it. Crests rise towards the camera, so the surface starts
        // nearer than flat water would ask for.
        let down = (VERTICAL_FOV / 2.0 - look.pitch + 0.1).clamp(0.1, 1.4);
        let above = EYE_HEIGHT - self.sea.expected_height().min(0.6 * EYE_HEIGHT);
        let nearest = (above / down.tan()).max(0.5);
        // The lower corners of the picture look furthest to the sides, the
        // more so the further down the camera looks.
        let reach = (VERTICAL_FOV / 2.0).tan();
        let forwards = (look.pitch.cos() + reach * look.pitch.sin()).max(0.05);
        let half = (reach * look.aspect).atan2(forwards) + 0.15;
        let mut columns = columns;
        let (turn, distances) = loop {
            let turn = 2.0 * half / (columns - 1) as f32;
            // Each row lies one cell beyond the last. The cells are as long
            // as they are wide at first, then longer, but never more than a
            // twentieth of the distance.
            let mut distances = vec![nearest];
            while distances[distances.len() - 1] < FARTHEST {
                let distance = distances[distances.len() - 1];
                let stretch = (distance / self.detail.square_until).max(1.0);
                distances.push(distance * (1.0 + (turn * stretch).min(0.05)));
            }
            // A tall picture or a steep look down asks for more rows; the
            // surface gets coarser before it outgrows what the engine holds.
            if 2 * (distances.len() - 1) * (columns - 1) <= MOST_TRIANGLES {
                break (turn, distances);
            }
            columns = columns * 9 / 10;
        };
        let rows = distances.len();
        self.triangles = 2 * (rows - 1) * (columns - 1);

        let mut positions: Vec<Vec3> = Vec::with_capacity(rows * columns);
        let mut held = Vec::with_capacity(rows);
        for row in 0..rows {
            let distance = distances[row];
            // The longer side of a cell of the mesh at this distance.
            let beyond = distances
                .get(row + 1)
                .map_or(distance * 0.05, |next| next - distance);
            let cell = beyond.max(distance * turn);
            let shares = shares(&self.sea, cell);
            for column in 0..columns {
                let angle = look.yaw - half + column as f32 * turn;
                let (x, z) = (distance * angle.cos(), distance * angle.sin());
                let [height, along, across] = self.sea.at(x, z, &shares);
                positions.push([x + along, height, z + across]);
            }
            held.push(shares);
        }
        let point = |row: usize, column: usize| positions[row * columns + column];
        let mut normals: Vec<Vec3> = Vec::with_capacity(rows * columns);
        for row in 0..rows {
            let (inner, outer) = (row.saturating_sub(1), (row + 1).min(rows - 1));
            for column in 0..columns {
                let (left, right) = (column.saturating_sub(1), (column + 1).min(columns - 1));
                let outwards = subtract(point(outer, column), point(inner, column));
                let around = subtract(point(row, right), point(row, left));
                normals.push(normalize(cross(around, outwards)));
            }
        }

        let mut edit = engine.scene().edit();
        for (mesh, instances) in self.strips.drain(..) {
            edit.remove_instances(instances);
            edit.remove_mesh(mesh);
        }
        let per_strip = (rows - 1).div_ceil(STRIPS);
        let mut alphas = Vec::with_capacity(STRIPS);
        for (strip, &material) in self.water.iter().enumerate() {
            let first = strip * per_strip;
            if first >= rows - 1 {
                break;
            }
            let last = (first + per_strip).min(rows - 1);
            // Neighbouring strips both hold the row they meet at, with the
            // same numbers, so no gap opens between them.
            let range = first * columns..(last + 1) * columns;
            let mut indices = Vec::with_capacity((last - first) * (columns - 1) * 6);
            for row in 0..last - first {
                for column in 0..columns - 1 {
                    let corner = (row * columns + column) as u32;
                    let beyond = corner + columns as u32;
                    indices.extend([corner, corner + 1, beyond, corner + 1, beyond + 1, beyond]);
                }
            }
            let mesh = Mesh::new(positions[range.clone()].to_vec(), indices)
                .and_then(|mesh| mesh.with_normals(normals[range].to_vec()))
                .expect("a valid strip of the surface");
            let mesh = edit.mesh(mesh);
            self.strips
                .push((mesh, edit.instances(mesh, material, &[Transform::IDENTITY])));
            let alpha = self.sea.hidden_alpha(&held[(first + last) / 2]).max(0.02);
            edit.set_material(material, water(alpha));
            alphas.push(alpha);
        }
        self.alphas = (alphas[0], alphas[alphas.len() - 1]);

        if let Some(floats) = self.floats {
            // A float follows the height of the water under it; it does not
            // drift or tilt.
            let places = FLOATS.map(|[x, z]| {
                let height = self.sea.at(x, z, &[1.0; BANDS])[0];
                Transform::scaling([FLOAT_RADIUS; 3]).then(Transform::translation([
                    x,
                    height + 0.2 * FLOAT_RADIUS,
                    z,
                ]))
            });
            edit.set_transforms(floats, &places);
        }
        edit.commit()
    }
}

/// How much of each band of waves a mesh with cells of this size shows. A
/// wave needs two cells along its length to be there at all, and shows in
/// full from three.
fn shares(sea: &Sea, cell: f32) -> [f32; BANDS] {
    let mut shares = [0.0; BANDS];
    for (share, band) in shares.iter_mut().zip(&sea.bands) {
        let cells = band.shortest / cell;
        let part = (cells - 2.0).clamp(0.0, 1.0);
        *share = part * part * (3.0 - 2.0 * part);
    }
    shares
}

/// A camera above the water.
pub fn camera(look: Look) -> Camera {
    let position = [0.0, EYE_HEIGHT, 0.0];
    let ahead = [
        look.pitch.cos() * look.yaw.cos(),
        look.pitch.sin(),
        look.pitch.cos() * look.yaw.sin(),
    ];
    Camera {
        position,
        target: [
            position[0] + ahead[0],
            position[1] + ahead[1],
            position[2] + ahead[2],
        ],
        up: [0.0, 1.0, 0.0],
        vertical_fov: VERTICAL_FOV,
    }
}

/// The share of the light falling on clear ocean water that comes back out
/// of it, for red, green and blue. A choice inside the range measured for
/// the clearest waters, where a few percent of the blue returns and almost
/// none of the red.
const WATER: Vec3 = [0.002, 0.012, 0.028];

/// Sea water: a clear dielectric over the dim blue that comes back out of
/// deep water. The engine has no transmission yet, so the light that enters
/// the water is not followed; the base colour stands in for it.
fn water(alpha: f32) -> OpenPbr {
    OpenPbr {
        base_color: WATER,
        specular_ior: 1.34,
        // OpenPBR squares the roughness to get alpha.
        specular_roughness: alpha.sqrt(),
        ..OpenPbr::default()
    }
}

/// The sky and the sun as a latitude-longitude image.
fn sky(air: &Air, width: u32) -> Environment {
    let height = width / 2;
    // The engine reads the image without blending its pixels.
    let pixel = PI / height as f32;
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
            pixels.push(air.light(direction, pixel));
        }
    }
    Environment::image(width, height, pixels).expect("a valid sky")
}

/// Puts the air between the camera and the water into a picture.
///
/// The engine has no air to trace light through, so this is done to its
/// finished image: every pixel that looks down at the sea is faded by the air
/// on the way to where flat water would lie. Waves are not flat water, so the
/// distance is a little off near the camera, where the air matters least.
pub fn haze(image: &mut Image, air: &Air, look: Look) {
    let (width, height) = (image.extent.width as usize, image.extent.height as usize);
    let basis = camera(look);
    let ahead = normalize(subtract(basis.target, basis.position));
    let right = normalize(cross(ahead, basis.up));
    let up = cross(right, ahead);
    let reach = (VERTICAL_FOV / 2.0).tan();
    for row in 0..height {
        let v = (1.0 - 2.0 * (row as f32 + 0.5) / height as f32) * reach;
        for column in 0..width {
            let u = (2.0 * (column as f32 + 0.5) / width as f32 - 1.0) * reach * look.aspect;
            let direction =
                normalize([0, 1, 2].map(|axis| ahead[axis] + u * right[axis] + v * up[axis]));
            if direction[1] >= 0.0 {
                continue;
            }
            let distance = (EYE_HEIGHT / -direction[1]).min(FARTHEST);
            let pixel = &mut image.pixels[row * width + column];
            let faded = air.through([pixel[0], pixel[1], pixel[2]], distance, direction);
            pixel[..3].copy_from_slice(&faded);
        }
    }
}

/// How much to brighten a picture so that its middle tones come out as
/// middle grey, as a camera's light meter would: 0.2 over the geometric mean
/// of the brightness.
pub fn metered(image: &Image) -> f32 {
    let mut sum = 0.0f64;
    for pixel in &image.pixels {
        let brightness = 0.2126 * pixel[0] + 0.7152 * pixel[1] + 0.0722 * pixel[2];
        sum += f64::from(brightness.max(1.0e-4).ln());
    }
    let mean = (sum / image.pixels.len().max(1) as f64).exp() as f32;
    (0.2 / mean).clamp(0.05, 50.0)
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
