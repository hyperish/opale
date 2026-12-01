//! The air: sunlight scattered on its way down, by the molecules of the air
//! (Rayleigh) and by haze (Mie).
//!
//! The model is the one Nishita and others described in 1993, with the usual
//! numbers for the Earth: the molecules thin out with a scale height of 8 km,
//! the haze with one of 1.2 km. It gives the colour of the sky in every
//! direction, the colour of the sun after its way through the air, and how
//! the air between the camera and the far water fades what lies behind it.
//!
//! Light that is scattered once is followed exactly. Light that is scattered
//! again and again is added the way Hillaire proposed in 2020: as if it left
//! evenly in all directions each time, which a hazy horizon is close to.
//! The water below reflects nothing back into the air, there is no ozone,
//! and there are no clouds.

use core::f32::consts::PI;
use opale::Vec3;

/// The radius of the Earth and of the top of the air, in metres.
const GROUND: f64 = 6_360e3;
const TOP: f64 = 6_420e3;
/// What the molecules of the air scatter per metre at sea level, for red,
/// green and blue light (680, 550 and 440 nm).
const MOLECULES: [f64; 3] = [5.8e-6, 13.5e-6, 33.1e-6];
const MOLECULES_HEIGHT: f64 = 7_994.0;
const HAZE_HEIGHT: f64 = 1_200.0;
/// How strongly haze scatters forwards: the mean cosine of its phase function.
const HAZE_FORWARD: f64 = 0.76;
/// Haze takes away a little more light than it scatters.
const HAZE_ABSORBS: f64 = 1.1;
/// The sunlight above the air, in the units of the picture: a white sheet
/// that faces the sun would then be about as bright as 1.
const SUNLIGHT: f64 = 4.0;
/// The sun is drawn 0.8° across its radius, about three times its real size,
/// so that it covers several pixels of the sky image. Its light is the same.
const SUN_RADIUS: f32 = 0.014;

const ELEVATIONS: usize = 64;
const AZIMUTHS: usize = 64;

/// The air on one day, with the sun in one place.
pub struct Air {
    /// The direction towards the sun.
    pub sun: Vec3,
    /// The sun's light after its way down through the air.
    pub sunlight: Vec3,
    /// What a metre of air near the water takes from light that crosses it.
    fading: Vec3,
    /// The sky's light by elevation and by the angle around from the sun.
    sky: Vec<Vec3>,
}

impl Air {
    /// The air with the sun `elevation` degrees up and `azimuth` degrees to
    /// the right of +X, on a day when one can see `visibility` kilometres.
    pub fn new(elevation: f32, azimuth: f32, visibility: f32) -> Self {
        let (elevation, azimuth) = (elevation.to_radians(), azimuth.to_radians());
        let sun = [
            elevation.cos() * azimuth.cos(),
            elevation.sin(),
            elevation.cos() * azimuth.sin(),
        ];
        // Koschmieder: one can see as far as the air leaves 2% of the
        // contrast, at 3.912 over what it takes per metre.
        let total = 3.912 / (f64::from(visibility.max(1.0)) * 1.0e3);
        let haze = ((total - MOLECULES[1]) / HAZE_ABSORBS).max(0.0);
        let towards_sun = sun.map(f64::from);
        let eye = [0.0, GROUND + 6.0, 0.0];

        let sunlight = match depth_to_top(eye, towards_sun) {
            Some(depth) => fade(depth, haze).map(|kept| (SUNLIGHT * kept) as f32),
            None => [0.0; 3],
        };
        let again = scattered_again(towards_sun, haze);
        let mut sky = Vec::with_capacity(ELEVATIONS * AZIMUTHS);
        for row in 0..ELEVATIONS {
            let up = elevation_of(row);
            for column in 0..AZIMUTHS {
                let around = f64::from(azimuth) + PI as f64 * column as f64 / (AZIMUTHS - 1) as f64;
                let direction = [up.cos() * around.cos(), up.sin(), up.cos() * around.sin()];
                sky.push(scattered(eye, direction, towards_sun, haze, &again));
            }
        }
        Self {
            sun,
            sunlight,
            fading: [0, 1, 2].map(|channel| (MOLECULES[channel] + HAZE_ABSORBS * haze) as f32),
            sky,
        }
    }

    /// The light of the sky from a direction at or above the horizon, without
    /// the sun itself.
    pub fn sky(&self, direction: Vec3) -> Vec3 {
        let up = direction[1].clamp(0.0, 1.0).asin();
        // Rows lie closer together near the horizon, where the sky changes fastest.
        let row = (up / (PI / 2.0)).sqrt() * (ELEVATIONS - 1) as f32;
        let flat = (direction[0] * self.sun[0] + direction[2] * self.sun[2])
            / ((direction[0].hypot(direction[2]) * self.sun[0].hypot(self.sun[2])).max(1.0e-6));
        let column = flat.clamp(-1.0, 1.0).acos() / PI * (AZIMUTHS - 1) as f32;
        let (row0, column0) = (
            (row as usize).min(ELEVATIONS - 2),
            (column as usize).min(AZIMUTHS - 2),
        );
        let (tr, tc) = (row - row0 as f32, column - column0 as f32);
        let read = |row: usize, column: usize| self.sky[row * AZIMUTHS + column];
        [0, 1, 2].map(|channel| {
            let near =
                read(row0, column0)[channel] * (1.0 - tc) + read(row0, column0 + 1)[channel] * tc;
            let far = read(row0 + 1, column0)[channel] * (1.0 - tc)
                + read(row0 + 1, column0 + 1)[channel] * tc;
            near * (1.0 - tr) + far * tr
        })
    }

    /// The light from a direction as the sky image holds it: the sky, the
    /// sun, and below the horizon a dim stand-in for water too far to draw.
    /// `pixel` is the size of a pixel of the image in radians.
    pub fn light(&self, direction: Vec3, pixel: f32) -> Vec3 {
        if direction[1] < 0.0 {
            let level = [direction[0], 0.0, direction[2]];
            return self.sky(level).map(|value| value * 0.3);
        }
        let towards =
            (direction[0] * self.sun[0] + direction[1] * self.sun[1] + direction[2] * self.sun[2])
                .clamp(-1.0, 1.0);
        // The rim fades over a pixel so the disc is round.
        let rim = ((SUN_RADIUS - towards.acos()) / pixel + 0.5).clamp(0.0, 1.0);
        let disc = rim / (PI * SUN_RADIUS * SUN_RADIUS);
        let sky = self.sky(direction);
        [0, 1, 2].map(|channel| sky[channel] + self.sunlight[channel] * disc)
    }

    /// What is left of `colour` after `distance` metres of air near the
    /// water, looking along `direction`, with the light the air itself adds.
    ///
    /// Along a level path the air adds light until it is as bright as the sky
    /// at the horizon, and takes away what lies behind at the same rate.
    pub fn through(&self, colour: Vec3, distance: f32, direction: Vec3) -> Vec3 {
        let horizon = self.sky([direction[0], 0.0, direction[2]]);
        [0, 1, 2].map(|channel| {
            let kept = (-self.fading[channel] * distance).exp();
            colour[channel] * kept + horizon[channel] * (1.0 - kept)
        })
    }
}

/// The elevation of a row of the sky table in radians.
fn elevation_of(row: usize) -> f64 {
    let part = row as f64 / (ELEVATIONS - 1) as f64;
    core::f64::consts::FRAC_PI_2 * part * part
}

type Point = [f64; 3];

fn along(from: Point, direction: Point, distance: f64) -> Point {
    [0, 1, 2].map(|axis| from[axis] + direction[axis] * distance)
}

fn height(point: Point) -> f64 {
    (point[0] * point[0] + point[1] * point[1] + point[2] * point[2]).sqrt() - GROUND
}

/// How far a ray travels to a sphere around the Earth's centre, if it meets
/// it ahead.
fn reach(from: Point, direction: Point, radius: f64) -> Option<f64> {
    let b = from[0] * direction[0] + from[1] * direction[1] + from[2] * direction[2];
    let c = from[0] * from[0] + from[1] * from[1] + from[2] * from[2] - radius * radius;
    let inside = b * b - c;
    if inside < 0.0 {
        return None;
    }
    let far = -b + inside.sqrt();
    (far > 0.0).then_some(far)
}

/// Whether a ray runs into the ground.
fn grounded(from: Point, direction: Point) -> bool {
    let b = from[0] * direction[0] + from[1] * direction[1] + from[2] * direction[2];
    let c = from[0] * from[0] + from[1] * from[1] + from[2] * from[2] - GROUND * GROUND;
    b < 0.0 && b * b - c > 0.0
}

/// How much air of each kind lies along a ray up to the top: the density of
/// the molecules and of the haze, summed over the way. `None` if the ground
/// is in the way.
fn depth_to_top(from: Point, direction: Point) -> Option<[f64; 2]> {
    const STEPS: usize = 16;
    if grounded(from, direction) {
        return None;
    }
    let length = reach(from, direction, TOP)?;
    let mut depth = [0.0; 2];
    for index in 0..STEPS {
        // The haze lies in the first kilometres of the way up, so the steps
        // start short.
        let start = stop(index, STEPS) * length;
        let step = stop(index + 1, STEPS) * length - start;
        let thick = thickness(height(along(from, direction, start + step / 2.0)).max(0.0));
        depth[0] += thick[0] * step;
        depth[1] += thick[1] * step;
    }
    Some(depth)
}

/// The share of light of each colour that crosses this much air.
fn fade(depth: [f64; 2], haze: f64) -> [f64; 3] {
    [0, 1, 2]
        .map(|channel| (-(MOLECULES[channel] * depth[0] + HAZE_ABSORBS * haze * depth[1])).exp())
}

/// How many heights the light that was scattered before is kept at.
const LEVELS: usize = 24;

/// Where a height falls among the levels: they lie closer together low down.
fn level_of(above: f64) -> f64 {
    (above.clamp(0.0, TOP - GROUND) / (TOP - GROUND)).sqrt() * (LEVELS - 1) as f64
}

/// Where a step along a ray begins, as a share of the ray's length: the steps
/// grow with the square of their number, so they are short where a low ray
/// crosses the thickest air.
fn stop(index: usize, steps: usize) -> f64 {
    let part = index as f64 / steps as f64;
    part * part
}

/// The length of a step as light from all along it counts: each part of the
/// step is faded by the air of the step that lies before it.
fn within(taken: f64, step: f64) -> f64 {
    if taken * step < 1.0e-6 {
        step
    } else {
        (1.0 - (-taken * step).exp()) / taken
    }
}

/// How thick the molecules and the haze are at a height, against sea level.
fn thickness(above: f64) -> [f64; 2] {
    [
        (-above / MOLECULES_HEIGHT).exp(),
        (-above / HAZE_HEIGHT).exp(),
    ]
}

/// How far a ray that runs into the ground travels before it does.
fn to_ground(from: Point, direction: Point) -> f64 {
    let b = from[0] * direction[0] + from[1] * direction[1] + from[2] * direction[2];
    let c = from[0] * from[0] + from[1] * from[1] + from[2] * from[2] - GROUND * GROUND;
    (-b - (b * b - c).max(0.0).sqrt()).max(0.0)
}

/// At each level, the light that reaches a point after it was scattered at
/// least once, for sunlight of 1 above the air, per unit of solid angle and
/// spread evenly over all directions.
fn scattered_again(towards_sun: Point, haze: f64) -> Vec<[f64; 3]> {
    const TURNS: usize = 8;
    const STEPS: usize = 16;
    let pi = core::f64::consts::PI;
    (0..LEVELS)
        .map(|level| {
            let part = level as f64 / (LEVELS - 1) as f64;
            let from = [0.0, GROUND + part * part * (TOP - GROUND), 0.0];
            let mut once = [0.0; 3];
            let mut share = [0.0; 3];
            for tilt in 0..TURNS {
                let up = 1.0 - 2.0 * (tilt as f64 + 0.5) / TURNS as f64;
                let level_part = (1.0 - up * up).sqrt();
                for turn in 0..TURNS {
                    let around = 2.0 * pi * (turn as f64 + 0.5) / TURNS as f64;
                    let direction = [level_part * around.cos(), up, level_part * around.sin()];
                    let length = if grounded(from, direction) {
                        to_ground(from, direction)
                    } else {
                        reach(from, direction, TOP).unwrap_or(0.0)
                    };
                    let mut behind = [0.0; 2];
                    for index in 0..STEPS {
                        let start = stop(index, STEPS) * length;
                        let step = stop(index + 1, STEPS) * length - start;
                        let point = along(from, direction, start + step / 2.0);
                        let thick = thickness(height(point).max(0.0));
                        let kept = fade(behind, haze);
                        let lit = depth_to_top(point, towards_sun).map(|depth| fade(depth, haze));
                        for channel in 0..3 {
                            let turned = MOLECULES[channel] * thick[0] + haze * thick[1];
                            let taken =
                                MOLECULES[channel] * thick[0] + HAZE_ABSORBS * haze * thick[1];
                            let part = kept[channel] * turned * within(taken, step);
                            share[channel] += part;
                            if let Some(lit) = lit {
                                once[channel] += part * lit[channel] / (4.0 * pi);
                            }
                        }
                        behind = [behind[0] + thick[0] * step, behind[1] + thick[1] * step];
                    }
                }
            }
            let directions = (TURNS * TURNS) as f64;
            [0, 1, 2].map(|channel| {
                let once = once[channel] / directions;
                let share = (share[channel] / directions).min(0.95);
                // Each further scattering keeps the same share of the light.
                once / (1.0 - share)
            })
        })
        .collect()
}

/// The sunlight that the air along a ray scatters towards its start.
fn scattered(
    eye: Point,
    direction: Point,
    towards_sun: Point,
    haze: f64,
    again: &[[f64; 3]],
) -> Vec3 {
    const STEPS: usize = 40;
    let Some(length) = reach(eye, direction, TOP) else {
        return [0.0; 3];
    };
    let cosine = direction[0] * towards_sun[0]
        + direction[1] * towards_sun[1]
        + direction[2] * towards_sun[2];
    let pi = core::f64::consts::PI;
    let by_molecules = 3.0 / (16.0 * pi) * (1.0 + cosine * cosine);
    let g = HAZE_FORWARD;
    let by_haze = 3.0 / (8.0 * pi) * ((1.0 - g * g) * (1.0 + cosine * cosine))
        / ((2.0 + g * g) * (1.0 + g * g - 2.0 * g * cosine).powf(1.5));
    let mut behind = [0.0; 2];
    let mut sum = [0.0; 3];
    for index in 0..STEPS {
        let start = stop(index, STEPS) * length;
        let step = stop(index + 1, STEPS) * length - start;
        let point = along(eye, direction, start + step / 2.0);
        let above = height(point).max(0.0);
        let thick = thickness(above);
        let kept = fade(behind, haze);
        let lit = depth_to_top(point, towards_sun).map(|depth| fade(depth, haze));
        let level = level_of(above);
        let below = (level as usize).min(LEVELS - 2);
        let between = level - below as f64;
        for channel in 0..3 {
            let before =
                again[below][channel] * (1.0 - between) + again[below + 1][channel] * between;
            let turned = MOLECULES[channel] * thick[0] + haze * thick[1];
            let direct = lit.map_or(0.0, |lit| {
                lit[channel]
                    * (MOLECULES[channel] * by_molecules * thick[0] + haze * by_haze * thick[1])
            });
            let taken = MOLECULES[channel] * thick[0] + HAZE_ABSORBS * haze * thick[1];
            sum[channel] += kept[channel] * (direct + turned * before) * within(taken, step);
        }
        behind = [behind[0] + thick[0] * step, behind[1] + thick[1] * step];
    }
    sum.map(|value| (SUNLIGHT * value) as f32)
}
