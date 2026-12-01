//! The sea surface: a spectrum of deep-water waves, summed by a Fourier
//! transform at each moment.
//!
//! The method is Tessendorf's ("Simulating Ocean Water", 2001). What sets the
//! sea state is measured, not tuned by hand:
//!
//! - how much energy each wave frequency carries follows the Pierson–Moskowitz
//!   spectrum of a fully developed sea (1964), which depends on the wind speed
//!   alone;
//! - each wave travels at the speed deep water gives its length, ω² = g·k.
//!
//! What is not from measurement is said where it happens: how the energy
//! spreads around the wind's direction, how far crests are sharpened, and the
//! roughness of the water between the points of the grid.

use core::f32::consts::{PI, TAU};

/// Standard gravity in m/s².
pub const GRAVITY: f32 = 9.81;

type Complex = [f32; 2];

fn multiply(a: Complex, b: Complex) -> Complex {
    [a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0]]
}

/// A square patch of sea that repeats in both directions.
pub struct Sea {
    /// Points along one side. A power of two.
    pub size: usize,
    /// The side of the patch in metres.
    pub length: f32,
    /// Wind speed in m/s, 19.5 m above the water.
    pub wind: f32,
    /// How far crests are pulled together. 1 is what the wave theory gives;
    /// less keeps steep waves from folding over themselves.
    pub choppiness: f32,
    /// The wave amplitudes at time zero.
    start: Vec<Complex>,
    /// Height above the mean level at each point, row by row along +Z.
    pub heights: Vec<f32>,
    /// How far each point of the surface is moved sideways, as (x, z).
    pub shifts: Vec<[f32; 2]>,
}

impl Sea {
    /// A sea under a steady wind that blows towards +X.
    pub fn new(size: usize, length: f32, wind: f32) -> Self {
        assert!(
            size.is_power_of_two() && size >= 8,
            "the size must be a power of two"
        );
        let mut sea = Self {
            size,
            length,
            wind: 0.0,
            choppiness: 0.7,
            start: Vec::new(),
            heights: vec![0.0; size * size],
            shifts: vec![[0.0; 2]; size * size],
        };
        sea.set_wind(wind);
        sea
    }

    /// The wave number along one axis for an index of the transform.
    fn wave_number(&self, index: usize) -> f32 {
        let signed = if index < self.size / 2 {
            index as f32
        } else {
            index as f32 - self.size as f32
        };
        TAU * signed / self.length
    }

    /// Draws the waves of a sea that this wind has fully raised.
    pub fn set_wind(&mut self, wind: f32) {
        self.wind = wind;
        let step = TAU / self.length;
        let mut random = Random(0x9e37_79b9);
        self.start = (0..self.size * self.size)
            .map(|at| {
                let kx = self.wave_number(at % self.size);
                let kz = self.wave_number(at / self.size);
                // Every mode gets its random numbers, so the same waves keep
                // their place when the wind changes.
                let [a, b] = random.gaussian_pair();
                let variance = spectrum(kx, kz, wind) * step * step;
                // Each wave appears twice in the sum, at k and at -k.
                let amplitude = (variance / 2.0).sqrt() * core::f32::consts::FRAC_1_SQRT_2;
                [a * amplitude, b * amplitude]
            })
            .collect();
    }

    /// Moves the surface to `seconds` after the start.
    pub fn advance(&mut self, seconds: f32) {
        let size = self.size;
        let mut height = vec![[0.0; 2]; size * size];
        let mut shift_x = vec![[0.0; 2]; size * size];
        let mut shift_z = vec![[0.0; 2]; size * size];
        for row in 0..size {
            for column in 0..size {
                let at = row * size + column;
                let opposite = (size - row) % size * size + (size - column) % size;
                let (kx, kz) = (self.wave_number(column), self.wave_number(row));
                let k = (kx * kx + kz * kz).sqrt();
                if k == 0.0 {
                    continue;
                }
                // Deep water: the frequency of a wave follows from its length.
                // The phase k·x - ωt moves the wave along +k, with the wind.
                let phase = (GRAVITY * k).sqrt() * seconds;
                let turn = [phase.cos(), -phase.sin()];
                let forward = multiply(self.start[at], turn);
                let other = self.start[opposite];
                let backward = multiply([other[0], -other[1]], [turn[0], -turn[1]]);
                let wave = [forward[0] + backward[0], forward[1] + backward[1]];
                height[at] = wave;
                // Water moves in circles, so the surface also moves sideways,
                // towards the crests: i·k/|k| times the height's amplitude.
                let sideways = [-wave[1], wave[0]];
                shift_x[at] = [sideways[0] * kx / k, sideways[1] * kx / k];
                shift_z[at] = [sideways[0] * kz / k, sideways[1] * kz / k];
            }
        }
        transform(&mut height, size);
        transform(&mut shift_x, size);
        transform(&mut shift_z, size);
        for at in 0..size * size {
            self.heights[at] = height[at][0];
            self.shifts[at] = [
                shift_x[at][0] * self.choppiness,
                shift_z[at][0] * self.choppiness,
            ];
        }
    }

    /// The significant wave height of the surface as it is now: four times
    /// the standard deviation of the height.
    pub fn significant_height(&self) -> f32 {
        let count = self.heights.len() as f32;
        let mean = self.heights.iter().sum::<f32>() / count;
        let variance = self.heights.iter().map(|h| (h - mean).powi(2)).sum::<f32>() / count;
        4.0 * variance.sqrt()
    }

    /// The significant wave height the Pierson–Moskowitz spectrum gives a
    /// fully developed sea in this wind: 0.21·U²/g.
    pub fn expected_height(&self) -> f32 {
        4.0 * (ALPHA / (4.0 * BETA)).sqrt() * self.wind * self.wind / GRAVITY
    }

    /// The mean square slope of the waves the grid is too coarse to hold,
    /// along and across the wind together. Cox and Munk measured the whole
    /// from sun glitter (1954) as 0.003 + 0.00512·U, for a wind 12.5 m above
    /// the water, which is taken here as the same wind; what the grid already
    /// shows is taken off.
    pub fn hidden_slope(&self) -> f32 {
        let step = TAU / self.length;
        let mut shown = 0.0;
        for row in 0..self.size {
            for column in 0..self.size {
                let (kx, kz) = (self.wave_number(column), self.wave_number(row));
                shown += (kx * kx + kz * kz) * spectrum(kx, kz, self.wind) * step * step;
            }
        }
        let measured = 0.003 + 0.00512 * self.wind;
        (measured - shown).max(0.0)
    }

    /// The roughness of the water's surface as OpenPBR takes it.
    ///
    /// Slopes with a mean square of σ² in all make a Beckmann surface of
    /// alpha σ, and the same number is used for GGX. The hidden waves put it
    /// between 0.12 and 0.25 for winds of 3 to 14 m/s. One roughness for the
    /// whole sea cannot
    /// show that: far away those waves do blur the sun's path, but close to
    /// the camera they are separate small mirrors, not a satin sheen. So this
    /// is a choice, not a measurement: the alpha stops at [`MOST_ALPHA`], and
    /// the sun's path is narrower than a real one.
    pub fn hidden_roughness(&self) -> f32 {
        let alpha = self.hidden_slope().sqrt().clamp(0.02, MOST_ALPHA);
        // OpenPBR squares the roughness to get alpha.
        alpha.sqrt()
    }

    /// The height at a place in metres, between the points of the grid.
    pub fn height_at(&self, x: f32, z: f32) -> f32 {
        let cell = self.length / self.size as f32;
        let (fx, fz) = (x / cell, z / cell);
        let (x0, z0) = (fx.floor(), fz.floor());
        let (tx, tz) = (fx - x0, fz - z0);
        let wrap = |value: f32| (value as i64).rem_euclid(self.size as i64) as usize;
        let read = |column: f32, row: f32| self.heights[wrap(row) * self.size + wrap(column)];
        let near = read(x0, z0) * (1.0 - tx) + read(x0 + 1.0, z0) * tx;
        let far = read(x0, z0 + 1.0) * (1.0 - tx) + read(x0 + 1.0, z0 + 1.0) * tx;
        near * (1.0 - tz) + far * tz
    }
}

const ALPHA: f32 = 8.1e-3;
const BETA: f32 = 0.74;
/// The roughest the water's surface is drawn, as a GGX alpha.
pub const MOST_ALPHA: f32 = 0.06;

/// The height variance per unit of wave-number area, in m⁴, for a wind that
/// blows towards +X.
fn spectrum(kx: f32, kz: f32, wind: f32) -> f32 {
    let k = (kx * kx + kz * kz).sqrt();
    if k == 0.0 || wind <= 0.0 || kx <= 0.0 {
        // Waves do not run against the wind that raises them.
        return 0.0;
    }
    let omega = (GRAVITY * k).sqrt();
    // Pierson–Moskowitz: the energy at each frequency of a fully developed sea.
    let peak = GRAVITY / wind;
    let energy = ALPHA * GRAVITY * GRAVITY / omega.powi(5) * (-BETA * (peak / omega).powi(4)).exp();
    // From frequency to wave number. The spectrum does not say where the
    // waves head; cos² around the wind is the usual simple choice.
    let per_wave_number = energy * GRAVITY / (2.0 * omega) / k;
    let along = kx / k;
    per_wave_number * (2.0 / PI) * along * along
}

/// The inverse discrete Fourier transform of a square grid, in place and
/// without the division by the number of points.
fn transform(grid: &mut [Complex], size: usize) {
    let mut line = vec![[0.0; 2]; size];
    for row in 0..size {
        line.copy_from_slice(&grid[row * size..(row + 1) * size]);
        transform_line(&mut line);
        grid[row * size..(row + 1) * size].copy_from_slice(&line);
    }
    for column in 0..size {
        for row in 0..size {
            line[row] = grid[row * size + column];
        }
        transform_line(&mut line);
        for row in 0..size {
            grid[row * size + column] = line[row];
        }
    }
}

fn transform_line(line: &mut [Complex]) {
    let size = line.len();
    let bits = size.trailing_zeros();
    for index in 0..size {
        let reversed = index.reverse_bits() >> (usize::BITS - bits);
        if reversed > index {
            line.swap(index, reversed);
        }
    }
    let mut span = 2;
    while span <= size {
        let angle = TAU / span as f32;
        let step = [angle.cos(), angle.sin()];
        for start in (0..size).step_by(span) {
            let mut turn = [1.0, 0.0];
            for offset in 0..span / 2 {
                let even = line[start + offset];
                let odd = multiply(line[start + offset + span / 2], turn);
                line[start + offset] = [even[0] + odd[0], even[1] + odd[1]];
                line[start + offset + span / 2] = [even[0] - odd[0], even[1] - odd[1]];
                turn = multiply(turn, step);
            }
        }
        span *= 2;
    }
}

/// A small generator of random numbers, so every run draws the same sea.
struct Random(u32);

impl Random {
    fn unit(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 17;
        self.0 ^= self.0 << 5;
        (self.0 >> 8) as f32 / (1u32 << 24) as f32
    }

    /// Two independent numbers from the normal distribution.
    fn gaussian_pair(&mut self) -> [f32; 2] {
        let radius = (-2.0 * self.unit().max(1.0e-7).ln()).sqrt();
        let angle = TAU * self.unit();
        [radius * angle.cos(), radius * angle.sin()]
    }
}
