//! The sea surface: a spectrum of deep-water waves, summed by Fourier
//! transforms at each moment.
//!
//! The method is Tessendorf's ("Simulating Ocean Water", 2001). What sets the
//! sea state is measured, not tuned by hand:
//!
//! - how much energy each wave frequency carries follows the Pierson–Moskowitz
//!   spectrum of a fully developed sea (1964), which depends on the wind speed
//!   alone;
//! - how that energy spreads around the wind's direction follows the fit of
//!   Mitsuyasu and others to buoy measurements (1975): narrow at the dominant
//!   waves, wide for shorter ones;
//! - each wave travels at the speed deep water gives its length, ω² = g·k,
//!   with the small correction surface tension makes for short waves.
//!
//! The waves are kept in bands, one for each doubling of the wave number,
//! from waves hundreds of metres long down to ripples of a hand's width. A
//! place far from the camera asks only for the bands its mesh can hold.
//!
//! What is not from measurement is said where it happens.

use core::f32::consts::{PI, TAU};

/// Standard gravity in m/s².
pub const GRAVITY: f32 = 9.81;
/// The wave number at which surface tension pulls as hard as gravity, in
/// rad/m: √(ρg/σ) for water.
const CAPILLARY: f32 = 364.0;
/// The lowest wave number of the first band, in rad/m.
const LOWEST: f32 = 0.02;
/// How many bands there are. The last ends at waves 7.7 cm long.
pub const BANDS: usize = 12;
/// How many of its longest waves fit along the patch of a band.
const WAVES_ALONG: f32 = 8.0;

type Complex = [f32; 2];

fn multiply(a: Complex, b: Complex) -> Complex {
    [a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0]]
}

/// The waves of one doubling of the wave number, on a square patch that
/// repeats in both directions.
pub struct Band {
    /// The shortest wave of the band in metres.
    pub shortest: f32,
    /// The mean square slope of the band's waves, along and across the wind
    /// together.
    pub slope: f32,
    low: f32,
    length: f32,
    size: usize,
    /// The wave amplitudes at time zero.
    start: Vec<Complex>,
    /// At each point, the height and how far the surface moves sideways along
    /// X and Z.
    surface: Vec<[f32; 3]>,
}

impl Band {
    fn wave_number(&self, index: usize) -> f32 {
        let signed = if index < self.size / 2 {
            index as f32
        } else {
            index as f32 - self.size as f32
        };
        TAU * signed / self.length
    }

    /// Whether a wave number belongs to this band and to no other.
    fn holds(&self, k: f32) -> bool {
        k >= self.low && k < 2.0 * self.low
    }

    fn draw(&mut self, wind: f32, seed: u32) {
        let step = TAU / self.length;
        let mut random = Random(seed);
        self.slope = 0.0;
        self.start = (0..self.size * self.size)
            .map(|at| {
                let kx = self.wave_number(at % self.size);
                let kz = self.wave_number(at / self.size);
                // Every mode gets its random numbers, so the same waves keep
                // their place when the wind changes.
                let [a, b] = random.gaussian_pair();
                let k = (kx * kx + kz * kz).sqrt();
                if !self.holds(k) {
                    return [0.0; 2];
                }
                let variance = spectrum(kx, kz, wind) * step * step;
                self.slope += k * k * variance;
                // Each wave appears twice in the sum, at k and at -k.
                let amplitude = (variance / 2.0).sqrt() * core::f32::consts::FRAC_1_SQRT_2;
                [a * amplitude, b * amplitude]
            })
            .collect();
    }

    fn advance(&mut self, seconds: f32, choppiness: f32) {
        if self.slope == 0.0 {
            return;
        }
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
                if !self.holds(k) {
                    continue;
                }
                // Deep water: the frequency of a wave follows from its length.
                // The phase k·x - ωt moves the wave along +k.
                let ratio = k / CAPILLARY;
                let phase = (GRAVITY * k * (1.0 + ratio * ratio)).sqrt() * seconds;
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
            self.surface[at] = [
                height[at][0],
                shift_x[at][0] * choppiness,
                shift_z[at][0] * choppiness,
            ];
        }
    }

    /// The height and the sideways shift at a place in metres, between the
    /// points of the grid.
    fn at(&self, x: f32, z: f32) -> [f32; 3] {
        let scale = self.size as f32 / self.length;
        let (fx, fz) = (x * scale, z * scale);
        let (x0, z0) = (fx.floor(), fz.floor());
        let (tx, tz) = (fx - x0, fz - z0);
        let mask = self.size as i64 - 1;
        let (column, row) = (x0 as i64, z0 as i64);
        let read = |column: i64, row: i64| {
            self.surface[(row & mask) as usize * self.size + (column & mask) as usize]
        };
        let (a, b) = (read(column, row), read(column + 1, row));
        let (c, d) = (read(column, row + 1), read(column + 1, row + 1));
        [0, 1, 2].map(|part| {
            let near = a[part] + (b[part] - a[part]) * tx;
            let far = c[part] + (d[part] - c[part]) * tx;
            near + (far - near) * tz
        })
    }

    /// The variance of the band's height as it is now, in m².
    fn variance(&self) -> f32 {
        let count = self.surface.len() as f32;
        self.surface
            .iter()
            .map(|point| point[0] * point[0])
            .sum::<f32>()
            / count
    }
}

/// A sea under a steady wind that blows towards +X.
pub struct Sea {
    /// Wind speed in m/s, 19.5 m above the water.
    pub wind: f32,
    /// How far crests are pulled together. 1 is what the wave theory gives;
    /// less keeps steep waves from folding over themselves.
    pub choppiness: f32,
    /// The waves, from the longest band to the shortest.
    pub bands: Vec<Band>,
}

impl Sea {
    /// A sea with `size` points along the patch of each band. A power of two,
    /// at least 64.
    pub fn new(size: usize, wind: f32) -> Self {
        assert!(
            size.is_power_of_two() && size >= 64,
            "the size must be a power of two, at least 64"
        );
        let bands = (0..BANDS)
            .map(|band| {
                let low = LOWEST * (1u32 << band) as f32;
                Band {
                    shortest: TAU / (2.0 * low),
                    slope: 0.0,
                    low,
                    length: WAVES_ALONG * TAU / low,
                    size,
                    start: Vec::new(),
                    surface: vec![[0.0; 3]; size * size],
                }
            })
            .collect();
        let mut sea = Self {
            wind: 0.0,
            choppiness: 0.7,
            bands,
        };
        sea.set_wind(wind);
        sea
    }

    /// Draws the waves of a sea that this wind has fully raised.
    pub fn set_wind(&mut self, wind: f32) {
        self.wind = wind;
        for (index, band) in self.bands.iter_mut().enumerate() {
            band.draw(
                wind,
                0x9e37_79b9 ^ (index as u32 + 1).wrapping_mul(0x85eb_ca6b),
            );
        }
    }

    /// Moves the surface to `seconds` after the start.
    pub fn advance(&mut self, seconds: f32) {
        for band in &mut self.bands {
            band.advance(seconds, self.choppiness);
        }
    }

    /// The height and the sideways shift at a place in metres. `shares` says
    /// how much of each band counts, from 0 to 1.
    pub fn at(&self, x: f32, z: f32, shares: &[f32; BANDS]) -> [f32; 3] {
        let mut sum = [0.0; 3];
        for (band, &share) in self.bands.iter().zip(shares) {
            if share > 0.0 && band.slope > 0.0 {
                let part = band.at(x, z);
                for (total, value) in sum.iter_mut().zip(part) {
                    *total += share * value;
                }
            }
        }
        sum
    }

    /// The significant wave height of the surface as it is now: four times
    /// the standard deviation of the height.
    pub fn significant_height(&self) -> f32 {
        4.0 * self.bands.iter().map(Band::variance).sum::<f32>().sqrt()
    }

    /// The significant wave height the Pierson–Moskowitz spectrum gives a
    /// fully developed sea in this wind: 0.21·U²/g.
    pub fn expected_height(&self) -> f32 {
        4.0 * (ALPHA / (4.0 * BETA)).sqrt() * self.wind * self.wind / GRAVITY
    }

    /// The mean square slope of the whole sea, along and across the wind
    /// together, as Cox and Munk measured it from sun glitter (1954):
    /// 0.003 + 0.00512·U. Their wind was 12.5 m above the water, which is
    /// taken here as the same wind.
    pub fn measured_slope(&self) -> f32 {
        0.003 + 0.00512 * self.wind
    }

    /// The GGX alpha that stands for the waves a mesh does not show, where
    /// the mesh shows `shares` of the bands.
    ///
    /// Slopes with a mean square of σ² in all make a Beckmann surface of
    /// alpha σ, and the same number is used for GGX. What the mesh shows is
    /// taken off the measured slope; the rest is roughness.
    pub fn hidden_alpha(&self, shares: &[f32; BANDS]) -> f32 {
        let shown: f32 = self
            .bands
            .iter()
            .zip(shares)
            .map(|(band, share)| share * share * band.slope)
            .sum();
        (self.measured_slope() - shown).max(0.0).sqrt()
    }
}

const ALPHA: f32 = 8.1e-3;
const BETA: f32 = 0.74;
/// How narrowly the dominant waves of a fully developed sea follow the wind,
/// as the exponent of Mitsuyasu's spread: 11.5·(ω·U/g)^-2.5 at the peak.
const NARROWEST: f32 = 15.97;

/// The height variance per unit of wave-number area, in m⁴, for a wind that
/// blows towards +X.
fn spectrum(kx: f32, kz: f32, wind: f32) -> f32 {
    let k = (kx * kx + kz * kz).sqrt();
    if k == 0.0 || wind <= 0.0 {
        return 0.0;
    }
    let omega = (GRAVITY * k).sqrt();
    // Pierson–Moskowitz: the energy at each frequency of a fully developed sea.
    let slow = GRAVITY / wind;
    let energy = ALPHA * GRAVITY * GRAVITY / omega.powi(5) * (-BETA * (slow / omega).powi(4)).exp();
    // From frequency to wave number.
    let per_wave_number = energy * GRAVITY / (2.0 * omega) / k;
    // Mitsuyasu: cos^2s(θ/2) around the wind, narrowest at the peak. Far above
    // the peak the fit has no measurements behind it and would spread the
    // waves evenly in all directions; the exponent stops at 1 there, which
    // still sends no wave straight against the wind.
    let relative = omega / (0.877 * slow);
    let exponent = if relative >= 1.0 {
        (NARROWEST * relative.powf(-2.5)).max(1.0)
    } else {
        NARROWEST * relative.powi(5)
    };
    let angle = kz.atan2(kx);
    let all = 2.0 * PI.sqrt() * (ln_gamma(exponent + 0.5) - ln_gamma(exponent + 1.0)).exp();
    per_wave_number * (angle / 2.0).cos().abs().powf(2.0 * exponent) / all
}

/// The logarithm of the gamma function, by Lanczos's approximation.
fn ln_gamma(x: f32) -> f32 {
    const WEIGHTS: [f64; 8] = [
        676.520_368_121_885_1,
        -1_259.139_216_722_402_8,
        771.323_428_777_653_1,
        -176.615_029_162_140_6,
        12.507_343_278_686_905,
        -0.138_571_095_265_720_12,
        9.984_369_578_019_572e-6,
        1.505_632_735_149_311_6e-7,
    ];
    let x = f64::from(x) - 1.0;
    let mut sum = 0.999_999_999_999_809_9;
    for (index, weight) in WEIGHTS.iter().enumerate() {
        sum += weight / (x + index as f64 + 1.0);
    }
    let t = x + 7.5;
    (0.5 * (2.0 * core::f64::consts::PI).ln() + (x + 0.5) * t.ln() - t + sum.ln()) as f32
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
