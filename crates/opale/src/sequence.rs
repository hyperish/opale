//! The scrambled Sobol sequence of `sequence.wgsl` on the CPU, bit for bit.
//! [`Engine::probe`](crate::Engine::probe) compares it with what the adapter
//! draws, and the tests below check the properties the sequence is for.
//!
//! The direction numbers are not written out here: they are made from Joe and
//! Kuo's parameters by their recurrence, and the tests check the constants in
//! the shader against them. The notices are in `THIRD_PARTY_NOTICES.md`.

/// `hash` of `sequence.wgsl`.
const fn hash(value: u32) -> u32 {
    let state = value.wrapping_mul(747_796_405).wrapping_add(2_891_336_453);
    let word = ((state >> ((state >> 28) + 4)) ^ state).wrapping_mul(277_803_737);
    (word >> 22) ^ word
}

/// `seed` of `sequence.wgsl`.
const fn seed(pixel: u32, sample: u32, base: u32) -> u32 {
    hash(pixel.wrapping_add(hash(sample.wrapping_add(hash(base)))))
}

/// `owen_scramble` of `sequence.wgsl`: a nested uniform scramble in base 2
/// (Burley 2020) with Vegdahl's hash (2021).
const fn owen_scramble(value: u32, seed: u32) -> u32 {
    let mut x = value.reverse_bits();
    x ^= x.wrapping_mul(0x3d20_adea);
    x = x.wrapping_add(seed);
    x = x.wrapping_mul((seed >> 16) | 1);
    x ^= x.wrapping_mul(0x0552_6c56);
    x ^= x.wrapping_mul(0x53a2_2864);
    x.reverse_bits()
}

/// Joe and Kuo's parameters for dimensions 1 to 3, the rows d = 2, 3 and 4 of
/// `new-joe-kuo-6.21201`: the degree `s` of the primitive polynomial, its
/// inner coefficients `a` and the initial direction numbers `m`.
const PARAMETERS: [(u32, u32, &[u32]); 3] = [(1, 0, &[1]), (2, 1, &[1, 3]), (3, 1, &[1, 3, 1])];

/// The first `N` direction numbers of a dimension, as 32-bit fractions, by
/// Joe and Kuo's recurrence. The bits of `a` are the coefficients a₁ to aₛ₋₁
/// of the polynomial, a₁ the highest.
const fn directions<const N: usize>(s: u32, a: u32, m: &[u32]) -> [u32; N] {
    let s = s as usize;
    let mut v = [0u32; N];
    let mut i = 0;
    while i < N {
        v[i] = if i < s {
            m[i] << (31 - i)
        } else {
            let mut x = v[i - s] ^ (v[i - s] >> s);
            let mut k = 1;
            while k < s {
                if (a >> (s - 1 - k)) & 1 == 1 {
                    x ^= v[i - k];
                }
                k += 1;
            }
            x
        };
        i += 1;
    }
    v
}

/// The first 16 direction numbers of dimensions 1 to 3, all a sample number
/// below 2¹⁶ needs.
const DIRECTIONS: [[u32; 16]; 3] = [
    directions(PARAMETERS[0].0, PARAMETERS[0].1, PARAMETERS[0].2),
    directions(PARAMETERS[1].0, PARAMETERS[1].1, PARAMETERS[1].2),
    directions(PARAMETERS[2].0, PARAMETERS[2].1, PARAMETERS[2].2),
];

/// Dimension `dimension` (0 to 3) of the Sobol sequence at `index`.
fn sobol_dimension(index: u32, dimension: usize) -> u32 {
    if dimension == 0 {
        return index.reverse_bits();
    }
    (0..32)
        .filter(|bit| (index >> bit) & 1 == 1)
        .fold(0, |x, bit| x ^ DIRECTIONS[dimension - 1][bit])
}

/// The four dimensions of group `group`, before they become numbers in
/// [0, 1), at sample `sample` of the pixel with index `pixel`, as the
/// kernels draw them with [`Settings::seed`](crate::Settings::seed) `base`.
pub(crate) fn sobol(pixel: u32, sample: u32, base: u32, group: u32) -> [u32; 4] {
    let pixel = seed(pixel, sample >> 16, base);
    let seed = hash(pixel.wrapping_add(group));
    let index = owen_scramble(sample & 0xffff, seed) & 0xffff;
    let mut numbers = [0; 4];
    for (dimension, number) in (0u32..).zip(&mut numbers) {
        *number = owen_scramble(
            sobol_dimension(index, dimension as usize),
            hash(seed.wrapping_add(1 + dimension)),
        );
    }
    numbers
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    const SHADER: &str = include_str!("sequence.wgsl");

    /// The constant and the mask of each `select(0u, CONSTANT, (index & MASK)
    /// != 0u)` line of the shader function `name`, in order.
    fn shader_directions(name: &str) -> Vec<(u32, u32)> {
        let start = SHADER
            .find(&format!("fn {name}("))
            .unwrap_or_else(|| panic!("sequence.wgsl has fn {name}"));
        let body = &SHADER[start..];
        let body = &body[..body.find("\n}").expect("the function ends")];
        body.lines()
            .filter(|line| line.contains("select("))
            .map(|line| {
                let hex: Vec<u32> = line
                    .split("0x")
                    .skip(1)
                    .map(|part| {
                        let digits: String =
                            part.chars().take_while(char::is_ascii_hexdigit).collect();
                        u32::from_str_radix(&digits, 16).expect("a hexadecimal constant")
                    })
                    .collect();
                assert_eq!(hex.len(), 2, "one constant and one mask: {line}");
                (hex[0], hex[1])
            })
            .collect()
    }

    #[test]
    fn the_shader_has_the_direction_numbers_of_joe_and_kuo() {
        let pair = shader_directions("sobol_pair");
        let third = shader_directions("sobol_dimension_3");
        assert_eq!((pair.len(), third.len()), (16, 16));
        for bit in 0..16 {
            let [one, two, three] = DIRECTIONS.map(|numbers| numbers[bit]);
            // The packing in `sobol_pair` loses nothing.
            assert_eq!((one & 0xffff, two & 0xffff), (0, 0));
            assert_eq!(pair[bit], ((one & 0xffff_0000) | (two >> 16), 1 << bit));
            assert_eq!(third[bit], (three, 1 << bit));
        }
    }

    /// The recurrence against the points the Joe and Kuo web page prints for
    /// `./sobol 10 3 new-joe-kuo-6.21201`, which come in Gray code order.
    #[test]
    fn the_recurrence_gives_the_points_joe_and_kuo_print() {
        let printed: [[f64; 3]; 10] = [
            [0.0, 0.0, 0.0],
            [0.5, 0.5, 0.5],
            [0.75, 0.25, 0.25],
            [0.25, 0.75, 0.75],
            [0.375, 0.375, 0.625],
            [0.875, 0.875, 0.125],
            [0.625, 0.125, 0.875],
            [0.125, 0.625, 0.375],
            [0.1875, 0.3125, 0.9375],
            [0.6875, 0.8125, 0.4375],
        ];
        for (n, point) in (0u32..).zip(printed) {
            let gray = n ^ (n >> 1);
            for (dimension, coordinate) in point.into_iter().enumerate() {
                let fraction = f64::from(sobol_dimension(gray, dimension)) / 2f64.powi(32);
                assert_eq!(fraction, coordinate, "point {n}, dimension {dimension}");
            }
        }
    }

    /// The top `bits` bits of `value`, which say which of 2^bits equal parts
    /// of [0, 1) it falls in.
    fn part(value: u32, bits: u32) -> u32 {
        value.checked_shr(32 - bits).unwrap_or(0)
    }

    /// Whether dimensions 0 and 1 of the points put exactly one point in every
    /// elementary interval of 2^p × 2^q parts with p + q = m, the points
    /// being 2^m.
    fn is_net(points: &[[u32; 4]], m: u32) -> bool {
        (0..=m).all(|p| {
            let q = m - p;
            let cells: HashSet<u32> = points
                .iter()
                .map(|point| (part(point[0], p) << q) | part(point[1], q))
                .collect();
            cells.len() == points.len()
        })
    }

    /// Whether dimension `dimension` puts exactly one of the 2^m points in
    /// every one of 2^m equal parts of [0, 1).
    fn is_stratified(points: &[[u32; 4]], dimension: usize, m: u32) -> bool {
        let parts: HashSet<u32> = points
            .iter()
            .map(|point| part(point[dimension], m))
            .collect();
        parts.len() == points.len()
    }

    #[test]
    fn the_first_samples_of_a_pixel_form_nets() {
        for (pixel, base) in [
            (0, 0),
            (1, 0),
            (4095, 7),
            (123_456, 20_261_201),
            (u32::MAX, u32::MAX),
        ] {
            for group in [0, 1, 2, 7, 128] {
                // The first run of 65,536 samples and the next.
                for first in [0, 1 << 16] {
                    let points: Vec<[u32; 4]> = (first..first + (1 << 12))
                        .map(|sample| sobol(pixel, sample, base, group))
                        .collect();
                    for m in 1..=12 {
                        let points = &points[..1 << m];
                        let what = format!(
                            "pixel {pixel}, seed {base}, group {group}, from {first}, m = {m}"
                        );
                        assert!(is_net(points, m), "{what}: not a (0,m,2)-net");
                        assert!(is_stratified(points, 2, m), "{what}: dimension 2");
                        assert!(is_stratified(points, 3, m), "{what}: dimension 3");
                    }
                }
            }
        }
    }

    #[test]
    fn a_whole_run_of_samples_and_its_aligned_parts_form_nets() {
        let points: Vec<[u32; 4]> = (0..1 << 16).map(|sample| sobol(77, sample, 3, 5)).collect();
        assert!(is_net(&points, 16));
        for m in [4, 9] {
            for run in points.chunks(1 << m) {
                assert!(is_net(run, m), "a run of 2^{m} samples");
            }
        }
    }

    /// For a sample number below 2¹⁶ the shuffle leaves the bits above 16 the
    /// same, permutes the bits below, and keeps every run of 2^m that starts
    /// at a multiple of 2^m together.
    #[test]
    fn the_shuffle_permutes_aligned_runs() {
        for seed in (0..8).map(hash) {
            let shuffled: Vec<u32> = (0..1 << 16).map(|i| owen_scramble(i, seed)).collect();
            assert!(shuffled.iter().all(|j| j >> 16 == shuffled[0] >> 16));
            let kept: HashSet<u32> = shuffled.iter().map(|j| j & 0xffff).collect();
            assert_eq!(kept.len(), 1 << 16);
            for m in 0..=16 {
                for run in shuffled.chunks(1 << m) {
                    assert!(
                        run.iter()
                            .all(|j| (j & 0xffff) >> m == (run[0] & 0xffff) >> m)
                    );
                }
            }
        }
    }

    /// Using only the low 16 bits of the shuffled number, as the shader does,
    /// moves every Sobol point of the run by the same XOR, because a Sobol
    /// point is linear in the bits of its index. Such a shift keeps a net a
    /// net, and the scramble after it is still a scramble.
    #[test]
    fn dropping_the_high_bits_of_the_shuffle_shifts_every_point_alike() {
        let whole: [[u32; 32]; 3] = PARAMETERS.map(|(s, a, m)| directions(s, a, m));
        let full = |index: u32, dimension: usize| -> u32 {
            if dimension == 0 {
                return index.reverse_bits();
            }
            (0..32)
                .filter(|bit| (index >> bit) & 1 == 1)
                .fold(0, |x, bit| x ^ whole[dimension - 1][bit])
        };
        for seed in (100..104).map(hash) {
            let shift = |i: u32| {
                let shuffled = owen_scramble(i, seed);
                [0, 1, 2, 3].map(|d| full(shuffled, d) ^ sobol_dimension(shuffled & 0xffff, d))
            };
            let first = shift(0);
            assert_ne!(first, [0; 4], "the seed sets some bit above 16");
            assert!((1..1 << 16).all(|i| shift(i) == first));
        }
    }

    /// `unit` of `sequence.wgsl`.
    fn unit(value: u32) -> f32 {
        #[allow(clippy::cast_precision_loss)]
        let top = (value >> 8) as f32;
        top * (1.0 / 16_777_216.0)
    }

    #[test]
    fn numbers_stay_below_one() {
        assert_eq!(unit(0), 0.0);
        assert!(unit(u32::MAX) < 1.0);
        assert_eq!(unit(u32::MAX), 1.0 - 2f32.powi(-24));
        for value in (u32::MAX - (1 << 20)..=u32::MAX).chain((0..u32::MAX).step_by(65_537)) {
            assert!(unit(value) < 1.0, "{value:#x}");
        }
        for sample in 0..4096 {
            let numbers = sobol(9, sample, 1, 3).map(unit);
            assert!(numbers.iter().all(|&x| (0.0..1.0).contains(&x)));
        }
    }

    #[test]
    fn another_seed_pixel_or_group_gives_other_numbers() {
        let first = |pixel, base, group| -> Vec<[u32; 4]> {
            (0..4)
                .map(|sample| sobol(pixel, sample, base, group))
                .collect()
        };
        let seeds: HashSet<_> = (0..256).map(|base| first(5, base, 1)).collect();
        assert_eq!(seeds.len(), 256);
        let pixels: HashSet<_> = (0..256).map(|pixel| first(pixel, 0, 1)).collect();
        assert_eq!(pixels.len(), 256);
        let groups: HashSet<_> = (0..130).map(|group| first(5, 0, group)).collect();
        assert_eq!(groups.len(), 130);
        // The next run of 65,536 samples is scrambled anew.
        assert_ne!(sobol(5, 3, 0, 1), sobol(5, 3 + (1 << 16), 0, 1));
    }

    /// The lines `THIRD_PARTY_NOTICES.md` says it covers still hold what it
    /// says, from the first line of each range to the last.
    #[test]
    fn the_notices_name_the_lines_they_cover() {
        let notices = include_str!("../THIRD_PARTY_NOTICES.md");
        let shader: Vec<&str> = SHADER.lines().collect();
        let mirror: Vec<&str> = include_str!("sequence.rs").lines().collect();
        for (claim, lines, first, last, starts, ends) in [
            (
                "`src/sequence.wgsl` lines 110 to 150:",
                &shader,
                110,
                150,
                "fn sobol_pair(",
                "}",
            ),
            (
                "`src/sequence.rs` line 36:",
                &mirror,
                36,
                36,
                "const PARAMETERS",
                ";",
            ),
            (
                "`src/sequence.rs` lines 150 to 161:",
                &mirror,
                150,
                161,
                "        let printed",
                "];",
            ),
            (
                "`src/sequence.wgsl` lines 51 to 59:",
                &shader,
                51,
                59,
                "fn owen_scramble(",
                "}",
            ),
            (
                "`src/sequence.rs` lines 23 to 31:",
                &mirror,
                23,
                31,
                "const fn owen_scramble(",
                "}",
            ),
        ] {
            assert!(notices.contains(claim), "the notices say {claim}");
            assert!(
                lines[first - 1].starts_with(starts),
                "{claim} starts with {starts}"
            );
            assert!(lines[last - 1].ends_with(ends), "{claim} ends with {ends}");
        }
        assert!(shader[130].starts_with("fn sobol_dimension_3("));
        assert!(shader[52].contains("0x3d20adeau") && shader[56].contains("0x53a22864u"));
    }
}
