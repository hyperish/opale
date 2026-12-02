//! opale's own part of the scrambled Sobol sequence of `sequence.wgsl`, on
//! the CPU. The rest is a port of the `sobol_burley` crate: the four numbers
//! of a group at a sample are the crate's `sample_4d(sample & 0xffff, 0, seed)`
//! with the seed [`group_seed`] gives. The tests below check the sequence
//! with the crate itself, which opale depends on in its tests only, and
//! [`Engine::probe_sequence`](crate::Engine::probe_sequence) checks what an
//! adapter draws with it.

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

/// The seed `sobol` of `sequence.wgsl` hands `sample_4d` for group `group`
/// at sample `sample` of the pixel with index `pixel`, as the kernels draw
/// it with [`Settings::seed`](crate::Settings::seed) `base`.
pub(crate) const fn group_seed(pixel: u32, sample: u32, base: u32, group: u32) -> u32 {
    hash(seed(pixel, sample >> 16, base).wrapping_add(group))
}

#[cfg(test)]
mod tests {
    use super::*;
    use sobol_burley::{parts, sample_4d};
    use std::collections::HashSet;

    const SHADER: &str = include_str!("sequence.wgsl");

    /// The four numbers of group `group` at sample `sample` of the pixel with
    /// index `pixel`, as the kernels draw them with `Settings::seed` `base`.
    fn draw(pixel: u32, sample: u32, base: u32, group: u32) -> [f32; 4] {
        sample_4d(sample & 0xffff, 0, group_seed(pixel, sample, base, group))
    }

    /// The 23 bits a number of the crate has: it is this many 2^-23ths.
    fn fixed(number: f32) -> u32 {
        let scaled = number * 8_388_608.0;
        assert!(scaled.fract() == 0.0 && (0.0..8_388_608.0).contains(&scaled));
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let fixed = scaled as u32;
        fixed
    }

    /// The constant and the mask of each `select(0u, CONSTANT, (i & MASK)
    /// != 0u)` line of the shader function `name`, in order.
    fn shader_selects(name: &str) -> Vec<(u32, u32)> {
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

    /// The selects of `sobol_rev_pair` and `sobol_rev_3` hold the crate's
    /// direction vectors of dimension set 0, which `sobol_int4_rev` gives for
    /// an index with one bit set, and `sobol_0` may do without a table.
    #[test]
    fn the_shader_has_the_direction_vectors_of_sobol_burley() {
        let pair = shader_selects("sobol_rev_pair");
        let third = shader_selects("sobol_rev_3");
        assert_eq!((pair.len(), third.len()), (16, 16));
        for (p, (pair, third)) in (0u32..).zip(pair.into_iter().zip(third)) {
            let bit = 0x8000_0000 >> p;
            let [zero, one, two, three]: [u32; 4] = parts::sobol_int4_rev(bit, 0).into();
            assert_eq!(zero, 1 << p, "lane 0 is the bit, reversed");
            assert!(one >> 16 == 0 && two >> 16 == 0, "the pair loses nothing");
            assert_eq!(pair, ((two << 16) | one, bit), "lanes 1 and 2, entry {p}");
            assert_eq!(third, (three, bit), "lane 3, entry {p}");
        }
        // The crate reads the top 16 bits of the index only.
        let below: [u32; 4] = parts::sobol_int4_rev(0xffff, 0).into();
        assert_eq!(below, [0; 4]);
    }

    /// The top `bits` bits of the 23 of `value`, which say which of 2^bits
    /// equal parts of [0, 1) it falls in.
    fn part(value: u32, bits: u32) -> u32 {
        value >> (23 - bits)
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
                        .map(|sample| draw(pixel, sample, base, group).map(fixed))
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
        let points: Vec<[u32; 4]> = (0..1 << 16)
            .map(|sample| draw(77, sample, 3, 5).map(fixed))
            .collect();
        assert!(is_net(&points, 16));
        for m in [4, 9] {
            for run in points.chunks(1 << m) {
                assert!(is_net(run, m), "a run of 2^{m} samples");
            }
        }
    }

    #[test]
    fn numbers_stay_below_one() {
        // The crate's conversion keeps the top 23 bits.
        assert_eq!(parts::u32_to_f32_norm(0), 0.0);
        assert_eq!(parts::u32_to_f32_norm(u32::MAX), 1.0 - 2f32.powi(-23));
        for value in (u32::MAX - (1 << 20)..=u32::MAX).chain((0..u32::MAX).step_by(65_537)) {
            assert!(parts::u32_to_f32_norm(value) < 1.0, "{value:#x}");
        }
        for sample in (0..4096).chain((1 << 16) - 4096..(1 << 16) + 4096) {
            let numbers = draw(9, sample, 1, 3);
            assert!(numbers.iter().all(|x| (0.0..1.0).contains(x)), "{sample}");
        }
    }

    #[test]
    fn another_seed_pixel_or_group_gives_other_numbers() {
        let first = |pixel, base, group| -> Vec<[u32; 4]> {
            (0..4)
                .map(|sample| draw(pixel, sample, base, group).map(f32::to_bits))
                .collect()
        };
        let seeds: HashSet<_> = (0..256).map(|base| first(5, base, 1)).collect();
        assert_eq!(seeds.len(), 256);
        let pixels: HashSet<_> = (0..256).map(|pixel| first(pixel, 0, 1)).collect();
        assert_eq!(pixels.len(), 256);
        let groups: HashSet<_> = (0..130).map(|group| first(5, 0, group)).collect();
        assert_eq!(groups.len(), 130);
    }

    /// Each run of 65,536 samples is scrambled anew: the same place in the
    /// next run gives other numbers.
    #[test]
    fn every_run_of_samples_has_a_scramble_of_its_own() {
        for sample in [0, 3, 4095, 65_535] {
            let runs: HashSet<[u32; 4]> = (0..64)
                .map(|run| draw(5, sample + (run << 16), 0, 1).map(f32::to_bits))
                .collect();
            assert_eq!(runs.len(), 64, "sample {sample}");
        }
    }

    /// The lines `THIRD_PARTY_NOTICES.md` says it covers still hold what it
    /// says, from the first line of each range to the last.
    #[test]
    fn the_notices_name_the_lines_they_cover() {
        let notices = include_str!("../THIRD_PARTY_NOTICES.md");
        let shader: Vec<&str> = SHADER.lines().collect();
        // The Sobol part runs to the end of the file.
        assert_eq!(shader.len(), 190);
        for (claim, first, last, starts, ends) in [
            (
                "`src/sequence.wgsl` lines 25 to 190:",
                25,
                190,
                "// -----",
                "}",
            ),
            (
                "`src/sequence.wgsl` lines 147 to 190:",
                147,
                190,
                "fn sobol_rev_pair(",
                "}",
            ),
            (
                "`src/sequence.wgsl` lines 47 to 58:",
                47,
                58,
                "fn hash_u32(",
                "}",
            ),
        ] {
            assert!(notices.contains(claim), "the notices say {claim}");
            assert!(
                shader[first - 1].starts_with(starts),
                "{claim} starts with {starts}"
            );
            assert!(shader[last - 1].ends_with(ends), "{claim} ends with {ends}");
        }
        assert!(shader[169].starts_with("fn sobol_rev_3("));
    }
}
