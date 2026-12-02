// The numbers samples are drawn from. `tracer.rs` compiles this file after
// `kernels.wgsl` as one module, and `probe.rs` after `probe.wgsl`.

// ---------------------------------------------------------------- random

fn hash(value: u32) -> u32 {
    let state = value * 747796405u + 2891336453u;
    let word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

// The stream depends on the pixel and the sample only, never on where the
// path sits in a queue.
fn seed(pixel: u32, sample: u32, base: u32) -> u32 {
    return hash(pixel + hash(sample + hash(base)));
}

fn rand(rng: ptr<function, u32>) -> f32 {
    *rng = *rng * 747796405u + 2891336453u;
    let state = *rng;
    let word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return f32(((word >> 22u) ^ word) >> 8u) * (1.0 / 16777216.0);
}

// ----------------------------------------------------------------- sobol
//
// The scrambled Sobol sequence of Burley 2020, "Practical Hash-based Owen
// Scrambling" (JCGT 9(4)), forked from the `sobol_burley` crate of Nathan
// Vegdahl, version 0.5.0 (revision 6902813a11cbd6e02f74df866e2083b1154eba7d),
// and ported from Rust to WGSL. The four numbers of a group are the crate's
// `sample_4d(sample_index, 0, seed)`, bit for bit. The notices, and the lines
// they cover, are in crates/opale/THIRD_PARTY_NOTICES.md.
//
// A comment `sobol_burley <file>:<lines>` marks code ported from those lines
// of the crate at 0.5.0, and `opale:` marks our changes: the seeds come from
// opale's pixels, seeds and uses, sample numbers go past 65,536, and a draw
// computes only the dimensions it uses.
//
// A pixel takes a seed for each run of 65,536 samples (`seed` above). Every
// use of numbers (the camera, and at each scattering the light and the
// material) takes a group of four dimensions, whose seed comes from the
// pixel's seed and the group. The samples of a pixel stay stratified within
// a group, and the groups do not correlate with each other.

// sobol_burley src/parts.rs:153-163, `hash`, which the crate has from
// hash-prospector. opale: renamed, as `hash` above is another hash.
fn hash_u32(value: u32) -> u32 {
    var n = value;
    n ^= 0xe6fe3bebu; // So zero doesn't map to zero.

    n ^= n >> 16u;
    n *= 0x7feb352du;
    n ^= n >> 15u;
    n *= 0x846ca68bu;
    n ^= n >> 16u;

    return n;
}

// sobol_burley src/parts.rs:124-132, `owen_scramble_rev`: a nested uniform
// scramble in base 2 of a number with its bits reversed, by Vegdahl's hash.
fn owen_scramble_rev(value_rev: u32, scramble: u32) -> u32 {
    var n_rev = value_rev;
    n_rev ^= n_rev * 0x3d20adeau;
    n_rev += scramble;
    n_rev *= (scramble >> 16u) | 1u;
    n_rev ^= n_rev * 0x05526c56u;
    n_rev ^= n_rev * 0x53a22864u;

    return n_rev;
}

// sobol_burley src/parts.rs:183-185, `u32_to_f32_norm`: a number in [0, 1)
// from the top 23 bits of `n`. The largest is 1 - 2^-23.
fn u32_to_f32_norm(n: u32) -> f32 {
    return bitcast<f32>((n >> 9u) | 0x3f800000u) - 1.0;
}

// What `sample_4d` (sobol_burley src/lib.rs:189-214) has computed for a
// group before its four lanes part. opale: a draw keeps it and computes only
// the lanes it uses, each with `sobol_0` to `sobol_3`.
struct Sobol {
    // `shuffled_rev_index` of lib.rs:195. Only its top 16 bits count.
    shuffled_rev_index: u32,
    // `seed.wrapping_mul(0x9c8f2d3b)` of lib.rs:205, which every lane's
    // scramble starts from. opale: multiplied once for the group.
    seed: u32,
    // Lanes 1 and 2 of `sobol` of lib.rs:198, before the scramble and with
    // their bits reversed. opale: lane 1 in the low 16 bits, lane 2 in the
    // high, see `sobol_rev_pair`.
    pair_rev: u32,
}

// Group `group` at `sample`, for a pixel whose seed for the run of samples
// is `pixel_seed`: `seed(pixel index, sample >> 16u, Settings.seed)`.
fn sobol(pixel_seed: u32, group: u32, sample: u32) -> Sobol {
    // opale: the seed of `sample_4d`, and its sample index, which is below
    // 2^16. The bits of the sample above 16 went into `pixel_seed`.
    let group_seed = hash(pixel_seed + group);
    let sample_index = sample & 0xffffu;
    // sobol_burley src/lib.rs:195-196.
    let shuffled_rev_index =
        owen_scramble_rev(reverseBits(sample_index), hash_u32(group_seed ^ 0x79c68e4au));
    return Sobol(shuffled_rev_index, group_seed * 0x9c8f2d3bu, sobol_rev_pair(shuffled_rev_index));
}

// One lane of sobol_burley src/lib.rs:204-213, whose Sobol number with its
// bits reversed is `sobol_rev` and whose constant in lib.rs:207 is `salt`.
fn sobol_lane(numbers: Sobol, sobol_rev: u32, salt: u32) -> f32 {
    // lib.rs:205-207. opale: without `^ ds`, as the dimension set is 0.
    let scramble = numbers.seed ^ salt;
    // lib.rs:210.
    let sobol_owen_rev = owen_scramble_rev(sobol_rev, hash_u32(scramble));
    // lib.rs:213.
    return u32_to_f32_norm(reverseBits(sobol_owen_rev));
}

// Lanes 0 to 3 of `sample_4d(sample_index, 0, seed)`.

// opale: lane 0 of the direction vectors is 1 << p for entry p, so the lane
// is the top 16 bits of the index reversed, without a table.
fn sobol_0(numbers: Sobol) -> f32 {
    return sobol_lane(numbers, reverseBits(numbers.shuffled_rev_index) & 0xffffu, 0x912f69bau);
}

fn sobol_1(numbers: Sobol) -> f32 {
    return sobol_lane(numbers, numbers.pair_rev & 0xffffu, 0x174f18abu);
}

fn sobol_2(numbers: Sobol) -> f32 {
    return sobol_lane(numbers, numbers.pair_rev >> 16u, 0x691e72cau);
}

fn sobol_3(numbers: Sobol) -> f32 {
    return sobol_lane(numbers, sobol_rev_3(numbers.shuffled_rev_index), 0xb40cc1b8u);
}

// sobol_burley src/parts.rs:85-105, `sobol_int4_rev` for dimension set 0: the
// XOR of the direction vectors REV_VECTORS[0][p] whose p-th bit from the top
// is set in the index, reading its top 16 bits only (parts.rs:91). The
// vectors are those the crate's build.rs:89-134 makes from rows d = 2, 3 and 4
// of Joe and Kuo's direction numbers (direction_numbers/new-joe-kuo-6.256.txt)
// and writes with their bits reversed (build.rs:43-63). opale: written out in
// selects, so that no backend copies a table into every invocation, and
// `sequence.rs` checks them against the crate. Every vector of lanes 1 and 2
// is below 2^16, so both lanes take one chain, lane 2 in the high 16 bits.
fn sobol_rev_pair(shuffled_rev_index: u32) -> u32 {
    let i = shuffled_rev_index;
    var x = 0u;
    x ^= select(0u, 0x00010001u, (i & 0x80000000u) != 0u);
    x ^= select(0u, 0x00030003u, (i & 0x40000000u) != 0u);
    x ^= select(0u, 0x00060005u, (i & 0x20000000u) != 0u);
    x ^= select(0u, 0x0009000fu, (i & 0x10000000u) != 0u);
    x ^= select(0u, 0x00170011u, (i & 0x08000000u) != 0u);
    x ^= select(0u, 0x003a0033u, (i & 0x04000000u) != 0u);
    x ^= select(0u, 0x00710055u, (i & 0x02000000u) != 0u);
    x ^= select(0u, 0x00a300ffu, (i & 0x01000000u) != 0u);
    x ^= select(0u, 0x01160101u, (i & 0x00800000u) != 0u);
    x ^= select(0u, 0x03390303u, (i & 0x00400000u) != 0u);
    x ^= select(0u, 0x06770505u, (i & 0x00200000u) != 0u);
    x ^= select(0u, 0x09aa0f0fu, (i & 0x00100000u) != 0u);
    x ^= select(0u, 0x16011111u, (i & 0x00080000u) != 0u);
    x ^= select(0u, 0x39033333u, (i & 0x00040000u) != 0u);
    x ^= select(0u, 0x77065555u, (i & 0x00020000u) != 0u);
    x ^= select(0u, 0xaa09ffffu, (i & 0x00010000u) != 0u);
    return x;
}

// Lane 3 of the same.
fn sobol_rev_3(shuffled_rev_index: u32) -> u32 {
    let i = shuffled_rev_index;
    var x = 0u;
    x ^= select(0u, 0x00000001u, (i & 0x80000000u) != 0u);
    x ^= select(0u, 0x00000003u, (i & 0x40000000u) != 0u);
    x ^= select(0u, 0x00000004u, (i & 0x20000000u) != 0u);
    x ^= select(0u, 0x0000000au, (i & 0x10000000u) != 0u);
    x ^= select(0u, 0x0000001fu, (i & 0x08000000u) != 0u);
    x ^= select(0u, 0x0000002eu, (i & 0x04000000u) != 0u);
    x ^= select(0u, 0x00000045u, (i & 0x02000000u) != 0u);
    x ^= select(0u, 0x000000c9u, (i & 0x01000000u) != 0u);
    x ^= select(0u, 0x0000011bu, (i & 0x00800000u) != 0u);
    x ^= select(0u, 0x000002a4u, (i & 0x00400000u) != 0u);
    x ^= select(0u, 0x0000079au, (i & 0x00200000u) != 0u);
    x ^= select(0u, 0x00000b67u, (i & 0x00100000u) != 0u);
    x ^= select(0u, 0x0000101eu, (i & 0x00080000u) != 0u);
    x ^= select(0u, 0x0000302du, (i & 0x00040000u) != 0u);
    x ^= select(0u, 0x00004041u, (i & 0x00020000u) != 0u);
    x ^= select(0u, 0x0000a0c3u, (i & 0x00010000u) != 0u);
    return x;
}
