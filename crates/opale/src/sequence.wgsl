// The numbers samples are drawn from. `tracer.rs` compiles this file after
// `kernels.wgsl` as one module, and `probe.rs` after `probe.wgsl`, whose
// kernel checks it against `sequence.rs` on the CPU bit for bit.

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
// Scrambling" (JCGT 9(4)), which builds on Laine and Karras 2011. The scramble
// hash is Vegdahl's (2021) and the direction numbers are Joe and Kuo's
// (2008). Their notices, and the lines they cover, are in
// crates/opale/THIRD_PARTY_NOTICES.md.
//
// A pixel takes a seed for each run of 65,536 samples. Every use of numbers
// (the camera, and at each scattering the light and the material) takes a
// group of four dimensions, whose seed comes from the pixel's seed and the
// group. The group shuffles the sample number with its seed, finds the Sobol
// point at the shuffled number and scrambles each dimension of it with a seed
// of its own. The samples of a pixel stay stratified within a group, and the
// groups do not correlate with each other.

// A number in [0, 1) from the top 24 bits of `value`, which an f32 holds
// exactly. Like `rand`, it never reaches 1.
fn unit(value: u32) -> f32 {
    return f32(value >> 8u) * (1.0 / 16777216.0);
}

// A nested uniform scramble in base 2 (Burley 2020, listing 2): each bit flips
// by a hash of the bits above it. Vegdahl's hash works on the bits reversed,
// where the bits above come below.
fn owen_scramble(value: u32, seed: u32) -> u32 {
    var x = reverseBits(value);
    x ^= x * 0x3d20adeau;
    x += seed;
    x *= (seed >> 16u) | 1u;
    x ^= x * 0x05526c56u;
    x ^= x * 0x53a22864u;
    return reverseBits(x);
}

// A group of four dimensions at one sample.
struct Sobol {
    // The shuffled sample number, below 2^16.
    index: u32,
    seed: u32,
    // Dimensions 1 and 2 of the Sobol point before they are scrambled, in the
    // high and the low 16 bits.
    pair: u32,
}

// Group `group` at `sample`, for a pixel whose seed for the run of samples
// is `pixel`: `seed(pixel index, sample >> 16u, Settings.seed)`.
fn sobol(pixel: u32, group: u32, sample: u32) -> Sobol {
    let seed = hash(pixel + group);
    // The shuffle keeps every run of 2^m samples that starts at a multiple of
    // 2^m together, so the first 2^m samples of a pixel are a whole net. The
    // bits above 16 that it drops are the same for every sample of the run:
    // they would only shift the point by a constant, which the scramble of
    // each dimension takes up.
    let index = owen_scramble(sample & 0xffffu, seed) & 0xffffu;
    return Sobol(index, seed, sobol_pair(index));
}

// The first dimension of the Sobol sequence is the index with its bits
// reversed.
fn sobol_0(numbers: Sobol) -> u32 {
    return owen_scramble(reverseBits(numbers.index), hash(numbers.seed + 1u));
}

fn sobol_1(numbers: Sobol) -> u32 {
    return owen_scramble(numbers.pair & 0xffff0000u, hash(numbers.seed + 2u));
}

fn sobol_2(numbers: Sobol) -> u32 {
    return owen_scramble(numbers.pair << 16u, hash(numbers.seed + 3u));
}

fn sobol_3(numbers: Sobol) -> u32 {
    return owen_scramble(sobol_dimension_3(numbers.index), hash(numbers.seed + 4u));
}

// Below, a dimension of the Sobol sequence at an index below 2^16 is the XOR
// of the direction numbers of the bits set in the index. The numbers are Joe
// and Kuo's, new-joe-kuo-6.21201 rows d = 2, 3 and 4, written out instead of
// indexed so that no backend copies a table into every invocation.
// `sequence.rs` checks them against Joe and Kuo's recurrence.

// Dimensions 1 and 2 at once. Their first 16 direction numbers only have the
// top 16 bits set, so dimension 1 takes the high half and dimension 2 the low.
fn sobol_pair(index: u32) -> u32 {
    var x = 0u;
    x ^= select(0u, 0x80008000u, (index & 0x0001u) != 0u);
    x ^= select(0u, 0xc000c000u, (index & 0x0002u) != 0u);
    x ^= select(0u, 0xa0006000u, (index & 0x0004u) != 0u);
    x ^= select(0u, 0xf0009000u, (index & 0x0008u) != 0u);
    x ^= select(0u, 0x8800e800u, (index & 0x0010u) != 0u);
    x ^= select(0u, 0xcc005c00u, (index & 0x0020u) != 0u);
    x ^= select(0u, 0xaa008e00u, (index & 0x0040u) != 0u);
    x ^= select(0u, 0xff00c500u, (index & 0x0080u) != 0u);
    x ^= select(0u, 0x80806880u, (index & 0x0100u) != 0u);
    x ^= select(0u, 0xc0c09cc0u, (index & 0x0200u) != 0u);
    x ^= select(0u, 0xa0a0ee60u, (index & 0x0400u) != 0u);
    x ^= select(0u, 0xf0f05590u, (index & 0x0800u) != 0u);
    x ^= select(0u, 0x88888068u, (index & 0x1000u) != 0u);
    x ^= select(0u, 0xccccc09cu, (index & 0x2000u) != 0u);
    x ^= select(0u, 0xaaaa60eeu, (index & 0x4000u) != 0u);
    x ^= select(0u, 0xffff9055u, (index & 0x8000u) != 0u);
    return x;
}

fn sobol_dimension_3(index: u32) -> u32 {
    var x = 0u;
    x ^= select(0u, 0x80000000u, (index & 0x0001u) != 0u);
    x ^= select(0u, 0xc0000000u, (index & 0x0002u) != 0u);
    x ^= select(0u, 0x20000000u, (index & 0x0004u) != 0u);
    x ^= select(0u, 0x50000000u, (index & 0x0008u) != 0u);
    x ^= select(0u, 0xf8000000u, (index & 0x0010u) != 0u);
    x ^= select(0u, 0x74000000u, (index & 0x0020u) != 0u);
    x ^= select(0u, 0xa2000000u, (index & 0x0040u) != 0u);
    x ^= select(0u, 0x93000000u, (index & 0x0080u) != 0u);
    x ^= select(0u, 0xd8800000u, (index & 0x0100u) != 0u);
    x ^= select(0u, 0x25400000u, (index & 0x0200u) != 0u);
    x ^= select(0u, 0x59e00000u, (index & 0x0400u) != 0u);
    x ^= select(0u, 0xe6d00000u, (index & 0x0800u) != 0u);
    x ^= select(0u, 0x78080000u, (index & 0x1000u) != 0u);
    x ^= select(0u, 0xb40c0000u, (index & 0x2000u) != 0u);
    x ^= select(0u, 0x82020000u, (index & 0x4000u) != 0u);
    x ^= select(0u, 0xc3050000u, (index & 0x8000u) != 0u);
    return x;
}
