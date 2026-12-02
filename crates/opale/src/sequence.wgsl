// The numbers samples are drawn from. `tracer.rs` compiles this file after
// `kernels.wgsl` as one module.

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
