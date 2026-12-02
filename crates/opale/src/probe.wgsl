// A known-answer kernel with the shape of a path tracing kernel. It walks a
// bounding tree with a local stack, writes a result per key, and appends the
// keys that hit a leaf to a queue through an atomic counter, the way a
// wavefront kernel hands live paths to the next kernel.
//
// Each node bounds the keys of its subtree as [lo, hi). A leaf has
// `left == LEAF` and carries a payload in `right`.

struct Node {
    lo: u32,
    hi: u32,
    left: u32,
    right: u32,
}

struct Params {
    count: u32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
}

const LEAF: u32 = 0xffffffffu;
const RAN: u32 = 0u;
const QUEUED: u32 = 1u;

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> nodes: array<Node>;
@group(0) @binding(2) var<storage, read> keys: array<u32>;
@group(0) @binding(3) var<storage, read_write> results: array<vec4<u32>>;
@group(0) @binding(4) var<storage, read_write> counters: array<atomic<u32>, 4>;
@group(0) @binding(5) var<storage, read_write> queue: array<u32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let index = id.x;
    if index >= params.count {
        return;
    }
    let key = keys[index];
    var stack: array<u32, 64>;
    var top = 1u;
    stack[0] = 0u;
    var hits = 0u;
    var sum = 0u;
    var steps = 0u;
    var total = 0.0;
    while top > 0u {
        top -= 1u;
        let node = nodes[stack[top]];
        steps += 1u;
        if key < node.lo || key >= node.hi {
            continue;
        }
        if node.left == LEAF {
            hits += 1u;
            sum += node.right;
            total += sqrt(f32(node.right & 1023u) + 1.0);
            continue;
        }
        stack[top] = node.left;
        stack[top + 1u] = node.right;
        top += 2u;
    }
    results[index] = vec4<u32>(hits, sum, steps, bitcast<u32>(total));
    // Atomics only ever take constants here. Chrome 158 on Apple Metal passed
    // a wrong value when a variable carried through the loop above went
    // straight into an atomic built-in (docs/05-implementation-plan.md).
    atomicAdd(&counters[RAN], 1u);
    if hits > 0u {
        let slot = atomicAdd(&counters[QUEUED], 1u);
        queue[slot] = index;
    }
}

// The scrambled Sobol sequence of `sequence.wgsl`, which `probe.rs` compiles
// after this file, at known inputs: each draw is a pixel, a sample, a seed
// and a group, and gives the four numbers of the group as the kernels draw
// them.
@group(0) @binding(6) var<storage, read> draws: array<vec4<u32>>;

@compute @workgroup_size(64)
fn sequence(@builtin(global_invocation_id) id: vec3<u32>) {
    let index = id.x;
    if index >= params.count {
        return;
    }
    let draw = draws[index];
    let numbers = sobol(seed(draw.x, draw.y >> 16u, draw.z), draw.w, draw.y);
    let drawn = vec4<f32>(sobol_0(numbers), sobol_1(numbers), sobol_2(numbers), sobol_3(numbers));
    results[index] = bitcast<vec4<u32>>(drawn);
}
