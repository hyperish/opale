// Where rays hit on the compute path (`Tracing::Compute`): the engine's own
// two-level BVH, walked within the WebGPU default limits. `tracer.rs`
// compiles this file after `kernels.wgsl` when the engine does not use the
// adapter's hardware ray tracing. `trace_hardware.wgsl` is the other choice,
// and `trace` means the same in both.

struct Node {
    lo: vec3<f32>,
    first: u32,
    hi: vec3<f32>,
    count: u32,
}

@group(0) @binding(6) var<storage, read> tlas: array<Node>;
@group(0) @binding(7) var<storage, read> blas: array<Node>;

fn reciprocal(dir: vec3<f32>) -> vec3<f32> {
    let tiny = vec3<f32>(1.0e-20);
    let safe = select(dir, select(-tiny, tiny, dir >= vec3<f32>(0.0)), abs(dir) < tiny);
    return 1.0 / safe;
}

// Distance at which the ray enters the box, or INF if it misses within `far`.
fn slab(lo: vec3<f32>, hi: vec3<f32>, origin: vec3<f32>, inv_dir: vec3<f32>, far: f32) -> f32 {
    let t0 = (lo - origin) * inv_dir;
    let t1 = (hi - origin) * inv_dir;
    let near3 = min(t0, t1);
    let far3 = max(t0, t1);
    let enter = max(max(near3.x, near3.y), max(near3.z, 0.0));
    let exit = min(min(far3.x, far3.y), min(far3.z, far));
    if enter <= exit {
        return enter;
    }
    return INF;
}

// Moeller-Trumbore. Returns (t, u, v) with t = INF for a miss.
fn triangle(index: u32, origin: vec3<f32>, dir: vec3<f32>, far: f32) -> vec3<f32> {
    let p = positions[index];
    let e1 = p.b.xyz - p.a.xyz;
    let e2 = p.c.xyz - p.a.xyz;
    let pv = cross(dir, e2);
    let det = dot(e1, pv);
    if abs(det) < 1.0e-20 {
        return vec3<f32>(INF, 0.0, 0.0);
    }
    let inv = 1.0 / det;
    let tv = origin - p.a.xyz;
    let u = dot(tv, pv) * inv;
    let qv = cross(tv, e1);
    let v = dot(dir, qv) * inv;
    let t = dot(e2, qv) * inv;
    if u < 0.0 || v < 0.0 || u + v > 1.0 || t <= 0.0 || t >= far {
        return vec3<f32>(INF, 0.0, 0.0);
    }
    return vec3<f32>(t, u, v);
}

fn to_object(inst: Instance, point: vec3<f32>, w: f32) -> vec3<f32> {
    let p = vec4<f32>(point, w);
    return vec3<f32>(dot(inst.row0, p), dot(inst.row1, p), dot(inst.row2, p));
}

// Walks one instance's tree in object space. The ray keeps its parameter, so
// distances compare across instances.
fn trace_instance(
    index: u32,
    world_origin: vec3<f32>,
    world_dir: vec3<f32>,
    first_hit: bool,
    hit: ptr<function, Hit>,
) {
    let inst = instances[index];
    let origin = to_object(inst, world_origin, 1.0);
    let dir = to_object(inst, world_dir, 0.0);
    let inv_dir = reciprocal(dir);
    var stack: array<u32, 32>;
    var top = 0u;
    var current = inst.root;
    let root = blas[current];
    if slab(root.lo, root.hi, origin, inv_dir, (*hit).t) >= INF {
        return;
    }
    loop {
        let node = blas[current];
        var descend = false;
        if node.count > 0u {
            for (var i = 0u; i < node.count; i += 1u) {
                let tri = node.first + i;
                let found = triangle(tri, origin, dir, (*hit).t);
                if found.x < (*hit).t {
                    (*hit).t = found.x;
                    (*hit).instance = index;
                    (*hit).tri = tri;
                    (*hit).bary = found.yz;
                    if first_hit {
                        return;
                    }
                }
            }
        } else {
            let left = blas[node.first];
            let right = blas[node.first + 1u];
            var near = node.first;
            var far = node.first + 1u;
            var near_t = slab(left.lo, left.hi, origin, inv_dir, (*hit).t);
            var far_t = slab(right.lo, right.hi, origin, inv_dir, (*hit).t);
            if far_t < near_t {
                let swap_t = near_t;
                near_t = far_t;
                far_t = swap_t;
                near = node.first + 1u;
                far = node.first;
            }
            if near_t < INF {
                if far_t < INF {
                    stack[top] = far;
                    top += 1u;
                }
                current = near;
                descend = true;
            }
        }
        if !descend {
            if top == 0u {
                break;
            }
            top -= 1u;
            current = stack[top];
        }
    }
}

// The nearest hit within `far`, or the first one found when `first_hit` is set.
// A shadow ray names the light it was aimed at in `skip`, so that the light
// never hides itself; 0 skips nothing.
fn trace(origin: vec3<f32>, dir: vec3<f32>, far: f32, first_hit: bool, skip: u32) -> Hit {
    var hit: Hit;
    hit.t = far;
    hit.instance = NONE;
    hit.tri = 0u;
    hit.bary = vec2<f32>(0.0);
    let inv_dir = reciprocal(dir);
    var stack: array<u32, 32>;
    var top = 0u;
    var current = 0u;
    let root = tlas[0];
    if slab(root.lo, root.hi, origin, inv_dir, hit.t) >= INF {
        return hit;
    }
    loop {
        let node = tlas[current];
        var descend = false;
        if node.count > 0u {
            for (var i = 0u; i < node.count; i += 1u) {
                let index = node.first + i;
                if skip == 0u || instances[index].light != skip {
                    trace_instance(index, origin, dir, first_hit, &hit);
                }
            }
            if first_hit && hit.instance != NONE {
                return hit;
            }
        } else {
            let left = tlas[node.first];
            let right = tlas[node.first + 1u];
            var near = node.first;
            var far_child = node.first + 1u;
            var near_t = slab(left.lo, left.hi, origin, inv_dir, hit.t);
            var far_t = slab(right.lo, right.hi, origin, inv_dir, hit.t);
            if far_t < near_t {
                let swap_t = near_t;
                near_t = far_t;
                far_t = swap_t;
                near = node.first + 1u;
                far_child = node.first;
            }
            if near_t < INF {
                if far_t < INF {
                    stack[top] = far_child;
                    top += 1u;
                }
                current = near;
                descend = true;
            }
        }
        if !descend {
            if top == 0u {
                break;
            }
            top -= 1u;
            current = stack[top];
        }
    }
    return hit;
}
