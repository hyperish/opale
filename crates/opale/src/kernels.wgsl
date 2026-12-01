// The wavefront path tracing kernels.
//
// A batch runs `generate` once, then for each path segment `plan`,
// `intersect`, `shade` and `shadow`, and `resolve` at the end. `shade` hands
// the paths that continue to the next segment through a queue, and `plan`
// sizes the dispatches of a segment to the paths that reached it. Every
// kernel stays inside the WebGPU default limits: at most eight storage
// buffers each.
//
// Atomics only ever take constants. Chrome on Apple Metal passed a wrong value
// when a loop-carried variable went straight into an atomic built-in
// (docs/05-implementation-plan.md).

const PI: f32 = 3.14159265358979;
const INF: f32 = 3.0e38;
const NONE: u32 = 0xffffffffu;
const GROUP: u32 = 64u;

// A path is always followed through this many scatterings. After that it ends
// by chance in proportion to how little light it still carries, and the ones
// that go on carry more to make up for it, so no light is lost on average.
const ROULETTE_AFTER: u32 = 3u;

const SAMPLING_MIS: u32 = 0u;
const SAMPLING_LIGHT: u32 = 1u;
const SAMPLING_BSDF: u32 = 2u;

const ENV_NONE: u32 = 0u;
const ENV_UNIFORM: u32 = 1u;
const ENV_IMAGE: u32 = 2u;

struct Frame {
    cam_origin: vec3<f32>,
    width: u32,
    cam_right: vec3<f32>,
    height: u32,
    cam_up: vec3<f32>,
    tile_start: u32,
    cam_forward: vec3<f32>,
    tile_count: u32,
    sample_index: u32,
    seed: u32,
    max_bounces: u32,
    sampling: u32,
    capacity: u32,
}

struct Segment {
    bounce: u32,
}

struct SceneParams {
    env_color: vec3<f32>,
    env_kind: u32,
    env_width: u32,
    env_height: u32,
    env_marginal: u32,
    env_conditional: u32,
    env_pixels: u32,
    quad_count: u32,
    instance_count: u32,
    env_select: f32,
}

struct Path {
    origin: vec3<f32>,
    // Distance to the hit, or negative for a miss.
    t: f32,
    dir: vec3<f32>,
    pixel: u32,
    throughput: vec3<f32>,
    // Solid-angle density that sampled `dir`, or negative for a camera ray.
    pdf: f32,
    radiance: vec3<f32>,
    rng: u32,
    shadow_origin: vec3<f32>,
    // Length of the pending shadow ray, or zero for none.
    shadow_t: f32,
    shadow_dir: vec3<f32>,
    // Low 8 bits: how often the path has scattered. The rest: the material
    // whose medium the path is in, plus 1, or 0 outside every medium.
    bounce: u32,
    shadow_color: vec3<f32>,
    instance: u32,
    bary: vec2<f32>,
    tri: u32,
    // The light the pending shadow ray was aimed at, as in `Instance.light`.
    shadow_light: u32,
}

struct Queues {
    counts: array<atomic<u32>, 4>,
    items: array<u32>,
}

struct Node {
    lo: vec3<f32>,
    first: u32,
    hi: vec3<f32>,
    count: u32,
}

struct Triangle {
    a: vec4<f32>,
    b: vec4<f32>,
    c: vec4<f32>,
}

struct Instance {
    // Rows of the world-to-object matrix.
    row0: vec4<f32>,
    row1: vec4<f32>,
    row2: vec4<f32>,
    root: u32,
    material: u32,
    // Light index + 1, or 0 for a surface.
    light: u32,
}

struct Material {
    // rgb: base_weight * base_color. a: base_metalness.
    base: vec4<f32>,
    // rgb: specular_color. a: specular_weight.
    specular: vec4<f32>,
    // x: GGX alpha. y: index of refraction after specular_weight.
    // z: light index + 1, or 0 for a surface.
    surface: vec4<f32>,
    emission: vec4<f32>,
    // rgb: what a refraction through the surface is multiplied by.
    // a: transmission_weight.
    transmission: vec4<f32>,
    // rgb: absorption per unit of distance inside.
    absorption: vec4<f32>,
    // Directional albedo of the dielectric specular lobe over cos(theta).
    albedo: array<f32, 32>,
}

@group(0) @binding(0) var<uniform> frame: Frame;
@group(0) @binding(1) var<uniform> segment: Segment;
@group(0) @binding(2) var<uniform> scene: SceneParams;
@group(0) @binding(3) var<storage, read_write> paths: array<Path>;
@group(0) @binding(4) var<storage, read_write> queues: Queues;
@group(0) @binding(5) var<storage, read_write> accum: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read> tlas: array<Node>;
@group(0) @binding(7) var<storage, read> blas: array<Node>;
@group(0) @binding(8) var<storage, read> positions: array<Triangle>;
@group(0) @binding(9) var<storage, read> normals: array<Triangle>;
@group(0) @binding(10) var<storage, read> instances: array<Instance>;
@group(0) @binding(11) var<storage, read> materials: array<Material>;
@group(0) @binding(12) var<storage, read> lights: array<f32>;
// The workgroup counts of the dispatches of one segment. Only `plan` binds it.
@group(0) @binding(13) var<storage, read_write> dispatch: array<u32, 4>;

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

// ------------------------------------------------------------ intersection

struct Hit {
    t: f32,
    instance: u32,
    tri: u32,
    bary: vec2<f32>,
}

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

// ------------------------------------------------------------------ lights

struct LightSample {
    dir: vec3<f32>,
    dist: f32,
    radiance: vec3<f32>,
    // Solid-angle density, including the choice between lights. Zero if the
    // sample carries no light.
    pdf: f32,
    // The sampled light as in `Instance.light`, or 0 for the environment.
    light: u32,
}

fn quad_origin(index: u32) -> vec3<f32> {
    let at = index * 16u;
    return vec3<f32>(lights[at], lights[at + 1u], lights[at + 2u]);
}

fn quad_area(index: u32) -> f32 {
    return lights[index * 16u + 3u];
}

fn quad_u(index: u32) -> vec3<f32> {
    let at = index * 16u + 4u;
    return vec3<f32>(lights[at], lights[at + 1u], lights[at + 2u]);
}

fn quad_v(index: u32) -> vec3<f32> {
    let at = index * 16u + 8u;
    return vec3<f32>(lights[at], lights[at + 1u], lights[at + 2u]);
}

fn quad_radiance(index: u32) -> vec3<f32> {
    let at = index * 16u + 12u;
    return vec3<f32>(lights[at], lights[at + 1u], lights[at + 2u]);
}

// Density of reaching a point on quad `index` along `dir` from `dist` away.
fn quad_pdf(index: u32, dir: vec3<f32>, dist: f32) -> f32 {
    let normal = normalize(cross(quad_u(index), quad_v(index)));
    let cosine = dot(normal, -dir);
    if cosine <= 0.0 {
        return 0.0;
    }
    let choice = (1.0 - scene.env_select) / f32(scene.quad_count);
    return choice * dist * dist / (quad_area(index) * cosine);
}

fn env_direction(uv: vec2<f32>) -> vec3<f32> {
    let theta = PI * uv.y;
    let phi = 2.0 * PI * (uv.x - 0.5);
    let ring = sin(theta);
    return vec3<f32>(ring * cos(phi), cos(theta), ring * sin(phi));
}

fn env_uv(dir: vec3<f32>) -> vec2<f32> {
    let u = atan2(dir.z, dir.x) / (2.0 * PI) + 0.5;
    let v = acos(clamp(dir.y, -1.0, 1.0)) / PI;
    return vec2<f32>(clamp(u, 0.0, 0.999999), clamp(v, 0.0, 0.999999));
}

fn env_cell(uv: vec2<f32>) -> vec2<u32> {
    let x = min(u32(uv.x * f32(scene.env_width)), scene.env_width - 1u);
    let y = min(u32(uv.y * f32(scene.env_height)), scene.env_height - 1u);
    return vec2<u32>(x, y);
}

fn env_texel(cell: vec2<u32>) -> vec3<f32> {
    let at = scene.env_pixels + (cell.y * scene.env_width + cell.x) * 3u;
    return vec3<f32>(lights[at], lights[at + 1u], lights[at + 2u]);
}

// Probability of the image cell under the tabulated distribution.
fn env_cell_probability(cell: vec2<u32>) -> f32 {
    let row = scene.env_marginal + cell.y;
    let column = scene.env_conditional + cell.y * (scene.env_width + 1u) + cell.x;
    return (lights[row + 1u] - lights[row]) * (lights[column + 1u] - lights[column]);
}

fn env_radiance(dir: vec3<f32>) -> vec3<f32> {
    if scene.env_kind == ENV_UNIFORM {
        return scene.env_color;
    }
    if scene.env_kind == ENV_IMAGE {
        return env_texel(env_cell(env_uv(dir)));
    }
    return vec3<f32>(0.0);
}

// Density of sampling `dir` from the environment, including the choice.
fn env_pdf(dir: vec3<f32>) -> f32 {
    if scene.env_kind == ENV_UNIFORM {
        return scene.env_select / (4.0 * PI);
    }
    if scene.env_kind == ENV_IMAGE {
        let uv = env_uv(dir);
        let ring = max(sin(PI * uv.y), 1.0e-6);
        let cells = f32(scene.env_width) * f32(scene.env_height);
        let density = env_cell_probability(env_cell(uv)) * cells;
        return scene.env_select * density / (2.0 * PI * PI * ring);
    }
    return 0.0;
}

// The last index in `count + 1` ascending values from `base` whose value is
// not above `x`, clamped to a valid cell.
fn search(base: u32, count: u32, x: f32) -> u32 {
    var low = 0u;
    var high = count;
    for (var iteration = 0u; iteration < 16u; iteration += 1u) {
        if high - low <= 1u {
            break;
        }
        let middle = (low + high) / 2u;
        if lights[base + middle] <= x {
            low = middle;
        } else {
            high = middle;
        }
    }
    return low;
}

fn sample_env(u: vec2<f32>) -> LightSample {
    var result: LightSample;
    result.dist = INF;
    if scene.env_kind == ENV_UNIFORM {
        let z = 1.0 - 2.0 * u.x;
        let ring = sqrt(max(1.0 - z * z, 0.0));
        let phi = 2.0 * PI * u.y;
        result.dir = vec3<f32>(ring * cos(phi), z, ring * sin(phi));
        result.radiance = scene.env_color;
        result.pdf = scene.env_select / (4.0 * PI);
        return result;
    }
    let row = search(scene.env_marginal, scene.env_height, u.y);
    let row_low = lights[scene.env_marginal + row];
    let row_span = lights[scene.env_marginal + row + 1u] - row_low;
    let base = scene.env_conditional + row * (scene.env_width + 1u);
    let column = search(base, scene.env_width, u.x);
    let column_low = lights[base + column];
    let column_span = lights[base + column + 1u] - column_low;
    if row_span <= 0.0 || column_span <= 0.0 {
        result.pdf = 0.0;
        return result;
    }
    let uv = vec2<f32>(
        (f32(column) + clamp((u.x - column_low) / column_span, 0.0, 0.999999)) / f32(scene.env_width),
        (f32(row) + clamp((u.y - row_low) / row_span, 0.0, 0.999999)) / f32(scene.env_height),
    );
    result.dir = env_direction(uv);
    result.radiance = env_texel(vec2<u32>(column, row));
    let ring = max(sin(PI * uv.y), 1.0e-6);
    let cells = f32(scene.env_width) * f32(scene.env_height);
    result.pdf = scene.env_select * row_span * column_span * cells / (2.0 * PI * PI * ring);
    return result;
}

fn sample_quad(start: vec3<f32>, pick: f32, u: vec2<f32>) -> LightSample {
    var result: LightSample;
    let index = min(u32(pick * f32(scene.quad_count)), scene.quad_count - 1u);
    let point = quad_origin(index) + u.x * quad_u(index) + u.y * quad_v(index);
    let offset = point - start;
    let dist = length(offset);
    result.dir = offset / max(dist, 1.0e-20);
    result.dist = dist;
    result.radiance = quad_radiance(index);
    result.pdf = quad_pdf(index, result.dir, dist);
    result.light = index + 1u;
    return result;
}

// --------------------------------------------------------------- materials

fn ggx_d(h: vec3<f32>, alpha: f32) -> f32 {
    let a2 = alpha * alpha;
    let t = h.z * h.z * (a2 - 1.0) + 1.0;
    return a2 / (PI * t * t);
}

fn smith_lambda(w: vec3<f32>, alpha: f32) -> f32 {
    let c2 = w.z * w.z;
    let tan2 = max(1.0 - c2, 0.0) / max(c2, 1.0e-12);
    return 0.5 * (sqrt(1.0 + alpha * alpha * tan2) - 1.0);
}

// A half vector from the distribution of normals visible from `wo`
// (Dupuy and Benyoub 2023, sampling by spherical caps).
fn sample_visible_normal(wo: vec3<f32>, alpha: f32, u: vec2<f32>) -> vec3<f32> {
    let stretched = normalize(vec3<f32>(wo.xy * alpha, wo.z));
    let phi = 2.0 * PI * u.x;
    let z = (1.0 - u.y) * (1.0 + stretched.z) - stretched.z;
    let ring = sqrt(clamp(1.0 - z * z, 0.0, 1.0));
    let cap = vec3<f32>(ring * cos(phi), ring * sin(phi), z) + stretched;
    return normalize(vec3<f32>(cap.xy * alpha, max(cap.z, 1.0e-6)));
}

fn fresnel_dielectric(cosine: f32, eta: f32) -> f32 {
    let c = clamp(cosine, 0.0, 1.0);
    let sin2 = (1.0 - c * c) / (eta * eta);
    if sin2 >= 1.0 {
        return 1.0;
    }
    let ct = sqrt(1.0 - sin2);
    let rs = (c - eta * ct) / (c + eta * ct);
    let rp = (eta * c - ct) / (eta * c + ct);
    return 0.5 * (rs * rs + rp * rp);
}

fn pow5(x: f32) -> f32 {
    let x2 = x * x;
    return x2 * x2 * x;
}

// The F82-tint model of OpenPBR, times specular_weight.
fn fresnel_metal(cosine: f32, f0: vec3<f32>, tint: vec3<f32>, weight: f32) -> vec3<f32> {
    let mu = clamp(cosine, 0.0, 1.0);
    let edge = 1.0 / 7.0;
    let schlick = f0 + (vec3<f32>(1.0) - f0) * pow5(1.0 - mu);
    let schlick_edge = f0 + (vec3<f32>(1.0) - f0) * pow5(1.0 - edge);
    let shape = (mu * pow5(1.0 - mu) * (1.0 - mu)) / (edge * pow5(1.0 - edge) * (1.0 - edge));
    return weight * max(schlick - shape * (schlick_edge - tint * schlick_edge), vec3<f32>(0.0));
}

fn specular_albedo(material: u32, cosine: f32) -> f32 {
    let x = clamp(cosine, 0.0, 1.0) * 32.0 - 0.5;
    let low = u32(clamp(floor(x), 0.0, 31.0));
    let high = min(low + 1u, 31u);
    let blend = clamp(x - f32(low), 0.0, 1.0);
    return mix(materials[material].albedo[low], materials[material].albedo[high], blend);
}

// How often to sample the specular lobe instead of the diffuse one.
fn specular_choice(material: u32, wo: vec3<f32>) -> f32 {
    let m = materials[material];
    let reflected = specular_albedo(material, wo.z);
    let glossy = reflected * max(m.specular.r, max(m.specular.g, m.specular.b));
    let diffuse = (1.0 - reflected) * max(m.base.r, max(m.base.g, m.base.b));
    var dielectric = 1.0;
    if glossy + diffuse > 0.0 {
        dielectric = glossy / (glossy + diffuse);
    }
    return mix(dielectric, 1.0, m.base.a);
}

struct Bsdf {
    // The BSDF value without the cosine.
    f: vec3<f32>,
    // Density of sampling `wi` given `wo`.
    pdf: f32,
}

// Both directions are in the shading frame, where z is the normal.
fn evaluate(material: u32, wo: vec3<f32>, wi: vec3<f32>) -> Bsdf {
    var result: Bsdf;
    result.f = vec3<f32>(0.0);
    result.pdf = 0.0;
    if wo.z <= 0.0 || wi.z <= 0.0 {
        return result;
    }
    let m = materials[material];
    let alpha = m.surface.x;
    let h = normalize(wo + wi);
    let cosine = dot(wo, h);
    let d = ggx_d(h, alpha);
    let lambda_o = smith_lambda(wo, alpha);
    let lambda_i = smith_lambda(wi, alpha);
    let lobe = d / (4.0 * wo.z * wi.z * (1.0 + lambda_o + lambda_i));

    let reflected = fresnel_dielectric(cosine, m.surface.y);
    let transmitted = 1.0 - specular_albedo(material, wo.z);
    let dielectric = m.specular.rgb * reflected * lobe + m.base.rgb * transmitted / PI;
    let metal = fresnel_metal(cosine, m.base.rgb, m.specular.rgb, m.specular.a) * lobe;
    result.f = mix(dielectric, metal, m.base.a);

    let choice = specular_choice(material, wo);
    let glossy_pdf = d / (4.0 * wo.z * (1.0 + lambda_o));
    result.pdf = choice * glossy_pdf + (1.0 - choice) * wi.z / PI;
    return result;
}

// ------------------------------------------------- surfaces light passes

// Indices of refraction closer than this make no boundary.
const NO_BOUNDARY: f32 = 1.0e-4;

// The index of refraction on the far side of the surface over the one on the
// near side. `inside` says the path arrived at the back, from the medium.
fn across(material: u32, inside: bool) -> f32 {
    let eta = materials[material].surface.y;
    return select(eta, 1.0 / eta, inside);
}

// How often to take the boundary (reflect or refract by Fresnel) instead of
// the opaque parts. Seen from inside there is only the boundary.
fn boundary_choice(material: u32, inside: bool) -> f32 {
    let m = materials[material];
    return select(m.transmission.a * (1.0 - m.base.a), 1.0, inside);
}

// How often the opaque parts sample the specular lobe instead of the diffuse
// one. The diffuse base only gets what does not pass through.
fn opaque_specular_choice(material: u32, wo: vec3<f32>) -> f32 {
    let m = materials[material];
    let reflected = specular_albedo(material, wo.z);
    let glossy = reflected * max(m.specular.r, max(m.specular.g, m.specular.b));
    let diffuse = (1.0 - reflected) * (1.0 - m.transmission.a)
        * max(m.base.r, max(m.base.g, m.base.b));
    var dielectric = 1.0;
    if glossy + diffuse > 0.0 {
        dielectric = glossy / (glossy + diffuse);
    }
    return mix(dielectric, 1.0, m.base.a);
}

// A material with a transmission weight (Walter et al. 2007 for the
// refraction). `wo` is on the side the path arrived on, which is +z; `wi` may
// be on either side.
fn evaluate_through(material: u32, wo: vec3<f32>, wi: vec3<f32>, inside: bool) -> Bsdf {
    var result: Bsdf;
    result.f = vec3<f32>(0.0);
    result.pdf = 0.0;
    if wo.z <= 0.0 || wi.z == 0.0 {
        return result;
    }
    let m = materials[material];
    let alpha = m.surface.x;
    let ratio = across(material, inside);
    let weight = select(m.transmission.a, 1.0, inside);
    let metalness = select(m.base.a, 0.0, inside);
    let boundary = boundary_choice(material, inside);
    let lambda_o = smith_lambda(wo, alpha);
    let lambda_i = smith_lambda(wi, alpha);

    if wi.z > 0.0 {
        let h = normalize(wo + wi);
        let cosine = dot(wo, h);
        let d = ggx_d(h, alpha);
        let lobe = d / (4.0 * wo.z * wi.z * (1.0 + lambda_o + lambda_i));
        let reflected = fresnel_dielectric(cosine, ratio);
        // specular_color tints light that reflects off the outside only.
        let tint = select(m.specular.rgb, vec3<f32>(1.0), inside);
        let diffuse = (1.0 - weight) * (1.0 - specular_albedo(material, wo.z)) / PI;
        let dielectric = tint * reflected * lobe + m.base.rgb * diffuse;
        let metal = fresnel_metal(cosine, m.base.rgb, m.specular.rgb, m.specular.a) * lobe;
        result.f = mix(dielectric, metal, metalness);

        let choice = opaque_specular_choice(material, wo);
        let glossy_pdf = d / (4.0 * wo.z * (1.0 + lambda_o));
        result.pdf = glossy_pdf * (boundary * reflected + (1.0 - boundary) * choice)
            + (1.0 - boundary) * (1.0 - choice) * wi.z / PI;
        return result;
    }

    // Without a boundary the light goes straight on, which no pair of
    // directions chosen in advance can describe.
    if abs(ratio - 1.0) < NO_BOUNDARY {
        return result;
    }
    // The normal of the facets that refract `wo` into `wi`.
    var h = wo + wi * ratio;
    if dot(h, h) < 1.0e-12 {
        return result;
    }
    h = normalize(h);
    if h.z < 0.0 {
        h = -h;
    }
    let cos_o = dot(wo, h);
    let cos_i = dot(wi, h);
    if cos_o <= 0.0 || cos_i >= 0.0 {
        return result;
    }
    let passed = 1.0 - fresnel_dielectric(cos_o, ratio);
    let bend = cos_i + cos_o / ratio;
    let d = ggx_d(h, alpha);
    let spread = d * abs(cos_i) / (bend * bend);
    // Radiance narrows or widens with the square of the index it enters.
    result.f = (1.0 - metalness) * weight * m.transmission.rgb * passed * spread * cos_o
        / (abs(wi.z) * wo.z * (1.0 + lambda_o + lambda_i) * ratio * ratio);
    result.pdf = boundary * passed * spread * cos_o / (wo.z * (1.0 + lambda_o));
    return result;
}

struct Scattered {
    // In the shading frame. Zero if the sample found no direction.
    wi: vec3<f32>,
    // The light went straight through a surface without a boundary.
    straight: bool,
}

fn sample_through(material: u32, wo: vec3<f32>, u: vec3<f32>, inside: bool) -> Scattered {
    var result: Scattered;
    result.wi = vec3<f32>(0.0);
    result.straight = false;
    let alpha = materials[material].surface.x;
    let boundary = boundary_choice(material, inside);
    if u.z < boundary {
        let ratio = across(material, inside);
        if abs(ratio - 1.0) < NO_BOUNDARY {
            result.wi = -wo;
            result.straight = true;
            return result;
        }
        let h = sample_visible_normal(wo, alpha, u.xy);
        // A rough facet can reflect below the surface or refract above it.
        // `evaluate_through` gives each side to one of the two, so a
        // direction that lands on the other one's side is not a sample.
        if u.z < boundary * fresnel_dielectric(dot(wo, h), ratio) {
            let wi = reflect(-wo, h);
            if wi.z > 0.0 {
                result.wi = wi;
            }
        } else {
            let wi = refract(-wo, h, 1.0 / ratio);
            if wi.z < 0.0 {
                result.wi = wi;
            }
        }
        return result;
    }
    let rest = (u.z - boundary) / (1.0 - boundary);
    if rest < opaque_specular_choice(material, wo) {
        let h = sample_visible_normal(wo, alpha, u.xy);
        result.wi = reflect(-wo, h);
        return result;
    }
    let radius = sqrt(u.x);
    let phi = 2.0 * PI * u.y;
    result.wi = vec3<f32>(radius * cos(phi), radius * sin(phi), sqrt(max(1.0 - u.x, 0.0)));
    return result;
}

// The share of light left after `distance` in the medium of `material`. A
// negative distance is a path that left the scene, which is infinitely far.
fn left_after(material: u32, distance: f32) -> vec3<f32> {
    let absorption = materials[material].absorption.rgb;
    if distance < 0.0 || distance >= INF {
        return select(vec3<f32>(1.0), vec3<f32>(0.0), absorption > vec3<f32>(0.0));
    }
    return exp(-absorption * distance);
}

fn sample_bsdf(material: u32, wo: vec3<f32>, u: vec3<f32>) -> vec3<f32> {
    if u.z < specular_choice(material, wo) {
        let h = sample_visible_normal(wo, materials[material].surface.x, u.xy);
        return reflect(-wo, h);
    }
    let radius = sqrt(u.x);
    let phi = 2.0 * PI * u.y;
    return vec3<f32>(radius * cos(phi), radius * sin(phi), sqrt(max(1.0 - u.x, 0.0)));
}

// ------------------------------------------------------------------ shading

fn power_heuristic(a: f32, b: f32) -> f32 {
    let a2 = a * a;
    let b2 = b * b;
    if a2 + b2 <= 0.0 {
        return 0.0;
    }
    return a2 / (a2 + b2);
}

// How much of light found by following the path counts, given the density
// `light_pdf` with which the previous vertex could have sampled it directly.
fn hit_weight(path_pdf: f32, light_pdf: f32) -> f32 {
    if path_pdf < 0.0 || frame.sampling == SAMPLING_BSDF {
        return 1.0;
    }
    if frame.sampling == SAMPLING_LIGHT {
        return 0.0;
    }
    return power_heuristic(path_pdf, light_pdf);
}

// Rotates a direction into world space with the normal matrix of the
// instance, the transpose of world-to-object.
fn normal_to_world(inst: Instance, n: vec3<f32>) -> vec3<f32> {
    return normalize(inst.row0.xyz * n.x + inst.row1.xyz * n.y + inst.row2.xyz * n.z);
}

fn finite(color: vec3<f32>) -> bool {
    return all(color >= vec3<f32>(0.0)) && all(color < vec3<f32>(1.0e30));
}

// ------------------------------------------------------------------ kernels

@compute @workgroup_size(64)
fn generate(@builtin(global_invocation_id) id: vec3<u32>) {
    let slot = id.x;
    if slot >= frame.tile_count {
        return;
    }
    // A batch is a run of the sequence that goes through every pixel once
    // per sample, so it may end one sample and start the next.
    let total = frame.width * frame.height;
    let place = frame.tile_start + slot;
    let pixel = place % total;
    var rng = seed(pixel, frame.sample_index + place / total, frame.seed);
    let x = (f32(pixel % frame.width) + rand(&rng)) / f32(frame.width);
    let y = (f32(pixel / frame.width) + rand(&rng)) / f32(frame.height);
    let across = 2.0 * x - 1.0;
    let down = 1.0 - 2.0 * y;
    var path: Path;
    path.origin = frame.cam_origin;
    path.t = -1.0;
    path.dir = normalize(frame.cam_forward + across * frame.cam_right + down * frame.cam_up);
    path.pixel = pixel;
    path.throughput = vec3<f32>(1.0);
    path.pdf = -1.0;
    path.radiance = vec3<f32>(0.0);
    path.rng = rng;
    path.shadow_origin = vec3<f32>(0.0);
    path.shadow_t = 0.0;
    path.shadow_dir = vec3<f32>(0.0);
    path.bounce = 0u;
    path.shadow_color = vec3<f32>(0.0);
    path.instance = NONE;
    path.bary = vec2<f32>(0.0);
    path.tri = 0u;
    path.shadow_light = 0u;
    paths[slot] = path;
    queues.items[slot] = slot;
}

@compute @workgroup_size(1)
fn plan() {
    let count = atomicLoad(&queues.counts[segment.bounce & 1u]);
    dispatch[0] = (count + GROUP - 1u) / GROUP;
    dispatch[1] = 1u;
    dispatch[2] = 1u;
}

@compute @workgroup_size(64)
fn intersect(@builtin(global_invocation_id) id: vec3<u32>) {
    let current = segment.bounce & 1u;
    if id.x >= atomicLoad(&queues.counts[current]) {
        return;
    }
    let slot = queues.items[current * frame.capacity + id.x];
    var hit: Hit;
    hit.t = INF;
    hit.instance = NONE;
    hit.tri = 0u;
    hit.bary = vec2<f32>(0.0);
    if scene.instance_count > 0u {
        hit = trace(paths[slot].origin, paths[slot].dir, INF, false, 0u);
    }
    if hit.instance == NONE {
        paths[slot].t = -1.0;
    } else {
        paths[slot].t = hit.t;
    }
    paths[slot].instance = hit.instance;
    paths[slot].tri = hit.tri;
    paths[slot].bary = hit.bary;
}

@compute @workgroup_size(64)
fn shade(@builtin(global_invocation_id) id: vec3<u32>) {
    let current = segment.bounce & 1u;
    if id.x >= atomicLoad(&queues.counts[current]) {
        return;
    }
    let slot = queues.items[current * frame.capacity + id.x];
    var path = paths[slot];
    path.shadow_t = 0.0;

    // The medium the path has just crossed takes its share first.
    let within = path.bounce >> 8u;
    if within != 0u {
        path.throughput *= left_after(within - 1u, path.t);
    }

    if path.t < 0.0 {
        if scene.env_kind != ENV_NONE {
            let weight = hit_weight(path.pdf, env_pdf(path.dir));
            path.radiance += path.throughput * env_radiance(path.dir) * weight;
        }
        paths[slot] = path;
        return;
    }

    let inst = instances[path.instance];
    let material = inst.material;
    let corners = positions[path.tri];
    let object_normal = cross(corners.b.xyz - corners.a.xyz, corners.c.xyz - corners.a.xyz);
    let front = normal_to_world(inst, object_normal);

    let light = materials[material].surface.z;
    if light > 0.5 {
        if dot(front, path.dir) < 0.0 {
            let index = u32(light) - 1u;
            let weight = hit_weight(path.pdf, quad_pdf(index, path.dir, path.t));
            path.radiance += path.throughput * materials[material].emission.rgb * weight;
        }
        paths[slot] = path;
        return;
    }

    // Surfaces are two-sided: the frame faces the side the ray arrived on.
    // Only a material that light passes through tells its back from its
    // front: the back is the inside of its medium.
    let through = materials[material].transmission.a > 0.0;
    let inside = through && dot(front, path.dir) > 0.0;
    let geometric = select(front, -front, dot(front, path.dir) > 0.0);
    let corner_normals = normals[path.tri];
    let w = 1.0 - path.bary.x - path.bary.y;
    let smooth_normal = corner_normals.a.xyz * w + corner_normals.b.xyz * path.bary.x
        + corner_normals.c.xyz * path.bary.y;
    var shading = normal_to_world(inst, smooth_normal);
    if dot(shading, geometric) < 0.0 {
        shading = -shading;
    }
    let sign_z = select(-1.0, 1.0, shading.z >= 0.0);
    let a = -1.0 / (sign_z + shading.z);
    let b = shading.x * shading.y * a;
    let tangent = vec3<f32>(1.0 + sign_z * shading.x * shading.x * a, sign_z * b, -sign_z * shading.x);
    let bitangent = vec3<f32>(b, sign_z + shading.y * shading.y * a, -shading.y);

    let out_world = -path.dir;
    var wo = vec3<f32>(dot(out_world, tangent), dot(out_world, bitangent), dot(out_world, shading));
    // A smooth normal can put the viewer just below the shading horizon.
    wo = normalize(vec3<f32>(wo.xy, max(wo.z, 1.0e-4)));

    let position = path.origin + path.t * path.dir;
    let scale = max(1.0, max(abs(position.x), max(abs(position.y), abs(position.z))));
    let above = position + geometric * (1.0e-4 * scale);
    let below = position - geometric * (1.0e-4 * scale);

    var rng = path.rng;
    let scatterings = path.bounce & 0xffu;
    let more = scatterings < frame.max_bounces;
    let lit = scene.env_kind != ENV_NONE || scene.quad_count > 0u;

    if more && lit && frame.sampling != SAMPLING_BSDF {
        let pick = rand(&rng);
        let u = vec2<f32>(rand(&rng), rand(&rng));
        var sampled: LightSample;
        if pick < scene.env_select {
            sampled = sample_env(u);
        } else {
            let rescaled = (pick - scene.env_select) / max(1.0 - scene.env_select, 1.0e-6);
            sampled = sample_quad(position, rescaled, u);
        }
        let wi = vec3<f32>(dot(sampled.dir, tangent), dot(sampled.dir, bitangent), dot(sampled.dir, shading));
        let side = dot(sampled.dir, geometric);
        let near = wi.z > 0.0 && side > 0.0;
        let far = through && wi.z < 0.0 && side < 0.0;
        if sampled.pdf > 0.0 && (near || far) {
            var bsdf: Bsdf;
            if through {
                bsdf = evaluate_through(material, wo, wi, inside);
            } else {
                bsdf = evaluate(material, wo, wi);
            }
            var weight = 1.0;
            if frame.sampling == SAMPLING_MIS {
                weight = power_heuristic(sampled.pdf, bsdf.pdf);
            }
            var color = path.throughput * bsdf.f * sampled.radiance * (abs(wi.z) * weight / sampled.pdf);
            // The medium on the way to the light takes its share as well.
            var crossed = within;
            if far {
                crossed = select(material + 1u, 0u, inside);
            }
            if crossed != 0u {
                color *= left_after(crossed - 1u, sampled.dist);
            }
            if finite(color) && max(color.r, max(color.g, color.b)) > 0.0 {
                path.shadow_origin = select(below, above, near);
                path.shadow_dir = sampled.dir;
                path.shadow_t = min(sampled.dist * 0.9999, INF);
                path.shadow_color = color;
                path.shadow_light = sampled.light;
            }
        }
    }

    var alive = false;
    if more {
        let u = vec3<f32>(rand(&rng), rand(&rng), rand(&rng));
        var wi: vec3<f32>;
        var straight = false;
        if through {
            let scattered = sample_through(material, wo, u, inside);
            wi = scattered.wi;
            straight = scattered.straight;
        } else {
            wi = sample_bsdf(material, wo, u);
        }
        var world = tangent * wi.x + bitangent * wi.y + shading * wi.z;
        if straight {
            world = path.dir;
        }
        let side = dot(world, geometric);
        let near = wi.z > 0.0 && side > 0.0;
        let far = through && wi.z < 0.0 && side < 0.0;
        if near || far {
            var bsdf: Bsdf;
            var throughput: vec3<f32>;
            if straight {
                // Nothing else could have chosen this direction, so light
                // found along it counts in full, as for a camera ray.
                bsdf.pdf = 1.0;
                throughput = path.throughput * materials[material].transmission.rgb;
            } else {
                if through {
                    bsdf = evaluate_through(material, wo, wi, inside);
                } else {
                    bsdf = evaluate(material, wo, wi);
                }
                throughput = path.throughput * bsdf.f * (abs(wi.z) / max(bsdf.pdf, 1.0e-30));
            }
            var carried = max(throughput.r, max(throughput.g, throughput.b));
            if bsdf.pdf > 0.0 && finite(throughput) && scatterings >= ROULETTE_AFTER && carried < 1.0 {
                if rand(&rng) < carried {
                    throughput /= carried;
                } else {
                    carried = 0.0;
                }
            }
            if bsdf.pdf > 0.0 && finite(throughput) && carried > 0.0 {
                path.throughput = throughput;
                path.pdf = select(bsdf.pdf, -1.0, straight);
                path.origin = select(below, above, near);
                path.dir = world;
                if far {
                    // Through the front the path enters this material's
                    // medium; through the back it leaves every medium.
                    let entered = select(material + 1u, 0u, inside);
                    path.bounce = scatterings | (entered << 8u);
                }
                path.bounce += 1u;
                alive = true;
            }
        }
    }
    path.rng = rng;
    paths[slot] = path;
    if alive {
        let next = 1u - current;
        let place = atomicAdd(&queues.counts[next], 1u);
        queues.items[next * frame.capacity + place] = slot;
    }
}

@compute @workgroup_size(64)
fn shadow(@builtin(global_invocation_id) id: vec3<u32>) {
    let current = segment.bounce & 1u;
    if id.x >= atomicLoad(&queues.counts[current]) {
        return;
    }
    let slot = queues.items[current * frame.capacity + id.x];
    let reach = paths[slot].shadow_t;
    if reach <= 0.0 {
        return;
    }
    let hit = trace(
        paths[slot].shadow_origin,
        paths[slot].shadow_dir,
        reach,
        true,
        paths[slot].shadow_light,
    );
    if hit.instance == NONE {
        paths[slot].radiance += paths[slot].shadow_color;
    }
    paths[slot].shadow_t = 0.0;
}

@compute @workgroup_size(64)
fn resolve(@builtin(global_invocation_id) id: vec3<u32>) {
    // One invocation per pixel of the batch. It adds the samples the batch
    // has for that pixel one by one in order, so the sum does not depend on
    // how the samples were split into batches.
    let total = frame.width * frame.height;
    let slot = id.x;
    if slot >= min(frame.tile_count, total) {
        return;
    }
    let pixel = paths[slot].pixel;
    var sum = accum[pixel];
    for (var at = slot; at < frame.tile_count; at += total) {
        let radiance = paths[at].radiance;
        if finite(radiance) {
            sum += vec4<f32>(radiance, 1.0);
        } else {
            sum.w += 1.0;
        }
    }
    accum[pixel] = sum;
}
