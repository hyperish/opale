// Where rays hit with the adapter's hardware ray tracing (`Tracing::Hardware`).
// `tracer.rs` compiles this file after `kernels.wgsl`, with
// `enable wgpu_ray_query;` in front of the module, in place of
// `trace_compute.wgsl`, and `trace` means the same in both. The instance is
// the index into `instances`, which the engine puts in each TLAS instance's
// custom data. The triangle is the index into `positions`: a mesh's BLAS is
// built from the mesh's run of `positions`, so it is the BLAS's own triangle
// index plus the run's start, `Instance.first`. The barycentric coordinates
// weigh the second and third corner, as on the compute path.
//
// Every geometry is opaque and no query looks at candidates. ThreeRT's notes
// report hits lost on Metal in the candidate loop of non-opaque geometry.

@group(0) @binding(6) var structure: acceleration_structure;

// The nearest hit within `far`, or any hit when `first_hit` is set. `skip`
// has nothing to do here. A shadow ray ends just before the point it aims at
// on a light (`shade` passes 0.9999 of the distance from the ray's own
// origin), and a light is a flat quad, so the ray cannot meet that light
// before it ends. Other lights block it, as on the compute path.
fn trace(origin: vec3<f32>, dir: vec3<f32>, far: f32, first_hit: bool, skip: u32) -> Hit {
    var hit: Hit;
    hit.t = far;
    hit.instance = NONE;
    hit.tri = 0u;
    hit.bary = vec2<f32>(0.0);
    var flags = RAY_FLAG_FORCE_OPAQUE;
    if first_hit {
        flags |= RAY_FLAG_TERMINATE_ON_FIRST_HIT;
    }
    var query: ray_query;
    rayQueryInitialize(&query, structure, RayDesc(flags, 0xffu, 0.0, far, origin, dir));
    rayQueryProceed(&query);
    let found = rayQueryGetCommittedIntersection(&query);
    if found.kind != RAY_QUERY_INTERSECTION_NONE {
        hit.t = found.t;
        hit.instance = found.instance_custom_data;
        hit.tri = instances[found.instance_custom_data].first + found.primitive_index;
        hit.bary = found.barycentrics;
    }
    return hit;
}
