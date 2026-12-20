// Evaluates one structure's bands onto `n_pts` points for `batch` realizations.
// Expects `philox.wgsl` prepended.

struct TbEvalParams {
    n_pts: u32,
    n_bands: u32,
    n_band_nodes: u32,
    batch: u32,
    inv_step: f32,
    weight: f32,
    nugget_scale: f32,
    struct_scale: f32,
    first_struct: u32,
    last_struct: u32,
    point_offset: u32,
    stream_tag: u32,
};

@group(0) @binding(0) var<uniform> params: TbEvalParams;
@group(0) @binding(1) var<storage, read> pts: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> dirs: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> bands: array<f32>;
@group(0) @binding(4) var<storage, read> keys: array<vec2<u32>>;
@group(0) @binding(5) var<storage, read_write> out_field: array<f32>;

var<workgroup> shared_dirs: array<vec4<f32>, 64>;

@compute @workgroup_size(64, 1, 1)
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let p = gid.x + gid.z * 4194240u;
    let b = gid.y;
    let in_bounds = p < params.n_pts && b < params.batch;
    var q = vec3<f32>(0.0f);
    if in_bounds {
        q = pts[p].xyz;
    }
    let n_bands = params.n_bands;
    let n_band_nodes = params.n_band_nodes;
    let max_idx = n_band_nodes - 2u;
    let inv_step = params.inv_step;
    let dir_base = b * n_bands;
    let band_batch_base = b * n_bands * n_band_nodes;

    var part = 0.0f;
    for (var tile: u32 = 0u; tile < n_bands; tile = tile + 64u) {
        let local_band = tile + lid.x;
        if local_band < n_bands {
            shared_dirs[lid.x] = dirs[dir_base + local_band];
        }
        workgroupBarrier();
        if in_bounds {
            let tile_end = min(64u, n_bands - tile);
            for (var t: u32 = 0u; t < tile_end; t = t + 1u) {
                let d = shared_dirs[t];
                let x = max((dot(q, d.xyz) - d.w) * inv_step, 0.0f);
                let i0 = min(u32(floor(x)), max_idx);
                let frac = x - f32(i0);
                let idx = band_batch_base + (tile + t) * n_band_nodes + i0;
                part = part + mix(bands[idx], bands[idx + 1u], frac);
            }
        }
        workgroupBarrier();
    }

    if !in_bounds {
        return;
    }
    let out_idx = b * params.n_pts + p;
    var total = params.weight * part;
    if params.first_struct == 0u {
        total = out_field[out_idx] + total;
    }
    if params.last_struct != 0u {
        total = total * params.struct_scale;
        if params.nugget_scale > 0.0f {
            let q0 = q + vec3<f32>(0.0f);
            let z = philox_normals(
                vec4<u32>(bitcast<u32>(q0.x), bitcast<u32>(q0.y), bitcast<u32>(q0.z), 3u),
                keys[b],
            );
            total = fma(z.x, params.nugget_scale, total);
        }
    }
    out_field[out_idx] = total;
}
