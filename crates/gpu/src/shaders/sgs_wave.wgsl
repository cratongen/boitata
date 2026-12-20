// One topological wave of Shared-Path SGS across `batch` realizations
// in node-major `scores[node * batch + b]` layout.
// Expects `philox.wgsl` prepended.

struct SgsWaveParams {
    wave_len: u32,
    batch: u32,
    real_start: u32,
    has_collocated: u32,
    collocated_rows: u32,
    n_nodes: u32,
    corr: f32,
    sill: f32,
};

@group(0) @binding(0) var<uniform> params: SgsWaveParams;
@group(0) @binding(1) var<storage, read> wave_nodes: array<u32>;
@group(0) @binding(2) var<storage, read> plan_offsets: array<u32>;
@group(0) @binding(3) var<storage, read> plan_nbrs: array<u32>;
@group(0) @binding(4) var<storage, read> plan_weights: array<f32>;
@group(0) @binding(5) var<storage, read> plan_constants: array<f32>;
@group(0) @binding(6) var<storage, read> plan_variances: array<f32>;
@group(0) @binding(7) var<storage, read> keys: array<vec2<u32>>;
@group(0) @binding(8) var<storage, read> collocated_scores: array<f32>;
@group(0) @binding(9) var<storage, read_write> scores: array<f32>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let b = gid.x;
    let w_idx = gid.y + gid.z * 65535u;
    if b >= params.batch || w_idx >= params.wave_len {
        return;
    }
    let m = wave_nodes[w_idx];
    let off0 = plan_offsets[w_idx];
    let off1 = plan_offsets[w_idx + 1u];

    var mean = plan_constants[w_idx];
    for (var j: u32 = off0; j < off1; j = j + 1u) {
        let nbr = plan_nbrs[j];
        mean = fma(plan_weights[j], scores[nbr * params.batch + b], mean);
    }

    var variance = plan_variances[w_idx];
    if params.has_collocated != 0u {
        let row = (params.real_start + b) % params.collocated_rows;
        let y2 = collocated_scores[row * params.n_nodes + m];
        let r = params.corr;
        let sill = params.sill;
        let denom = sill - r * r * (sill - variance);
        if denom <= 0.0f {
            variance = 0.0f;
        } else {
            let mu = r * variance / denom;
            let shrink = 1.0f - r * mu;
            mean = shrink * mean + mu * y2;
            variance = max(shrink * variance, 0.0f);
        }
    }

    let z = philox_normals(vec4<u32>(m, 0u, 0u, 4u), keys[b]).x;
    scores[m * params.batch + b] = mean + sqrt(max(variance, 0.0f)) * z;
}
