// In-place normal-score back-transform for node-major SGS `scores[node * batch + b]`,
// honoring hard datum grades at centroid-coincident nodes.
// Expects `normal_score.wgsl` prepended.

struct SgsBackParams {
    total: u32,
    batch: u32,
    has_domains: u32,
    has_on_datum: u32,
};

@group(0) @binding(0) var<uniform> params: SgsBackParams;
@group(0) @binding(1) var<storage, read> target_domains: array<u32>;
@group(0) @binding(2) var<storage, read> ns_domains: array<NormalScoreDomain>;
@group(0) @binding(3) var<storage, read> ns_scores: array<f32>;
@group(0) @binding(4) var<storage, read> ns_values: array<f32>;
@group(0) @binding(5) var<storage, read> on_datum_flag: array<u32>;
@group(0) @binding(6) var<storage, read> on_datum_grade: array<f32>;
@group(0) @binding(7) var<storage, read_write> scores: array<f32>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.y * 4194240u + gid.x;
    if idx >= params.total {
        return;
    }
    let node = idx / params.batch;
    if params.has_on_datum != 0u && on_datum_flag[node] != 0u {
        scores[idx] = on_datum_grade[node];
        return;
    }
    var dom_idx: u32 = 0u;
    if params.has_domains != 0u {
        dom_idx = target_domains[node];
    }
    scores[idx] = nscore_back(ns_domains[dom_idx], scores[idx]);
}
