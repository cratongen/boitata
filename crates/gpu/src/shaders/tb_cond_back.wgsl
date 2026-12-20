// Fused conditioning SpMM + NormalScoreTable back-transform (in-place on `field`).
// Expects `normal_score.wgsl` prepended.

struct TbCondParams {
    n_targets: u32,
    n_data: u32,
    batch: u32,
    has_domains: u32,
};

@group(0) @binding(0) var<uniform> params: TbCondParams;
@group(0) @binding(1) var<storage, read> data_scores: array<f32>;
@group(0) @binding(2) var<storage, read> at_data: array<f32>;
@group(0) @binding(3) var<storage, read> csr_offsets: array<u32>;
@group(0) @binding(4) var<storage, read> csr_datums: array<u32>;
@group(0) @binding(5) var<storage, read> csr_weights: array<f32>;
@group(0) @binding(6) var<storage, read> target_domains: array<u32>;
@group(0) @binding(7) var<storage, read> ns_domains: array<NormalScoreDomain>;
@group(0) @binding(8) var<storage, read> ns_scores: array<f32>;
@group(0) @binding(9) var<storage, read> ns_values: array<f32>;
@group(0) @binding(10) var<storage, read_write> field: array<f32>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x + gid.z * 4194240u;
    let b = gid.y;
    if i >= params.n_targets || b >= params.batch {
        return;
    }
    let start = csr_offsets[i];
    let end = csr_offsets[i + 1u];
    let data_base = b * params.n_data;
    var rk = 0.0f;
    for (var j: u32 = start; j < end; j = j + 1u) {
        let d = csr_datums[j];
        let residual = data_scores[d] - at_data[data_base + d];
        rk = fma(csr_weights[j], residual, rk);
    }
    let idx = b * params.n_targets + i;
    let score = field[idx] + rk;
    var dom_idx: u32 = 0u;
    if params.has_domains != 0u {
        dom_idx = target_domains[i];
    }
    field[idx] = nscore_back(ns_domains[dom_idx], score);
}
