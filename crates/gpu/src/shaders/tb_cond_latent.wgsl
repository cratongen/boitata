// Conditioning SpMM for a turning-bands latent Gaussian field (in-place on `field`),
// using per-realization site-major Gibbs data values `gibbs_data[d * batch + b]`.

struct TbCondLatentParams {
    n_targets: u32,
    n_data: u32,
    batch: u32,
    _pad: u32,
};

@group(0) @binding(0) var<uniform> params: TbCondLatentParams;
@group(0) @binding(1) var<storage, read> gibbs_data: array<f32>;
@group(0) @binding(2) var<storage, read> at_data: array<f32>;
@group(0) @binding(3) var<storage, read> csr_offsets: array<u32>;
@group(0) @binding(4) var<storage, read> csr_datums: array<u32>;
@group(0) @binding(5) var<storage, read> csr_weights: array<f32>;
@group(0) @binding(6) var<storage, read_write> field: array<f32>;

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
    let batch = params.batch;
    var rk = 0.0f;
    for (var j: u32 = start; j < end; j = j + 1u) {
        let d = csr_datums[j];
        let residual = gibbs_data[d * batch + b] - at_data[data_base + d];
        rk = fma(csr_weights[j], residual, rk);
    }
    let idx = b * params.n_targets + i;
    field[idx] = field[idx] + rk;
}
