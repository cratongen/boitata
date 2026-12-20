// Linear multivariate back-transform `x_v = mean[v] + sum_j inv[v * p + j] * f_j`
// for one output variable `var_idx` across `(target, batch)` in VRAM.

struct MvBackParams {
    n_targets: u32,
    batch: u32,
    n_factors: u32,
    var_idx: u32,
    mean_v: f32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
};

@group(0) @binding(0) var<uniform> params: MvBackParams;
@group(0) @binding(1) var<storage, read> inv_row: array<f32>;
@group(0) @binding(2) var<storage, read> factors: array<f32>;
@group(0) @binding(3) var<storage, read_write> out_var: array<f32>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x + gid.z * 4194240u;
    let b = gid.y;
    if i >= params.n_targets || b >= params.batch {
        return;
    }
    let stride = params.batch * params.n_targets;
    let offset = b * params.n_targets + i;
    var acc = params.mean_v;
    for (var j: u32 = 0u; j < params.n_factors; j = j + 1u) {
        acc = fma(inv_row[j], factors[j * stride + offset], acc);
    }
    out_var[offset] = acc;
}
