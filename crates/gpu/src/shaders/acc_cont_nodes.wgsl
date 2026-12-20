// Continuous node-wise summary accumulator (mean, shifted variance, cutoffs).

struct ContAccParams {
    n_nodes: u32,
    batch: u32,
    n_cutoffs: u32,
    node_major: u32,
    first_batch: u32,
    real_offset: u32,
    total_reals: u32,
    _pad: u32,
};

fn df_add(a: vec2<f32>, b: f32) -> vec2<f32> {
    let s = a.x + b;
    let v = s - a.x;
    let e = (a.x - (s - v)) + (b - v);
    let lo = a.y + e;
    let hi = s + lo;
    return vec2<f32>(hi, lo - (hi - s));
}

@group(0) @binding(0) var<uniform> params: ContAccParams;
@group(0) @binding(1) var<storage, read> values: array<f32>;
@group(0) @binding(2) var<storage, read> cutoffs: array<f32>;
@group(0) @binding(3) var<storage, read_write> ref_val: array<f32>;
@group(0) @binding(4) var<storage, read_write> sum_df: array<vec2<f32>>;
@group(0) @binding(5) var<storage, read_write> sum_sq_df: array<vec2<f32>>;
@group(0) @binding(6) var<storage, read_write> count_above: array<u32>;
@group(0) @binding(7) var<storage, read_write> sum_above_df: array<vec2<f32>>;

fn load_value(node: u32, b: u32) -> f32 {
    if params.node_major != 0u {
        return values[node * params.batch + b];
    }
    return values[b * params.n_nodes + node];
}

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let node = gid.x + gid.y * 4194240u;
    if node >= params.n_nodes {
        return;
    }
    var r = ref_val[node];
    if params.first_batch != 0u {
        r = load_value(node, 0u);
        ref_val[node] = r;
    }
    var s1 = sum_df[node];
    var s2 = sum_sq_df[node];
    let nc = params.n_cutoffs;
    var loc_cnt: array<u32, 8>;
    var loc_sum: array<vec2<f32>, 8>;
    let fast_c = min(nc, 8u);
    for (var c: u32 = 0u; c < fast_c; c = c + 1u) {
        let idx = c * params.n_nodes + node;
        loc_cnt[c] = count_above[idx];
        loc_sum[c] = sum_above_df[idx];
    }
    for (var b: u32 = 0u; b < params.batch; b = b + 1u) {
        let v = load_value(node, b);
        let d = v - r;
        s1 = df_add(s1, d);
        s2 = df_add(s2, d * d);
        for (var c: u32 = 0u; c < fast_c; c = c + 1u) {
            if v >= cutoffs[c] {
                loc_cnt[c] = loc_cnt[c] + 1u;
                loc_sum[c] = df_add(loc_sum[c], v);
            }
        }
        for (var c: u32 = 8u; c < nc; c = c + 1u) {
            if v >= cutoffs[c] {
                let idx = c * params.n_nodes + node;
                count_above[idx] = count_above[idx] + 1u;
                sum_above_df[idx] = df_add(sum_above_df[idx], v);
            }
        }
    }
    for (var c: u32 = 0u; c < fast_c; c = c + 1u) {
        let idx = c * params.n_nodes + node;
        count_above[idx] = loc_cnt[c];
        sum_above_df[idx] = loc_sum[c];
    }
    sum_df[node] = s1;
    sum_sq_df[node] = s2;
}
