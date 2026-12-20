// Per-realization mean & cutoff fraction reduction (1 workgroup per realization).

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
@group(0) @binding(3) var<storage, read_write> real_mean: array<f32>;
@group(0) @binding(4) var<storage, read_write> real_above: array<f32>;

var<workgroup> wg_sum_hi: array<f32, 256>;
var<workgroup> wg_sum_lo: array<f32, 256>;
var<workgroup> wg_cnt: array<u32, 256>;

fn load_value(node: u32, b: u32) -> f32 {
    if params.node_major != 0u {
        return values[node * params.batch + b];
    }
    return values[b * params.n_nodes + node];
}

@compute @workgroup_size(256, 1, 1)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let b = wid.x;
    let tid = lid.x;
    if b >= params.batch {
        return;
    }
    let n = params.n_nodes;
    var acc = vec2<f32>(0.0f, 0.0f);
    for (var i: u32 = tid; i < n; i = i + 256u) {
        acc = df_add(acc, load_value(i, b));
    }
    wg_sum_hi[tid] = acc.x;
    wg_sum_lo[tid] = acc.y;
    workgroupBarrier();
    for (var stride: u32 = 128u; stride > 0u; stride = stride >> 1u) {
        if tid < stride {
            var a = vec2<f32>(wg_sum_hi[tid], wg_sum_lo[tid]);
            a = df_add(a, wg_sum_hi[tid + stride]);
            a = df_add(a, wg_sum_lo[tid + stride]);
            wg_sum_hi[tid] = a.x;
            wg_sum_lo[tid] = a.y;
        }
        workgroupBarrier();
    }
    let r = params.real_offset + b;
    if tid == 0u {
        real_mean[r] = (wg_sum_hi[0] + wg_sum_lo[0]) / f32(n);
    }

    for (var c: u32 = 0u; c < params.n_cutoffs; c = c + 1u) {
        let cut = cutoffs[c];
        var cnt: u32 = 0u;
        for (var i: u32 = tid; i < n; i = i + 256u) {
            if load_value(i, b) >= cut {
                cnt = cnt + 1u;
            }
        }
        wg_cnt[tid] = cnt;
        workgroupBarrier();
        for (var stride: u32 = 128u; stride > 0u; stride = stride >> 1u) {
            if tid < stride {
                wg_cnt[tid] = wg_cnt[tid] + wg_cnt[tid + stride];
            }
            workgroupBarrier();
        }
        if tid == 0u {
            real_above[c * params.total_reals + r] = f32(wg_cnt[0]) / f32(n);
        }
        workgroupBarrier();
    }
}
