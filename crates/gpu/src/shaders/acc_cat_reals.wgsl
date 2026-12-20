// Per-realization category proportions (1 workgroup per realization `b`).
// Reads node-major packed u32 (4 u8 realizations per word). Supports up to 32 categories.

struct CatRealParams {
    n_nodes: u32,
    batch: u32,
    n_categories: u32,
    words_per_node: u32,
    real_offset: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};

@group(0) @binding(0) var<uniform> params: CatRealParams;
@group(0) @binding(1) var<storage, read> packed_cats: array<u32>;
@group(0) @binding(2) var<storage, read_write> real_props: array<f32>;

var<workgroup> wg_counts: array<u32, 256>;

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
    let k = params.n_categories;
    let n = params.n_nodes;
    let word_col = b >> 2u;
    let shift = (b & 3u) * 8u;
    let stride = params.words_per_node;
    let r = params.real_offset + b;

    // Single pass over packed_cats into thread-local counters (supports up to 32 categories).
    var local_cnt: array<u32, 32>;
    for (var c: u32 = 0u; c < k; c = c + 1u) {
        local_cnt[c] = 0u;
    }
    for (var i: u32 = tid; i < n; i = i + 256u) {
        let word = packed_cats[i * stride + word_col];
        let cat = (word >> shift) & 0xFFu;
        if cat < k {
            local_cnt[cat] = local_cnt[cat] + 1u;
        }
    }
    for (var c: u32 = 0u; c < k; c = c + 1u) {
        wg_counts[tid] = local_cnt[c];
        workgroupBarrier();
        for (var s: u32 = 128u; s > 0u; s = s >> 1u) {
            if tid < s {
                wg_counts[tid] = wg_counts[tid] + wg_counts[tid + s];
            }
            workgroupBarrier();
        }
        if tid == 0u {
            real_props[r * k + c] = f32(wg_counts[0]) / f32(n);
        }
        workgroupBarrier();
    }
}
