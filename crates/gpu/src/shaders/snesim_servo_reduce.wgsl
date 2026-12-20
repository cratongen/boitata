// Deterministic post-wave servosystem reduction (1 workgroup of 256 threads per realization).

struct ServoReduceParams {
    wave_len: u32,
    batch: u32,
    words_per_node: u32,
    n_categories: u32,
};

@group(0) @binding(0) var<uniform> params: ServoReduceParams;
@group(0) @binding(1) var<storage, read> wave_nodes: array<u32>;
@group(0) @binding(2) var<storage, read> grid: array<u32>;
@group(0) @binding(3) var<storage, read_write> servo_informed: array<u32>;

var<workgroup> wg_cnt: array<u32, 256>;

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
    let word = b >> 2u;
    let shift = (b & 3u) * 8u;

    var local_cnt: array<u32, 16>;
    for (var c: u32 = 0u; c < 16u; c = c + 1u) {
        local_cnt[c] = 0u;
    }

    for (var i: u32 = tid; i < params.wave_len; i = i + 256u) {
        let node = wave_nodes[i];
        let packed = grid[node * params.words_per_node + word];
        let cat = (packed >> shift) & 0xFFu;
        if cat < k {
            local_cnt[cat] = local_cnt[cat] + 1u;
        }
    }

    for (var c: u32 = 0u; c < k; c = c + 1u) {
        wg_cnt[tid] = local_cnt[c];
        workgroupBarrier();
        for (var stride: u32 = 128u; stride > 0u; stride = stride >> 1u) {
            if tid < stride {
                wg_cnt[tid] = wg_cnt[tid] + wg_cnt[tid + stride];
            }
            workgroupBarrier();
        }
        if tid == 0u {
            servo_informed[b * k + c] = servo_informed[b * k + c] + wg_cnt[0];
        }
        workgroupBarrier();
    }
}
