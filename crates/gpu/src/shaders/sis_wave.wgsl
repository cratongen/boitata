// One topological wave of Shared-Path SIS across `batch` realizations
// packed 4 u8 categories per u32 in `cats[node * words_per_node + word]`.
// Expects `philox.wgsl` prepended.

const MAX_CATS: u32 = 32u;

struct SisWaveParams {
    wave_len: u32,
    batch: u32,
    words_per_node: u32,
    n_categories: u32,
    n_groups: u32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
};

@group(0) @binding(0) var<uniform> params: SisWaveParams;
@group(0) @binding(1) var<storage, read> wave_nodes: array<u32>;
@group(0) @binding(2) var<storage, read> plan_offsets: array<u32>;
@group(0) @binding(3) var<storage, read> plan_nbrs: array<u32>;
@group(0) @binding(4) var<storage, read> plan_constants: array<f32>;
@group(0) @binding(5) var<storage, read> plan_priors: array<f32>;
@group(0) @binding(6) var<storage, read> plan_group_valid: array<u32>;
@group(0) @binding(7) var<storage, read> plan_weights: array<f32>;
@group(0) @binding(8) var<storage, read> cat_to_group: array<u32>;
@group(0) @binding(9) var<storage, read> keys: array<vec2<u32>>;
@group(0) @binding(10) var<storage, read_write> cats: array<u32>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let word = gid.x;
    let w_idx = gid.y + gid.z * 65535u;
    if word >= params.words_per_node || w_idx >= params.wave_len {
        return;
    }

    let m = wave_nodes[w_idx];
    let off0 = plan_offsets[w_idx];
    let off1 = plan_offsets[w_idx + 1u];
    let k = min(params.n_categories, MAX_CATS);
    let ng = params.n_groups;
    let cat_base = w_idx * k;
    let valid_base = w_idx * ng;

    var packed: u32 = 0u;
    var probs: array<f32, 32>;

    for (var lane: u32 = 0u; lane < 4u; lane = lane + 1u) {
        let b = word * 4u + lane;
        if b >= params.batch {
            break;
        }

        for (var c: u32 = 0u; c < k; c = c + 1u) {
            probs[c] = plan_constants[cat_base + c];
        }

        let shift = lane * 8u;
        for (var j: u32 = off0; j < off1; j = j + 1u) {
            let nbr = plan_nbrs[j];
            let nbr_word = cats[nbr * params.words_per_node + word];
            let nbr_cat = (nbr_word >> shift) & 0xFFu;
            if nbr_cat < k {
                let g = cat_to_group[nbr_cat];
                if plan_group_valid[valid_base + g] != 0u {
                    probs[nbr_cat] = probs[nbr_cat] + plan_weights[j * ng + g];
                }
            }
        }

        var sum_p = 0.0f;
        for (var c: u32 = 0u; c < k; c = c + 1u) {
            let p = clamp(probs[c], 0.0f, 1.0f);
            probs[c] = p;
            sum_p = sum_p + p;
        }

        if sum_p <= 0.0f {
            for (var c: u32 = 0u; c < k; c = c + 1u) {
                probs[c] = plan_priors[cat_base + c];
            }
        } else {
            let inv_sum = 1.0f / sum_p;
            for (var c: u32 = 0u; c < k; c = c + 1u) {
                probs[c] = probs[c] * inv_sum;
            }
        }

        let u = u32_to_unit_f32(philox4x32(vec4<u32>(m, 0u, 0u, 5u), keys[b]).x);
        var cum = 0.0f;
        var chosen: u32 = 0u;
        for (var c: u32 = 0u; c < k; c = c + 1u) {
            if probs[c] > 0.0f {
                chosen = c;
                cum = cum + probs[c];
                if u <= cum {
                    break;
                }
            }
        }

        packed = packed | ((chosen & 0xFFu) << shift);
    }

    cats[m * params.words_per_node + word] = packed;
}
