// SNESIM conflict-free wave simulation using GPU-resident flat search trees.
// Expects `philox.wgsl` prepended.

const NO_CODE: u32 = 255u;
const MAX_CATS: u32 = 16u;
const MAX_TEMPLATE: u32 = 64u;
const MAX_FRONTIER: u32 = 64u;

struct SnesimTreeParams {
    wave_len: u32,
    batch: u32,
    words_per_node: u32,
    n_categories: u32,
    template_len: u32,
    min_replicates: u32,
    has_soft: u32,
    has_servo: u32,
    servo_gain: f32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
};

struct SnesimTreeMeta {
    counts_offset: u32,
    children_offset: u32,
    scale_offset: u32,
    prior_offset: u32,
};

@group(0) @binding(0) var<uniform> params: SnesimTreeParams;
@group(0) @binding(1) var<storage, read> wave_nodes: array<u32>;
@group(0) @binding(2) var<storage, read> wave_classes: array<u32>;
@group(0) @binding(3) var<storage, read> wave_nbrs: array<i32>;
@group(0) @binding(4) var<storage, read> tree_meta: array<SnesimTreeMeta>;
@group(0) @binding(5) var<storage, read> tree_counts: array<u32>;
@group(0) @binding(6) var<storage, read> tree_children: array<u32>;
@group(0) @binding(7) var<storage, read> tree_scales: array<f32>;
@group(0) @binding(8) var<storage, read> tree_priors: array<f32>;
@group(0) @binding(9) var<storage, read> servo_targets: array<f32>;
@group(0) @binding(10) var<storage, read> servo_informed: array<u32>;
@group(0) @binding(11) var<storage, read> soft_probs: array<f32>;
@group(0) @binding(12) var<storage, read> keys: array<vec2<u32>>;
@group(0) @binding(13) var<storage, read_write> grid: array<u32>;

fn compute_weights(
    counts: ptr<function, array<u32, 16>>,
    scale_base: u32,
    depth: u32,
    k: u32,
    use_servo: bool,
    servo_corr: ptr<function, array<f32, 16>>,
    apply_soft: bool,
    soft_base: u32,
    prior_base: u32,
    out_weights: ptr<function, array<f32, 16>>,
) -> f32 {
    var total = 0.0f;
    let depth_scale_base = scale_base + depth * k;
    for (var c: u32 = 0u; c < k; c = c + 1u) {
        let cnt = (*counts)[c];
        var w = 0.0f;
        if cnt > 0u {
            w = f32(cnt) * tree_scales[depth_scale_base + c];
        }
        (*out_weights)[c] = w;
        total = total + w;
    }
    if total <= 0.0f {
        return 0.0f;
    }
    var is_certain = false;
    for (var c: u32 = 0u; c < k; c = c + 1u) {
        let w = (*out_weights)[c] / total;
        (*out_weights)[c] = w;
        if w == 1.0f {
            is_certain = true;
        }
    }
    if use_servo && !is_certain {
        for (var c: u32 = 0u; c < k; c = c + 1u) {
            (*out_weights)[c] = max((*out_weights)[c] + (*servo_corr)[c], 0.0f);
        }
    }
    if apply_soft {
        for (var c: u32 = 0u; c < k; c = c + 1u) {
            let p = tree_priors[prior_base + c];
            if p > 0.0f {
                (*out_weights)[c] = (*out_weights)[c] * soft_probs[soft_base + c] / p;
            } else {
                (*out_weights)[c] = 0.0f;
            }
        }
    }
    var sum = 0.0f;
    for (var c: u32 = 0u; c < k; c = c + 1u) {
        sum = sum + (*out_weights)[c];
    }
    return sum;
}

fn pick_category(weights: ptr<function, array<f32, 16>>, k: u32, u_scaled: f32) -> u32 {
    var rem = u_scaled;
    var chosen: u32 = 0u;
    for (var c: u32 = 0u; c < k; c = c + 1u) {
        let w = (*weights)[c];
        if w > 0.0f {
            chosen = c;
            if rem < w {
                break;
            }
            rem = rem - w;
        }
    }
    return chosen;
}

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let word = gid.x;
    let wave_idx = gid.y + gid.z * 65535u;
    if word >= params.words_per_node || wave_idx >= params.wave_len {
        return;
    }

    let node = wave_nodes[wave_idx];
    let cls = wave_classes[wave_idx];
    let k = params.n_categories;
    let tlen = min(params.template_len, MAX_TEMPLATE);

    let tm = tree_meta[cls];
    let counts_base = tm.counts_offset;
    let children_base = tm.children_offset;
    let scale_base = tm.scale_offset;
    let prior_base = tm.prior_offset;

    let soft_base = wave_idx * k;
    var node_has_soft = false;
    if params.has_soft != 0u {
        node_has_soft = soft_probs[soft_base] >= 0.0f;
    }
    let use_servo = params.has_servo != 0u;

    // Load neighbor words once for all 4 realizations packed in this word.
    var nbr_words: array<u32, 64>;
    let nbr_base = wave_idx * params.template_len;
    for (var d: u32 = 0u; d < tlen; d = d + 1u) {
        let nbr = wave_nbrs[nbr_base + d];
        if nbr >= 0 {
            nbr_words[d] = grid[u32(nbr) * params.words_per_node + word];
        } else {
            nbr_words[d] = 0xFFFFFFFFu;
        }
    }

    var root_counts: array<u32, 16>;
    for (var c: u32 = 0u; c < k; c = c + 1u) {
        root_counts[c] = tree_counts[counts_base + c];
    }

    var packed: u32 = 0xFFFFFFFFu;
    for (var lane: u32 = 0u; lane < 4u; lane = lane + 1u) {
        let b = word * 4u + lane;
        if b >= params.batch {
            break;
        }
        let shift = lane * 8u;

        var servo_corr: array<f32, 16>;
        if use_servo {
            var inf_total: u32 = 0u;
            let inf_base = b * k;
            for (var c: u32 = 0u; c < k; c = c + 1u) {
                inf_total = inf_total + servo_informed[inf_base + c];
            }
            if inf_total > 0u {
                let inv_inf = 1.0f / f32(inf_total);
                for (var c: u32 = 0u; c < k; c = c + 1u) {
                    let curr = f32(servo_informed[inf_base + c]) * inv_inf;
                    servo_corr[c] = params.servo_gain * (servo_targets[c] - curr);
                }
            } else {
                for (var c: u32 = 0u; c < k; c = c + 1u) {
                    servo_corr[c] = 0.0f;
                }
            }
        }

        var last_inf: i32 = -1;
        for (var d: u32 = 0u; d < tlen; d = d + 1u) {
            let v = (nbr_words[d] >> shift) & 0xFFu;
            if v != NO_CODE {
                last_inf = i32(d);
            }
        }

        var best_depth: u32 = 0u;
        var best_counts: array<u32, 16>;
        for (var c: u32 = 0u; c < k; c = c + 1u) {
            best_counts[c] = root_counts[c];
        }

        var best_weights: array<f32, 16>;
        var best_total = 0.0f;
        var found_soft = false;
        if node_has_soft {
            var tmp_w: array<f32, 16>;
            let tot0 = compute_weights(
                &root_counts,
                scale_base,
                0u,
                k,
                use_servo,
                &servo_corr,
                true,
                soft_base,
                prior_base,
                &tmp_w,
            );
            if tot0 > 0.0f {
                best_total = tot0;
                for (var c: u32 = 0u; c < k; c = c + 1u) {
                    best_weights[c] = tmp_w[c];
                }
                found_soft = true;
            }
        }

        if last_inf >= 0 {
            var frontier: array<u32, 64>;
            var next_f: array<u32, 64>;
            frontier[0] = 0u;
            var frontier_len: u32 = 1u;
            let max_d = u32(last_inf + 1);

            for (var depth: u32 = 1u; depth <= max_d; depth = depth + 1u) {
                let v = (nbr_words[depth - 1u] >> shift) & 0xFFu;
                if v == NO_CODE {
                    var next_len: u32 = 0u;
                    var overflow = false;
                    for (var fi: u32 = 0u; fi < frontier_len; fi = fi + 1u) {
                        let node_child_base = children_base + frontier[fi] * k;
                        for (var c: u32 = 0u; c < k; c = c + 1u) {
                            let ch = tree_children[node_child_base + c];
                            if ch != 0u {
                                if next_len < MAX_FRONTIER {
                                    next_f[next_len] = ch;
                                    next_len = next_len + 1u;
                                } else {
                                    overflow = true;
                                }
                            }
                        }
                    }
                    if overflow || next_len == 0u {
                        break;
                    }
                    for (var fi: u32 = 0u; fi < next_len; fi = fi + 1u) {
                        frontier[fi] = next_f[fi];
                    }
                    frontier_len = next_len;
                    continue;
                }

                if v >= k {
                    break;
                }

                var next_len: u32 = 0u;
                for (var fi: u32 = 0u; fi < frontier_len; fi = fi + 1u) {
                    let ch = tree_children[children_base + frontier[fi] * k + v];
                    if ch != 0u {
                        next_f[next_len] = ch;
                        next_len = next_len + 1u;
                    }
                }
                if next_len == 0u {
                    break;
                }

                var cur_counts: array<u32, 16>;
                for (var c: u32 = 0u; c < k; c = c + 1u) {
                    cur_counts[c] = 0u;
                }
                var reps: u32 = 0u;
                for (var fi: u32 = 0u; fi < next_len; fi = fi + 1u) {
                    let fnode = next_f[fi];
                    frontier[fi] = fnode;
                    let node_cnt_base = counts_base + fnode * k;
                    for (var c: u32 = 0u; c < k; c = c + 1u) {
                        let cnt = tree_counts[node_cnt_base + c];
                        cur_counts[c] = cur_counts[c] + cnt;
                        reps = reps + cnt;
                    }
                }
                frontier_len = next_len;

                if reps < params.min_replicates || reps == 0u {
                    break;
                }

                best_depth = depth;
                for (var c: u32 = 0u; c < k; c = c + 1u) {
                    best_counts[c] = cur_counts[c];
                }

                if node_has_soft {
                    var tmp_w: array<f32, 16>;
                    let tot = compute_weights(
                        &cur_counts,
                        scale_base,
                        depth,
                        k,
                        use_servo,
                        &servo_corr,
                        true,
                        soft_base,
                        prior_base,
                        &tmp_w,
                    );
                    if tot > 0.0f {
                        best_total = tot;
                        for (var c: u32 = 0u; c < k; c = c + 1u) {
                            best_weights[c] = tmp_w[c];
                        }
                        found_soft = true;
                    }
                }
            }
        }

        if !node_has_soft {
            best_total = compute_weights(
                &best_counts,
                scale_base,
                best_depth,
                k,
                use_servo,
                &servo_corr,
                false,
                soft_base,
                prior_base,
                &best_weights,
            );
        } else if !found_soft {
            best_total = compute_weights(
                &root_counts,
                scale_base,
                0u,
                k,
                use_servo,
                &servo_corr,
                false,
                soft_base,
                prior_base,
                &best_weights,
            );
        }

        let r = philox4x32(vec4<u32>(node, 0u, 0u, 6u), keys[b]);
        let u = u32_to_unit_f32(r.x);
        let chosen = pick_category(&best_weights, k, u * best_total);
        packed = (packed & ~(0xFFu << shift)) | ((chosen & 0xFFu) << shift);
    }

    grid[node * params.words_per_node + word] = packed;
}
