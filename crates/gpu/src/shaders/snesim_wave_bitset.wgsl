// SNESIM conflict-free wave simulation using bit-parallel TI bitset intersection.
// Expects `philox.wgsl` prepended.

const NO_CODE: u32 = 255u;
const MAX_CATS: u32 = 16u;
const MAX_TEMPLATE: u32 = 64u;

struct SnesimBitsetParams {
    wave_len: u32,
    batch: u32,
    words_per_node: u32,
    n_categories: u32,
    min_replicates: u32,
    has_soft: u32,
    has_servo: u32,
    servo_gain: f32,
};

struct SnesimBitsetWaveNode {
    node: u32,
    ti_idx: u32,
    inf_start: u32,
    inf_count: u32,
};

struct SnesimTiMeta {
    nx: u32,
    ny: u32,
    nz: u32,
    n_ti: u32,
    ti_words: u32,
    bits_offset: u32,
    counts_offset: u32,
    has_missing: u32,
};

@group(0) @binding(0) var<uniform> params: SnesimBitsetParams;
@group(0) @binding(1) var<storage, read> wave_items: array<SnesimBitsetWaveNode>;
@group(0) @binding(2) var<storage, read> wave_inf_nbrs: array<i32>;
@group(0) @binding(3) var<storage, read> wave_inf_img_offsets: array<vec4<i32>>;
@group(0) @binding(4) var<storage, read> ti_meta: array<SnesimTiMeta>;
@group(0) @binding(5) var<storage, read> ti_bits: array<u32>;
@group(0) @binding(6) var<storage, read> ti_cat_counts: array<u32>;
@group(0) @binding(7) var<storage, read> ti_priors: array<f32>;
@group(0) @binding(8) var<storage, read> servo_targets: array<f32>;
@group(0) @binding(9) var<storage, read> servo_informed: array<u32>;
@group(0) @binding(10) var<storage, read> soft_probs: array<f32>;
@group(0) @binding(11) var<storage, read> keys: array<vec2<u32>>;
@group(0) @binding(12) var<storage, read_write> grid: array<u32>;

var<workgroup> wg_dx: array<i32, 64>;
var<workgroup> wg_dy: array<i32, 64>;
var<workgroup> wg_dz: array<i32, 64>;
var<workgroup> wg_delta: array<i32, 64>;
var<workgroup> wg_nbr_word: array<u32, 64>;
var<workgroup> wg_counts: array<atomic<u32>, 1024>;
var<workgroup> wg_valid: array<atomic<u32>, 1024>;

fn read_shifted_bits(base: u32, ti_words: u32, w: u32, delta: i32) -> u32 {
    let q0 = i32(w) * 32 + delta;
    let w_lo = q0 >> 5u;
    let bit_shift = u32(q0 - w_lo * 32);
    var lo: u32 = 0u;
    if w_lo >= 0 && u32(w_lo) < ti_words {
        lo = ti_bits[base + u32(w_lo)];
    }
    if bit_shift == 0u {
        return lo;
    }
    var hi: u32 = 0u;
    let w_hi = w_lo + 1;
    if w_hi >= 0 && u32(w_hi) < ti_words {
        hi = ti_bits[base + u32(w_hi)];
    }
    return (lo >> bit_shift) | (hi << (32u - bit_shift));
}

fn bounds_mask(
    w: u32,
    dx: i32,
    dy: i32,
    dz: i32,
    nx: u32,
    ny: u32,
    nz: u32,
    n_ti: u32,
) -> u32 {
    let p0 = w * 32u;
    if p0 >= n_ti {
        return 0u;
    }
    let yz0 = p0 / nx;
    let x0 = p0 - yz0 * nx;
    if p0 + 32u <= n_ti && x0 + 32u <= nx {
        let z0 = yz0 / ny;
        let y0 = yz0 - z0 * ny;
        let qy = i32(y0) + dy;
        let qz = i32(z0) + dz;
        if qy < 0 || qy >= i32(ny) || qz < 0 || qz >= i32(nz) {
            return 0u;
        }
        let lo = max(0, -(i32(x0) + dx));
        let hi = min(32, i32(nx) - (i32(x0) + dx));
        if lo >= hi {
            return 0u;
        }
        let cnt = u32(hi - lo);
        let mask = select((1u << (cnt & 31u)) - 1u, 0xFFFFFFFFu, cnt >= 32u);
        return mask << u32(lo);
    }

    var mask: u32 = 0u;
    let limit = min(32u, n_ti - p0);
    var x = x0;
    var z = yz0 / ny;
    var y = yz0 - z * ny;
    for (var bit: u32 = 0u; bit < limit; bit = bit + 1u) {
        let qx = i32(x) + dx;
        let qy = i32(y) + dy;
        let qz = i32(z) + dz;
        if qx >= 0 && qx < i32(nx) && qy >= 0 && qy < i32(ny) && qz >= 0 && qz < i32(nz) {
            mask = mask | (1u << bit);
        }
        x = x + 1u;
        if x == nx {
            x = 0u;
            y = y + 1u;
            if y == ny {
                y = 0u;
                z = z + 1u;
            }
        }
    }
    return mask;
}

fn compute_bitset_weights(
    counts: ptr<function, array<u32, 16>>,
    valid_counts: ptr<function, array<u32, 16>>,
    root_counts: ptr<function, array<u32, 16>>,
    k: u32,
    use_servo: bool,
    servo_corr: ptr<function, array<f32, 16>>,
    apply_soft: bool,
    soft_base: u32,
    prior_base: u32,
    out_weights: ptr<function, array<f32, 16>>,
) -> f32 {
    var total = 0.0f;
    for (var c: u32 = 0u; c < k; c = c + 1u) {
        let cnt = (*counts)[c];
        let vld = (*valid_counts)[c];
        var w = 0.0f;
        if cnt > 0u && vld > 0u {
            w = f32(cnt) * (f32((*root_counts)[c]) / f32(vld));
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
            let p = ti_priors[prior_base + c];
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
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let word = wid.x;
    let wave_idx = wid.y + wid.z * 65535u;
    let tid = lid.x;
    if word >= params.words_per_node || wave_idx >= params.wave_len {
        return;
    }

    let item = wave_items[wave_idx];
    let node = item.node;
    let ti_info = ti_meta[item.ti_idx];
    let k = params.n_categories;
    let m = min(item.inf_count, MAX_TEMPLATE);

    let nx = ti_info.nx;
    let ny = ti_info.ny;
    let nz = ti_info.nz;
    let n_ti = ti_info.n_ti;
    let ti_words = ti_info.ti_words;
    let bits_base = ti_info.bits_offset;
    let valid_base = bits_base + k * ti_words;
    let counts_base = ti_info.counts_offset;
    let ti_has_missing = ti_info.has_missing != 0u;

    if tid < m {
        let idx = item.inf_start + tid;
        let nbr = wave_inf_nbrs[idx];
        if nbr >= 0 {
            wg_nbr_word[tid] = grid[u32(nbr) * params.words_per_node + word];
        } else {
            wg_nbr_word[tid] = 0xFFFFFFFFu;
        }
        let ofs = wave_inf_img_offsets[idx];
        wg_dx[tid] = ofs.x;
        wg_dy[tid] = ofs.y;
        wg_dz[tid] = ofs.z;
        wg_delta[tid] = ofs.x + i32(nx) * (ofs.y + i32(ny) * ofs.z);
    }

    let total_slots = m * k;
    for (var idx: u32 = tid; idx < total_slots; idx = idx + 64u) {
        atomicStore(&wg_valid[idx], 0u);
    }
    workgroupBarrier();

    // Pass 1: compute edge-bias valid cell counts per informed depth once for all 4 lanes.
    if m > 0u {
        for (var w: u32 = tid; w < ti_words; w = w + 64u) {
            var vmask = ti_bits[valid_base + w];
            if vmask == 0u {
                continue;
            }
            for (var j: u32 = 0u; j < m; j = j + 1u) {
                if wg_nbr_word[j] == 0xFFFFFFFFu {
                    continue;
                }
                let bmask = bounds_mask(w, wg_dx[j], wg_dy[j], wg_dz[j], nx, ny, nz, n_ti);
                vmask = vmask & bmask;
                if ti_has_missing && vmask != 0u {
                    vmask = vmask & read_shifted_bits(valid_base, ti_words, w, wg_delta[j]);
                }
                if vmask == 0u {
                    break;
                }
                let slot_base = j * k;
                for (var c: u32 = 0u; c < k; c = c + 1u) {
                    let cnt = countOneBits(vmask & ti_bits[bits_base + c * ti_words + w]);
                    if cnt != 0u {
                        _ = atomicAdd(&wg_valid[slot_base + c], cnt);
                    }
                }
            }
        }
    }
    workgroupBarrier();

    let soft_base = wave_idx * k;
    var node_has_soft = false;
    if params.has_soft != 0u {
        node_has_soft = soft_probs[soft_base] >= 0.0f;
    }
    let use_servo = params.has_servo != 0u;

    var root_counts: array<u32, 16>;
    if tid == 0u {
        for (var c: u32 = 0u; c < k; c = c + 1u) {
            root_counts[c] = ti_cat_counts[counts_base + c];
        }
    }

    var packed: u32 = 0xFFFFFFFFu;
    for (var lane: u32 = 0u; lane < 4u; lane = lane + 1u) {
        let b = word * 4u + lane;
        if b >= params.batch {
            break;
        }
        let shift = lane * 8u;

        for (var idx: u32 = tid; idx < total_slots; idx = idx + 64u) {
            atomicStore(&wg_counts[idx], 0u);
        }
        workgroupBarrier();

        // Pass 2: bit-parallel TI match intersection across all 64 threads.
        if m > 0u {
            for (var w: u32 = tid; w < ti_words; w = w + 64u) {
                var mmask = ti_bits[valid_base + w];
                if mmask == 0u {
                    continue;
                }
                for (var j: u32 = 0u; j < m; j = j + 1u) {
                    let val = (wg_nbr_word[j] >> shift) & 0xFFu;
                    if val >= k {
                        continue;
                    }
                    let bmask = bounds_mask(w, wg_dx[j], wg_dy[j], wg_dz[j], nx, ny, nz, n_ti);
                    mmask = mmask & bmask;
                    if mmask == 0u {
                        break;
                    }
                    mmask = mmask & read_shifted_bits(
                        bits_base + val * ti_words,
                        ti_words,
                        w,
                        wg_delta[j],
                    );
                    if mmask == 0u {
                        break;
                    }
                    let slot_base = j * k;
                    for (var c: u32 = 0u; c < k; c = c + 1u) {
                        let cnt = countOneBits(mmask & ti_bits[bits_base + c * ti_words + w]);
                        if cnt != 0u {
                            _ = atomicAdd(&wg_counts[slot_base + c], cnt);
                        }
                    }
                }
            }
        }
        workgroupBarrier();

        if tid == 0u {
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

            var best_counts: array<u32, 16>;
            var best_valid: array<u32, 16>;
            for (var c: u32 = 0u; c < k; c = c + 1u) {
                best_counts[c] = root_counts[c];
                best_valid[c] = root_counts[c];
            }

            var best_weights: array<f32, 16>;
            var best_total = 0.0f;
            var found_soft = false;
            if node_has_soft {
                var tmp_w: array<f32, 16>;
                let tot0 = compute_bitset_weights(
                    &root_counts,
                    &root_counts,
                    &root_counts,
                    k,
                    use_servo,
                    &servo_corr,
                    true,
                    soft_base,
                    counts_base,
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

            for (var j: u32 = 0u; j < m; j = j + 1u) {
                let val = (wg_nbr_word[j] >> shift) & 0xFFu;
                if val >= k {
                    continue;
                }
                let slot_base = j * k;
                var cur_counts: array<u32, 16>;
                var cur_valid: array<u32, 16>;
                var reps: u32 = 0u;
                for (var c: u32 = 0u; c < k; c = c + 1u) {
                    let cnt = atomicLoad(&wg_counts[slot_base + c]);
                    cur_counts[c] = cnt;
                    cur_valid[c] = atomicLoad(&wg_valid[slot_base + c]);
                    reps = reps + cnt;
                }
                if reps < params.min_replicates || reps == 0u {
                    break;
                }
                for (var c: u32 = 0u; c < k; c = c + 1u) {
                    best_counts[c] = cur_counts[c];
                    best_valid[c] = cur_valid[c];
                }
                if node_has_soft {
                    var tmp_w: array<f32, 16>;
                    let tot = compute_bitset_weights(
                        &cur_counts,
                        &cur_valid,
                        &root_counts,
                        k,
                        use_servo,
                        &servo_corr,
                        true,
                        soft_base,
                        counts_base,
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

            if !node_has_soft {
                best_total = compute_bitset_weights(
                    &best_counts,
                    &best_valid,
                    &root_counts,
                    k,
                    use_servo,
                    &servo_corr,
                    false,
                    soft_base,
                    counts_base,
                    &best_weights,
                );
            } else if !found_soft {
                best_total = compute_bitset_weights(
                    &root_counts,
                    &root_counts,
                    &root_counts,
                    k,
                    use_servo,
                    &servo_corr,
                    false,
                    soft_base,
                    counts_base,
                    &best_weights,
                );
            }

            let r = philox4x32(vec4<u32>(node, 0u, 0u, 6u), keys[b]);
            let u = u32_to_unit_f32(r.x);
            let chosen = pick_category(&best_weights, k, u * best_total);
            packed = (packed & ~(0xFFu << shift)) | ((chosen & 0xFFu) << shift);
        }
        workgroupBarrier();
    }

    if tid == 0u {
        grid[node * params.words_per_node + word] = packed;
    }
}
