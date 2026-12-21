// Batched Gibbs sampler for interval-truncated multivariate Gaussians.
// Expects `philox.wgsl` prepended.
// Runs `batch` independent chains in parallel (1 thread per realization `b`).

struct GibbsParams {
    n_data: u32,
    batch: u32,
    iter_start: u32,
    iter_count: u32,
    field_idx: u32,
    do_init: u32,
    _p1: u32,
    _p2: u32,
};

@group(0) @binding(0) var<uniform> params: GibbsParams;
@group(0) @binding(1) var<storage, read> prec_mat: array<f32>;
@group(0) @binding(2) var<storage, read> bounds: array<vec2<f32>>;
@group(0) @binding(3) var<storage, read> keys: array<vec2<u32>>;
@group(0) @binding(4) var<storage, read_write> out_y: array<f32>;

const UNBOUNDED_THRESH: f32 = 1e15f;

// `0.5 * erfc(|z| / sqrt(2))` via Abramowitz-Stegun 7.1.26 (max error < 1.5e-7 in f32).
fn half_erfc_abs_f32(z: f32) -> f32 {
    let x = abs(z) * 0.7071067811865475f;
    // Above x = 10, exp(-x*x) < 4e-44 underflows f32 to 0; guard avoids x*x overflow for +-1e20 bounds.
    if x > 10.0f {
        return 0.0f;
    }
    let t = 1.0f / (1.0f + 0.3275911f * x);
    let poly = t * (0.254829592f
        + t * (-0.284496736f
            + t * (1.421413741f
                + t * (-1.453152027f + t * 1.061405429f))));
    return clamp(0.5f * poly * exp(-x * x), 0.0f, 0.5f);
}

fn phi_f32(z: f32) -> f32 {
    let tail = half_erfc_abs_f32(z);
    if z >= 0.0f {
        return 1.0f - tail;
    }
    return tail;
}

// Inverse standard-normal CDF via Acklam's rational approximation.
fn probit_f32(p_in: f32) -> f32 {
    let p = clamp(p_in, 1e-7f, 1.0f - 1e-7f);
    let plow = 0.02425f;
    let phigh = 1.0f - plow;
    if p < plow {
        let q = sqrt(-2.0f * log(p));
        let num = (((((-7.7848940e-3f * q - 3.2239646e-1f) * q - 2.4007583f) * q
            - 2.5497325f) * q + 4.3746641f) * q + 2.9381640f);
        let den = ((((7.7846957e-3f * q + 3.2246713e-1f) * q + 2.4451341f) * q
            + 3.7544087f) * q + 1.0f);
        return num / den;
    }
    if p <= phigh {
        let q = p - 0.5f;
        let r = q * q;
        let num = (((((-3.9696830e1f * r + 2.2094610e2f) * r - 2.7592851e2f) * r
            + 1.3835775e2f) * r - 3.0664798e1f) * r + 2.5066283f) * q;
        let den = (((((-5.4476099e1f * r + 1.6158584e2f) * r - 1.5569898e2f) * r
            + 6.6801312e1f) * r - 1.3280682e1f) * r + 1.0f);
        return num / den;
    }
    let q = sqrt(-2.0f * log(1.0f - p));
    let num = (((((-7.7848940e-3f * q - 3.2239646e-1f) * q - 2.4007583f) * q
        - 2.5497325f) * q + 4.3746641f) * q + 2.9381640f);
    let den = ((((7.7846957e-3f * q + 3.2246713e-1f) * q + 2.4451341f) * q
        + 3.7544087f) * q + 1.0f);
    return -num / den;
}

// Keep samples inside half-open (lo, hi] so conditioning datums classify into their facies.
fn nudge_above_lo(y: f32, lo: f32, hi: f32) -> f32 {
    if y <= lo && lo < hi {
        let eps = max(abs(lo) * 1e-6f, 1e-6f);
        return min(lo + eps, hi);
    }
    return y;
}

fn draw_truncated_f32(mean: f32, sd: f32, lo: f32, hi: f32, u: f32) -> f32 {
    let a = (lo - mean) / sd;
    let b = (hi - mean) / sd;
    var y: f32;
    if a > 0.0f {
        // Use upper tail directly to avoid `1 - tail` cancellation in f32.
        let ua = half_erfc_abs_f32(a);
        let ub = half_erfc_abs_f32(b);
        if ua - ub > 1e-6f {
            let z = -probit_f32(mix(ub, ua, u));
            y = clamp(mean + sd * z, lo, hi);
        } else {
            y = clamp(mean, lo, hi);
        }
    } else {
        let pa = phi_f32(a);
        let pb = phi_f32(b);
        if pb - pa > 1e-6f {
            let z = probit_f32(mix(pa, pb, u));
            y = clamp(mean + sd * z, lo, hi);
        } else {
            y = clamp(mean, lo, hi);
        }
    }
    return nudge_above_lo(y, lo, hi);
}

@compute @workgroup_size(32, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let b = gid.x + gid.y * 2097120u;
    let batch = params.batch;
    if b >= batch {
        return;
    }
    let n_data = params.n_data;
    let key = keys[b];

    // Site-major layout `out_y[i * batch + b]` gives coalesced warp loads/stores across `b`.
    if params.do_init != 0u {
        for (var i: u32 = 0u; i < n_data; i = i + 1u) {
            let bnd = bounds[i];
            let lo = bnd.x;
            let hi = bnd.y;
            let lo_inf = lo <= -UNBOUNDED_THRESH;
            let hi_inf = hi >= UNBOUNDED_THRESH;
            var init_y: f32;
            if lo_inf && hi_inf {
                init_y = 0.0f;
            } else if hi_inf {
                init_y = lo + 0.5f;
            } else if lo_inf {
                init_y = hi - 0.5f;
            } else {
                init_y = 0.5f * (lo + hi);
            }
            out_y[i * batch + b] = nudge_above_lo(init_y, lo, hi);
        }
    }

    for (var k: u32 = 0u; k < params.iter_count; k = k + 1u) {
        let iter = params.iter_start + k;
        for (var i: u32 = 0u; i < n_data; i = i + 1u) {
            let row_base = i * n_data;
            let pii = prec_mat[row_base + i];
            if pii <= 1e-12f {
                continue;
            }
            let var_cond = 1.0f / pii;
            let sd = sqrt(var_cond);
            var sum = 0.0f;
            var j: u32 = 0u;
            var y_idx = b;
            while j + 4u <= i {
                sum = fma(prec_mat[row_base + j], out_y[y_idx], sum);
                sum = fma(prec_mat[row_base + j + 1u], out_y[y_idx + batch], sum);
                sum = fma(prec_mat[row_base + j + 2u], out_y[y_idx + 2u * batch], sum);
                sum = fma(prec_mat[row_base + j + 3u], out_y[y_idx + 3u * batch], sum);
                j = j + 4u;
                y_idx = y_idx + 4u * batch;
            }
            while j < i {
                sum = fma(prec_mat[row_base + j], out_y[y_idx], sum);
                j = j + 1u;
                y_idx = y_idx + batch;
            }
            j = i + 1u;
            y_idx = j * batch + b;
            while j + 4u <= n_data {
                sum = fma(prec_mat[row_base + j], out_y[y_idx], sum);
                sum = fma(prec_mat[row_base + j + 1u], out_y[y_idx + batch], sum);
                sum = fma(prec_mat[row_base + j + 2u], out_y[y_idx + 2u * batch], sum);
                sum = fma(prec_mat[row_base + j + 3u], out_y[y_idx + 3u * batch], sum);
                j = j + 4u;
                y_idx = y_idx + 4u * batch;
            }
            while j < n_data {
                sum = fma(prec_mat[row_base + j], out_y[y_idx], sum);
                j = j + 1u;
                y_idx = y_idx + batch;
            }
            let mean = -sum * var_cond;
            let bnd = bounds[i];
            let r = philox4x32(vec4<u32>(i, iter, params.field_idx, 8u), key);
            let u = u32_to_unit_f32(r.x);
            out_y[i * batch + b] = draw_truncated_f32(mean, sd, bnd.x, bnd.y, u);
        }
    }
}
