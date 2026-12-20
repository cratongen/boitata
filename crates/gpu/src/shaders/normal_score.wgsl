// Normal-score back-transform LUT matching `transforms::NormalScoreTable::back`.

struct NormalScoreDomain {
    offset: u32,
    len: u32,
    tail_lo: f32,
    tail_hi: f32,
    phi_first: f32,
    one_minus_phi_last: f32,
    _pad0: u32,
    _pad1: u32,
};

// `0.5 * erfc(|z| / sqrt(2))` via Abramowitz-Stegun 7.1.26 (max error < 1.5e-7 in f32).
fn half_erfc_abs_f32(z: f32) -> f32 {
    let x = abs(z) * 0.7071067811865475f;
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

// `1 - Phi(z)` computed directly in the upper tail without catastrophic cancellation.
fn upper_phi_f32(z: f32) -> f32 {
    let tail = half_erfc_abs_f32(z);
    if z >= 0.0f {
        return tail;
    }
    return 1.0f - tail;
}

fn nscore_back(dom: NormalScoreDomain, score: f32) -> f32 {
    let off = dom.offset;
    let n = dom.len;
    if n == 0u {
        return score;
    }
    if n == 1u {
        return ns_values[off];
    }
    let s_first = ns_scores[off];
    let s_last = ns_scores[off + n - 1u];
    if score < s_first {
        let frac = clamp(phi_f32(score) / max(dom.phi_first, 1e-30f), 0.0f, 1.0f);
        return dom.tail_lo + (ns_values[off] - dom.tail_lo) * frac;
    }
    if score > s_last {
        let upper = upper_phi_f32(score);
        let frac = clamp(1.0f - upper / max(dom.one_minus_phi_last, 1e-30f), 0.0f, 1.0f);
        let v_last = ns_values[off + n - 1u];
        return v_last + (dom.tail_hi - v_last) * frac;
    }
    var lo: u32 = 0u;
    var hi: u32 = n - 1u;
    while lo + 1u < hi {
        let mid = (lo + hi) >> 1u;
        if ns_scores[off + mid] <= score {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let s0 = ns_scores[off + lo];
    let s1 = ns_scores[off + hi];
    let v0 = ns_values[off + lo];
    let v1 = ns_values[off + hi];
    let span = s1 - s0;
    if span <= 0.0f {
        return v0;
    }
    let t = clamp((score - s0) / span, 0.0f, 1.0f);
    return v0 + (v1 - v0) * t;
}
