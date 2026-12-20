// One topological wave of Shared-Path DSS across `batch` realizations
// in node-major `values[node * batch + b]` layout.
// Expects `philox.wgsl` and `normal_score.wgsl` prepended.

const DSS_MEANS: u32 = 161u;
const DSS_SPREADS: u32 = 41u;

struct DssWaveParams {
    wave_len: u32,
    batch: u32,
    n_nodes: u32,
    _p0: u32,
    domain_mean: f32,
    _p1: f32,
    _p2: f32,
    _p3: f32,
};

struct DssHit {
    found: bool,
    m: f32,
    v: f32,
};

@group(0) @binding(0) var<uniform> params: DssWaveParams;
@group(0) @binding(1) var<storage, read> wave_nodes: array<u32>;
@group(0) @binding(2) var<storage, read> plan_offsets: array<u32>;
@group(0) @binding(3) var<storage, read> plan_nbrs: array<u32>;
@group(0) @binding(4) var<storage, read> plan_weights: array<f32>;
@group(0) @binding(5) var<storage, read> plan_meta: array<vec2<f32>>;
@group(0) @binding(6) var<storage, read> lookup: array<vec2<f32>>;
@group(0) @binding(7) var<storage, read> ns_domains: array<NormalScoreDomain>;
@group(0) @binding(8) var<storage, read> ns_scores: array<f32>;
@group(0) @binding(9) var<storage, read> ns_values: array<f32>;
@group(0) @binding(10) var<storage, read> keys: array<vec2<u32>>;
@group(0) @binding(11) var<storage, read_write> values: array<f32>;

fn dss_gaussian_mean(i: u32) -> f32 {
    return -4.0f + 8.0f * f32(i) / f32(DSS_MEANS - 1u);
}

fn dss_spread(j: u32) -> f32 {
    return 2.0f * f32(j) / f32(DSS_SPREADS - 1u);
}

fn dss_hit(j: u32, mean: f32) -> DssHit {
    let base = j * DSS_MEANS;
    let m_first = lookup[base].x;
    let m_last = lookup[base + DSS_MEANS - 1u].x;
    if !(mean >= m_first && mean <= m_last) {
        return DssHit(false, 0.0f, 0.0f);
    }
    var lo: u32 = 0u;
    var hi: u32 = DSS_MEANS;
    while lo < hi {
        let mid = (lo + hi) >> 1u;
        if lookup[base + mid].x < mean {
            lo = mid + 1u;
        } else {
            hi = mid;
        }
    }
    let i = clamp(lo, 1u, DSS_MEANS - 1u);
    let prev = lookup[base + i - 1u];
    let curr = lookup[base + i];
    let width = curr.x - prev.x;
    var t = 0.0f;
    if width > 0.0f {
        t = clamp((mean - prev.x) / width, 0.0f, 1.0f);
    }
    let m0 = dss_gaussian_mean(i - 1u);
    let m1 = dss_gaussian_mean(i);
    return DssHit(
        true,
        m0 + (m1 - m0) * t,
        prev.y + (curr.y - prev.y) * t,
    );
}

fn dss_query(mean: f32, variance: f32) -> vec2<f32> {
    let h0 = dss_hit(0u, mean);
    if !h0.found {
        let m = select(4.0f, -4.0f, mean < lookup[0u].x);
        return vec2<f32>(m, 0.0f);
    }
    var prev_m = h0.m;
    var prev_s = 0.0f;
    var prev_v = h0.v;
    for (var j: u32 = 1u; j < DSS_SPREADS; j = j + 1u) {
        let hj = dss_hit(j, mean);
        if !hj.found {
            break;
        }
        let sj = dss_spread(j);
        if hj.v >= variance {
            if variance <= prev_v {
                return vec2<f32>(prev_m, prev_s);
            }
            let sd0 = sqrt(max(prev_v, 0.0f));
            let sd1 = sqrt(max(hj.v, 0.0f));
            let denom = sd1 - sd0;
            var t = 0.0f;
            if denom > 0.0f {
                t = clamp((sqrt(variance) - sd0) / denom, 0.0f, 1.0f);
            }
            return vec2<f32>(
                prev_m + (hj.m - prev_m) * t,
                prev_s + (sj - prev_s) * t,
            );
        }
        prev_m = hj.m;
        prev_s = sj;
        prev_v = hj.v;
    }
    return vec2<f32>(prev_m, prev_s);
}

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let b = gid.x;
    let w_idx = gid.y + gid.z * 65535u;
    if b >= params.batch || w_idx >= params.wave_len {
        return;
    }
    let m = wave_nodes[w_idx];
    let off0 = plan_offsets[w_idx];
    let off1 = plan_offsets[w_idx + 1u];
    let pmeta = plan_meta[w_idx];
    let domain_mean = params.domain_mean;

    var residual = pmeta.x;
    for (var j: u32 = off0; j < off1; j = j + 1u) {
        let nbr = plan_nbrs[j];
        let diff = values[nbr * params.batch + b] - domain_mean;
        residual = fma(plan_weights[j], diff, residual);
    }
    let kriged_mean = domain_mean + residual;
    let kriged_var = max(pmeta.y, 0.0f);

    let ms = dss_query(kriged_mean, kriged_var);
    let z = philox_normals(vec4<u32>(m, 0u, 0u, 7u), keys[b]).x;
    values[m * params.batch + b] = nscore_back(ns_domains[0u], ms.x + ms.y * z);
}
