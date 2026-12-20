struct QuiltingCostParams {
    nx: u32,
    ny: u32,
    mx: u32,
    my: u32,
    n_positions: u32,
    n_compared: u32,
    categorical: u32,
    first_term: u32,
    inv_range: f32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
};

@group(0) @binding(0) var<uniform> params: QuiltingCostParams;
@group(0) @binding(1) var<storage, read> image: array<f32>;
@group(0) @binding(2) var<storage, read> image_valid: array<u32>;
@group(0) @binding(3) var<storage, read> cmp_offsets: array<u32>;
@group(0) @binding(4) var<storage, read> cmp_values: array<f32>;
@group(0) @binding(5) var<storage, read> cmp_weights: array<f32>;
@group(0) @binding(6) var<storage, read_write> costs: array<f32>;

fn is_valid(idx: u32) -> bool {
    return ((image_valid[idx >> 5u] >> (idx & 31u)) & 1u) != 0u;
}

fn is_nan_f32(v: f32) -> bool {
    let bits = bitcast<u32>(v);
    return (bits & 0x7F800000u) == 0x7F800000u && (bits & 0x007FFFFFu) != 0u;
}

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let p = gid.x + gid.y * 4194240u;
    if p >= params.n_positions {
        return;
    }

    let tx = p % params.mx;
    let rem = p / params.mx;
    let ty = rem % params.my;
    let tz = rem / params.my;
    let start = tx + params.nx * (ty + params.ny * tz);

    var acc: f32 = 0.0;
    for (var c: u32 = 0u; c < params.n_compared; c = c + 1u) {
        let w = cmp_weights[c];
        let val = cmp_values[c];
        if is_nan_f32(w) || !(w > 0.0) || is_nan_f32(val) {
            continue;
        }
        let idx = start + cmp_offsets[c];
        var m: f32;
        if !is_valid(idx) {
            m = 1.0;
        } else if params.categorical != 0u {
            m = select(1.0, 0.0, image[idx] == val);
        } else {
            let d = (image[idx] - val) * params.inv_range;
            m = d * d;
        }
        acc = acc + w * m;
    }

    if params.first_term != 0u {
        costs[p] = acc;
    } else {
        costs[p] = costs[p] + acc;
    }
}
