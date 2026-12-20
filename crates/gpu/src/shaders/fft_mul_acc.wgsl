struct FftMulAccParams {
    n_cells: u32,
    first_term: u32,
    pad_x: u32,
    pad_y: u32,
    mx: u32,
    my: u32,
    n_positions: u32,
    _p0: u32,
    coeff: f32,
    inv_n_cells: f32,
    base_cost: f32,
    _p1: u32,
};

@group(0) @binding(0) var<uniform> params: FftMulAccParams;
@group(0) @binding(1) var<storage, read> img_spec: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read> kern_spec: array<vec2<f32>>;
@group(0) @binding(3) var<storage, read_write> acc: array<vec2<f32>>;
@group(0) @binding(4) var<storage, read_write> costs: array<f32>;

@compute @workgroup_size(64, 1, 1)
fn mul_acc(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x + gid.y * 4194240u;
    if i >= params.n_cells {
        return;
    }
    let a = img_spec[i];
    let b = kern_spec[i];
    let prod = vec2<f32>(
        a.x * b.x + a.y * b.y,
        a.y * b.x - a.x * b.y,
    ) * params.coeff;
    if params.first_term != 0u {
        acc[i] = prod;
    } else {
        acc[i] = acc[i] + prod;
    }
}

@compute @workgroup_size(64, 1, 1)
fn extract_costs(@builtin(global_invocation_id) gid: vec3<u32>) {
    let p = gid.x + gid.y * 4194240u;
    if p >= params.n_positions {
        return;
    }
    let tx = p % params.mx;
    let rem = p / params.mx;
    let ty = rem % params.my;
    let tz = rem / params.my;
    let src_idx = tx + params.pad_x * (ty + params.pad_y * tz);
    costs[p] = params.base_cost + img_spec[src_idx].x * params.inv_n_cells;
}
