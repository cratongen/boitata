// Banded lower-triangular Cholesky matvec `L * w`.

struct TbBandParams {
    n_nodes: u32,
    width: u32,
    n_bands: u32,
    batch: u32,
    struct_idx: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};

@group(0) @binding(0) var<uniform> params: TbBandParams;
@group(0) @binding(1) var<storage, read> factor: array<f32>;
@group(0) @binding(2) var<storage, read> noise_in: array<f32>;
@group(0) @binding(3) var<storage, read_write> bands_out: array<f32>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    let band = gid.y;
    let b = gid.z;
    if i >= params.n_nodes || band >= params.n_bands || b >= params.batch {
        return;
    }
    let w = params.width;
    let row_base = i * w;
    let band_base = (b * params.n_bands + band) * params.n_nodes;
    let lo_pad = select(0u, w - 1u - i, i + 1u < w);
    let w_start = select(i + 1u - w, 0u, i + 1u < w);
    var acc = 0.0f;
    for (var k: u32 = lo_pad; k < w; k = k + 1u) {
        acc = fma(factor[row_base + k], noise_in[band_base + w_start + (k - lo_pad)], acc);
    }
    bands_out[band_base + i] = acc;
}
