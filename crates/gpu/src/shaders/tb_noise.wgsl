// Fills standard normal noise `[batch * n_bands * n_nodes]` (4 normals per Philox call).
// Expects `philox.wgsl` prepended.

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
@group(0) @binding(1) var<storage, read> keys: array<vec2<u32>>;
@group(0) @binding(2) var<storage, read_write> noise_out: array<f32>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let quad = gid.x;
    let n_quads = (params.n_nodes + 3u) >> 2u;
    if quad >= n_quads {
        return;
    }
    let band = gid.y;
    let b = gid.z;
    if band >= params.n_bands || b >= params.batch {
        return;
    }
    let key = keys[b];
    let z = philox_normals(vec4<u32>(quad, band, params.struct_idx, 2u), key);
    let i0 = quad << 2u;
    let base = (b * params.n_bands + band) * params.n_nodes + i0;
    let n = params.n_nodes;
    noise_out[base] = z.x;
    if i0 + 1u < n {
        noise_out[base + 1u] = z.y;
    }
    if i0 + 2u < n {
        noise_out[base + 2u] = z.z;
    }
    if i0 + 3u < n {
        noise_out[base + 3u] = z.w;
    }
}
