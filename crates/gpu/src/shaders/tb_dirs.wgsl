// Generates unit directions (on sphere) and projected tmin for each `(b, band)`.
// Expects `philox.wgsl` prepended.

struct TbDirParams {
    n_bands: u32,
    batch: u32,
    _pad0: u32,
    _pad1: u32,
    corners: array<vec4<f32>, 8>,
};

@group(0) @binding(0) var<uniform> params: TbDirParams;
@group(0) @binding(1) var<storage, read> keys: array<vec2<u32>>;
@group(0) @binding(2) var<storage, read_write> out_dirs: array<vec4<f32>>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x + gid.y * 4194240u;
    let total = params.batch * params.n_bands;
    if idx >= total {
        return;
    }
    let b = idx / params.n_bands;
    let band = idx % params.n_bands;
    let key = keys[b];

    var attempt: u32 = 0u;
    var dir = vec3<f32>(1.0f, 0.0f, 0.0f);
    loop {
        let z = philox_normals(vec4<u32>(band, attempt, 0u, 1u), key);
        let v = z.xyz;
        let len = length(v);
        if len > 1e-6f {
            dir = v / len;
            break;
        }
        attempt = attempt + 1u;
        if attempt >= 16u {
            break;
        }
    }
    var tmin = 1e30f;
    for (var c: u32 = 0u; c < 8u; c = c + 1u) {
        tmin = min(tmin, dot(params.corners[c].xyz, dir));
    }
    out_dirs[idx] = vec4<f32>(dir, tmin);
}
