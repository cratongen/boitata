// Truncates up to 4 conditioned latent Gaussian fields through a PGS truncation rule
// and packs 4 realizations per u32 into `packed_cats[node * words_per_node + word]`.

struct PgsTruncParams {
    n_targets: u32,
    batch: u32,
    words_per_node: u32,
    n_fields: u32,
    n_regions: u32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
};

struct GpuPgsRegion {
    facies: u32,
    n_bounds: u32,
    _p0: u32,
    _p1: u32,
    lo: vec4<f32>,
    hi: vec4<f32>,
};

@group(0) @binding(0) var<uniform> params: PgsTruncParams;
@group(0) @binding(1) var<storage, read> latent: array<f32>;
@group(0) @binding(2) var<storage, read> regions: array<GpuPgsRegion>;
@group(0) @binding(3) var<storage, read_write> packed_cats: array<u32>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let node = gid.x + gid.z * 4194240u;
    let word = gid.y;
    if node >= params.n_targets || word >= params.words_per_node {
        return;
    }
    let field_stride = params.batch * params.n_targets;
    var fallback: u32 = 0u;
    if params.n_regions > 0u {
        fallback = regions[0].facies;
    }
    var packed: u32 = 0u;
    let b0 = word << 2u;

    for (var lane: u32 = 0u; lane < 4u; lane = lane + 1u) {
        let b = b0 + lane;
        if b >= params.batch {
            break;
        }
        let bn = b * params.n_targets + node;
        var y0 = 0.0f;
        var y1 = 0.0f;
        var y2 = 0.0f;
        var y3 = 0.0f;
        if params.n_fields > 0u {
            y0 = latent[bn];
        }
        if params.n_fields > 1u {
            y1 = latent[field_stride + bn];
        }
        if params.n_fields > 2u {
            y2 = latent[2u * field_stride + bn];
        }
        if params.n_fields > 3u {
            y3 = latent[3u * field_stride + bn];
        }

        var chosen = fallback;
        for (var r: u32 = 0u; r < params.n_regions; r = r + 1u) {
            let reg = regions[r];
            let nb = min(reg.n_bounds, params.n_fields);
            var ok = true;
            if nb > 0u && !(y0 > reg.lo.x && y0 <= reg.hi.x) {
                ok = false;
            }
            if nb > 1u && !(y1 > reg.lo.y && y1 <= reg.hi.y) {
                ok = false;
            }
            if nb > 2u && !(y2 > reg.lo.z && y2 <= reg.hi.z) {
                ok = false;
            }
            if nb > 3u && !(y3 > reg.lo.w && y3 <= reg.hi.w) {
                ok = false;
            }
            if ok {
                chosen = reg.facies;
                break;
            }
        }
        packed = packed | ((chosen & 0xFFu) << (lane * 8u));
    }

    packed_cats[node * params.words_per_node + word] = packed;
}
