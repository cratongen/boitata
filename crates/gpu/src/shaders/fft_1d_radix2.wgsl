struct FftStageParams {
    total_half: u32,
    stride: u32,
    half_n: u32,
    m: u32,
    dir: f32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
};

const PI: f32 = 3.14159265358979323846;

@group(0) @binding(0) var<uniform> params: FftStageParams;
@group(0) @binding(1) var<storage, read> src: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read_write> dst: array<vec2<f32>>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let tid = gid.x + gid.y * 4194240u;
    if tid >= params.total_half {
        return;
    }

    let stride = params.stride;
    let half_n = params.half_n;
    let n = half_n << 1u;

    let inner = tid % stride;
    let t = tid / stride;
    let b = t % half_n;
    let outer = t / half_n;
    let base = inner + outer * (stride * n);

    let u0 = src[base + b * stride];
    let u1 = src[base + (b + half_n) * stride];

    let k = b & (params.m - 1u);
    let angle = params.dir * PI * f32(k) / f32(params.m);
    let w = vec2<f32>(cos(angle), sin(angle));
    let v = vec2<f32>(
        w.x * u1.x - w.y * u1.y,
        w.x * u1.y + w.y * u1.x,
    );

    let dst_lo = (b << 1u) - k;
    let dst_hi = dst_lo + params.m;
    dst[base + dst_lo * stride] = u0 + v;
    dst[base + dst_hi * stride] = u0 - v;
}
