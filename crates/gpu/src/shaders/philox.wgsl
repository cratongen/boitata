// Philox-4x32-10 counter-based RNG (Salmon et al., 2011).
// Bit-for-bit identical to `boitata_core::rng::philox4x32`.

const PHILOX_M0: u32 = 0xD2511F53u;
const PHILOX_M1: u32 = 0xCD9E8D57u;
const PHILOX_W0: u32 = 0x9E3779B9u;
const PHILOX_W1: u32 = 0xBB67AE85u;
const TAU_F32: f32 = 6.283185307179586f;

fn mulhi_u32(a: u32, b: u32) -> u32 {
    let a_lo = a & 0xFFFFu;
    let a_hi = a >> 16u;
    let b_lo = b & 0xFFFFu;
    let b_hi = b >> 16u;
    let p0 = a_lo * b_lo;
    let p1 = a_lo * b_hi;
    let p2 = a_hi * b_lo;
    let p3 = a_hi * b_hi;
    let mid = (p0 >> 16u) + (p1 & 0xFFFFu) + (p2 & 0xFFFFu);
    return p3 + (p1 >> 16u) + (p2 >> 16u) + (mid >> 16u);
}

fn philox4x32(counter: vec4<u32>, key_in: vec2<u32>) -> vec4<u32> {
    var c = counter;
    var k = key_in;
    for (var r: u32 = 0u; r < 10u; r = r + 1u) {
        let lo0 = PHILOX_M0 * c.x;
        let hi0 = mulhi_u32(PHILOX_M0, c.x);
        let lo1 = PHILOX_M1 * c.z;
        let hi1 = mulhi_u32(PHILOX_M1, c.z);
        c = vec4<u32>(hi1 ^ c.y ^ k.x, lo1, hi0 ^ c.w ^ k.y, lo0);
        k.x = k.x + PHILOX_W0;
        k.y = k.y + PHILOX_W1;
    }
    return c;
}

fn u32_to_unit_f32(x: u32) -> f32 {
    return (f32(x >> 9u) + 0.5f) * (1.0f / 8388608.0f);
}

fn philox_normals(counter: vec4<u32>, key: vec2<u32>) -> vec4<f32> {
    let r = philox4x32(counter, key);
    let u0 = u32_to_unit_f32(r.x);
    let u1 = u32_to_unit_f32(r.y);
    let u2 = u32_to_unit_f32(r.z);
    let u3 = u32_to_unit_f32(r.w);
    let rad0 = sqrt(-2.0f * log(u0));
    let ang0 = TAU_F32 * u1;
    let rad1 = sqrt(-2.0f * log(u2));
    let ang1 = TAU_F32 * u3;
    return vec4<f32>(
        rad0 * cos(ang0),
        rad0 * sin(ang0),
        rad1 * cos(ang1),
        rad1 * sin(ang1),
    );
}
