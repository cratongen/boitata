//! Seed derivation shared by every seeded algorithm.

/// The SplitMix64 finalizer: a bijection on `u64` that scatters nearby
/// inputs across the whole range.
pub fn splitmix(z: u64) -> u64 {
    let z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    let z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Seed of realization (or stream) `k` under the user seed `seed`.
///
/// Stable and portable: pure integer arithmetic, identical on every platform
/// and release. Nearby seeds share no realization, and realization `k` does
/// not depend on how many are drawn. Nest it for streams within a
/// realization: `realization_seed(realization_seed(seed, k), j)`.
pub fn realization_seed(seed: u64, k: u64) -> u64 {
    splitmix(splitmix(seed) ^ k)
}

/// A standard-normal draw fixed by `key`: Box-Muller on two SplitMix64
/// outputs, so any draw can be made without a stream, in any order.
pub fn gaussian(key: u64) -> f64 {
    let unit = |z: u64| (z >> 11) as f64 / (1u64 << 53) as f64;
    let h = splitmix(key);
    let (u1, u2) = (unit(h) + 0.5 / (1u64 << 53) as f64, unit(splitmix(h)));
    (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
}

const PHILOX_M0: u32 = 0xD251_1F53;
const PHILOX_M1: u32 = 0xCD9E_8D57;
const PHILOX_W0: u32 = 0x9E37_79B9;
const PHILOX_W1: u32 = 0xBB67_AE85;

/// Philox-4x32-10 counter-based RNG (Salmon et al., 2011).
///
/// Pure 32-bit integer arithmetic so CPU and GPU (WGSL / CUDA) implementations
/// agree bit-for-bit without 64-bit emulation.
pub fn philox4x32(mut c: [u32; 4], mut k: [u32; 2]) -> [u32; 4] {
    for _ in 0..10 {
        let p0 = u64::from(PHILOX_M0) * u64::from(c[0]);
        let p1 = u64::from(PHILOX_M1) * u64::from(c[2]);
        let (lo0, hi0) = (p0 as u32, (p0 >> 32) as u32);
        let (lo1, hi1) = (p1 as u32, (p1 >> 32) as u32);
        c = [hi1 ^ c[1] ^ k[0], lo1, hi0 ^ c[3] ^ k[1], lo0];
        k[0] = k[0].wrapping_add(PHILOX_W0);
        k[1] = k[1].wrapping_add(PHILOX_W1);
    }
    c
}

/// Splits a 64-bit seed into the two 32-bit key words of [`philox4x32`].
pub fn philox_key(seed: u64) -> [u32; 2] {
    [seed as u32, (seed >> 32) as u32]
}

/// Maps a 32-bit word to `(0, 1)` in `f32` using 23 bits; exact in `f32`, strictly in `[2^-24, 1 - 2^-24]`.
pub fn u32_to_unit_f32(x: u32) -> f32 {
    ((x >> 9) as f32 + 0.5) * (1.0 / 8_388_608.0)
}

/// Four independent standard-normal `f32` draws from one [`philox4x32`] call.
pub fn philox_normals(counter: [u32; 4], key: [u32; 2]) -> [f32; 4] {
    let r = philox4x32(counter, key);
    let u0 = u32_to_unit_f32(r[0]);
    let u1 = u32_to_unit_f32(r[1]);
    let u2 = u32_to_unit_f32(r[2]);
    let u3 = u32_to_unit_f32(r[3]);
    let rad0 = (-2.0 * u0.ln()).sqrt();
    let ang0 = std::f32::consts::TAU * u1;
    let rad1 = (-2.0 * u2.ln()).sqrt();
    let ang1 = std::f32::consts::TAU * u3;
    [
        rad0 * ang0.cos(),
        rad0 * ang0.sin(),
        rad1 * ang1.cos(),
        rad1 * ang1.sin(),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn philox_matches_known_statistics_and_is_deterministic() {
        let key = philox_key(realization_seed(7, 0));
        let mut draws = Vec::with_capacity(200_000);
        for i in 0..50_000u32 {
            draws.extend_from_slice(&philox_normals([i, 0, 0, 0], key));
        }
        let n = draws.len() as f64;
        let mean = draws.iter().map(|&x| f64::from(x)).sum::<f64>() / n;
        let var = draws
            .iter()
            .map(|&x| (f64::from(x) - mean).powi(2))
            .sum::<f64>()
            / n;
        assert!(mean.abs() < 0.01, "mean {mean}");
        assert!((var - 1.0).abs() < 0.01, "variance {var}");
        assert!(draws.iter().all(|v| v.is_finite()));
        assert_eq!(
            philox4x32([0, 0, 0, 0], [0, 0]),
            [0x6627_E8D5, 0xE169_C58D, 0xBC57_AC4C, 0x9B00_DBD8]
        );
    }

    #[test]
    fn gaussian_is_standard_normal_and_fixed_by_its_key() {
        let draws: Vec<f64> = (0..200_000u64)
            .map(|k| gaussian(realization_seed(7, k)))
            .collect();
        let n = draws.len() as f64;
        let mean = draws.iter().sum::<f64>() / n;
        let var = draws.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / n;
        assert!(mean.abs() < 0.01, "mean {mean}");
        assert!((var - 1.0).abs() < 0.01, "variance {var}");
        assert!(draws.iter().all(|v| v.is_finite()));
        assert_eq!(gaussian(42), gaussian(42));
    }

    #[test]
    fn fixed_values() {
        assert_eq!(splitmix(0), 0xE220_A839_7B1D_CDAF);
        assert_eq!(realization_seed(0, 0), splitmix(splitmix(0)));
    }

    #[test]
    fn nearby_seeds_share_no_realization() {
        let seeds: std::collections::HashSet<u64> = (0..100)
            .flat_map(|s| (0..1000).map(move |k| realization_seed(s, k)))
            .collect();
        assert_eq!(seeds.len(), 100_000);
    }
}
