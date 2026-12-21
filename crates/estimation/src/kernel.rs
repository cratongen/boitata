//! Kriging of up to [`MAX`] samples on the stack: Cholesky of the sample
//! covariances in the variogram's frame, and the ordinary-kriging constraint
//! by its Schur complement.

use crate::Sample;
use crate::coincident::{EPS, close};
use crate::error::{EstimError, Result};
use crate::krige::{Estimate, Kind};
use nalgebra::Vector3;
use variogram::Variogram;
use variogram::model::Model;

pub(crate) const MAX: usize = 64;

/// Pivots at or below this fraction of the sill make the system singular.
const PIVOT: f64 = 1e-12;

pub(crate) enum FastOutcome {
    Solved(Result<Estimate>),
    HasCoincident,
    Fallback,
}

#[derive(Clone, Copy)]
enum CovEval<'a> {
    Zero,
    Spherical {
        sill: f64,
        inv_r: f64,
        r2: f64,
    },
    Exponential {
        sill: f64,
        neg3_inv_r: f64,
    },
    Gaussian {
        sill: f64,
        neg3_inv_r2: f64,
    },
    TwoSpherical {
        s1: f64,
        inv_r1: f64,
        r1_2: f64,
        s2: f64,
        inv_r2: f64,
        r2_2: f64,
    },
    SphericalExp {
        s1: f64,
        inv_r1: f64,
        r1_2: f64,
        s2: f64,
        neg3_inv_r2: f64,
    },
    General {
        vg: &'a Variogram,
        c0: f64,
    },
}

impl<'a> CovEval<'a> {
    #[inline]
    fn new(vg: &'a Variogram, c0: f64) -> Self {
        match vg.structures.as_slice() {
            [] => Self::Zero,
            [s] => match s.model {
                Model::Spherical => {
                    let r = s.range.max(f64::MIN_POSITIVE);
                    Self::Spherical {
                        sill: s.sill,
                        inv_r: 1.0 / r,
                        r2: r * r,
                    }
                }
                Model::Exponential => {
                    let r = s.range.max(f64::MIN_POSITIVE);
                    Self::Exponential {
                        sill: s.sill,
                        neg3_inv_r: -3.0 / r,
                    }
                }
                Model::Gaussian => {
                    let r = s.range.max(f64::MIN_POSITIVE);
                    Self::Gaussian {
                        sill: s.sill,
                        neg3_inv_r2: -3.0 / (r * r),
                    }
                }
                _ => Self::General { vg, c0 },
            },
            [a, b] => match (a.model, b.model) {
                (Model::Spherical, Model::Spherical) => {
                    let r1 = a.range.max(f64::MIN_POSITIVE);
                    let r2 = b.range.max(f64::MIN_POSITIVE);
                    Self::TwoSpherical {
                        s1: a.sill,
                        inv_r1: 1.0 / r1,
                        r1_2: r1 * r1,
                        s2: b.sill,
                        inv_r2: 1.0 / r2,
                        r2_2: r2 * r2,
                    }
                }
                (Model::Spherical, Model::Exponential) => {
                    let r1 = a.range.max(f64::MIN_POSITIVE);
                    let r2 = b.range.max(f64::MIN_POSITIVE);
                    Self::SphericalExp {
                        s1: a.sill,
                        inv_r1: 1.0 / r1,
                        r1_2: r1 * r1,
                        s2: b.sill,
                        neg3_inv_r2: -3.0 / r2,
                    }
                }
                (Model::Exponential, Model::Spherical) => {
                    let r1 = b.range.max(f64::MIN_POSITIVE);
                    let r2 = a.range.max(f64::MIN_POSITIVE);
                    Self::SphericalExp {
                        s1: b.sill,
                        inv_r1: 1.0 / r1,
                        r1_2: r1 * r1,
                        s2: a.sill,
                        neg3_inv_r2: -3.0 / r2,
                    }
                }
                _ => Self::General { vg, c0 },
            },
            _ => Self::General { vg, c0 },
        }
    }

    #[inline(always)]
    fn cov_pos_d2(self, d2: f64) -> f64 {
        match self {
            Self::Zero => 0.0,
            Self::Spherical { sill, inv_r, r2 } => {
                if d2 >= r2 {
                    0.0
                } else {
                    let t = d2.sqrt() * inv_r;
                    sill * (1.0 - t * (1.5 - 0.5 * t * t))
                }
            }
            Self::Exponential { sill, neg3_inv_r } => sill * (neg3_inv_r * d2.sqrt()).exp(),
            Self::Gaussian { sill, neg3_inv_r2 } => sill * (neg3_inv_r2 * d2).exp(),
            Self::TwoSpherical {
                s1,
                inv_r1,
                r1_2,
                s2,
                inv_r2,
                r2_2,
            } => {
                if d2 >= r1_2 && d2 >= r2_2 {
                    return 0.0;
                }
                let h = d2.sqrt();
                let mut sum = 0.0;
                if d2 < r1_2 {
                    let t = h * inv_r1;
                    sum += s1 * (1.0 - t * (1.5 - 0.5 * t * t));
                }
                if d2 < r2_2 {
                    let t = h * inv_r2;
                    sum += s2 * (1.0 - t * (1.5 - 0.5 * t * t));
                }
                sum
            }
            Self::SphericalExp {
                s1,
                inv_r1,
                r1_2,
                s2,
                neg3_inv_r2,
            } => {
                let h = d2.sqrt();
                let mut sum = s2 * (neg3_inv_r2 * h).exp();
                if d2 < r1_2 {
                    let t = h * inv_r1;
                    sum += s1 * (1.0 - t * (1.5 - 0.5 * t * t));
                }
                sum
            }
            Self::General { vg, c0 } => c0 - vg.gamma(d2.sqrt()),
        }
    }

    #[inline(always)]
    fn cov_d2(self, d2: f64, c0: f64) -> f64 {
        if d2 <= 0.0 { c0 } else { self.cov_pos_d2(d2) }
    }

    #[inline(always)]
    fn block_cov_d2(self, d2: f64, sill_no_nugget: f64) -> f64 {
        if d2 <= 0.0 {
            sill_no_nugget
        } else {
            self.cov_pos_d2(d2)
        }
    }
}

#[inline(always)]
fn dot4(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len().min(b.len());
    let mut s0 = 0.0;
    let mut s1 = 0.0;
    let mut s2 = 0.0;
    let mut s3 = 0.0;
    let mut k = 0;
    while k + 4 <= n {
        s0 += a[k] * b[k];
        s1 += a[k + 1] * b[k + 1];
        s2 += a[k + 2] * b[k + 2];
        s3 += a[k + 3] * b[k + 3];
        k += 4;
    }
    let mut s = (s0 + s1) + (s2 + s3);
    while k < n {
        s += a[k] * b[k];
        k += 1;
    }
    s
}

#[inline(always)]
fn dot2_4(row: &[f64], a: &[f64], b: &[f64]) -> (f64, f64) {
    let n = row.len().min(a.len()).min(b.len());
    let (mut a0, mut a1, mut a2, mut a3) = (0.0, 0.0, 0.0, 0.0);
    let (mut b0, mut b1, mut b2, mut b3) = (0.0, 0.0, 0.0, 0.0);
    let mut k = 0;
    while k + 4 <= n {
        let r0 = row[k];
        let r1 = row[k + 1];
        let r2 = row[k + 2];
        let r3 = row[k + 3];
        a0 += r0 * a[k];
        b0 += r0 * b[k];
        a1 += r1 * a[k + 1];
        b1 += r1 * b[k + 1];
        a2 += r2 * a[k + 2];
        b2 += r2 * b[k + 2];
        a3 += r3 * a[k + 3];
        b3 += r3 * b[k + 3];
        k += 4;
    }
    let mut sa = (a0 + a1) + (a2 + a3);
    let mut sb = (b0 + b1) + (b2 + b3);
    while k < n {
        let r = row[k];
        sa += r * a[k];
        sb += r * b[k];
        k += 1;
    }
    (sa, sb)
}

#[inline(always)]
fn dist2(a: &[f64; 3], b: &[f64; 3]) -> f64 {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    let dz = a[2] - b[2];
    dx * dx + dy * dy + dz * dz
}

#[inline(always)]
fn solve_sized<const S: usize>(
    kind: Kind,
    samples: &[Sample],
    l: &mut [[f64; S]; S],
    rhs: &[f64; S],
    c0: f64,
    support_variance: f64,
) -> Result<Estimate> {
    let n = samples.len();
    let mut inv_diag = [0.0f64; S];

    for i in 0..n {
        let (before, after) = l.split_at_mut(i);
        let row_i = &mut after[0];
        let mut diag_sub = 0.0;
        for j in 0..i {
            let s = dot4(&row_i[..j], &before[j][..j]);
            let lij = (row_i[j] - s) * inv_diag[j];
            row_i[j] = lij;
            diag_sub += lij * lij;
        }
        let d = row_i[i] - diag_sub;
        if d.is_nan() || d <= PIVOT * c0 {
            return Err(EstimError::Singular(format!(
                "kriging matrix is not positive definite at sample {i} of {n} (duplicate locations without a nugget, or a model not valid in 3D)"
            )));
        }
        let sd = d.sqrt();
        row_i[i] = sd;
        inv_diag[i] = 1.0 / sd;
    }

    let ordinary = !matches!(kind, Kind::Simple { .. });
    let mut y = [0.0f64; S];
    let mu = if ordinary {
        let mut yb = [0.0f64; S];
        for i in 0..n {
            let row = &l[i][..i];
            let (sa, sb) = dot2_4(row, &y[..i], &yb[..i]);
            let id = inv_diag[i];
            y[i] = (rhs[i] - sa) * id;
            yb[i] = (1.0 - sb) * id;
        }
        // C = L L^T => 1^T C^-1 c = y_b · y_a and 1^T C^-1 1 = y_b · y_b;
        // combining y = y_a - mu * y_b reduces the solve to one L^T back-substitution.
        let sum_a = dot4(&yb[..n], &y[..n]);
        let sum_b = dot4(&yb[..n], &yb[..n]);
        let mu = (sum_a - 1.0) / sum_b;
        for i in 0..n {
            y[i] -= mu * yb[i];
        }
        mu
    } else {
        for i in 0..n {
            let row = &l[i][..i];
            y[i] = (rhs[i] - dot4(row, &y[..i])) * inv_diag[i];
        }
        0.0
    };

    // Row-oriented AXPY back-substitution on L^T w = y keeps reads/writes contiguous.
    for i in (0..n).rev() {
        let wi = y[i] * inv_diag[i];
        y[i] = wi;
        let row = &l[i][..i];
        let mut j = 0;
        while j + 4 <= i {
            y[j] -= row[j] * wi;
            y[j + 1] -= row[j + 1] * wi;
            y[j + 2] -= row[j + 2] * wi;
            y[j + 3] -= row[j + 3] * wi;
            j += 4;
        }
        while j < i {
            y[j] -= row[j] * wi;
            j += 1;
        }
    }

    let weights = y[..n].to_vec();
    let value = match kind {
        Kind::Simple { mean } => {
            mean + weights
                .iter()
                .zip(samples)
                .map(|(w, s)| w * (s.value - mean))
                .sum::<f64>()
        }
        Kind::Indicator { threshold } => weights
            .iter()
            .zip(samples)
            .map(|(w, s)| w * f64::from(u8::from(s.value <= threshold)))
            .sum::<f64>()
            .clamp(0.0, 1.0),
        Kind::Ordinary => weights.iter().zip(samples).map(|(w, s)| w * s.value).sum(),
    };
    let sum_wc = dot4(&weights, &rhs[..n]);
    Ok(Estimate {
        value,
        variance: (support_variance - sum_wc - mu).max(0.0),
        n_used: n,
        weights,
        lagrange: mu,
        support_variance,
    })
}

#[inline(always)]
fn fill_and_solve_point_impl<const S: usize>(
    kind: Kind,
    target: &(f64, f64, f64),
    samples: &[Sample],
    vg: &Variogram,
    check_coincident: bool,
) -> FastOutcome {
    let n = samples.len();
    let frame = vg.anisotropy.as_ref().map(|a| a.matrix());
    let mut p = [[0.0f64; 3]; S];
    if let Some(m) = frame {
        for (q, s) in p[..n].iter_mut().zip(samples) {
            let d = m * Vector3::new(s.loc.0 - target.0, s.loc.1 - target.1, s.loc.2 - target.2);
            *q = [d.x, d.y, d.z];
        }
    } else {
        for (q, s) in p[..n].iter_mut().zip(samples) {
            *q = [s.loc.0 - target.0, s.loc.1 - target.1, s.loc.2 - target.2];
        }
    }

    let c0 = vg.total_sill();
    let cov = CovEval::new(vg, c0);
    let exact_only = vg.nugget > 1e-9 * c0;
    let check_bound2 = if !check_coincident {
        -1.0
    } else if exact_only {
        0.0
    } else if let Some(a) = &vg.anisotropy {
        let min_axis = a.angles.major.min(a.angles.semi).min(a.angles.minor);
        let b = EPS / min_axis;
        b * b * (1.0 + 1e-9)
    } else {
        EPS * EPS
    };

    let mut l = [[0.0f64; S]; S];
    let mut rhs = [0.0f64; S];
    for i in 0..n {
        let pi = p[i];
        let row = &mut l[i];
        for j in 0..i {
            let d2 = dist2(&pi, &p[j]);
            if d2 <= check_bound2
                && (exact_only || frame.is_none() || close(&samples[i].loc, &samples[j].loc))
            {
                return FastOutcome::HasCoincident;
            }
            row[j] = cov.cov_d2(d2, c0);
        }
        row[i] = c0 + samples[i].error_variance;
        let d2_t = pi[0] * pi[0] + pi[1] * pi[1] + pi[2] * pi[2];
        rhs[i] = cov.cov_d2(d2_t, c0);
    }

    FastOutcome::Solved(solve_sized::<S>(kind, samples, &mut l, &rhs, c0, c0))
}

#[inline(always)]
fn fill_and_solve_block_impl<const S: usize>(
    kind: Kind,
    pts: &[(f64, f64, f64)],
    samples: &[Sample],
    vg: &Variogram,
) -> FastOutcome {
    let n = samples.len();
    let m = pts.len();
    let origin = pts[0];
    let frame = vg.anisotropy.as_ref().map(|a| a.matrix());

    let mut p = [[0.0f64; 3]; S];
    if let Some(mat) = frame {
        for (q, s) in p[..n].iter_mut().zip(samples) {
            let d = mat * Vector3::new(s.loc.0 - origin.0, s.loc.1 - origin.1, s.loc.2 - origin.2);
            *q = [d.x, d.y, d.z];
        }
    } else {
        for (q, s) in p[..n].iter_mut().zip(samples) {
            *q = [s.loc.0 - origin.0, s.loc.1 - origin.1, s.loc.2 - origin.2];
        }
    }

    let c0 = vg.total_sill();
    let sill_no_nugget = c0 - vg.nugget;
    let cov = CovEval::new(vg, c0);
    let exact_only = vg.nugget > 1e-9 * c0;
    let check_bound2 = if exact_only {
        0.0
    } else if let Some(a) = &vg.anisotropy {
        let min_axis = a.angles.major.min(a.angles.semi).min(a.angles.minor);
        let b = EPS / min_axis;
        b * b * (1.0 + 1e-9)
    } else {
        EPS * EPS
    };

    let mut l = [[0.0f64; S]; S];
    for i in 0..n {
        let pi = p[i];
        let row = &mut l[i];
        for j in 0..i {
            let d2 = dist2(&pi, &p[j]);
            if d2 <= check_bound2
                && (exact_only || frame.is_none() || close(&samples[i].loc, &samples[j].loc))
            {
                return FastOutcome::HasCoincident;
            }
            row[j] = cov.cov_d2(d2, c0);
        }
        row[i] = c0 + samples[i].error_variance;
    }

    let mut rhs = [0.0f64; S];
    let cbb = if m == 1 {
        for i in 0..n {
            let pi = p[i];
            let d2 = pi[0] * pi[0] + pi[1] * pi[1] + pi[2] * pi[2];
            rhs[i] = cov.cov_d2(d2, c0);
        }
        c0
    } else {
        let mut q_stack = [[0.0f64; 3]; 64];
        let mut q_heap: Vec<[f64; 3]> = Vec::new();
        let q: &mut [[f64; 3]] = if m <= 64 {
            &mut q_stack[..m]
        } else {
            q_heap.resize(m, [0.0; 3]);
            &mut q_heap
        };
        if let Some(mat) = frame {
            for (dst, pt) in q.iter_mut().zip(pts) {
                let d = mat * Vector3::new(pt.0 - origin.0, pt.1 - origin.1, pt.2 - origin.2);
                *dst = [d.x, d.y, d.z];
            }
        } else {
            for (dst, pt) in q.iter_mut().zip(pts) {
                *dst = [pt.0 - origin.0, pt.1 - origin.1, pt.2 - origin.2];
            }
        }

        let inv_m = 1.0 / m as f64;
        for i in 0..n {
            let pi = p[i];
            let mut sum = 0.0;
            for qk in q.iter() {
                sum += cov.block_cov_d2(dist2(&pi, qk), sill_no_nugget);
            }
            rhs[i] = sum * inv_m;
        }

        let mut off_diag = 0.0;
        for i in 1..m {
            let qi = q[i];
            for qj in &q[..i] {
                off_diag += cov.block_cov_d2(dist2(&qi, qj), sill_no_nugget);
            }
        }
        (m as f64 * sill_no_nugget + 2.0 * off_diag) / (m * m) as f64
    };

    FastOutcome::Solved(solve_sized::<S>(kind, samples, &mut l, &rhs, c0, cbb))
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
unsafe fn fill_and_solve_point_avx2<const S: usize>(
    kind: Kind,
    target: &(f64, f64, f64),
    samples: &[Sample],
    vg: &Variogram,
    check_coincident: bool,
) -> FastOutcome {
    fill_and_solve_point_impl::<S>(kind, target, samples, vg, check_coincident)
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
unsafe fn fill_and_solve_block_avx2<const S: usize>(
    kind: Kind,
    pts: &[(f64, f64, f64)],
    samples: &[Sample],
    vg: &Variogram,
) -> FastOutcome {
    fill_and_solve_block_impl::<S>(kind, pts, samples, vg)
}

#[inline]
fn fill_and_solve_point<const S: usize>(
    kind: Kind,
    target: &(f64, f64, f64),
    samples: &[Sample],
    vg: &Variogram,
    check_coincident: bool,
) -> FastOutcome {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
        // SAFETY: AVX2 and FMA support verified at runtime above.
        return unsafe {
            fill_and_solve_point_avx2::<S>(kind, target, samples, vg, check_coincident)
        };
    }
    fill_and_solve_point_impl::<S>(kind, target, samples, vg, check_coincident)
}

#[inline]
fn fill_and_solve_block<const S: usize>(
    kind: Kind,
    pts: &[(f64, f64, f64)],
    samples: &[Sample],
    vg: &Variogram,
) -> FastOutcome {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
        // SAFETY: AVX2 and FMA support verified at runtime above.
        return unsafe { fill_and_solve_block_avx2::<S>(kind, pts, samples, vg) };
    }
    fill_and_solve_block_impl::<S>(kind, pts, samples, vg)
}

/// Kriging on the stack with fused coincident-sample detection.
pub(crate) fn krige_checked(
    kind: Kind,
    target: &(f64, f64, f64),
    samples: &[Sample],
    vg: &Variogram,
) -> FastOutcome {
    let n = samples.len();
    if n == 0 || n > MAX || !vg.is_stationary() {
        return FastOutcome::Fallback;
    }
    if n <= 16 {
        fill_and_solve_point::<16>(kind, target, samples, vg, true)
    } else if n <= 32 {
        fill_and_solve_point::<32>(kind, target, samples, vg, true)
    } else {
        fill_and_solve_point::<64>(kind, target, samples, vg, true)
    }
}

/// Block kriging on the stack with fused coincident-sample detection.
pub(crate) fn block_krige_checked(
    kind: Kind,
    pts: &[(f64, f64, f64)],
    samples: &[Sample],
    vg: &Variogram,
) -> FastOutcome {
    let n = samples.len();
    if n == 0 || n > MAX || !vg.is_stationary() {
        return FastOutcome::Fallback;
    }
    if n <= 16 {
        fill_and_solve_block::<16>(kind, pts, samples, vg)
    } else if n <= 32 {
        fill_and_solve_block::<32>(kind, pts, samples, vg)
    } else {
        fill_and_solve_block::<64>(kind, pts, samples, vg)
    }
}

/// Kriging on the stack, or `None` when the system is beyond it (no or more
/// than [`MAX`] samples, a variogram without a sill), which
/// [`crate::krige::krige_lu`] then takes. A covariance matrix that is not
/// positive definite (duplicates without nugget, a model not valid in 3D) is
/// [`EstimError::Singular`].
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn krige(
    kind: Kind,
    target: &(f64, f64, f64),
    samples: &[Sample],
    vg: &Variogram,
) -> Option<Result<Estimate>> {
    let n = samples.len();
    if n == 0 || n > MAX || !vg.is_stationary() {
        return None;
    }
    let out = if n <= 16 {
        fill_and_solve_point::<16>(kind, target, samples, vg, false)
    } else if n <= 32 {
        fill_and_solve_point::<32>(kind, target, samples, vg, false)
    } else {
        fill_and_solve_point::<64>(kind, target, samples, vg, false)
    };
    match out {
        FastOutcome::Solved(r) => Some(r),
        FastOutcome::HasCoincident | FastOutcome::Fallback => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::krige::krige_lu;
    use variogram::aniso::{Angles, Anisotropy};
    use variogram::model::{Model, Structure};

    fn unit(state: &mut u64) -> f64 {
        *state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (*state >> 11) as f64 / (1u64 << 53) as f64
    }

    fn variogram() -> Variogram {
        Variogram {
            nugget: 0.1,
            structures: vec![
                Structure::new(Model::Spherical, 0.6, 80.0),
                Structure::new(Model::Exponential, 0.3, 200.0),
            ],
            anisotropy: None,
        }
        .with_anisotropy(
            Anisotropy::new(Angles {
                azimuth: 30.0,
                dip: 10.0,
                rake: 0.0,
                major: 1.0,
                semi: 0.5,
                minor: 0.25,
            })
            .unwrap(),
        )
    }

    /// `n` samples scattered around a target at UTM-sized coordinates.
    fn system(state: &mut u64, n: usize) -> ((f64, f64, f64), Vec<Sample>) {
        let origin = (650_000.0, 7_400_000.0, 1_200.0);
        let samples = (0..n)
            .map(|_| {
                let p = (
                    origin.0 + unit(state) * 200.0,
                    origin.1 + unit(state) * 200.0,
                    origin.2 + unit(state) * 50.0,
                );
                Sample::new(p, unit(state) * 3.0)
            })
            .collect();
        let target = (origin.0 + 100.0, origin.1 + 100.0, origin.2 + 25.0);
        (target, samples)
    }

    fn close(a: f64, b: f64) -> bool {
        (a - b).abs() <= 1e-9 * (1.0 + a.abs().max(b.abs()))
    }

    #[test]
    fn matches_lu() {
        let vg = variogram();
        let mut state = 7;
        for trial in 0..300 {
            let n = 1 + trial % 40;
            let (target, samples) = system(&mut state, n);
            for kind in [
                Kind::Ordinary,
                Kind::Simple { mean: 1.2 },
                Kind::Indicator { threshold: 1.5 },
            ] {
                let fast = krige(kind, &target, &samples, &vg).unwrap().unwrap();
                let slow = krige_lu(kind, &target, &samples, &vg).unwrap();
                assert!(close(fast.value, slow.value), "value {trial} {kind:?}");
                assert!(
                    close(fast.variance, slow.variance),
                    "variance {trial} {kind:?}"
                );
                assert!(
                    close(fast.lagrange, slow.lagrange),
                    "lagrange {trial} {kind:?}"
                );
                for (a, b) in fast.weights.iter().zip(&slow.weights) {
                    assert!(close(*a, *b), "weight {trial} {kind:?}");
                }
            }
        }
    }

    #[test]
    fn ordinary_weights_sum_to_one() {
        let vg = variogram();
        let mut state = 11;
        for n in [1, 5, 32, MAX] {
            let (target, samples) = system(&mut state, n);
            let e = krige(Kind::Ordinary, &target, &samples, &vg)
                .unwrap()
                .unwrap();
            assert!((e.weights.iter().sum::<f64>() - 1.0).abs() < 1e-10);
            assert!(e.variance >= 0.0);
        }
    }

    #[test]
    fn exact_at_a_datum_without_nugget() {
        let vg = Variogram {
            nugget: 0.0,
            ..variogram()
        };
        let mut state = 3;
        let (_, samples) = system(&mut state, 20);
        let e = krige(Kind::Ordinary, &samples[4].loc, &samples, &vg)
            .unwrap()
            .unwrap();
        assert!((e.value - samples[4].value).abs() < 1e-9);
        assert!(e.variance < 1e-9);
    }

    #[test]
    fn duplicate_locations_are_singular_before_the_guard() {
        let vg = Variogram {
            nugget: 0.0,
            ..variogram()
        };
        let mut state = 5;
        let (target, mut samples) = system(&mut state, 6);
        samples.push(samples[0].clone());
        assert!(matches!(
            krige(Kind::Ordinary, &target, &samples, &vg),
            Some(Err(EstimError::Singular(_)))
        ));
        let e = crate::krige::krige(Kind::Ordinary, &target, &samples, &vg).unwrap();
        assert_eq!(e.weights[0], e.weights[6]);
    }

    #[test]
    fn falls_back_beyond_max_and_without_a_sill() {
        let mut state = 9;
        let (target, samples) = system(&mut state, MAX + 1);
        assert!(krige(Kind::Ordinary, &target, &samples, &variogram()).is_none());
        let power = Variogram::single(Model::Power { exponent: 1.5 }, 1.0, 100.0);
        assert!(krige(Kind::Ordinary, &target, &samples[..8], &power).is_none());
        assert!(krige(Kind::Ordinary, &target, &[], &variogram()).is_none());
    }

    #[test]
    fn measurement_error_enters_the_diagonal() {
        let vg = variogram();
        let mut state = 13;
        let (target, mut samples) = system(&mut state, 10);
        samples[2].error_variance = 0.4;
        let fast = krige(Kind::Ordinary, &target, &samples, &vg)
            .unwrap()
            .unwrap();
        let slow = krige_lu(Kind::Ordinary, &target, &samples, &vg).unwrap();
        assert!(close(fast.value, slow.value) && close(fast.variance, slow.variance));
    }
}
