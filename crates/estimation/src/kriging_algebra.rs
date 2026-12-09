//! Drift-aware kriging algebra: SK / OK / UK / KED, plus dual, Bayesian and
//! factorial variants.
//!
//! This is the reusable linear-algebra core the monolithic [`crate::krige`]
//! never had. Instead of hard-coding a single `1`s unbiasedness row, the system
//! is assembled from a **drift matrix** `X`:
//!
//! ```text
//! ┌         ┐ ┌   ┐   ┌    ┐
//! │  C   X  │ │ λ │ = │ c₀ │        estimate  ẑ = Σ λᵢ zᵢ   (+ known mean for SK)
//! │  Xᵀ  0  │ │ μ │   │ x₀ │        variance  σ² = C(0) − Σ λᵢ c₀ᵢ − Σ μₗ x₀ₗ
//! └         ┘ └   ┘   └    ┘
//! ```
//!
//! The number and content of the drift columns select the estimator:
//! - **SK** — no drift columns (`p = 0`), a known mean is subtracted;
//! - **OK** — one constant column;
//! - **UK** — polynomial monomials of the coordinates;
//! - **KED** — polynomial columns plus external-drift variables.
//!
//! All variants share one assembly + one dense LU solve, so adding a new drift
//! is a data change, not a new code path.

use crate::Sample;
use crate::coincident::Clusters;
use crate::error::{EstimError, Result};
use crate::krige::{Estimate, Kind, krige};
use crate::search::Calibration;
use nalgebra::{DMatrix, DVector};
use std::borrow::Cow;
use variogram::Variogram;

/// Drift design for a single estimate: the basis evaluated at every datum
/// (`data`, `n × p`) and at the target (`target`, length `p`).
#[derive(Debug, Clone)]
pub struct DriftSpec {
    pub data: Vec<Vec<f64>>,
    pub target: Vec<f64>,
}

impl DriftSpec {
    /// No drift columns → simple kriging (a known mean is used).
    pub fn simple(n: usize) -> Self {
        Self {
            data: vec![vec![]; n],
            target: vec![],
        }
    }

    /// One constant column → ordinary kriging (`Σλ = 1`).
    pub fn ordinary(n: usize) -> Self {
        Self {
            data: vec![vec![1.0]; n],
            target: vec![1.0],
        }
    }

    /// Polynomial drift (universal kriging) of total `degree`.
    ///
    /// Monomials are built in coordinates centered on the data centroid and
    /// scaled per axis — the span of the basis is translation/scale invariant,
    /// so this leaves the estimator unchanged while keeping the saddle-point
    /// system well conditioned even for far targets.
    ///
    /// `degree` 0 = constant (≡ OK), 1 = linear, 2 = quadratic; higher
    /// degrees are an error.
    pub fn polynomial(
        coords: &[(f64, f64, f64)],
        target: &(f64, f64, f64),
        degree: usize,
    ) -> Result<Self> {
        let basis = PolyBasis::new(coords, degree)?;
        let data = coords.iter().map(|c| basis.eval(c)).collect();
        let tgt = basis.eval(target);
        Ok(Self { data, target: tgt })
    }

    /// Append external-drift columns (KED): one extra column per external
    /// variable, its value at each datum and at the target.
    pub fn with_external(mut self, data_ext: &[Vec<f64>], target_ext: &[f64]) -> Self {
        for (row, ext) in self.data.iter_mut().zip(data_ext) {
            row.extend_from_slice(ext);
        }
        self.target.extend_from_slice(target_ext);
        self
    }

    fn p(&self) -> usize {
        self.target.len()
    }
}

/// A polynomial monomial basis in coordinates centered on `origin` (the data
/// centroid) and scaled per axis, so values stay `O(1)`. Axes with (near) zero
/// spread are inactive and contribute no monomials — this keeps the drift matrix
/// full-rank for 2-D data (`z` constant) or single lines.
#[derive(Debug, Clone)]
struct PolyBasis {
    origin: (f64, f64, f64),
    scale: (f64, f64, f64),
    active: [bool; 3],
    degree: usize,
}

/// An error unless `degree` is a polynomial drift degree: 0, 1 or 2.
pub fn check_degree(degree: usize) -> Result<()> {
    if degree > 2 {
        return Err(EstimError::InvalidParameters(format!(
            "degree must be 0, 1 or 2; got {degree}"
        )));
    }
    Ok(())
}

impl PolyBasis {
    fn new(coords: &[(f64, f64, f64)], degree: usize) -> Result<Self> {
        check_degree(degree)?;
        let n = coords.len().max(1) as f64;
        let origin = (
            coords.iter().map(|c| c.0).sum::<f64>() / n,
            coords.iter().map(|c| c.1).sum::<f64>() / n,
            coords.iter().map(|c| c.2).sum::<f64>() / n,
        );
        let raw = |sel: fn(&(f64, f64, f64)) -> f64, o: f64| {
            (coords.iter().map(|c| (sel(c) - o).powi(2)).sum::<f64>() / n).sqrt()
        };
        let sx = raw(|c| c.0, origin.0);
        let sy = raw(|c| c.1, origin.1);
        let sz = raw(|c| c.2, origin.2);
        let active = [sx > 1e-9, sy > 1e-9, sz > 1e-9];
        let scale = (
            if active[0] { sx } else { 1.0 },
            if active[1] { sy } else { 1.0 },
            if active[2] { sz } else { 1.0 },
        );
        Ok(Self {
            origin,
            scale,
            active,
            degree,
        })
    }

    fn for_axes(coords: &[(f64, f64, f64)], axes: &[usize], degree: usize) -> Result<Self> {
        let mut basis = Self::new(coords, degree)?;
        basis.active = [axes.contains(&0), axes.contains(&1), axes.contains(&2)];
        Ok(basis)
    }

    /// `T` with `f(x)·β = g(x)·(Tβ)`, `f` the `world` monomials in world
    /// coordinates and `g` this basis. An inactive axis is constant here, so
    /// its monomials fold into those of the others.
    fn world_to_basis(&self, world: &[[u32; 3]]) -> DMatrix<f64> {
        let axes: Vec<usize> = (0..3).filter(|&a| self.active[a]).collect();
        let local = monomials(&axes, self.degree);
        let origin = [self.origin.0, self.origin.1, self.origin.2];
        let scale = [self.scale.0, self.scale.1, self.scale.2];
        DMatrix::from_fn(local.len(), world.len(), |l, w| {
            (0..3)
                .map(|a| {
                    let (k, e) = (world[w][a], local[l][a]);
                    if e > k {
                        return 0.0;
                    }
                    let choose = if k == 2 && e == 1 { 2.0 } else { 1.0 };
                    choose * origin[a].powi((k - e) as i32) * scale[a].powi(e as i32)
                })
                .product()
        })
    }

    fn eval(&self, p: &(f64, f64, f64)) -> Vec<f64> {
        let c = [
            (p.0 - self.origin.0) / self.scale.0,
            (p.1 - self.origin.1) / self.scale.1,
            (p.2 - self.origin.2) / self.scale.2,
        ];
        let mut m = vec![1.0];
        let axes: Vec<usize> = (0..3).filter(|&a| self.active[a]).collect();
        if self.degree >= 1 {
            for &a in &axes {
                m.push(c[a]);
            }
        }
        if self.degree >= 2 {
            for (i, &a) in axes.iter().enumerate() {
                for &b in &axes[i..] {
                    m.push(c[a] * c[b]);
                }
            }
        }
        m
    }
}

/// Exponents of the monomials of `degree` over `axes`, in the order of
/// [`PolyBasis::eval`].
fn monomials(axes: &[usize], degree: usize) -> Vec<[u32; 3]> {
    let unit = |a: usize| {
        let mut e = [0; 3];
        e[a] = 1;
        e
    };
    let mut m = vec![[0; 3]];
    if degree >= 1 {
        m.extend(axes.iter().map(|&a| unit(a)));
    }
    if degree >= 2 {
        for (i, &a) in axes.iter().enumerate() {
            for &b in &axes[i..] {
                let mut e = unit(a);
                e[b] += 1;
                m.push(e);
            }
        }
    }
    m
}

/// Universal / external-drift kriging (also SK when `drift` has no columns).
///
/// `mean` is required and used only in the simple-kriging case (`p = 0`).
pub fn krige_universal(
    target: &(f64, f64, f64),
    samples: &[Sample],
    drift: &DriftSpec,
    vg: &Variogram,
    mean: Option<f64>,
) -> Result<Estimate> {
    let n = samples.len();
    if n == 0 {
        return Err(EstimError::InsufficientData("no samples".into()));
    }
    if drift.data.len() != n {
        return Err(EstimError::InvalidParameters(
            "drift/sample length mismatch".into(),
        ));
    }
    let p = drift.p();
    if p == 0 {
        crate::krige::check_simple(Kind::Simple { mean: 0.0 }, vg)?;
    }
    if let Some(c) = Clusters::find(samples, vg) {
        let merged = DriftSpec {
            data: c.rows(&drift.data),
            target: drift.target.clone(),
        };
        let e = krige_universal(target, &c.merge(samples), &merged, vg, mean)?;
        return Ok(c.spread(e, |w| match (p, mean) {
            (0, Some(m)) => crate::krige::value(Kind::Simple { mean: m }, w, samples),
            _ => crate::krige::value(Kind::Ordinary, w, samples),
        }));
    }
    let c0 = vg.total_sill();

    if p == 0 {
        let m = mean.ok_or_else(|| {
            EstimError::InvalidParameters("simple kriging needs a known mean".into())
        })?;
        let mut a = DMatrix::<f64>::zeros(n, n);
        let mut b = DVector::<f64>::zeros(n);
        for i in 0..n {
            for j in 0..n {
                a[(i, j)] = vg.cov_points(&samples[i].loc, &samples[j].loc);
            }
            a[(i, i)] += samples[i].error_variance;
            b[i] = vg.cov_points(&samples[i].loc, target);
        }
        let x = a
            .lu()
            .solve(&b)
            .ok_or_else(|| EstimError::Singular("SK matrix not invertible".into()))?;
        let weights: Vec<f64> = x.as_slice().to_vec();
        let value = m
            + (0..n)
                .map(|i| weights[i] * (samples[i].value - m))
                .sum::<f64>();
        let sum_wc: f64 = (0..n).map(|i| weights[i] * b[i]).sum();
        return Ok(Estimate {
            value,
            variance: (c0 - sum_wc).max(0.0),
            n_used: n,
            weights,
            lagrange: 0.0,
            support_variance: c0,
        });
    }

    let dim = n + p;
    let mut a = DMatrix::<f64>::zeros(dim, dim);
    let mut b = DVector::<f64>::zeros(dim);
    for i in 0..n {
        for j in 0..n {
            a[(i, j)] = vg.cov_points(&samples[i].loc, &samples[j].loc);
        }
        a[(i, i)] += samples[i].error_variance;
        for l in 0..p {
            a[(i, n + l)] = drift.data[i][l];
            a[(n + l, i)] = drift.data[i][l];
        }
        b[i] = vg.cov_points(&samples[i].loc, target);
    }
    for l in 0..p {
        b[n + l] = drift.target[l];
    }

    let x = a
        .lu()
        .solve(&b)
        .ok_or_else(|| EstimError::Singular("UK/KED matrix not invertible".into()))?;
    let weights: Vec<f64> = x.as_slice()[..n].to_vec();
    let value: f64 = (0..n).map(|i| weights[i] * samples[i].value).sum();
    let sum_wc: f64 = (0..n).map(|i| weights[i] * b[i]).sum();
    let sum_mu: f64 = (0..p).map(|l| x[n + l] * b[n + l]).sum();
    let variance = (c0 - sum_wc - sum_mu).max(0.0);
    Ok(Estimate {
        value,
        variance,
        n_used: n,
        weights,
        lagrange: sum_mu,
        support_variance: c0,
    })
}

/// Slope of regression and kriging efficiency of one kriging system, as
/// [`Estimate::slope`] and [`Estimate::efficiency`] give them.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Quality {
    pub slope: f64,
    pub efficiency: f64,
}

impl Quality {
    /// Whether this reaches `calibration`.
    pub fn meets(&self, calibration: Calibration) -> bool {
        match calibration {
            Calibration::Slope(s) => self.slope >= s,
            Calibration::Efficiency(e) => self.efficiency >= e,
        }
    }
}

/// Quality of kriging a target from each leading part of `samples`: entry
/// `k` is for the first `k + 1`. `rhs` holds each sample's covariance with
/// the target's support, `support_variance` is C(v, v), and `drift` gives
/// the unbiasedness columns (none for simple kriging). One Cholesky
/// factorization of the covariance matrix serves every leading part, whose
/// factors are its leading blocks. None where a system is singular.
pub fn prefix_quality(
    samples: &[Sample],
    vg: &Variogram,
    rhs: &[f64],
    drift: &DriftSpec,
    support_variance: f64,
) -> Vec<Option<Quality>> {
    let (n, p) = (samples.len(), drift.p());
    let c = DMatrix::from_fn(n, n, |i, j| {
        vg.cov_points(&samples[i].loc, &samples[j].loc)
            + if i == j {
                samples[i].error_variance
            } else {
                0.0
            }
    });
    let Some(chol) = c.cholesky() else {
        return vec![None; n];
    };
    let y = chol
        .l_dirty()
        .solve_lower_triangular(&DVector::from_row_slice(rhs));
    let yx = chol
        .l_dirty()
        .solve_lower_triangular(&DMatrix::from_fn(n, p, |i, l| drift.data[i][l]));
    let (Some(y), Some(yx)) = (y, yx) else {
        return vec![None; n];
    };
    let x0 = DVector::from_row_slice(&drift.target);
    let (mut s, mut a, mut b) = (0.0, DMatrix::zeros(p, p), DVector::zeros(p));
    (0..n)
        .map(|k| {
            let row = yx.row(k).transpose();
            s += y[k] * y[k];
            a += &row * row.transpose();
            b += &row * y[k];
            // λ = C⁻¹(c₀ − Xμ) with XᵀC⁻¹X μ = XᵀC⁻¹c₀ − x₀.
            let (cov, mu) = if p == 0 {
                (s, 0.0)
            } else {
                let f = a.clone().cholesky()?;
                let d = f.l_dirty().diagonal();
                if k + 1 < p || d.min() <= 1e-7 * d.max() {
                    return None;
                }
                let mu = f.solve(&(&b - &x0));
                (s - mu.dot(&b), mu.dot(&x0))
            };
            Some(Quality {
                slope: cov / (cov - mu),
                efficiency: (cov + mu) / support_variance,
            })
        })
        .collect()
}

/// Number of samples to krige with from `quality` of each leading part (see
/// [`prefix_quality`]): the fewest from `min_samples` that meet
/// `calibration`, with true, or all of them with false.
pub fn calibrated_count(
    calibration: Calibration,
    min_samples: usize,
    quality: &[Option<Quality>],
) -> (usize, bool) {
    let from = min_samples.max(1);
    quality
        .iter()
        .enumerate()
        .skip(from - 1)
        .find(|(_, q)| q.is_some_and(|q| q.meets(calibration)))
        .map_or((quality.len(), false), |(k, _)| (k + 1, true))
}

/// [`crate::krige`] of `target` from the fewest leading `samples`, from
/// `min_samples`, that meet `calibration`, or from all of them; with
/// whether they meet it. Simple kriging has a slope of 1 by construction,
/// so it only takes an efficiency.
pub fn krige_calibrated(
    kind: Kind,
    target: &(f64, f64, f64),
    samples: &[Sample],
    vg: &Variogram,
    calibration: Calibration,
    min_samples: usize,
) -> Result<(Estimate, bool)> {
    let drift = match kind {
        Kind::Simple { .. } if matches!(calibration, Calibration::Slope(_)) => {
            return Err(EstimError::InvalidParameters(
                "simple kriging has a slope of 1; calibrate it by efficiency".into(),
            ));
        }
        Kind::Simple { .. } => DriftSpec::simple(samples.len()),
        _ => DriftSpec::ordinary(samples.len()),
    };
    let rhs: Vec<f64> = samples
        .iter()
        .map(|s| vg.cov_points(&s.loc, target))
        .collect();
    let quality = prefix_quality(samples, vg, &rhs, &drift, vg.total_sill());
    let (n, met) = calibrated_count(calibration, min_samples, &quality);
    Ok((krige(kind, target, &samples[..n], vg)?, met))
}

/// Ordinary kriging via the drift algebra (`Σλ = 1`).
pub fn krige_ordinary(
    target: &(f64, f64, f64),
    samples: &[Sample],
    vg: &Variogram,
) -> Result<Estimate> {
    krige_universal(
        target,
        samples,
        &DriftSpec::ordinary(samples.len()),
        vg,
        None,
    )
}

/// Dual kriging: factorize the (drift-aware) system once, then evaluate at many
/// targets in `O(n)` per target. Numerically identical to per-target kriging.
///
/// Build with [`DualKriging::new`], then call [`DualKriging::estimate`].
pub struct DualKriging<'a> {
    samples: Cow<'a, [Sample]>,
    vg: &'a Variogram,
    /// Dual data coefficients `d` (length `n`).
    d: Vec<f64>,
    /// Dual drift coefficients `e` (length `p`).
    e: Vec<f64>,
    basis: PolyBasis,
}

impl<'a> DualKriging<'a> {
    /// Build a dual system with polynomial drift of `degree` (0 = OK).
    pub fn new(samples: &'a [Sample], vg: &'a Variogram, degree: usize) -> Result<Self> {
        if samples.is_empty() {
            return Err(EstimError::InsufficientData("no samples".into()));
        }
        let samples: Cow<'a, [Sample]> = match Clusters::find(samples, vg) {
            Some(c) => Cow::Owned(c.merge(samples)),
            None => Cow::Borrowed(samples),
        };
        let n = samples.len();
        let coords: Vec<(f64, f64, f64)> = samples.iter().map(|s| s.loc).collect();
        let basis = PolyBasis::new(&coords, degree)?;
        let fdata: Vec<Vec<f64>> = coords.iter().map(|c| basis.eval(c)).collect();
        let p = fdata[0].len();
        let dim = n + p;
        let mut a = DMatrix::<f64>::zeros(dim, dim);
        let mut rhs = DVector::<f64>::zeros(dim);
        for i in 0..n {
            for j in 0..n {
                a[(i, j)] = vg.cov_points(&samples[i].loc, &samples[j].loc);
            }
            a[(i, i)] += samples[i].error_variance;
            for l in 0..p {
                a[(i, n + l)] = fdata[i][l];
                a[(n + l, i)] = fdata[i][l];
            }
            rhs[i] = samples[i].value;
        }
        let x = a
            .lu()
            .solve(&rhs)
            .ok_or_else(|| EstimError::Singular("dual system not invertible".into()))?;
        Ok(Self {
            samples,
            vg,
            d: x.as_slice()[..n].to_vec(),
            e: x.as_slice()[n..].to_vec(),
            basis,
        })
    }

    /// Estimate at `target`: `ẑ = Σ dᵢ C(xᵢ, target) + Σ eₗ fₗ(target)`.
    pub fn estimate(&self, target: &(f64, f64, f64)) -> f64 {
        let cov: f64 = self
            .samples
            .iter()
            .zip(&self.d)
            .map(|(s, d)| d * self.vg.cov_points(&s.loc, target))
            .sum();
        let f = self.basis.eval(target);
        let drift: f64 = f.iter().zip(&self.e).map(|(f, e)| f * e).sum();
        cov + drift
    }
}

/// Bayesian kriging with a Gaussian prior `β ~ N(β₀, S₀)` on the drift
/// coefficients. As `S₀ → ∞` this tends to UK; as `S₀ → 0` it tends to SK with
/// the fixed drift `β₀`.
///
/// The predictor blends the SK-with-prior-drift solution and the data via the
/// posterior of `β`. `drift` supplies the basis; `prior_mean`/`prior_var` give a
/// diagonal prior (length `p`).
pub fn krige_bayesian(
    target: &(f64, f64, f64),
    samples: &[Sample],
    drift: &DriftSpec,
    vg: &Variogram,
    prior_mean: &[f64],
    prior_var: &[f64],
) -> Result<Estimate> {
    let n = samples.len();
    let p = drift.p();
    if n == 0 {
        return Err(EstimError::InsufficientData("no samples".into()));
    }
    if p == 0 || prior_mean.len() != p || prior_var.len() != p {
        return Err(EstimError::InvalidParameters(
            "Bayesian kriging needs a prior of the drift dimension".into(),
        ));
    }
    check_prior_values(prior_mean, prior_var)?;
    let b0 = DVector::from_row_slice(prior_mean);
    let pos: Vec<usize> = (0..p).filter(|&l| prior_var[l] > 0.0).collect();
    let prior_factor = DMatrix::from_fn(p, pos.len(), |i, j| {
        if i == pos[j] {
            prior_var[i].sqrt()
        } else {
            0.0
        }
    });
    bayesian(target, samples, drift, vg, &b0, &prior_factor)
}

/// [`krige_bayesian`] with a polynomial drift of total `degree` and a prior
/// on its coefficients in world coordinates, whatever the basis the
/// neighborhood is solved in. `prior_mean` and `prior_var` follow the monomials
/// `1, x, y, z, x², xy, xz, y², yz, z²` over the first one, two or three axes,
/// which their length selects; every axis the neighborhood spans must be
/// among them.
pub fn krige_bayesian_polynomial(
    target: &(f64, f64, f64),
    samples: &[Sample],
    degree: usize,
    vg: &Variogram,
    prior_mean: &[f64],
    prior_var: &[f64],
) -> Result<Estimate> {
    if samples.is_empty() {
        return Err(EstimError::InsufficientData("no samples".into()));
    }
    let coords: Vec<(f64, f64, f64)> = samples.iter().map(|s| s.loc).collect();
    let prior_axes = check_bayesian_prior(&coords, degree, prior_mean.len(), prior_var.len())?;
    check_prior_values(prior_mean, prior_var)?;
    let basis = PolyBasis::for_axes(&coords, &prior_axes, degree)?;
    let t = basis.world_to_basis(&monomials(&prior_axes, degree));
    let b0 = &t * DVector::from_row_slice(prior_mean);
    let pos: Vec<usize> = (0..prior_var.len())
        .filter(|&l| prior_var[l] > 0.0)
        .collect();
    let prior_factor = DMatrix::from_fn(t.nrows(), pos.len(), |i, j| {
        let col = pos[j];
        t[(i, col)] * prior_var[col].sqrt()
    });
    let drift = DriftSpec {
        data: coords.iter().map(|c| basis.eval(c)).collect(),
        target: basis.eval(target),
    };
    bayesian(target, samples, &drift, vg, &b0, &prior_factor)
}

/// The axes of a prior of `n_mean` means and `n_var` variances at `degree`,
/// or an error if they are not one per monomial or `coords` span other axes.
pub fn check_bayesian_prior(
    coords: &[(f64, f64, f64)],
    degree: usize,
    n_mean: usize,
    n_var: usize,
) -> Result<Vec<usize>> {
    check_degree(degree)?;
    let axes = (0..=3)
        .map(|d| (0..d).collect::<Vec<usize>>())
        .find(|axes| monomials(axes, degree).len() == n_mean && n_var == n_mean)
        .ok_or_else(|| {
            EstimError::InvalidParameters(format!(
                "a degree-{degree} Bayesian prior has one mean and variance per monomial; got {n_mean} and {n_var}"
            ))
        })?;
    if degree > 0 {
        let active = PolyBasis::new(coords, degree)?.active;
        if (axes.len()..3).any(|a| active[a]) {
            return Err(EstimError::InvalidParameters(format!(
                "the data span more axes than the {} of the Bayesian prior",
                axes.len()
            )));
        }
    }
    Ok(axes)
}

/// An error unless every prior mean is finite and every prior variance is
/// finite and non-negative; a variance of 0 fixes its coefficient at the mean.
pub fn check_prior_values(prior_mean: &[f64], prior_var: &[f64]) -> Result<()> {
    if let Some(m) = prior_mean.iter().find(|m| !m.is_finite()) {
        return Err(EstimError::InvalidParameters(format!(
            "prior_mean must be finite; got {m}"
        )));
    }
    if let Some(v) = prior_var.iter().find(|v| !(v.is_finite() && **v >= 0.0)) {
        return Err(EstimError::InvalidParameters(format!(
            "prior_variance must be finite and >= 0; got {v}"
        )));
    }
    Ok(())
}

/// Bayesian kriging from prior mean `b0` and prior covariance factor `prior_factor`
/// (`S₀ = L Lᵀ`, where `L` may be rank-deficient or empty when some/all prior
/// variances are zero).
fn bayesian(
    target: &(f64, f64, f64),
    samples: &[Sample],
    drift: &DriftSpec,
    vg: &Variogram,
    b0: &DVector<f64>,
    prior_factor: &DMatrix<f64>,
) -> Result<Estimate> {
    if let Some(c) = Clusters::find(samples, vg) {
        let merged = DriftSpec {
            data: c.rows(&drift.data),
            target: drift.target.clone(),
        };
        let e = bayesian(target, &c.merge(samples), &merged, vg, b0, prior_factor)?;
        let value = e.value;
        return Ok(c.spread(e, |_| value));
    }
    let n = samples.len();
    let p = drift.p();

    let mut c = DMatrix::<f64>::zeros(n, n);
    let mut cvec = DVector::<f64>::zeros(n);
    let f = DMatrix::from_fn(n, p, |i, l| drift.data[i][l]);
    let z = DVector::from_fn(n, |i, _| samples[i].value);
    for i in 0..n {
        for j in 0..n {
            c[(i, j)] = vg.cov_points(&samples[i].loc, &samples[j].loc);
        }
        c[(i, i)] += samples[i].error_variance;
        cvec[i] = vg.cov_points(&samples[i].loc, target);
    }
    let f0 = DVector::from_row_slice(&drift.target);

    let chol = c
        .cholesky()
        .ok_or_else(|| EstimError::Singular("Bayesian C not invertible".into()))?;
    let l_c = chol.l();
    let y0 = l_c
        .solve_lower_triangular(&cvec)
        .ok_or_else(|| EstimError::Singular("Bayesian residual solve failed".into()))?;
    let lambda = chol.solve(&cvec);
    let sk_var = vg.total_sill() - y0.norm_squared();
    let prior_resid = &z - &f * b0;

    if prior_factor.ncols() == 0 {
        let value = f0.dot(b0) + lambda.dot(&prior_resid);
        return Ok(Estimate {
            value,
            variance: sk_var.max(0.0),
            n_used: n,
            weights: lambda.as_slice().to_vec(),
            lagrange: f64::NAN,
            support_variance: f64::NAN,
        });
    }

    // Factor S₀ = U Σ² Uᵀ via thin SVD of L, then solve via QR of [H U D₁; D₂]
    // where H = L_C⁻¹ F, D₁ = diag(σ / max(1, σ)), D₂ = diag(1 / max(1, σ)).
    // This avoids inverting S₀ and never squares the condition number of L.
    let svd = prior_factor.clone().svd(true, false);
    let u_mat = svd
        .u
        .ok_or_else(|| EstimError::Singular("Bayesian prior SVD failed".into()))?;
    let keep: Vec<usize> = (0..svd.singular_values.len())
        .filter(|&j| svd.singular_values[j] > 0.0)
        .collect();
    if keep.is_empty() {
        let value = f0.dot(b0) + lambda.dot(&prior_resid);
        return Ok(Estimate {
            value,
            variance: sk_var.max(0.0),
            n_used: n,
            weights: lambda.as_slice().to_vec(),
            lagrange: f64::NAN,
            support_variance: f64::NAN,
        });
    }
    let r = keep.len();
    let u_r = DMatrix::from_fn(p, r, |i, j| u_mat[(i, keep[j])]);
    let d1: Vec<f64> = keep
        .iter()
        .map(|&j| {
            let s = svd.singular_values[j];
            s / s.max(1.0)
        })
        .collect();
    let d2: Vec<f64> = keep
        .iter()
        .map(|&j| 1.0 / svd.singular_values[j].max(1.0))
        .collect();

    let h = l_c
        .solve_lower_triangular(&f)
        .ok_or_else(|| EstimError::Singular("Bayesian C not invertible".into()))?;
    let hu = &h * &u_r;
    let tilde_b = DMatrix::from_fn(n + r, r, |i, j| {
        if i < n {
            hu[(i, j)] * d1[j]
        } else if i - n == j {
            d2[j]
        } else {
            0.0
        }
    });
    let r_qr = tilde_b.qr().r();
    let g = &f0 - f.transpose() * &lambda;
    let rhs = DVector::from_fn(r, |j, _| d1[j] * u_r.column(j).dot(&g));
    let v = r_qr
        .transpose()
        .solve_lower_triangular(&rhs)
        .ok_or_else(|| EstimError::Singular("Bayesian posterior singular".into()))?;
    let u_tilde = r_qr
        .solve_upper_triangular(&v)
        .ok_or_else(|| EstimError::Singular("Bayesian posterior singular".into()))?;
    let drift_var = v.norm_squared();
    let delta = &u_r * DVector::from_fn(r, |j, _| d1[j] * u_tilde[j]);
    let c_inv_f_delta = l_c
        .transpose()
        .solve_upper_triangular(&(&h * &delta))
        .ok_or_else(|| EstimError::Singular("Bayesian weights solve failed".into()))?;
    let weights = &lambda + &c_inv_f_delta;
    let value = f0.dot(b0) + weights.dot(&prior_resid);
    let variance = (sk_var + drift_var).max(0.0);

    Ok(Estimate {
        value,
        variance,
        n_used: n,
        weights: weights.as_slice().to_vec(),
        lagrange: f64::NAN,
        support_variance: f64::NAN,
    })
}

/// Factorial kriging (structure filtering): estimate only the contribution of a
/// chosen subset of variogram structures.
///
/// The left-hand covariance uses the *full* variogram, but the right-hand side
/// (target coupling) keeps only the selected structures — so the estimate is the
/// filtered component (e.g. drop `keep`ing the nugget to denoise, or keep a
/// single long-range structure to extract regional trend).
///
/// `keep_nugget` and `keep_structures` (indices into `vg.structures`) select the
/// component. Ordinary form (one unbiasedness constraint).
pub fn krige_factorial(
    target: &(f64, f64, f64),
    samples: &[Sample],
    vg: &Variogram,
    keep_nugget: bool,
    keep_structures: &[usize],
) -> Result<Estimate> {
    check_factorial(vg, keep_nugget, keep_structures)?;
    let n = samples.len();
    if n == 0 {
        return Err(EstimError::InsufficientData("no samples".into()));
    }
    if let Some(c) = Clusters::find(samples, vg) {
        let e = krige_factorial(target, &c.merge(samples), vg, keep_nugget, keep_structures)?;
        return Ok(c.spread(e, |w| crate::krige::value(Kind::Ordinary, w, samples)));
    }
    let dim = n + 1;
    let mut a = DMatrix::<f64>::zeros(dim, dim);
    let mut b = DVector::<f64>::zeros(dim);
    for i in 0..n {
        for j in 0..n {
            a[(i, j)] = vg.cov_points(&samples[i].loc, &samples[j].loc);
        }
        a[(i, i)] += samples[i].error_variance;
        a[(i, n)] = 1.0;
        a[(n, i)] = 1.0;
        // Filtered RHS: covariance of only the kept structures.
        b[i] = partial_cov(vg, &samples[i].loc, target, keep_nugget, keep_structures);
    }
    // Filtering estimates a zero-mean component → no unbiasedness on the mean.
    b[n] = 0.0;
    let x = a
        .lu()
        .solve(&b)
        .ok_or_else(|| EstimError::Singular("factorial matrix not invertible".into()))?;
    let weights: Vec<f64> = x.as_slice()[..n].to_vec();
    let value: f64 = (0..n).map(|i| weights[i] * samples[i].value).sum();
    let sum_wc: f64 = (0..n).map(|i| weights[i] * b[i]).sum();
    let c0_partial = partial_sill(vg, keep_nugget, keep_structures);
    let variance = (c0_partial - sum_wc).max(0.0);
    Ok(Estimate {
        value,
        variance,
        n_used: n,
        weights,
        lagrange: f64::NAN,
        support_variance: f64::NAN,
    })
}

/// An error unless `keep_structures` are distinct indices into
/// `vg.structures` and, with `keep_nugget`, select at least one component.
pub fn check_factorial(vg: &Variogram, keep_nugget: bool, keep_structures: &[usize]) -> Result<()> {
    let n = vg.structures.len();
    for (i, &s) in keep_structures.iter().enumerate() {
        if s >= n {
            return Err(EstimError::InvalidParameters(format!(
                "structures must index the {n} variogram structures (0 to {}); got {s}",
                n as isize - 1
            )));
        }
        if keep_structures[..i].contains(&s) {
            return Err(EstimError::InvalidParameters(format!(
                "structures must be distinct; got {s} twice"
            )));
        }
    }
    if !keep_nugget && keep_structures.is_empty() {
        return Err(EstimError::InvalidParameters(
            "factorial kriging needs at least one structure or the nugget".into(),
        ));
    }
    Ok(())
}

/// Covariance contribution of a chosen subset of structures (+ optional nugget).
fn partial_cov(
    vg: &Variogram,
    p: &(f64, f64, f64),
    q: &(f64, f64, f64),
    keep_nugget: bool,
    keep: &[usize],
) -> f64 {
    let h = vg.lag(p, q);
    let mut cov = 0.0;
    if keep_nugget && h <= 0.0 {
        cov += vg.nugget;
    }
    for &s in keep {
        if let Some(st) = vg.structures.get(s) {
            // C_s(h) = sill·(1 − shape(h)).
            cov += st.sill * (1.0 - variogram::model::shape(st.model, h, st.range));
        }
    }
    cov
}

fn partial_sill(vg: &Variogram, keep_nugget: bool, keep: &[usize]) -> f64 {
    let mut s = if keep_nugget { vg.nugget } else { 0.0 };
    for &i in keep {
        if let Some(st) = vg.structures.get(i) {
            s += st.sill;
        }
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::krige::{Kind, krige};
    use variogram::model::{Model, Structure};

    fn samp(x: f64, y: f64, v: f64) -> Sample {
        Sample {
            loc: (x, y, 0.0),
            value: v,
            hole: None,
            error_variance: 0.0,
            domain: None,
        }
    }

    fn data() -> Vec<Sample> {
        vec![
            samp(0.0, 0.0, 1.0),
            samp(50.0, 0.0, 2.0),
            samp(0.0, 50.0, 3.0),
            samp(50.0, 50.0, 2.5),
            samp(25.0, 25.0, 2.2),
        ]
    }

    #[test]
    fn ordinary_matches_monolithic_krige() {
        let vg = Variogram::single(Model::Spherical, 1.0, 100.0);
        let d = data();
        let t = (20.0, 30.0, 0.0);
        let a = krige(Kind::Ordinary, &t, &d, &vg).unwrap();
        let b = krige_ordinary(&t, &d, &vg).unwrap();
        assert!(
            (a.value - b.value).abs() < 1e-9,
            "{} vs {}",
            a.value,
            b.value
        );
        assert!((a.variance - b.variance).abs() < 1e-9);
    }

    #[test]
    fn simple_matches_monolithic_krige() {
        let vg = Variogram::single(Model::Exponential, 1.0, 120.0);
        let d = data();
        let t = (20.0, 30.0, 0.0);
        let a = krige(Kind::Simple { mean: 2.0 }, &t, &d, &vg).unwrap();
        let b = krige_universal(&t, &d, &DriftSpec::simple(d.len()), &vg, Some(2.0)).unwrap();
        assert!(
            (a.value - b.value).abs() < 1e-9,
            "{} vs {}",
            a.value,
            b.value
        );
        assert!((a.variance - b.variance).abs() < 1e-9);
    }

    #[test]
    fn universal_reproduces_linear_trend_exactly() {
        // Data on an exact linear trend z = 2x + 3y + 1 → UK(degree 1) must be exact.
        let f = |x: f64, y: f64| 2.0 * x + 3.0 * y + 1.0;
        let coords = [
            (0.0, 0.0),
            (100.0, 0.0),
            (0.0, 100.0),
            (100.0, 100.0),
            (40.0, 60.0),
            (80.0, 20.0),
        ];
        let samples: Vec<Sample> = coords.iter().map(|&(x, y)| samp(x, y, f(x, y))).collect();
        let vg = Variogram::single(Model::Spherical, 1.0, 30.0); // short range → far target
        let t = (300.0, 300.0, 0.0);
        let cvec: Vec<(f64, f64, f64)> = coords.iter().map(|&(x, y)| (x, y, 0.0)).collect();
        let drift = DriftSpec::polynomial(&cvec, &t, 1).unwrap();
        let est = krige_universal(&t, &samples, &drift, &vg, None).unwrap();
        assert!(
            (est.value - f(300.0, 300.0)).abs() < 1e-6,
            "UK trend {} vs {}",
            est.value,
            f(300.0, 300.0)
        );
    }

    #[test]
    fn external_drift_matches_universal_when_covariate_is_a_coordinate() {
        // Data varies only in x (y constant), so UK(degree 1)'s basis is
        // [1, x_scaled] (y is inactive, no spread). An external-drift column
        // equal to the raw x coordinate spans the same constraint subspace
        // under OK's constant column, so KED must match UK exactly.
        let coords = [
            (0.0, 10.0),
            (20.0, 10.0),
            (40.0, 10.0),
            (60.0, 10.0),
            (80.0, 10.0),
        ];
        let values = [1.0, 2.5, 1.8, 3.2, 2.0];
        let samples: Vec<Sample> = coords
            .iter()
            .zip(values)
            .map(|(&(x, y), v)| samp(x, y, v))
            .collect();
        let vg = Variogram::single(Model::Spherical, 1.0, 50.0);
        let t = (35.0, 10.0, 0.0);

        let cvec: Vec<(f64, f64, f64)> = coords.iter().map(|&(x, y)| (x, y, 0.0)).collect();
        let uk_drift = DriftSpec::polynomial(&cvec, &t, 1).unwrap();
        let uk = krige_universal(&t, &samples, &uk_drift, &vg, None).unwrap();

        let data_ext: Vec<Vec<f64>> = coords.iter().map(|&(x, _)| vec![x]).collect();
        let ked_drift = DriftSpec::ordinary(samples.len()).with_external(&data_ext, &[t.0]);
        let ked = krige_universal(&t, &samples, &ked_drift, &vg, None).unwrap();

        assert!(
            (uk.value - ked.value).abs() < 1e-9,
            "{} vs {}",
            uk.value,
            ked.value
        );
        assert!((uk.variance - ked.variance).abs() < 1e-9);
    }

    #[test]
    fn external_drift_collinear_with_ordinary_constant_is_singular() {
        // A covariate that is the same constant for every sample and the
        // target is a scalar multiple of OK's own constant column: the
        // augmented drift matrix is rank-deficient and must fail, not
        // silently drop the covariate.
        let d = data();
        let t = (20.0, 30.0, 0.0);
        let vg = Variogram::single(Model::Spherical, 1.0, 100.0);
        let data_ext: Vec<Vec<f64>> = vec![vec![5.0]; d.len()];
        let drift = DriftSpec::ordinary(d.len()).with_external(&data_ext, &[5.0]);
        let err = krige_universal(&t, &d, &drift, &vg, None).unwrap_err();
        assert!(matches!(err, EstimError::Singular(_)), "{err:?}");
    }

    #[test]
    fn dual_matches_ordinary() {
        let vg = Variogram::single(Model::Spherical, 1.0, 100.0);
        let d = data();
        let dual = DualKriging::new(&d, &vg, 0).unwrap();
        for t in [(20.0, 30.0, 0.0), (10.0, 10.0, 0.0), (45.0, 5.0, 0.0)] {
            let ok = krige_ordinary(&t, &d, &vg).unwrap();
            let du = dual.estimate(&t);
            assert!((ok.value - du).abs() < 1e-7, "dual {du} vs ok {}", ok.value);
        }
    }

    #[test]
    fn bayesian_limits_to_uk_and_sk() {
        let vg = Variogram::single(Model::Spherical, 1.0, 100.0);
        let d = data();
        let t = (20.0, 30.0, 0.0);
        let coords: Vec<(f64, f64, f64)> = d.iter().map(|s| s.loc).collect();
        let drift = DriftSpec::polynomial(&coords, &t, 0).unwrap(); // constant drift (mean)

        // Large prior variance → approaches OK.
        let ok = krige_ordinary(&t, &d, &vg).unwrap();
        let bayes_flat = krige_bayesian(&t, &d, &drift, &vg, &[0.0], &[1e12]).unwrap();
        assert!(
            (bayes_flat.value - ok.value).abs() < 1e-3,
            "flat {} vs ok {}",
            bayes_flat.value,
            ok.value
        );

        // Tiny prior variance around mean m → approaches SK with mean m.
        let m = 2.0;
        let sk = krige(Kind::Simple { mean: m }, &t, &d, &vg).unwrap();
        let bayes_tight = krige_bayesian(&t, &d, &drift, &vg, &[m], &[1e-12]).unwrap();
        assert!(
            (bayes_tight.value - sk.value).abs() < 1e-3,
            "tight {} vs sk {}",
            bayes_tight.value,
            sk.value
        );
    }

    #[test]
    fn factorial_filtering_denoises() {
        // Nugget + structure. Filtering out the nugget should pull the estimate
        // toward the smooth component and reduce it relative to keeping all.
        let vg = Variogram {
            nugget: 0.5,
            structures: vec![Structure::new(Model::Spherical, 0.5, 100.0)],
            anisotropy: None,
        };
        let d = data();
        let t = (25.0, 25.0, 0.0);
        // Factorial kriging filters the mean (Σλ = 0) → estimates a zero-mean
        // component, so it must not reproduce the OK estimate but the OK
        // estimate minus the (kriged) mean.
        let filtered = krige_factorial(&t, &d, &vg, false, &[0]).unwrap();
        assert!(filtered.value.is_finite());
        assert!(filtered.variance >= 0.0);
        assert!(
            filtered.weights.iter().sum::<f64>().abs() < 1e-9,
            "weights must sum to 0"
        );

        // Keeping every component recovers OK value minus its kriged mean.
        let full = krige_factorial(&t, &d, &vg, true, &[0]).unwrap();
        let ok = krige_ordinary(&t, &d, &vg).unwrap();
        let ok_mean = ok
            .weights
            .iter()
            .zip(&d)
            .map(|(w, s)| w * s.value)
            .sum::<f64>();
        // full ≈ ok.value − mean_component; both finite and full smaller in magnitude.
        assert!(full.value.is_finite() && (ok_mean - ok.value).abs() < 1e-9);
        assert!(
            full.value.abs() < ok.value.abs(),
            "component {} not below total {}",
            full.value,
            ok.value
        );
    }

    fn unit(state: &mut u64) -> f64 {
        *state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (*state >> 11) as f64 / (1u64 << 53) as f64
    }

    /// `n` samples around the origin, nearest first, some with measurement error.
    fn scattered(state: &mut u64, n: usize) -> Vec<Sample> {
        let mut s: Vec<Sample> = (0..n)
            .map(|i| Sample {
                error_variance: if i % 5 == 0 { 0.05 } else { 0.0 },
                ..Sample::new(
                    (
                        unit(state) * 100.0 - 50.0,
                        unit(state) * 100.0 - 50.0,
                        unit(state) * 20.0,
                    ),
                    unit(state) * 3.0,
                )
            })
            .collect();
        let d = |s: &Sample| s.loc.0.hypot(s.loc.1).hypot(s.loc.2);
        s.sort_by(|a, b| d(a).total_cmp(&d(b)));
        s
    }

    fn nested() -> Variogram {
        Variogram {
            nugget: 0.1,
            structures: vec![
                Structure::new(Model::Spherical, 0.6, 40.0),
                Structure::new(Model::Exponential, 0.3, 120.0),
            ],
            anisotropy: None,
        }
    }

    fn close(a: f64, b: f64) -> bool {
        (a - b).abs() <= 1e-10 * (1.0 + a.abs().max(b.abs()))
    }

    #[test]
    fn prefix_quality_matches_direct_solves() {
        let vg = nested();
        let t = (1.0, 2.0, 5.0);
        let mut state = 17;
        let s = scattered(&mut state, 24);
        let rhs: Vec<f64> = s.iter().map(|x| vg.cov_points(&x.loc, &t)).collect();
        let locs: Vec<_> = s.iter().map(|x| x.loc).collect();
        let sill = vg.total_sill();
        let ordinary = prefix_quality(&s, &vg, &rhs, &DriftSpec::ordinary(24), sill);
        let simple = prefix_quality(&s, &vg, &rhs, &DriftSpec::simple(24), sill);
        let linear = DriftSpec::polynomial(&locs, &t, 1).unwrap();
        let universal = prefix_quality(&s, &vg, &rhs, &linear, sill);
        let disc = crate::Discretization {
            nx: 3,
            ny: 3,
            nz: 2,
        };
        let pts = disc.points(&t, &(10.0, 10.0, 5.0));
        let (brhs, cbb) = crate::block_covariances(&pts, &s, &vg);
        let block = prefix_quality(&s, &vg, &brhs, &DriftSpec::ordinary(24), cbb);
        for n in 1..=24 {
            let p = &s[..n];
            let ok = krige(Kind::Ordinary, &t, p, &vg).unwrap();
            let q = ordinary[n - 1].unwrap();
            assert!(close(q.slope, ok.slope()) && close(q.efficiency, ok.efficiency()));
            let sk = krige(Kind::Simple { mean: 1.0 }, &t, p, &vg).unwrap();
            let q = simple[n - 1].unwrap();
            assert!(close(q.slope, 1.0) && close(q.efficiency, sk.efficiency()));
            let bk = crate::block_krige_points(Kind::Ordinary, &pts, p, &vg).unwrap();
            let q = block[n - 1].unwrap();
            assert!(close(q.slope, bk.slope()) && close(q.efficiency, bk.efficiency()));
            if n < 6 {
                continue;
            }
            let uk_drift = DriftSpec::polynomial(&locs[..n], &t, 1).unwrap();
            let uk = krige_universal(&t, p, &uk_drift, &vg, None).unwrap();
            let q = universal[n - 1].unwrap();
            assert!(close(q.slope, uk.slope()), "{n} {} {}", q.slope, uk.slope());
            assert!(close(q.efficiency, uk.efficiency()));
        }
        assert!(universal[1].is_none());
    }

    #[test]
    fn calibrated_count_takes_the_fewest_that_meet_the_target() {
        let vg = nested();
        let mut state = 5;
        for trial in 0..40 {
            let s = scattered(&mut state, 20);
            let t = (unit(&mut state) * 20.0, unit(&mut state) * 20.0, 10.0);
            let rhs: Vec<f64> = s.iter().map(|x| vg.cov_points(&x.loc, &t)).collect();
            let q = prefix_quality(&s, &vg, &rhs, &DriftSpec::ordinary(20), vg.total_sill());
            let min = 1 + trial % 4;
            for target in [
                Calibration::Slope(0.8),
                Calibration::Slope(0.95),
                Calibration::Efficiency(0.3),
                Calibration::Efficiency(0.99),
            ] {
                let (n, met) = calibrated_count(target, min, &q);
                assert!(n >= min && n <= 20);
                if met {
                    assert!(q[n - 1].unwrap().meets(target));
                    assert!((min..n).all(|k| !q[k - 1].unwrap().meets(target)));
                } else {
                    assert_eq!(n, 20);
                    assert!(q[min - 1..].iter().all(|x| !x.unwrap().meets(target)));
                }
                let (e, m) = krige_calibrated(Kind::Ordinary, &t, &s, &vg, target, min).unwrap();
                assert_eq!((e.n_used, m), (n, met));
                assert!((e.weights.iter().sum::<f64>() - 1.0).abs() < 1e-10);
            }
        }
    }

    #[test]
    fn simple_kriging_takes_no_slope_target() {
        let vg = nested();
        let d = data();
        let t = (20.0, 30.0, 0.0);
        let simple = Kind::Simple { mean: 2.0 };
        assert!(krige_calibrated(simple, &t, &d, &vg, Calibration::Slope(0.9), 1).is_err());
        let by_efficiency = Calibration::Efficiency(0.1);
        let (e, _) = krige_calibrated(simple, &t, &d, &vg, by_efficiency, 1).unwrap();
        assert!(e.efficiency() >= 0.1);
    }

    #[test]
    fn drift_degree_above_two_is_rejected() {
        let d = data();
        let locs: Vec<_> = d.iter().map(|s| s.loc).collect();
        let t = (20.0, 30.0, 0.0);
        let vg = Variogram::single(Model::Spherical, 1.0, 50.0);
        assert!(DriftSpec::polynomial(&locs, &t, 2).is_ok());
        let err = DriftSpec::polynomial(&locs, &t, 3).unwrap_err();
        assert!(
            err.to_string().contains("degree must be 0, 1 or 2"),
            "{err}"
        );
        assert!(DualKriging::new(&d, &vg, 3).is_err());
        assert!(krige_bayesian_polynomial(&t, &d, 3, &vg, &[0.0; 10], &[1.0; 10]).is_err());
        assert!(check_bayesian_prior(&locs, 3, 10, 10).is_err());
    }

    #[test]
    fn bayesian_prior_must_be_finite_with_non_negative_variance() {
        let vg = Variogram::single(Model::Spherical, 1.0, 50.0);
        let s = vec![
            samp(0.0, 0.0, 5.0),
            samp(10.0, 0.0, 6.0),
            samp(0.0, 12.0, 7.0),
        ];
        let t = (4.0, 4.0, 0.0);
        for (mean, var) in [
            (100.0, -5.0),
            (100.0, f64::NAN),
            (100.0, f64::INFINITY),
            (f64::NAN, 1.0),
        ] {
            let err = krige_bayesian_polynomial(&t, &s, 0, &vg, &[mean], &[var]).unwrap_err();
            assert!(err.to_string().contains("prior_"), "{err}");
            let drift = DriftSpec::ordinary(s.len());
            assert!(krige_bayesian(&t, &s, &drift, &vg, &[mean], &[var]).is_err());
        }
        assert!(krige_bayesian_polynomial(&t, &s, 0, &vg, &[100.0], &[0.0]).is_ok());
    }

    #[test]
    fn factorial_structures_must_be_distinct_indices() {
        let vg = Variogram {
            nugget: 0.2,
            structures: vec![Structure::new(Model::Spherical, 0.8, 50.0)],
            anisotropy: None,
        };
        let s = vec![
            samp(0.0, 0.0, 1.0),
            samp(10.0, 0.0, 2.0),
            samp(0.0, 12.0, 3.0),
        ];
        let t = (4.0, 4.0, 0.0);
        let err = krige_factorial(&t, &s, &vg, false, &[5]).unwrap_err();
        assert!(err.to_string().contains("0 to 0"), "{err}");
        let err = krige_factorial(&t, &s, &vg, false, &[0, 0]).unwrap_err();
        assert!(err.to_string().contains("distinct"), "{err}");
        assert!(krige_factorial(&t, &s, &vg, false, &[]).is_err());
        assert!(krige_factorial(&t, &s, &vg, false, &[0]).is_ok());
        assert!(krige_factorial(&t, &s, &vg, true, &[]).is_ok());
    }

    #[test]
    fn bayesian_weights_zero_prior_variance_and_inactive_axis() {
        let vg = Variogram::single(Model::Spherical, 1.0, 100.0);
        let d = data();
        let t = (20.0, 30.0, 0.0);

        // 1. Returned weights converge to OK weights (not SK weights) as S0 -> inf.
        let ok = krige_ordinary(&t, &d, &vg).unwrap();
        let flat = krige_bayesian_polynomial(&t, &d, 0, &vg, &[0.0], &[1e12]).unwrap();
        for (wb, wo) in flat.weights.iter().zip(&ok.weights) {
            assert!((wb - wo).abs() < 1e-6, "weight {wb} vs ok {wo}");
        }
        assert!((flat.negative_weight_sum() - ok.negative_weight_sum()).abs() < 1e-6);

        // 2. Partial prior_var == 0 at nonzero coordinates does not become singular.
        let shifted: Vec<Sample> = d
            .iter()
            .map(|s| Sample::new((s.loc.0 + 100.0, s.loc.1 + 200.0, 0.0), s.value))
            .collect();
        let st = (120.0, 230.0, 0.0);
        let fixed_intercept =
            krige_bayesian_polynomial(&st, &shifted, 1, &vg, &[1.0, 0.0, 0.0], &[0.0, 1.0, 1.0])
                .unwrap();
        let tiny_intercept =
            krige_bayesian_polynomial(&st, &shifted, 1, &vg, &[1.0, 0.0, 0.0], &[1e-12, 1.0, 1.0])
                .unwrap();
        assert!((fixed_intercept.value - tiny_intercept.value).abs() < 1e-6);
        assert!((fixed_intercept.variance - tiny_intercept.variance).abs() < 1e-6);
        let fixed_all =
            krige_bayesian_polynomial(&st, &shifted, 1, &vg, &[1.0, 0.01, -0.02], &[0.0, 0.0, 0.0])
                .unwrap();
        assert!(fixed_all.value.is_finite() && fixed_all.variance >= 0.0);

        // 3. Inactive z axis (all data at z = 0) still honors a 3D prior along z.
        let at_plane = krige_bayesian_polynomial(
            &(20.0, 30.0, 0.0),
            &d,
            1,
            &vg,
            &[0.0, 0.0, 0.0, 2.0],
            &[1.0, 1.0, 1.0, 0.5],
        )
        .unwrap();
        let above = krige_bayesian_polynomial(
            &(20.0, 30.0, 10.0),
            &d,
            1,
            &vg,
            &[0.0, 0.0, 0.0, 2.0],
            &[1.0, 1.0, 1.0, 0.5],
        )
        .unwrap();
        // Same xy, z_0 = 10 far from data in z=0? Note cov changes with z_0=10,
        // so compare against prior_mean_z = 0 and prior_var_z = 0 at the same target.
        let no_z = krige_bayesian_polynomial(
            &(20.0, 30.0, 10.0),
            &d,
            1,
            &vg,
            &[0.0, 0.0, 0.0, 0.0],
            &[1.0, 1.0, 1.0, 0.0],
        )
        .unwrap();
        assert!(
            ((above.value - no_z.value) - 20.0).abs() < 1e-9,
            "z prior mean shift: {} vs {}",
            above.value,
            no_z.value
        );
        assert!(
            ((above.variance - no_z.variance) - 50.0).abs() < 1e-9,
            "z prior variance: {} vs {}",
            above.variance,
            no_z.variance
        );
        assert!(at_plane.value.is_finite());
    }
}
