//! Cokriging over a Linear Model of Coregionalization.
//!
//! Estimates one (primary) variable from several correlated variables using the
//! full cross-covariance structure ([`variogram::Coregionalization`]). Supports
//! heterotopic sampling — each datum is a [`CoSample`] tagged with its variable,
//! so variables need not be co-located.
//!
//! - **Simple cokriging** — known mean per variable.
//! - **Ordinary cokriging** — one unbiasedness constraint per variable
//!   (`Σλ = 1` for the primary, `0` for the others).
//! - **Collocated cokriging** — a convenience that appends a secondary datum at
//!   the target location before solving.

use crate::coincident::close as close_points;
use crate::error::{EstimError, Result};
use crate::krige::Estimate;
use nalgebra::{DMatrix, DVector};
use serde::{Deserialize, Serialize};
use variogram::Coregionalization;

/// A located datum tagged with the variable it measures.
#[derive(Debug, Clone, PartialEq)]
pub struct CoSample {
    pub loc: (f64, f64, f64),
    /// Variable index into the coregionalization model.
    pub var: usize,
    pub value: f64,
}

impl CoSample {
    pub fn new(loc: (f64, f64, f64), var: usize, value: f64) -> Self {
        Self { loc, var, value }
    }
}

/// Cokriging variant.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum CoKind {
    /// Simple cokriging with a known mean per variable.
    Simple { means: Vec<f64> },
    /// Ordinary cokriging (unbiasedness constraint per variable).
    Ordinary,
}

/// Validate `collocated_means` for collocated cokriging.
pub fn check_collocated_means(
    has_collocated: bool,
    kind: &CoKind,
    collocated_means: Option<&[f64]>,
    nvar: usize,
) -> Result<()> {
    match (has_collocated, kind, collocated_means) {
        (true, CoKind::Ordinary, None) => Err(EstimError::InvalidParameters(
            "collocated ordinary cokriging requires variable means for mean-shift standardization (pass collocated_means, or use Simple cokriging)".into(),
        )),
        (true, CoKind::Ordinary, Some(m)) => {
            if m.len() != nvar || m.iter().any(|v| !v.is_finite()) {
                return Err(EstimError::InvalidParameters(
                    "collocated_means must have one finite mean per variable".into(),
                ));
            }
            Ok(())
        }
        (false, _, Some(_)) => Err(EstimError::InvalidParameters(
            "collocated_means is only valid with collocated data".into(),
        )),
        (_, CoKind::Simple { .. }, Some(_)) => Err(EstimError::InvalidParameters(
            "collocated_means is only for ordinary cokriging; simple cokriging already carries means".into(),
        )),
        _ => Ok(()),
    }
}

/// Cokrige `target_var` at `target` from multivariable `samples`.
pub fn cokrige(
    target: &(f64, f64, f64),
    target_var: usize,
    samples: &[CoSample],
    model: &Coregionalization,
    kind: &CoKind,
) -> Result<Estimate> {
    cokrige_inner(target, target_var, samples, model, kind, None)
}

fn cokrige_inner(
    target: &(f64, f64, f64),
    target_var: usize,
    samples: &[CoSample],
    model: &Coregionalization,
    kind: &CoKind,
    standardized_means: Option<&[f64]>,
) -> Result<Estimate> {
    let n = samples.len();
    if n == 0 {
        return Err(EstimError::InsufficientData("no samples".into()));
    }
    if target_var >= model.nvar {
        return Err(EstimError::InvalidParameters(
            "target variable out of range".into(),
        ));
    }
    if samples.iter().any(|s| s.var >= model.nvar) {
        return Err(EstimError::InvalidParameters(
            "sample variable out of range".into(),
        ));
    }

    let same_datum = |a: &CoSample, b: &CoSample| {
        if a.var != b.var {
            return false;
        }
        let v = a.var;
        if model.nugget[v][v] > 1e-9 * model.sill(v, v) {
            model.lag(&a.loc, &b.loc) <= 0.0
        } else {
            close_points(&a.loc, &b.loc)
        }
    };
    if samples
        .iter()
        .enumerate()
        .any(|(i, s)| samples[..i].iter().any(|t| same_datum(s, t)))
    {
        let mut of = Vec::with_capacity(n);
        let mut members: Vec<Vec<usize>> = Vec::new();
        for (i, s) in samples.iter().enumerate() {
            match members.iter().position(|m| same_datum(&samples[m[0]], s)) {
                Some(c) => {
                    of.push(c);
                    members[c].push(i);
                }
                None => {
                    of.push(members.len());
                    members.push(vec![i]);
                }
            }
        }
        let merged: Vec<CoSample> = members
            .iter()
            .map(|m| {
                let first = &samples[m[0]];
                if m.len() == 1 {
                    return first.clone();
                }
                let k = m.len() as f64;
                let loc = if m.iter().all(|&i| samples[i].loc == first.loc) {
                    first.loc
                } else {
                    (
                        m.iter().map(|&i| samples[i].loc.0).sum::<f64>() / k,
                        m.iter().map(|&i| samples[i].loc.1).sum::<f64>() / k,
                        m.iter().map(|&i| samples[i].loc.2).sum::<f64>() / k,
                    )
                };
                let value = m.iter().map(|&i| samples[i].value).sum::<f64>() / k;
                CoSample::new(loc, first.var, value)
            })
            .collect();
        let mut est = cokrige_inner(target, target_var, &merged, model, kind, standardized_means)?;
        est.weights = of
            .iter()
            .map(|&c| est.weights[c] / members[c].len() as f64)
            .collect();
        est.value = match (kind, standardized_means) {
            (CoKind::Simple { means }, _) => {
                means[target_var]
                    + (0..n)
                        .map(|i| est.weights[i] * (samples[i].value - means[samples[i].var]))
                        .sum::<f64>()
            }
            (CoKind::Ordinary, Some(means)) => {
                let m_t = means[target_var];
                (0..n)
                    .map(|i| est.weights[i] * (samples[i].value - means[samples[i].var] + m_t))
                    .sum()
            }
            (CoKind::Ordinary, None) => (0..n).map(|i| est.weights[i] * samples[i].value).sum(),
        };
        est.n_used = n;
        return Ok(est);
    }

    let c_tt = model.sill(target_var, target_var);

    // Data-data cross-covariance and data-target RHS.
    let cov_dd = |i: usize, j: usize| {
        model.cross_cov(
            samples[i].var,
            samples[j].var,
            &samples[i].loc,
            &samples[j].loc,
        )
    };
    let cov_dt = |i: usize| model.cross_cov(samples[i].var, target_var, &samples[i].loc, target);

    match kind {
        CoKind::Simple { means } => {
            if means.len() != model.nvar {
                return Err(EstimError::InvalidParameters("means length ≠ nvar".into()));
            }
            let mut a = DMatrix::<f64>::zeros(n, n);
            let mut b = DVector::<f64>::zeros(n);
            for i in 0..n {
                for j in 0..n {
                    a[(i, j)] = cov_dd(i, j);
                }
                b[i] = cov_dt(i);
            }
            let x = a
                .lu()
                .solve(&b)
                .ok_or_else(|| EstimError::Singular("simple cokriging singular".into()))?;
            let w: Vec<f64> = x.as_slice().to_vec();
            let value = means[target_var]
                + (0..n)
                    .map(|i| w[i] * (samples[i].value - means[samples[i].var]))
                    .sum::<f64>();
            let sum_wc: f64 = (0..n).map(|i| w[i] * b[i]).sum();
            Ok(Estimate {
                value,
                variance: (c_tt - sum_wc).max(0.0),
                n_used: n,
                weights: w,
                lagrange: f64::NAN,
                support_variance: f64::NAN,
            })
        }
        CoKind::Ordinary => {
            if let Some(means) = standardized_means {
                if !samples.iter().any(|s| s.var == target_var) {
                    return Err(EstimError::InsufficientData(
                        "no sample of the target variable".into(),
                    ));
                }
                let dim = n + 1;
                let mut a = DMatrix::<f64>::zeros(dim, dim);
                let mut b = DVector::<f64>::zeros(dim);
                for i in 0..n {
                    for j in 0..n {
                        a[(i, j)] = cov_dd(i, j);
                    }
                    a[(i, n)] = 1.0;
                    a[(n, i)] = 1.0;
                    b[i] = cov_dt(i);
                }
                b[n] = 1.0;
                let x = a
                    .lu()
                    .solve(&b)
                    .ok_or_else(|| EstimError::Singular("ordinary cokriging singular".into()))?;
                let w: Vec<f64> = x.as_slice()[..n].to_vec();
                let m_t = means[target_var];
                let value: f64 = (0..n)
                    .map(|i| w[i] * (samples[i].value - means[samples[i].var] + m_t))
                    .sum();
                let sum_wc: f64 = (0..n).map(|i| w[i] * b[i]).sum();
                let mu = x[n];
                return Ok(Estimate {
                    value,
                    variance: (c_tt - sum_wc - mu).max(0.0),
                    n_used: n,
                    weights: w,
                    lagrange: f64::NAN,
                    support_variance: f64::NAN,
                });
            }
            // One unbiasedness constraint per variable present in the neighborhood.
            let mut present: Vec<usize> = samples.iter().map(|s| s.var).collect();
            present.sort_unstable();
            present.dedup();
            if !present.contains(&target_var) {
                return Err(EstimError::InsufficientData(
                    "no sample of the target variable".into(),
                ));
            }
            let slot = |var: usize| present.binary_search(&var).expect("present");
            let nv = present.len();
            let dim = n + nv;
            let mut a = DMatrix::<f64>::zeros(dim, dim);
            let mut b = DVector::<f64>::zeros(dim);
            for i in 0..n {
                for j in 0..n {
                    a[(i, j)] = cov_dd(i, j);
                }
                let v = slot(samples[i].var);
                a[(i, n + v)] = 1.0;
                a[(n + v, i)] = 1.0;
                b[i] = cov_dt(i);
            }
            b[n + slot(target_var)] = 1.0;
            let x = a
                .lu()
                .solve(&b)
                .ok_or_else(|| EstimError::Singular("ordinary cokriging singular".into()))?;
            let w: Vec<f64> = x.as_slice()[..n].to_vec();
            let value: f64 = (0..n).map(|i| w[i] * samples[i].value).sum();
            let sum_wc: f64 = (0..n).map(|i| w[i] * b[i]).sum();
            let sum_mu: f64 = (0..nv).map(|v| x[n + v] * b[n + v]).sum();
            Ok(Estimate {
                value,
                variance: (c_tt - sum_wc - sum_mu).max(0.0),
                n_used: n,
                weights: w,
                lagrange: f64::NAN,
                support_variance: f64::NAN,
            })
        }
    }
}

/// Collocated cokriging: the secondary variable is known at the target. Appends
/// the collocated datum(s) `(var, value)` at the target location, then cokriges.
///
/// Under [`CoKind::Ordinary`] with non-empty `collocated`, uses standardized
/// collocated ordinary cokriging: `collocated_means` (one finite mean per
/// variable) is required, secondary values enter shifted as
/// `z - m_var + m_target`, and a single unbiasedness constraint (`Σw = 1`)
/// covers all weights. When `collocated` is empty, delegates to [`cokrige`]
/// with per-variable unbiasedness constraints.
pub fn collocated_cokrige(
    target: &(f64, f64, f64),
    target_var: usize,
    samples: &[CoSample],
    collocated: &[(usize, f64)],
    model: &Coregionalization,
    kind: &CoKind,
    collocated_means: Option<&[f64]>,
) -> Result<Estimate> {
    check_collocated_means(!collocated.is_empty(), kind, collocated_means, model.nvar)?;
    if collocated.is_empty() {
        return cokrige(target, target_var, samples, model, kind);
    }
    let mut all = samples.to_vec();
    for &(var, value) in collocated {
        all.push(CoSample::new(*target, var, value));
    }
    cokrige_inner(target, target_var, &all, model, kind, collocated_means)
}

/// Collocated simple cokriging of zero-mean scores under a Markov model, the
/// cross-covariance `correlation` times the primary covariance of sill
/// `sill`: the estimate and variance from the simple kriging `mean` and
/// `variance` of the primary from its neighbors alone and the `secondary`
/// score at the target, as [`collocated_cokrige`] solves them.
pub fn markov_collocated(
    mean: f64,
    variance: f64,
    sill: f64,
    correlation: f64,
    secondary: f64,
) -> (f64, f64) {
    let denominator = sill - correlation * correlation * (sill - variance);
    if denominator <= 0.0 {
        return (mean, 0.0);
    }
    let mu = correlation * variance / denominator;
    let shrink = 1.0 - correlation * mu;
    (shrink * mean + mu * secondary, (shrink * variance).max(0.0))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn markov_collocated_solves_the_collocated_system() {
        use variogram::{CoregStructure, Model, Variogram};
        let (rho, nugget, sill) = (0.6, 0.2, 1.0);
        let model = Coregionalization::new(
            vec![vec![nugget, rho * nugget], vec![rho * nugget, nugget]],
            vec![CoregStructure {
                model: Model::Spherical,
                range: 30.0,
                sills: vec![
                    vec![sill - nugget, rho * (sill - nugget)],
                    vec![rho * (sill - nugget), sill - nugget],
                ],
            }],
        )
        .unwrap();
        let vg = Variogram {
            nugget,
            ..Variogram::single(Model::Spherical, sill - nugget, 30.0)
        };
        let locs = [(0.0, 0.0, 0.0), (10.0, 5.0, 0.0), (3.0, 12.0, 0.0)];
        let vals = [0.8, -0.4, 1.3];
        let co: Vec<CoSample> = locs
            .iter()
            .zip(vals)
            .map(|(&l, v)| CoSample::new(l, 0, v))
            .collect();
        let plain: Vec<crate::Sample> = locs
            .iter()
            .zip(vals)
            .map(|(&l, v)| crate::Sample::new(l, v))
            .collect();
        let simple = CoKind::Simple {
            means: vec![0.0, 0.0],
        };
        for target in [(6.0, 4.0, 0.0), (40.0, 40.0, 0.0)] {
            let want =
                collocated_cokrige(&target, 0, &co, &[(1, -1.1)], &model, &simple, None).unwrap();
            let sk = crate::krige(crate::Kind::Simple { mean: 0.0 }, &target, &plain, &vg).unwrap();
            let (mean, variance) = markov_collocated(sk.value, sk.variance, sill, rho, -1.1);
            assert!(
                (mean - want.value).abs() < 1e-10,
                "{mean} vs {}",
                want.value
            );
            assert!((variance - want.variance).abs() < 1e-10);
        }
        assert_eq!(markov_collocated(0.3, 0.5, 1.0, 0.0, 2.0), (0.3, 0.5));
    }

    #[test]
    fn ordinary_cokriging_without_secondary_data_is_ordinary_kriging() {
        use variogram::{CoregStructure, Model, Variogram};
        let model = Coregionalization::new(
            vec![vec![0.0, 0.0], vec![0.0, 0.0]],
            vec![CoregStructure {
                model: Model::Spherical,
                range: 30.0,
                sills: vec![vec![1.0, 0.6], vec![0.6, 1.0]],
            }],
        )
        .unwrap();
        let locs = [
            (0.0, 0.0, 0.0),
            (10.0, 5.0, 0.0),
            (3.0, 12.0, 0.0),
            (15.0, 15.0, 0.0),
        ];
        let vals = [1.0, 2.5, 0.5, 3.0];
        let co: Vec<CoSample> = locs
            .iter()
            .zip(vals)
            .map(|(&l, v)| CoSample::new(l, 0, v))
            .collect();
        let plain: Vec<crate::Sample> = locs
            .iter()
            .zip(vals)
            .map(|(&l, v)| crate::Sample::new(l, v))
            .collect();
        let target = (7.0, 7.0, 0.0);
        let ck = cokrige(&target, 0, &co, &model, &CoKind::Ordinary).unwrap();
        let vg = Variogram::single(Model::Spherical, 1.0, 30.0);
        let ok = crate::krige(crate::Kind::Ordinary, &target, &plain, &vg).unwrap();
        assert!((ck.value - ok.value).abs() < 1e-10);
        assert!((ck.variance - ok.variance).abs() < 1e-10);
        assert!(cokrige(&target, 1, &co, &model, &CoKind::Ordinary).is_err());
    }
    use variogram::model::Model;
    use variogram::{CoregStructure, Variogram};

    fn biv_model(cross: f64) -> Coregionalization {
        Coregionalization::new(
            vec![vec![0.0, 0.0], vec![0.0, 0.0]],
            vec![CoregStructure {
                model: Model::Spherical,
                range: 100.0,
                sills: vec![vec![1.0, cross], vec![cross, 1.0]],
            }],
        )
        .unwrap()
    }

    #[test]
    fn zero_cross_reduces_to_univariate_ordinary() {
        // With no cross-correlation, cokriging of var 0 ignores var-1 data and
        // matches ordinary kriging on the var-0 data alone.
        let model = biv_model(0.0);
        let samples = vec![
            CoSample::new((0.0, 0.0, 0.0), 0, 1.0),
            CoSample::new((50.0, 0.0, 0.0), 0, 2.0),
            CoSample::new((0.0, 50.0, 0.0), 0, 3.0),
            CoSample::new((25.0, 25.0, 0.0), 1, 9.0), // secondary, uncorrelated
        ];
        let t = (20.0, 20.0, 0.0);
        let co = cokrige(&t, 0, &samples, &model, &CoKind::Ordinary).unwrap();

        let vg = Variogram::single(Model::Spherical, 1.0, 100.0);
        let prim: Vec<crate::Sample> = samples
            .iter()
            .filter(|s| s.var == 0)
            .map(|s| crate::Sample {
                loc: s.loc,
                value: s.value,
                hole: None,
                error_variance: 0.0,
                domain: None,
            })
            .collect();
        let ok = crate::krige_ordinary(&t, &prim, &vg).unwrap();
        assert!(
            (co.value - ok.value).abs() < 1e-6,
            "cok {} vs ok {}",
            co.value,
            ok.value
        );
    }

    #[test]
    fn cross_correlation_shifts_estimate() {
        // A strongly correlated, high secondary datum near the target should pull
        // the primary estimate up relative to the uncorrelated case.
        let t = (20.0, 20.0, 0.0);
        let samples = vec![
            CoSample::new((0.0, 0.0, 0.0), 0, 1.0),
            CoSample::new((60.0, 0.0, 0.0), 0, 1.0),
            CoSample::new((0.0, 60.0, 0.0), 0, 1.0),
            CoSample::new((20.0, 20.0, 0.0), 1, 5.0), // high secondary at target
        ];
        let base = cokrige(
            &t,
            0,
            &samples,
            &biv_model(0.0),
            &CoKind::Simple {
                means: vec![1.0, 1.0],
            },
        )
        .unwrap();
        let corr = cokrige(
            &t,
            0,
            &samples,
            &biv_model(0.8),
            &CoKind::Simple {
                means: vec![1.0, 1.0],
            },
        )
        .unwrap();
        assert!(
            corr.value > base.value + 1e-6,
            "corr {} base {}",
            corr.value,
            base.value
        );
    }

    #[test]
    fn collocated_uses_target_secondary() {
        let model = biv_model(0.7);
        let samples = vec![
            CoSample::new((0.0, 0.0, 0.0), 0, 1.0),
            CoSample::new((60.0, 0.0, 0.0), 0, 2.0),
            CoSample::new((0.0, 60.0, 0.0), 0, 1.5),
        ];
        let t = (20.0, 20.0, 0.0);
        let means = CoKind::Simple {
            means: vec![1.5, 1.5],
        };
        let plain = cokrige(&t, 0, &samples, &model, &means).unwrap();
        let colo = collocated_cokrige(&t, 0, &samples, &[(1, 4.0)], &model, &means, None).unwrap();
        // The high collocated secondary should raise the estimate.
        assert!(
            colo.value > plain.value + 1e-6,
            "colo {} plain {}",
            colo.value,
            plain.value
        );
        assert_eq!(colo.n_used, samples.len() + 1);
    }

    #[test]
    fn collocated_ordinary_standardized_unbiased_and_coincident() {
        let model = biv_model(0.8);
        let (m1, m2) = (1.5, 100.0);
        let samples = vec![
            CoSample::new((0.0, 0.0, 0.0), 0, m1),
            CoSample::new((60.0, 0.0, 0.0), 0, m1),
            CoSample::new((0.0, 60.0, 0.0), 0, m1),
        ];
        let t = (20.0, 20.0, 0.0);

        // Missing means on collocated ordinary path is rejected (no silent default).
        let err = collocated_cokrige(&t, 0, &samples, &[(1, m2)], &model, &CoKind::Ordinary, None)
            .unwrap_err();
        assert!(matches!(err, EstimError::InvalidParameters(_)), "{err:?}");

        // Constant primary = m1 and constant secondary = m2 -> unbiased estimate == m1.
        let plain = cokrige(&t, 0, &samples, &model, &CoKind::Ordinary).unwrap();
        let colo = collocated_cokrige(
            &t,
            0,
            &samples,
            &[(1, m2)],
            &model,
            &CoKind::Ordinary,
            Some(&[m1, m2]),
        )
        .unwrap();
        assert!(
            (colo.value - m1).abs() < 1e-12,
            "biased: {} vs {m1}",
            colo.value
        );
        assert!((colo.weights.iter().sum::<f64>() - 1.0).abs() < 1e-12);
        assert!(
            colo.weights[3] > 0.1,
            "secondary weight {}",
            colo.weights[3]
        );
        assert!(colo.variance < plain.variance - 1e-3);

        // A secondary deviation delta above m2 shifts the estimate by w_sec * delta.
        let raised = collocated_cokrige(
            &t,
            0,
            &samples,
            &[(1, m2 + 4.0)],
            &model,
            &CoKind::Ordinary,
            Some(&[m1, m2]),
        )
        .unwrap();
        assert!((raised.value - (m1 + colo.weights[3] * 4.0)).abs() < 1e-12);

        // Coincident same-variable samples merge cleanly and stay unbiased.
        let mut with_dup = samples.clone();
        with_dup.push(CoSample::new((0.0, 0.0, 0.0), 0, m1));
        with_dup.push(CoSample::new(t, 1, m2));
        let dup = collocated_cokrige(
            &t,
            0,
            &with_dup,
            &[(1, m2)],
            &model,
            &CoKind::Ordinary,
            Some(&[m1, m2]),
        )
        .unwrap();
        assert!((dup.value - m1).abs() < 1e-12);
        assert!((dup.weights.iter().sum::<f64>() - 1.0).abs() < 1e-12);
        assert!((dup.weights[0] - dup.weights[3]).abs() < 1e-12);
        assert!((dup.weights[4] - dup.weights[5]).abs() < 1e-12);
    }
}
