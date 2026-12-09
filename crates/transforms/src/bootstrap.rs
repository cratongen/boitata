//! Spatial bootstrap: uncertainty in global statistics of correlated data.
//!
//! Unconditional Gaussian values are drawn at the data locations with the
//! correlation of a normal-score variogram (one Cholesky factor, reused), turned
//! into uniform ranks, and read through the declustered distribution of the
//! data. Each draw gives one resampled data set and its statistics. With no
//! spatial correlation this is the classical bootstrap; with correlation the
//! resampled values cluster and the statistics spread more.

use boitata_core::rng::realization_seed;
use nalgebra::{DMatrix, DVector};
use rand::SeedableRng;
use rand::rngs::StdRng;
use rand_distr::{Distribution, StandardNormal};
use rayon::prelude::*;
use variogram::Variogram;

use crate::error::{Result, TransformError};
use crate::normal::phi;

/// Statistics of each bootstrap realization.
#[derive(Debug, Clone, PartialEq)]
pub struct Bootstrap {
    /// Mean of each realization.
    pub mean: Vec<f64>,
    /// Per realization, the quantile at each requested probability.
    pub quantiles: Vec<Vec<f64>>,
    /// Per realization, the fraction of values at or above each cutoff.
    pub above: Vec<Vec<f64>>,
}

/// `n` resampled data sets of `values` at `coords`, drawn with the correlation of
/// `variogram` (a normal-score variogram; only its shape matters) from the
/// distribution of `values` weighted by `weights`.
#[allow(clippy::too_many_arguments)]
pub fn spatial_bootstrap(
    coords: &[(f64, f64, f64)],
    values: &[f64],
    weights: Option<&[f64]>,
    variogram: &Variogram,
    n: usize,
    seed: u64,
    quantiles: &[f64],
    cutoffs: &[f64],
) -> Result<Bootstrap> {
    let invalid = |m: &str| TransformError::InvalidParameters(m.into());
    let m = values.len();
    if m == 0 {
        return Err(TransformError::InsufficientData("no samples".into()));
    }
    if coords.len() != m {
        return Err(invalid("coords and values differ in length"));
    }
    if values.iter().any(|v| !v.is_finite()) {
        return Err(invalid("values must be finite"));
    }
    let weights = weights.map_or_else(|| vec![1.0; m], <[f64]>::to_vec);
    if weights.len() != m
        || weights.iter().any(|w| !w.is_finite() || *w < 0.0)
        || weights.iter().sum::<f64>() <= 0.0
    {
        return Err(invalid(
            "weights must match values, be >= 0 and sum above 0",
        ));
    }
    if quantiles.iter().any(|p| !(0.0..=1.0).contains(p)) {
        return Err(invalid("quantiles must be within [0, 1]"));
    }
    if cutoffs.iter().any(|c| c.is_nan()) {
        return Err(invalid("cutoffs must not be NaN"));
    }
    let sill = variogram.total_sill();
    if !variogram.is_stationary() || !(sill.is_finite() && sill > 0.0) {
        return Err(invalid("the variogram needs a finite, positive sill"));
    }

    let mut order: Vec<usize> = (0..m).collect();
    order.sort_by(|&a, &b| values[a].total_cmp(&values[b]));
    let sorted: Vec<f64> = order.iter().map(|&i| values[i]).collect();
    let total: f64 = weights.iter().sum();
    let nw: Vec<f64> = weights.iter().map(|&wi| wi / total).collect();
    let cdf: Vec<f64> = order
        .iter()
        .scan(0.0, |c, &i| {
            *c += nw[i];
            Some(*c)
        })
        .collect();
    let draw = |u: f64| sorted[cdf.partition_point(|&c| c < u).min(m - 1)];

    let factor = cholesky(coords, variogram, sill)?;
    let realizations: Vec<(f64, Vec<f64>, Vec<f64>)> = (0..n)
        .into_par_iter()
        .map(|k| {
            let mut rng = StdRng::seed_from_u64(realization_seed(seed, k as u64));
            let w = DVector::from_fn(m, |_, _| StandardNormal.sample(&mut rng));
            let y = &factor * w;
            let x: Vec<f64> = y.iter().map(|&y| draw(phi(y))).collect();
            let mean: f64 = x.iter().zip(&nw).map(|(&v, &wi)| v * wi).sum();
            let mut pairs: Vec<(f64, f64)> = x
                .into_iter()
                .zip(nw.iter().copied())
                .filter(|&(_, wi)| wi > 0.0)
                .collect();
            pairs.sort_by(|a, b| a.0.total_cmp(&b.0));
            let q = if quantiles.is_empty() {
                Vec::new()
            } else {
                let mut cum = 0.0;
                let mids: Vec<f64> = pairs
                    .iter()
                    .map(|&(_, wi)| {
                        let mid = cum + wi / 2.0;
                        cum += wi;
                        mid
                    })
                    .collect();
                quantiles
                    .iter()
                    .map(|&p| weighted_quantile(&pairs, &mids, p))
                    .collect()
            };
            let above = cutoffs
                .iter()
                .map(|&c| {
                    let idx = pairs.partition_point(|&(v, _)| v < c);
                    if idx == 0 {
                        1.0
                    } else {
                        pairs[idx..].iter().map(|&(_, wi)| wi).sum()
                    }
                })
                .collect();
            (mean, q, above)
        })
        .collect();
    let mut out = Bootstrap {
        mean: Vec::with_capacity(n),
        quantiles: Vec::with_capacity(n),
        above: Vec::with_capacity(n),
    };
    for (mean, q, a) in realizations {
        out.mean.push(mean);
        out.quantiles.push(q);
        out.above.push(a);
    }
    Ok(out)
}

/// Lower Cholesky factor of the correlation between `coords`, with a growing
/// diagonal jitter when the matrix is numerically singular.
fn cholesky(coords: &[(f64, f64, f64)], variogram: &Variogram, sill: f64) -> Result<DMatrix<f64>> {
    let m = coords.len();
    let rows: Vec<Vec<f64>> = (0..m)
        .into_par_iter()
        .map(|i| {
            (0..m)
                .map(|j| variogram.cov_points(&coords[i], &coords[j]) / sill)
                .collect()
        })
        .collect();
    let c = DMatrix::from_fn(m, m, |i, j| rows[i][j]);
    for jitter in [0.0, 1e-10, 1e-8, 1e-6, 1e-4] {
        let mut a = c.clone();
        for i in 0..m {
            a[(i, i)] += jitter;
        }
        if let Some(l) = a.cholesky() {
            return Ok(l.l());
        }
    }
    Err(TransformError::FittingFailed(
        "the data correlation matrix is not positive definite (duplicate locations?)".into(),
    ))
}

/// Weighted quantile of value/weight `pairs` sorted by value, using cumulative
/// weight midpoints `mids`.
fn weighted_quantile(pairs: &[(f64, f64)], mids: &[f64], p: f64) -> f64 {
    match mids.partition_point(|&q| q < p) {
        0 => pairs[0].0,
        k if k == pairs.len() => pairs[k - 1].0,
        k => {
            let t = (p - mids[k - 1]) / (mids[k] - mids[k - 1]);
            pairs[k - 1].0 + t * (pairs[k].0 - pairs[k - 1].0)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::Rng;
    use variogram::Model;

    fn data(m: usize) -> (Vec<(f64, f64, f64)>, Vec<f64>) {
        let mut rng = StdRng::seed_from_u64(5);
        let coords = (0..m)
            .map(|_| (rng.gen_range(0.0..100.0), rng.gen_range(0.0..100.0), 0.0))
            .collect();
        let values = (0..m).map(|_| rng.gen_range(0.0..10.0)).collect();
        (coords, values)
    }

    fn spread(x: &[f64]) -> f64 {
        let mean = x.iter().sum::<f64>() / x.len() as f64;
        (x.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (x.len() - 1) as f64).sqrt()
    }

    fn sigma(values: &[f64]) -> f64 {
        let mean = values.iter().sum::<f64>() / values.len() as f64;
        (values.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / values.len() as f64).sqrt()
    }

    fn nugget() -> Variogram {
        Variogram {
            nugget: 1.0,
            structures: vec![],
            anisotropy: None,
        }
    }

    #[test]
    fn pure_nugget_matches_the_classical_bootstrap() {
        let (coords, values) = data(100);
        let b = spatial_bootstrap(&coords, &values, None, &nugget(), 2000, 1, &[], &[]).unwrap();
        let expected = sigma(&values) / 10.0;
        assert!((spread(&b.mean) / expected - 1.0).abs() < 0.08);
    }

    #[test]
    fn long_ranges_spread_the_mean_towards_the_data_spread() {
        let (coords, values) = data(100);
        let run = |range| {
            let v = Variogram::single(Model::Spherical, 1.0, range);
            spread(
                &spatial_bootstrap(&coords, &values, None, &v, 1000, 1, &[], &[])
                    .unwrap()
                    .mean,
            )
        };
        let (short, mid, long) = (run(5.0), run(60.0), run(1e6));
        assert!(short < mid && mid < long);
        assert!((long / sigma(&values) - 1.0).abs() < 0.1);
    }

    #[test]
    fn weights_shift_the_resampled_distribution() {
        let (coords, values) = data(100);
        let w: Vec<f64> = values
            .iter()
            .map(|&v| if v > 5.0 { 3.0 } else { 1.0 })
            .collect();
        let b = spatial_bootstrap(
            &coords,
            &values,
            Some(&w),
            &nugget(),
            500,
            1,
            &[0.5],
            &[5.0],
        )
        .unwrap();
        let mean = b.mean.iter().sum::<f64>() / 500.0;
        let above = b.above.iter().map(|a| a[0]).sum::<f64>() / 500.0;
        let wm = values.iter().zip(&w).map(|(v, w)| v * w).sum::<f64>() / w.iter().sum::<f64>();
        assert!((mean - wm).abs() < 0.1);
        assert!(above > 0.7 && b.quantiles[0][0] > 5.0);
    }

    #[test]
    fn values_at_a_cutoff_count_as_above_it() {
        let coords: Vec<_> = (0..6).map(|i| (i as f64 * 10.0, 0.0, 0.0)).collect();
        let values = [0.0, 0.0, 0.0, 1.0, 1.0, 2.0];
        let b =
            spatial_bootstrap(&coords, &values, None, &nugget(), 200, 3, &[], &[0.0, 2.5]).unwrap();
        assert!(b.above.iter().all(|a| a == &[1.0, 0.0]));
    }

    #[test]
    fn deterministic_for_a_seed_and_any_thread_count() {
        let (coords, values) = data(60);
        let v = Variogram::single(Model::Exponential, 1.0, 30.0);
        let run = |threads, seed| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
                .install(|| {
                    spatial_bootstrap(&coords, &values, None, &v, 50, seed, &[0.1], &[3.0]).unwrap()
                })
        };
        assert_eq!(run(1, 3), run(8, 3));
        assert_ne!(run(1, 3), run(1, 4));
    }

    #[test]
    fn rejects_bad_input() {
        let (coords, values) = data(5);
        let v = nugget();
        let f = |c: &[_], x: &[f64], w: Option<&[f64]>, q: &[f64]| {
            spatial_bootstrap(c, x, w, &v, 5, 0, q, &[]).is_err()
        };
        assert!(f(&[], &[], None, &[]));
        assert!(f(&coords[..4], &values, None, &[]));
        assert!(f(&coords, &[f64::NAN; 5], None, &[]));
        assert!(f(&coords, &values, Some(&[0.0; 5]), &[]));
        assert!(f(&coords, &values, None, &[1.5]));
        let power = Variogram::single(Model::Power { exponent: 1.0 }, 1.0, 1.0);
        assert!(spatial_bootstrap(&coords, &values, None, &power, 5, 0, &[], &[]).is_err());
    }

    #[test]
    fn realization_statistics_honor_declustering_weights() {
        // 20 tightly clustered samples (total weight 0.5) and 1 isolated sample (weight 0.5).
        // With range 50, the cluster behaves as one location and the isolated sample as a second,
        // so the declustered mean has variance sigma^2 / 2 (std = 5 / sqrt(2) ≈ 3.54), whereas
        // unweighted realization statistics would weight the cluster 20:1 (std ≈ 4.76).
        let mut coords: Vec<(f64, f64, f64)> =
            (0..20).map(|i| (i as f64 * 1e-4, 0.0, 0.0)).collect();
        coords.push((1000.0, 0.0, 0.0));
        let mut values = vec![0.0; 20];
        values.push(10.0);
        let mut weights = vec![0.025; 20];
        weights.push(0.5);
        let vg = Variogram::single(Model::Spherical, 1.0, 50.0);
        let b = spatial_bootstrap(
            &coords,
            &values,
            Some(&weights),
            &vg,
            2000,
            7,
            &[0.75],
            &[5.0],
        )
        .unwrap();

        let expected_std = 5.0 / std::f64::consts::SQRT_2;
        assert!(
            (spread(&b.mean) - expected_std).abs() < 0.25,
            "weighted mean std {} vs expected {expected_std}",
            spread(&b.mean)
        );
        // When cluster and isolated sample draw opposite values, weighted mean == 5,
        // above == 0.5, and P75 == 10 (unweighted realizations never produce mean == 5 or above == 0.5).
        let exact_half = (0..b.mean.len())
            .filter(|&k| {
                (b.mean[k] - 5.0).abs() < 1e-9
                    && (b.above[k][0] - 0.5).abs() < 1e-9
                    && (b.quantiles[k][0] - 10.0).abs() < 1e-9
            })
            .count();
        assert!(
            exact_half as f64 / b.mean.len() as f64 > 0.4,
            "expected ~50% opposite-draw realizations with mean=5, above=0.5, P75=10; got {exact_half}/{}",
            b.mean.len()
        );
    }
}
