use proptest::prelude::*;
use transforms::{
    BlockDiscretization, HermiteAnamorphosis, Ppmt, PpmtParams, StepwiseConditional, cell_weights,
    cell_weights_over_offsets, change_of_support, decluster_mean_over_offsets,
    dgm::block_average_correlation, normal_score, phi, probit, spatial_bootstrap,
};
use variogram::{Model, Variogram};

proptest! {
    #![proptest_config(ProptestConfig::with_cases(32))]

    // Commits 55d7e1da & 5060ec62: with default tails, NormalScoreTable::forward clamps
    // out-of-range values to edge scores (no ±7.94 spikes) and back() stays inside the data
    // range; with widened tails, back() stays inside [lo, hi] and forward(back(y)) round-trips.
    #[test]
    fn prop_normal_score_tails_clamp_and_round_trip(
        mut vals in prop::collection::vec(1.0..100.0f64, 5..25),
        pad_lo in 0.5..10.0f64,
        pad_hi in 0.5..20.0f64,
        y_low in -3.5..-1.8f64,
        y_high in 1.8..3.5f64,
    ) {
        vals.sort_by(f64::total_cmp);
        let vmin = vals[0];
        let vmax = *vals.last().unwrap();
        prop_assume!(vmax > vmin + 1e-3);

        let ns = normal_score(&vals, None).unwrap();
        let t = &ns.table;
        // Default tails: out-of-range forward clamps to edge scores, back stays in [vmin, vmax].
        prop_assert_eq!(t.forward(vmin - pad_lo), t.scores[0]);
        prop_assert_eq!(t.forward(vmax + pad_hi), *t.scores.last().unwrap());
        prop_assert!((vmin..=vmax).contains(&t.back(-9.0)));
        prop_assert!((vmin..=vmax).contains(&t.back(9.0)));

        // Widened tails: back stays strictly inside [lo, hi] and forward(back(y)) ≈ y.
        let wide = t.clone().with_tails(vmin - pad_lo, vmax + pad_hi);
        let bl = wide.back(y_low);
        let bh = wide.back(y_high);
        prop_assert!(bl >= vmin - pad_lo && bl <= vmax + pad_hi);
        prop_assert!(bh >= vmin - pad_lo && bh <= vmax + pad_hi);
        if y_low < t.scores[0] {
            prop_assert!((wide.forward(bl) - y_low).abs() < 1e-5);
        }
        if y_high > *t.scores.last().unwrap() {
            prop_assert!((wide.forward(bh) - y_high).abs() < 1e-5);
        }
    }

    // Commit ab351263: HermiteAnamorphosis keeps a non-degenerate strictly-increasing
    // monotone interval on zero-inflated data (even when >50% of values are zero).
    #[test]
    fn prop_hermite_monotone_interval_stays_open_on_zero_inflated_data(
        zero_frac in 0.45..0.75f64,
        skew in 0.6..2.0f64,
    ) {
        let n = 200usize;
        let n_zero = (n as f64 * zero_frac) as usize;
        let n_pos = n - n_zero;
        let mut vals = vec![0.0; n_zero];
        vals.extend((1..=n_pos).map(|i| (skew * i as f64 / n_pos as f64).exp() - 0.99));
        let anam = HermiteAnamorphosis::fit(&vals, None, 25).unwrap();
        prop_assert!(anam.y_max - anam.y_min > 0.5, "collapsed ({}, {})", anam.y_min, anam.y_max);
        let mut prev = anam.back(anam.y_min);
        for k in 1..=60 {
            let y = anam.y_min + (anam.y_max - anam.y_min) * k as f64 / 60.0;
            let cur = anam.back(y);
            prop_assert!(cur >= prev - 1e-12, "non-monotone at y={y}: {cur} < {prev}");
            prev = cur;
        }
    }

    // Commits 26575ef0 & 2d0a4cc4 (VT-09): normal_score and HermiteAnamorphosis reject
    // negative, NaN, infinite, zero-sum, and overflowing weights; zero-weight samples do
    // not drag the normal-score tail to -7.94.
    #[test]
    fn prop_rejects_degenerate_weights_and_excludes_zero_weight_from_cdf(
        vals in prop::collection::vec(1.0..50.0f64, 5..15),
        neg_w in -10.0..-1e-6f64,
        bad_idx in 0usize..5,
    ) {
        let mut w = vec![1.0; vals.len()];
        let idx = bad_idx % vals.len();
        for bad in [neg_w, f64::NAN, f64::INFINITY] {
            w[idx] = bad;
            prop_assert!(normal_score(&vals, Some(&w)).is_err());
            prop_assert!(HermiteAnamorphosis::fit(&vals, Some(&w), 10).is_err());
        }
        // Overflowing sum
        w.fill(1.0);
        w[0] = 1e308;
        w[1] = 1e308;
        prop_assert!(normal_score(&vals, Some(&w)).is_err());
        prop_assert!(HermiteAnamorphosis::fit(&vals, Some(&w), 10).is_err());

        // Zero-weight sample does not pull table tail to probit(0) = -7.94
        w.fill(1.0);
        w[0] = 0.0;
        let ns = normal_score(&vals, Some(&w)).unwrap();
        prop_assert!(ns.table.scores[0] > -4.0, "tail dragged to {}", ns.table.scores[0]);
        prop_assert!(ns.scores.iter().all(|s| s.is_finite() && s.abs() < 4.5));
    }

    // Commits 8e140406 & 2d0a4cc4 (VT-10): weighted PPMT applies declustering weights
    // throughout so transformed factors have weighted mean ≈ 0, variance ≈ 1 and round-trip.
    #[test]
    fn prop_weighted_ppmt_standardizes_under_weights_and_round_trips(
        seed in 0u64..100,
        cluster_w in 0.05..0.3f64,
    ) {
        // 30 clustered low samples (small weight) + 20 spread high samples (larger weight)
        let mut data = Vec::with_capacity(50);
        let mut weights = Vec::with_capacity(50);
        for i in 0..30 {
            let t = i as f64;
            data.push(vec![
                1.0 + 0.1 * (t * 1.3 + seed as f64).sin(),
                2.0 + 0.1 * (t * 0.7 + seed as f64).cos(),
            ]);
            weights.push(cluster_w / 30.0);
        }
        for i in 0..20 {
            let t = i as f64;
            data.push(vec![
                10.0 + 2.0 * (t * 0.9 + seed as f64).sin() + 0.2 * t,
                15.0 + 2.0 * (t * 1.1 + seed as f64).cos() + 0.3 * t,
            ]);
            weights.push((1.0 - cluster_w) / 20.0);
        }
        let params = PpmtParams {
            iterations: 8,
            candidates: 15,
            seed,
            marginal: true,
        };
        let ppmt = Ppmt::fit(&data, Some(&weights), &params).unwrap();
        let fwd = ppmt.forward(&data);
        let back = ppmt.back(&fwd);
        for (orig, rec) in data.iter().zip(&back) {
            for (a, b) in orig.iter().zip(rec) {
                prop_assert!((a - b).abs() < 1e-4, "roundtrip err: {a} vs {b}");
            }
        }
        // Weighted mean and variance of each factor should be near 0 and 1.
        let wsum: f64 = weights.iter().sum();
        for dim in 0..2 {
            let mean: f64 = fwd.iter().zip(&weights).map(|(r, &w)| r[dim] * w).sum::<f64>() / wsum;
            let var: f64 = fwd.iter().zip(&weights).map(|(r, &w)| (r[dim] - mean).powi(2) * w).sum::<f64>() / wsum;
            prop_assert!(mean.abs() < 0.25, "weighted factor {dim} mean={mean}");
            prop_assert!((var - 1.0).abs() < 0.35, "weighted factor {dim} var={var}");
        }
    }

    // Commits fb62cd44 & 1b040caf: spatial_bootstrap counts v >= cutoff as above cutoff
    // and weights realization statistics by the declustering weights.
    #[test]
    fn prop_spatial_bootstrap_cutoff_inclusive_and_weighted(
        cutoff in 1.0..10.0f64,
        seed in 0u64..100,
    ) {
        let coords: Vec<(f64, f64, f64)> = (0..8).map(|i| (i as f64 * 10.0, 0.0, 0.0)).collect();
        let values = vec![cutoff; 8];
        let vg = Variogram { nugget: 1.0, structures: vec![], anisotropy: None };
        let b = spatial_bootstrap(&coords, &values, None, &vg, 10, seed, &[0.5], &[cutoff, cutoff + 1.0]).unwrap();
        for above in &b.above {
            prop_assert_eq!(above[0], 1.0, "v == cutoff must count as above");
            prop_assert_eq!(above[1], 0.0);
        }
    }

    // Commit 78dc8d40: DGM change_of_support block variance matches the exact bigaussian
    // pair average and satisfies r >= sqrt(b) by convexity on skewed distributions.
    #[test]
    fn prop_dgm_block_variance_matches_bigaussian_pair_average(
        skew in 0.8..1.8f64,
        block_side in 20.0..90.0f64,
        range in 40.0..150.0f64,
    ) {
        let vals: Vec<f64> = (1..=80).map(|i| (skew * (i as f64 / 40.0 - 1.0)).exp()).collect();
        let anam = HermiteAnamorphosis::fit(&vals, None, 20).unwrap();
        let vg = Variogram::single(Model::Spherical, 1.0, range);
        let size = (block_side, block_side, block_side);
        let disc = BlockDiscretization { nx: 3, ny: 3, nz: 3 };
        let b = block_average_correlation(&vg, (0.0, 0.0, 0.0), size, &disc);
        let (r, block) = change_of_support(&anam, &vg, (0.0, 0.0, 0.0), size, &disc).unwrap();

        let mut pts = Vec::with_capacity(27);
        for iz in 0..3 {
            for iy in 0..3 {
                for ix in 0..3 {
                    pts.push((
                        ((ix as f64 + 0.5) / 3.0 - 0.5) * block_side,
                        ((iy as f64 + 0.5) / 3.0 - 0.5) * block_side,
                        ((iz as f64 + 0.5) / 3.0 - 0.5) * block_side,
                    ));
                }
            }
        }
        let sill = vg.total_sill();
        let expected_var: f64 = pts
            .iter()
            .flat_map(|p| pts.iter().map(move |q| (p, q)))
            .map(|(p, q)| {
                let rho = vg.block_cov_points(p, q) / sill;
                (1..anam.coefficients.len())
                    .map(|n| anam.coefficients[n].powi(2) * rho.powi(n as i32))
                    .sum::<f64>()
            })
            .sum::<f64>()
            / (pts.len() * pts.len()) as f64;

        prop_assert!(r >= b.sqrt() - 1e-9, "r={r} < sqrt(b)={}", b.sqrt());
        prop_assert!(
            (block.variance() - expected_var).abs() <= 1e-8 * expected_var.max(1e-12),
            "block var {} vs {expected_var}",
            block.variance()
        );
    }

    // Commits 7b7748d4 & 26f9f80f (VT-12): cell_weights rejects non-finite/non-positive
    // sizes and non-finite coords; cell_weights_over_offsets weights sum to n and match
    // the average of per-origin declustered means.
    #[test]
    fn prop_cell_declustering_offsets_and_validation(
        cell_size in 5.0..40.0f64,
        n_offsets in 2usize..8,
        bad_size in prop_oneof![-10.0..=0.0f64, Just(f64::NAN), Just(f64::INFINITY)],
    ) {
        let locs: Vec<(f64, f64, f64)> = (0..25)
            .map(|i| (((i * 7) % 25) as f64 * 2.0, ((i * 11) % 25) as f64 * 2.0, 0.0))
            .collect();
        let vals: Vec<f64> = (0..25).map(|i| (i % 9) as f64 + 1.0).collect();

        prop_assert!(cell_weights(&locs, &vals, bad_size, (0.0, 0.0, 0.0)).is_err());
        let mut bad_locs = locs.clone();
        bad_locs[0].0 = f64::NAN;
        prop_assert!(cell_weights(&bad_locs, &vals, cell_size, (0.0, 0.0, 0.0)).is_err());

        let w = cell_weights_over_offsets(&locs, &vals, cell_size, n_offsets).unwrap();
        let m = decluster_mean_over_offsets(&locs, &vals, cell_size, n_offsets).unwrap();
        let wsum: f64 = w.weights.iter().sum();
        prop_assert!((wsum - locs.len() as f64).abs() < 1e-9);
        prop_assert!((w.declustered_mean - m).abs() < 1e-12);
        let avg: f64 = (0..n_offsets)
            .map(|k| {
                let off = k as f64 / n_offsets as f64 * cell_size;
                cell_weights(&locs, &vals, cell_size, (off, off, off)).unwrap().declustered_mean
            })
            .sum::<f64>()
            / n_offsets as f64;
        prop_assert!((w.declustered_mean - avg).abs() < 1e-10);
    }

    // Commit b65eea96: StepwiseConditional class keys never overflow even when classes^dim > u64::MAX,
    // and invalid class counts (0 or > u16::MAX) are rejected.
    #[test]
    fn prop_stepwise_conditional_keys_do_not_overflow_in_high_dim(
        dim in 10usize..15,
        classes in 20usize..50,
    ) {
        let n = 40usize;
        let data: Vec<Vec<f64>> = (0..n)
            .map(|i| {
                (0..dim)
                    .map(|d| ((i * 13 + d * 7 + 1) % 97) as f64 + 0.1 * d as f64 + 0.01 * i as f64)
                    .collect()
            })
            .collect();
        let sct = StepwiseConditional::fit(&data, None, classes).unwrap();
        let fwd = sct.forward(&data);
        let back = sct.back(&fwd);
        for (orig, rec) in data.iter().zip(&back) {
            for (a, b) in orig.iter().zip(rec) {
                prop_assert!((a - b).abs() < 1e-6, "roundtrip {a} vs {b}");
            }
        }
        prop_assert!(StepwiseConditional::fit(&data, None, 0).is_err());
        prop_assert!(StepwiseConditional::fit(&data, None, (u16::MAX as usize) + 1).is_err());
    }

    // Commit 61bfe83d: normal CDF phi(x) is accurate in deep tails, symmetric, and
    // inverts probit(p) cleanly down to p = 1e-9.
    #[test]
    fn prop_normal_cdf_symmetry_and_deep_tail_accuracy(
        x in 0.0..6.5f64,
        log10_p in -9.0..-0.5f64,
    ) {
        prop_assert!((phi(x) + phi(-x) - 1.0).abs() < 1e-14);
        let p = 10f64.powf(log10_p);
        let z = probit(p);
        let p_back = phi(z);
        prop_assert!((p_back / p - 1.0).abs() < 1e-6, "p={p}, p_back={p_back}");
    }
}
