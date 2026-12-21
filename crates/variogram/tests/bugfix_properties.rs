use nalgebra::Vector3;
use proptest::prelude::*;
use variogram::{
    Angles, Anisotropy, CoregStructure, Coregionalization, Direction, Estimator, Experimental,
    LagBins, Model, NestedSpec, PlaneMapParams, Structure, StructureSpec, Transiogram, Variogram,
    Weighting, aniso::rotation_matrix, empirical_transiogram, experimental, experimental_local,
    fit, fit_coregionalization, fit_nested, plane_map, unit_vector,
};

proptest! {
    #![proptest_config(ProptestConfig::with_cases(32))]

    // Commit 692d25ec: power exponents must lie in (0, 2); coregionalization rejects power;
    // Variogram::validate rejects anisotropy with major != 1.0 and scales lags properly when major == 1.0.
    #[test]
    fn prop_power_validation_and_anisotropy_ratio_contract(
        bad_exp in prop_oneof![-5.0..=0.0f64, 2.0..10.0f64, Just(f64::NAN), Just(f64::INFINITY)],
        good_exp in 0.05..1.95f64,
        range in 10.0..200.0f64,
        semi in 0.1..1.0f64,
        minor in 0.1..1.0f64,
        bad_major in 1.5..200.0f64,
    ) {
        let bad_struct = Structure::new(Model::Power { exponent: bad_exp }, 1.0, 1.0);
        let good_struct = Structure::new(Model::Power { exponent: good_exp }, 1.0, 1.0);
        prop_assert!(bad_struct.validate().is_err());
        prop_assert!(good_struct.validate().is_ok());

        // Coregionalization rejects power models
        let coreg_power = Coregionalization::new(
            vec![vec![0.0]],
            vec![CoregStructure {
                model: Model::Power { exponent: good_exp },
                range,
                sills: vec![vec![1.0]],
            }],
        );
        prop_assert!(coreg_power.is_err());

        // Variogram rejects anisotropy with major != 1
        let bad_aniso = Anisotropy::new(Angles {
            azimuth: 0.0,
            dip: 0.0,
            rake: 0.0,
            major: bad_major,
            semi,
            minor,
        })
        .unwrap();
        let bad_vg = Variogram {
            nugget: 0.0,
            structures: vec![Structure::new(Model::Spherical, 1.0, range)],
            anisotropy: Some(bad_aniso),
        };
        prop_assert!(bad_vg.validate().is_err());

        // Valid anisotropy with major == 1 reaches sill at `range` along major and `range*semi` along semi.
        let ok_aniso = Anisotropy::new(Angles {
            azimuth: 0.0,
            dip: 0.0,
            rake: 0.0,
            major: 1.0,
            semi,
            minor,
        })
        .unwrap();
        let ok_vg = Variogram {
            nugget: 0.0,
            structures: vec![Structure::new(Model::Spherical, 1.0, range)],
            anisotropy: Some(ok_aniso),
        };
        prop_assert!(ok_vg.validate().is_ok());
        prop_assert!((ok_vg.gamma_points(&(0.0, 0.0, 0.0), &(0.0, range, 0.0)) - 1.0).abs() < 1e-9);
        prop_assert!((ok_vg.gamma_points(&(0.0, 0.0, 0.0), &(-range * semi, 0.0, 0.0)) - 1.0).abs() < 1e-9);
    }

    // Commits 99706a0d & d72ce37f: omnidirectional covariance/correlogram and experimental_local
    // are invariant to row permutations; directional correlogram on linear trend Z(x) = a*x + b
    // equals 1.0 (1 - rho = 0) because tails and heads are centered separately.
    #[test]
    fn prop_empirical_order_independence_and_directional_centering(
        slope in 0.1..5.0f64,
        intercept in -10.0..10.0f64,
        perm_seed in 0usize..24,
        az_local in 0.0..180.0f64,
    ) {
        let n = 12usize;
        let locs: Vec<(f64, f64, f64)> = (0..n).map(|i| (i as f64 * 10.0, 0.0, 0.0)).collect();
        let vals: Vec<f64> = locs.iter().map(|&(x, _, _)| intercept + slope * x).collect();
        let bins = LagBins { lag_width: 10.0, max_lag: 45.0 };

        // Directional correlogram along East (az=90) on linear trend: rho(h) == 1 => gamma = 1 - rho == 0.
        let dir = Direction { azimuth: 90.0, dip: 0.0, tolerance: 20.0, bandwidth: None };
        let corr = experimental(&locs[..], &vals, &bins, Estimator::Correlogram, Some(&dir), false).unwrap();
        for (&g, &cnt) in corr.gammas.iter().zip(&corr.counts) {
            if cnt > 2 {
                prop_assert!(g.abs() < 1e-9, "directional 1-rho(h)={} on pure linear trend", g);
            }
        }

        // Permute rows and verify omnidirectional covariance/correlogram and experimental_local match.
        let mut order: Vec<usize> = (0..n).collect();
        let mut s = perm_seed;
        for i in (1..n).rev() {
            let j = s % (i + 1);
            s /= i + 1;
            order.swap(i, j);
        }
        let plocs: Vec<_> = order.iter().map(|&i| locs[i]).collect();
        let pvals: Vec<_> = order.iter().map(|&i| vals[i]).collect();

        for est in [Estimator::Covariance, Estimator::Correlogram, Estimator::Matheron] {
            let e1 = experimental(&locs[..], &vals, &bins, est, None, false).unwrap();
            let e2 = experimental(&plocs[..], &pvals, &bins, est, None, false).unwrap();
            prop_assert_eq!(e1.counts, e2.counts);
            for (a, b) in e1.gammas.iter().zip(&e2.gammas) {
                prop_assert!((a - b).abs() < 1e-9, "est={:?}: {} vs {}", est, a, b);
            }
        }

        // experimental_local with varying frames per point is order-independent.
        let rots: Vec<_> = (0..n)
            .map(|i| rotation_matrix(az_local + i as f64 * 7.0, 0.0, 0.0))
            .collect();
        let prots: Vec<_> = order.iter().map(|&i| rots[i]).collect();
        let local_dir = Direction { azimuth: 0.0, dip: 0.0, tolerance: 35.0, bandwidth: None };
        let l1 = experimental_local(&locs, &rots, &vals, &bins, Estimator::Matheron, Some(&local_dir), false).unwrap();
        let l2 = experimental_local(&plocs, &prots, &pvals, &bins, Estimator::Matheron, Some(&local_dir), false).unwrap();
        prop_assert_eq!(l1.counts, l2.counts);
        for (a, b) in l1.gammas.iter().zip(&l2.gammas) {
            prop_assert!((a - b).abs() < 1e-9);
        }
    }

    // Commits 8af4950a & 2e760f81: fit() solves the nugget exactly (never stuck at 0)
    // and unbounded ranges in fit() and fit_nested() stay <= 1.5 * h_max even on drifting data.
    #[test]
    fn prop_fit_solves_nugget_exactly_and_caps_unbounded_ranges(
        nugget in 0.05..0.6f64,
        sill in 0.4..2.0f64,
        range in 25.0..120.0f64,
        drift_slope in 0.002..0.05f64,
    ) {
        let true_vg = Variogram {
            nugget,
            structures: vec![Structure::new(Model::Spherical, sill, range)],
            anisotropy: None,
        };
        let lags: Vec<f64> = (1..=20).map(|i| i as f64 * 10.0).collect();
        let exp = Experimental {
            gammas: lags.iter().map(|&h| true_vg.gamma(h)).collect(),
            counts: vec![100; lags.len()],
            lags: lags.clone(),
            covariances: None,
        };
        let res = fit(&exp, Model::Spherical, Weighting::ByCount).unwrap();
        prop_assert!((res.variogram.nugget - nugget).abs() < 0.02, "nugget {} vs {}", res.variogram.nugget, nugget);
        prop_assert!((res.variogram.structures[0].sill - sill).abs() < 0.05);
        prop_assert!((res.variogram.structures[0].range - range).abs() < 3.0);

        // Unbounded linear drift experimental variogram -> free ranges stay <= 1.5 * h_max.
        let h_max = *lags.last().unwrap();
        let drift_exp = Experimental {
            gammas: lags.iter().map(|&h| 0.1 + drift_slope * h).collect(),
            counts: vec![100; lags.len()],
            lags,
            covariances: None,
        };
        let f1 = fit(&drift_exp, Model::Spherical, Weighting::ByCount).unwrap();
        let spec2 = NestedSpec {
            nugget: None,
            structures: vec![StructureSpec::new(Model::Spherical), StructureSpec::new(Model::Spherical)],
        };
        let f2 = fit_nested(&drift_exp, &spec2, Weighting::ByCount).unwrap();
        for v in [&f1.variogram, &f2.variogram] {
            for s in &v.structures {
                prop_assert!(s.range <= 1.5 * h_max + 1e-9, "range {} > 1.5*{}", s.range, h_max);
            }
        }
    }

    // Commits 26f9f80f & 94ff4863: non-finite/out-of-range Direction, Variogram, Transiogram,
    // and LagBins (including >10000 bins and >200 map bins) are rejected without panicking;
    // Transiogram::transition is even in h and produces valid stochastic rows.
    #[test]
    fn prop_validation_and_transiogram_symmetry(
        p0 in 0.1..0.8f64,
        range in 1.0..100.0f64,
        h in -200.0..200.0f64,
        bad_tol in prop_oneof![-10.0..-1e-6f64, 90.001..180.0f64, Just(f64::NAN)],
        bad_bw in prop_oneof![-10.0..=0.0f64, Just(f64::NAN), Just(f64::INFINITY)],
    ) {
        let dir_bad_tol = Direction { azimuth: 0.0, dip: 0.0, tolerance: bad_tol, bandwidth: None };
        prop_assert!(dir_bad_tol.validate().is_err());
        let dir_bad_bw = Direction { azimuth: 0.0, dip: 0.0, tolerance: 22.5, bandwidth: Some(bad_bw) };
        prop_assert!(dir_bad_bw.validate().is_err());

        // Transiogram symmetry in h and row stochasticity
        let t = Transiogram::new(vec![p0, 1.0 - p0], range).unwrap();
        let m_pos = t.matrix(h.abs());
        let m_neg = t.matrix(-h.abs());
        for i in 0..2 {
            let row_sum: f64 = m_neg[i].iter().sum();
            prop_assert!((row_sum - 1.0).abs() < 1e-12);
            for j in 0..2 {
                prop_assert!((0.0..=1.0).contains(&m_neg[i][j]));
                prop_assert!((m_pos[i][j] - m_neg[i][j]).abs() < 1e-12);
            }
        }
        prop_assert!(Transiogram::new(vec![p0, 1.0 - p0], f64::NAN).is_err());
        prop_assert!(Transiogram::new(vec![-0.1, 1.1], range).is_err());

        // Lag bin caps & non-finite guards
        let pts = [(0.0, 0.0, 0.0), (10.0, 0.0, 0.0)];
        let vals = [1.0, 2.0];
        let cats = [0usize, 1];
        for bad_bins in [
            LagBins { lag_width: f64::NAN, max_lag: 10.0 },
            LagBins { lag_width: 1.0, max_lag: f64::INFINITY },
            LagBins { lag_width: 1e-6, max_lag: 100.0 },
        ] {
            prop_assert!(experimental(&pts[..], &vals, &bad_bins, Estimator::Matheron, None, false).is_err());
            prop_assert!(empirical_transiogram(&pts, &cats, 2, bad_bins.max_lag, bad_bins.lag_width).is_err());
        }
        let map_params = PlaneMapParams {
            bins: LagBins { lag_width: 1.0, max_lag: 250.0 },
            ..Default::default()
        };
        prop_assert!(plane_map(&pts, &vals, (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), &map_params).is_err());
    }

    // Commit 06089532: Matern snaps any positive order to nearest {0.5, 1.5, 2.5}, ties up.
    #[test]
    fn prop_matern_snaps_to_nearest_supported_order(
        order in 0.01..5.0f64,
        h in 0.1..5.0f64,
    ) {
        let snapped = if order < 1.0 {
            0.5
        } else if order < 2.0 {
            1.5
        } else {
            2.5
        };
        let a = variogram::shape(Model::Matern { order }, h, 1.0);
        let b = variogram::shape(Model::Matern { order: snapped }, h, 1.0);
        prop_assert_eq!(a.to_bits(), b.to_bits(), "order={}, snapped={}", order, snapped);
    }

    // Commits ab387064, d2d91465, 9c2e4559, a231e4e8: Anisotropy JSON round-trip keeps rotation;
    // major axis matches unit_vector(az, dip); 1-point block keeps nugget while multi-point drops it.
    #[test]
    fn prop_aniso_serde_direction_and_block_nugget(
        az in 0.0..360.0f64,
        dip in -80.0..80.0f64,
        rake in -180.0..180.0f64,
        semi in 0.1..1.0f64,
        minor in 0.1..1.0f64,
        nugget in 0.05..2.0f64,
        sill in 0.1..3.0f64,
        range in 10.0..100.0f64,
        px in -100.0..100.0f64,
        py in -100.0..100.0f64,
        pz in -100.0..100.0f64,
    ) {
        let p = (px, py, pz);
        // Anisotropy JSON round-trip preserves lag
        let a = Anisotropy::new(Angles { azimuth: az, dip, rake, major: 1.0, semi, minor }).unwrap();
        let json = serde_json::to_string(&a).unwrap();
        let b: Anisotropy = serde_json::from_str(&json).unwrap();
        let origin = (0.0, 0.0, 0.0);
        prop_assert!((a.lag(&origin, &p) - b.lag(&origin, &p)).abs() < 1e-10);

        // Major axis row 0 matches experimental unit_vector(az, dip)
        let major = rotation_matrix(az, dip, rake).row(0).transpose();
        let (ux, uy, uz) = unit_vector(az, dip);
        prop_assert!((major - Vector3::new(ux, uy, uz)).norm() < 1e-11);

        // 1-point block_mean_cov keeps nugget (= total_sill); pure-nugget multi-point block drops it (= 0)
        let vg = Variogram {
            nugget,
            structures: vec![Structure::new(Model::Spherical, sill, range)],
            anisotropy: None,
        };
        prop_assert!((vg.block_mean_cov(&[origin]) - vg.total_sill()).abs() < 1e-12);
        let pure = Variogram { nugget, structures: vec![], anisotropy: None };
        prop_assert!((pure.block_mean_cov(&[origin]) - nugget).abs() < 1e-12);
        prop_assert_eq!(pure.block_mean_cov(&[origin, (1.0, 0.0, 0.0)]), 0.0);
    }

    // Commits 692d25ec & f68a42de: fit_coregionalization projects off-diagonal sills cleanly
    // (halved before Frobenius PSD projection) into symmetric PSD coregionalization matrices
    // and reproduces a noiseless 2-variable LMC deterministically.
    #[test]
    fn prop_coregionalization_fit_produces_symmetric_psd_sills(
        s00 in 0.5..3.0f64,
        s11 in 0.5..3.0f64,
        rho in -0.7..0.7f64,
        range in 25.0..90.0f64,
    ) {
        let s01 = rho * (s00 * s11).sqrt();
        let lags: Vec<f64> = (1..=12).map(|i| i as f64 * 10.0).collect();
        let make = |sill: f64| Experimental {
            gammas: lags.iter().map(|&h| sill * variogram::shape(Model::Spherical, h, range)).collect(),
            counts: vec![100; lags.len()],
            lags: lags.clone(),
            covariances: None,
        };
        let exps = vec![
            vec![Some(vec![make(s00)]), Some(vec![make(s01)])],
            vec![Some(vec![make(s01)]), Some(vec![make(s11)])],
        ];
        let spec = NestedSpec {
            nugget: Some((0.0, 0.0)),
            structures: vec![StructureSpec::new(Model::Spherical)],
        };
        let fitted = fit_coregionalization(&exps, None, &spec, Weighting::ByCount).unwrap();
        let b = &fitted.coregionalization.structures[0].sills;
        // Symmetry and positive semi-definiteness (2x2: diag >= 0 and det >= -1e-9)
        prop_assert!((b[0][1] - b[1][0]).abs() < 1e-10);
        prop_assert!(b[0][0] >= -1e-9 && b[1][1] >= -1e-9);
        prop_assert!(b[0][0] * b[1][1] - b[0][1] * b[1][0] >= -1e-8);
        // Accurate recovery of true LMC sills
        prop_assert!((b[0][0] - s00).abs() < 0.08 * s00);
        prop_assert!((b[1][1] - s11).abs() < 0.08 * s11);
        prop_assert!((b[0][1] - s01).abs() < 0.08 * (s00 * s11).sqrt());
    }
}
