use boitata_core::Geometry;
use estimation::search::Search;
use proptest::prelude::*;
use rand::SeedableRng;
use rand::rngs::StdRng;
use simulation::post::{ContinuousOptions, TonnageOptions, continuous};
use simulation::{
    Bands, GibbsParams, Lattice, PgsParams, Region, SgsParams, SharedSgs, SisParams,
    TruncationRule, TurningBandsParams, dss_in, plurigaussian, select_realizations, sgs,
    sgs_shared, sis, turning_bands,
};
use variogram::{Model, Structure, Variogram};

proptest! {
    #![proptest_config(ProptestConfig::with_cases(16))]

    // Commit 8560462a: multi-region PGS conditions on the union of a facies' regions (never
    // sampling in excluded gaps) and far-tail Gibbs draws land inside (lo, hi] so hard data
    // are always honored identically on reclassification.
    #[test]
    fn prop_pgs_multi_region_union_and_far_tail_honoring(
        seed in 0u64..40,
        cut in 0.8..2.2f64,
    ) {
        // Facies 0 has TWO disjoint regions: y < -cut and y > +cut; Facies 1 is (-cut, +cut].
        // A bounding box over facies 0 would swallow facies 1; conditioning must keep facies 0 outside.
        let rule = TruncationRule {
            regions: vec![
                Region { facies: 0, bounds: vec![(f64::NEG_INFINITY, -cut)] },
                Region { facies: 1, bounds: vec![(-cut, cut)] },
                Region { facies: 0, bounds: vec![(cut, f64::INFINITY)] },
            ],
        };
        let data_locs = vec![(0.0, 0.0, 0.0), (10.0, 0.0, 0.0), (20.0, 0.0, 0.0), (30.0, 0.0, 0.0)];
        let data_facies = vec![0usize, 1, 0, 1];
        let grid = vec![(0.0, 0.0, 0.0), (5.0, 0.0, 0.0), (10.0, 0.0, 0.0), (20.0, 0.0, 0.0), (30.0, 0.0, 0.0)];
        let vg = vec![Variogram::single(Model::Spherical, 1.0, 25.0)];
        let params = PgsParams {
            bands: TurningBandsParams { n_bands: 64, seed, ..Default::default() },
            gibbs: GibbsParams { iterations: 25, burn_in: 5, seed },
            seed,
        };
        let out = plurigaussian(&data_locs, &data_facies, &grid, &vg, &rule, &params).unwrap();
        // Hard conditioning data must be honored exactly (grid indices 0, 2, 3, 4).
        prop_assert_eq!(out[0], 0);
        prop_assert_eq!(out[2], 1);
        prop_assert_eq!(out[3], 0);
        prop_assert_eq!(out[4], 1);
    }

    // Commits 18093d65, 12f7716f & 1f2c2233: continuous summary rejects NaN cutoffs and
    // non-finite/negative tonnes, applies v >= cutoff consistently across probability/mean/
    // validate(type_1/type_2), and sets precision = NaN when mean is 0 or NaN.
    #[test]
    fn prop_continuous_summary_cutoffs_tonnes_precision_and_validation(
        cutoff in 0.5..10.0f64,
        bad_tonne in prop_oneof![-5.0..-1e-6f64, Just(f64::NAN), Just(f64::INFINITY)],
        n_real in 3usize..10,
    ) {
        let sim = |k: usize| Ok(vec![0.0, f64::NAN, cutoff, cutoff + k as f64]);
        // NaN cutoff rejected
        let bad_c = ContinuousOptions { cutoffs: vec![cutoff, f64::NAN], ..Default::default() };
        prop_assert!(continuous(n_real, &bad_c, sim).is_err());

        // Non-finite or negative tonnes rejected
        let bad_t = ContinuousOptions {
            tonnage: Some(TonnageOptions {
                cutoffs: vec![cutoff],
                tonnes: vec![1.0, 1.0, bad_tonne, 1.0],
                ..Default::default()
            }),
            ..Default::default()
        };
        prop_assert!(continuous(n_real, &bad_t, sim).is_err());

        // Valid run: v == cutoff counts as above (v >= cutoff), precision is NaN where mean is 0 or NaN.
        let opts = ContinuousOptions {
            cutoffs: vec![f64::NEG_INFINITY, cutoff, f64::INFINITY],
            quantiles: vec![0.05, 0.95],
            tolerances: vec![0.15],
            ..Default::default()
        };
        let s = continuous(n_real, &opts, sim).unwrap();
        prop_assert_eq!(s.probability_above[0][2], 1.0); // -inf
        prop_assert_eq!(s.probability_above[1][2], 1.0); // node 2 == cutoff in every realization
        prop_assert_eq!(s.probability_above[2][2], 0.0); // +inf
        prop_assert!((s.mean_above[1][2] - cutoff).abs() < 1e-12);
        prop_assert!(s.precision[0][0].is_nan()); // mean == 0
        prop_assert!(s.precision[0][1].is_nan()); // mean == NaN
        prop_assert!((0.0..=1.0).contains(&s.precision[0][2]));

        // validate() type_1 / type_2 uses the same v >= cutoff rule:
        // truth == cutoff classified as ore (p=1 >= 0.5) is NOT a type_1 error!
        let val = s.validate(&[0.0, 0.0, cutoff, cutoff], 0.9, Some((cutoff, 0.5))).unwrap();
        prop_assert!(!val.type_1.as_ref().unwrap()[2]);
        prop_assert!(!val.type_2.as_ref().unwrap()[2]);
    }

    // Commits dbfc528b, 83a49305, 35c4e4d0 & 1386b79b: turning bands rejects 2D-only models
    // (Circular) when the domain spans the range, honors the nugget, and honors conditioning data.
    #[test]
    fn prop_turning_bands_rejects_invalid_3d_honors_nugget_and_data(
        seed in 0u64..40,
        nugget in 0.2..0.6f64,
        range in 15.0..50.0f64,
    ) {
        let lo = [0.0; 3];
        let hi = [40.0, 40.0, 0.0];
        // Circular model is invalid in 3D -> Bands::new must error, not fall back to identity.
        let circ = Variogram::single(Model::Circular, 1.0, range);
        let tb_params = TurningBandsParams { n_bands: 40, seed, ..Default::default() };
        let mut rng = StdRng::seed_from_u64(seed);
        prop_assert!(Bands::new(lo, hi, &circ, &tb_params, &mut rng).is_err());

        // Nugget produces jump between near-coincident pairs vs zero-nugget smooth field.
        let vg_nug = Variogram {
            nugget,
            structures: vec![Structure::new(Model::Spherical, 1.0 - nugget, range)],
            anisotropy: None,
        };
        let vg_smooth = Variogram::single(Model::Spherical, 1.0, range);
        let mut rng1 = StdRng::seed_from_u64(seed);
        let mut rng2 = StdRng::seed_from_u64(seed);
        let b_nug = Bands::new(lo, hi, &vg_nug, &tb_params, &mut rng1).unwrap();
        let b_smooth = Bands::new(lo, hi, &vg_smooth, &tb_params, &mut rng2).unwrap();
        let pts: Vec<(f64, f64, f64)> = (0..12).map(|i| (i as f64 * 3.0, 0.0, 0.0)).collect();
        let shifted: Vec<(f64, f64, f64)> = pts.iter().map(|&(x, y, z)| (x + 1e-4, y, z)).collect();
        let diff_nug: f64 = b_nug.field(&pts).iter().zip(b_nug.field(&shifted)).map(|(a, b)| (a - b).powi(2)).sum();
        let diff_smooth: f64 = b_smooth.field(&pts).iter().zip(b_smooth.field(&shifted)).map(|(a, b)| (a - b).powi(2)).sum();
        prop_assert!(diff_nug > diff_smooth * 10.0 + 1e-3, "nugget not honored: {} vs {}", diff_nug, diff_smooth);

        // Conditioning data honored at data locations.
        let data_locs = vec![(0.0, 0.0, 0.0), (20.0, 0.0, 0.0), (0.0, 20.0, 0.0), (20.0, 20.0, 0.0)];
        let data_vals = vec![1.0, 5.0, 2.0, 8.0];
        let grid = vec![(0.0, 0.0, 0.0), (10.0, 10.0, 0.0), (20.0, 20.0, 0.0)];
        let real = turning_bands(&data_locs, &data_vals, None, None, &grid, &vg_smooth, &tb_params).unwrap();
        prop_assert!((real.values[0] - 1.0).abs() < 1e-6);
        prop_assert!((real.values[2] - 8.0).abs() < 1e-6);
    }

    // Commits 28deb79a, f044358f, 4baead06, 312c1383 & ed8f94b3: SGS is invariant to variogram
    // sill scaling, honors isolated data even below min_samples (in SGS, SIS, and shared SGS),
    // and rejects mismatched hole arrays.
    #[test]
    fn prop_sgs_sill_invariance_datum_honoring_and_shared_fallback(
        sill_scale in 0.2..20.0f64,
        seed in 0u64..40,
        isolated_val in 1.0..100.0f64,
    ) {
        let data_locs = vec![
            (0.0, 0.0, 0.0),
            (10.0, 0.0, 0.0),
            (0.0, 10.0, 0.0),
            (10.0, 10.0, 0.0),
            (500.0, 500.0, 0.0), // isolated datum
        ];
        let data_vals = vec![1.0, 2.0, 3.0, 4.0, isolated_val];
        let grid = vec![(5.0, 5.0, 0.0), (500.0, 500.0, 0.0), (2.0, 8.0, 0.0)];

        let vg1 = Variogram {
            nugget: 0.1,
            structures: vec![Structure::new(Model::Spherical, 0.9, 30.0)],
            anisotropy: None,
        };
        let vgk = Variogram {
            nugget: 0.1 * sill_scale,
            structures: vec![Structure::new(Model::Spherical, 0.9 * sill_scale, 30.0)],
            anisotropy: None,
        };
        // min_samples = 3 cannot be satisfied at the isolated datum (500, 500, 0) within radius 25!
        let search = Search { min_samples: 3, max_samples: 8, radius: 25.0, ..Default::default() };
        let params = SgsParams {
            search: vec![search.clone()],
            seed,
        };
        let r1 = sgs(&data_locs, &data_vals, None, None, &grid, &vg1, &params, None).unwrap();
        let rk = sgs(&data_locs, &data_vals, None, None, &grid, &vgk, &params, None).unwrap();
        for (a, b) in r1.values.iter().zip(&rk.values) {
            prop_assert!((a - b).abs() < 1e-9, "sill scale changed SGS: {} vs {}", a, b);
        }
        // Isolated datum honored despite min_samples > 1!
        prop_assert!((r1.values[1] - isolated_val).abs() < 1e-9);

        // SIS also honors isolated datum below min_samples
        let cats = vec![0usize, 1, 0, 1, 1];
        let sis_vgs = vec![vg1.clone(), vg1.clone()];
        let sis_p = SisParams { search: search.clone(), seed };
        let r_sis = sis(&data_locs, &cats, None, &grid, 2, &sis_vgs, &sis_p, None, None).unwrap();
        prop_assert_eq!(r_sis.categories[1], 1);

        // Mismatched holes length rejected
        prop_assert!(sgs(&data_locs, &data_vals, None, Some(&[0, 1]), &grid, &vg1, &params, None).is_err());

        // Shared-path SGS is also sill-invariant and keeps data below min_samples (4baead06)
        let lattice = Lattice::regular(Geometry {
            origin: [0.0, 0.0, 0.0],
            size: [10.0, 10.0, 1.0],
            count: [3, 3, 1],
            rotation: [0.0; 3],
        });
        let sh_search = [Search { min_samples: 10, max_samples: 8, radius: 50.0, ..Default::default() }];
        let shared = SharedSgs {
            lattice: &lattice,
            search: &sh_search,
            seed,
            levels: Some(1),
        };
        let sh1 = sgs_shared(&data_locs[..4], &data_vals[..4], None, None, None, None, &vg1, &shared, 0..1, None, None).unwrap();
        let shk = sgs_shared(&data_locs[..4], &data_vals[..4], None, None, None, None, &vgk, &shared, 0..1, None, None).unwrap();
        let v_sh1 = sh1.realization(0);
        let v_shk = shk.realization(0);
        for (a, b) in v_sh1.iter().zip(&v_shk) {
            prop_assert!((a - b).abs() < 1e-6, "shared SGS sill mismatch: {} vs {}", a, b);
        }
    }

    // Commits e65c72f8 & d8a5c334: select_realizations rejects overflowing distances;
    // DSS handles tied data, unsimulated domains, and rejects non-finite data.
    #[test]
    fn prop_select_overflow_and_dss_tied_unsimulated_nan(
        tie_val in 1.0..20.0f64,
        seed in 0u64..30,
    ) {
        // select_realizations rejects overflowing pairwise distances
        prop_assert!(select_realizations(&[vec![1e200], vec![-1e200]], 1, seed).is_err());
        let ok = select_realizations(&[vec![1.0, 2.0], vec![3.0, 4.0], vec![10.0, 12.0]], 2, seed).unwrap();
        prop_assert_eq!(ok.len(), 2);
        prop_assert_ne!(ok[0], ok[1]);

        // DSS with tied values + an extra domain absent from grid nodes succeeds; NaN data fails.
        let locs = vec![
            (0.0, 0.0, 0.0),
            (10.0, 0.0, 0.0),
            (0.0, 10.0, 0.0),
            (10.0, 10.0, 0.0),
            (20.0, 0.0, 0.0),
            (30.0, 0.0, 0.0), // unsimulated domain 1
        ];
        let vals = vec![tie_val, tie_val, tie_val, tie_val + 2.0, tie_val + 5.0, tie_val + 1.0];
        let data_dom = vec![0u32, 0, 0, 0, 0, 1];
        let grid = vec![(5.0, 5.0, 0.0), (15.0, 5.0, 0.0)];
        let grid_dom = vec![0u32, 0];
        let vg = Variogram::single(Model::Spherical, 1.0, 30.0);
        let params = SgsParams {
            search: vec![Search { min_samples: 1, max_samples: 8, radius: 50.0, ..Default::default() }],
            seed,
        };
        let r = dss_in(&locs, &vals, None, None, Some((&data_dom, &grid_dom)), &grid, &vg, &params, None).unwrap();
        prop_assert!(r.values.iter().all(|v| v.is_finite()));

        let mut bad_vals = vals;
        bad_vals[0] = f64::NAN;
        prop_assert!(dss_in(&locs, &bad_vals, None, None, Some((&data_dom, &grid_dom)), &grid, &vg, &params, None).is_err());
    }

    // PARTIAL FIX DISCOVERY (commit dbfc528b): Bands::new only rejects 2D-only Circular
    // variograms when Cholesky hits a non-positive pivot, so when range > box diagonal
    // the truncated band covariance passes Cholesky and silently accepts an invalid 3D model.
    #[test]
    #[ignore = "PARTIAL FIX (dbfc528b): Bands::new accepts 2D-only Circular model when range > box diagonal"]
    fn prop_turning_bands_rejects_circular_when_range_exceeds_domain(
        seed in 0u64..16,
        range in 60.0..120.0f64,
    ) {
        let lo = [0.0; 3];
        let hi = [40.0, 40.0, 0.0];
        let circ = Variogram::single(Model::Circular, 1.0, range);
        let tb_params = TurningBandsParams { n_bands: 40, seed, ..Default::default() };
        let mut rng = StdRng::seed_from_u64(seed);
        prop_assert!(Bands::new(lo, hi, &circ, &tb_params, &mut rng).is_err());
    }
}
