use estimation::lva::{LocalAnisotropy, local_parameters};
use estimation::multigaussian::{Multigaussian, conditional};
use estimation::search::{MAX_SECTORS, PlaneSectors, Search, SearchTree, neighbors, neighbors_in};
use estimation::{
    CoKind, CoSample, Discretization, DriftSpec, DualKriging, HighGrade, HighGradeMode, Kind,
    Sample, Soft, block_krige, block_krige_points, check_degree, cokrige, collocated_cokrige,
    estimate_many, inverse_distance, krige, krige_bayesian, krige_bayesian_polynomial,
    krige_factorial, krige_universal, leave_one_out_at, leave_one_out_many, local_least_squares,
};
use proptest::prelude::*;
use transforms::{normal_score, phi};
use variogram::{
    Angles, Anisotropy, CoregStructure, Coregionalization, Model, Structure, Variogram,
};

fn make_samples(n: usize, seed: u64) -> Vec<Sample> {
    let mut s = seed.wrapping_add(1);
    let mut next = || {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((s >> 11) as f64) / ((1u64 << 53) as f64)
    };
    (0..n)
        .map(|i| {
            let x = next() * 80.0;
            let y = next() * 80.0;
            let z = next() * 20.0;
            let v = 1.0 + 10.0 * next();
            Sample::with_hole((x, y, z), v, (i % 5) as u32)
        })
        .collect()
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(24))]

    // Commit 4a4c4909: standardized collocated ordinary cokriging requires collocated_means,
    // gives non-zero weight to a lone collocated secondary, and sums all weights to 1;
    // LVA smooth() never emits NaN angles and local_parameters preserves major range.
    #[test]
    fn prop_collocated_ok_and_robust_lva(
        rho in 0.2..0.85f64,
        m0 in 1.0..10.0f64,
        m1 in 20.0..100.0f64,
        sec_val in 10.0..120.0f64,
        range in 20.0..100.0f64,
        az in 0.0..360.0f64,
    ) {
        let model = Coregionalization::new(
            vec![vec![0.0, 0.0], vec![0.0, 0.0]],
            vec![CoregStructure {
                model: Model::Spherical,
                range,
                sills: vec![vec![1.0, rho], vec![rho, 1.0]],
            }],
        )
        .unwrap();
        let samples = vec![
            CoSample::new((0.0, 0.0, 0.0), 0, m0 + 1.0),
            CoSample::new((20.0, 0.0, 0.0), 0, m0 - 1.0),
            CoSample::new((0.0, 20.0, 0.0), 0, m0 + 0.5),
        ];
        let target = (10.0, 10.0, 0.0);
        // Without collocated_means, collocated ordinary cokriging must reject.
        prop_assert!(collocated_cokrige(&target, 0, &samples, &[(1, sec_val)], &model, &CoKind::Ordinary, None).is_err());

        let est = collocated_cokrige(
            &target,
            0,
            &samples,
            &[(1, sec_val)],
            &model,
            &CoKind::Ordinary,
            Some(&[m0, m1]),
        )
        .unwrap();
        let wsum: f64 = est.weights.iter().sum();
        prop_assert!((wsum - 1.0).abs() < 1e-9, "weights sum {wsum}");
        let w_sec = *est.weights.last().unwrap();
        prop_assert!(w_sec.abs() > 1e-4, "collocated secondary got near-zero weight {w_sec}");

        // LVA smooth() with antipodal orientations and tiny radius produces finite angles, never NaN.
        let lva = LocalAnisotropy::new(
            vec![(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (50.0, 0.0, 0.0)],
            vec![[az, 0.0, 0.0], [(az + 180.0) % 360.0, 0.0, 0.0], [az, 15.0, 0.0]],
            vec![[0.5, 0.25]; 3],
        )
        .unwrap();
        let smoothed = lva.smooth(0.1);
        for i in 0..smoothed.len() {
            let a = smoothed.anisotropy(i).angles;
            prop_assert!(
                a.azimuth.is_finite() && a.dip.is_finite() && a.rake.is_finite()
                    && a.major.is_finite() && a.semi.is_finite() && a.minor.is_finite(),
                "non-finite smoothed angles: {a:?}"
            );
        }
        // local_parameters keeps base anisotropy scales finite & positive (major == 1.0 when scale == 1.0)
        let base_vg = Variogram::single(Model::Spherical, 1.0, range);
        let lp = local_parameters(
            &[(0.0, 0.0, 0.0)],
            &[(0.0, 0.0, 0.0), (10.0, 0.0, 0.0)],
            &[1.0, 2.0],
            &base_vg,
            Some(&lva),
            &estimation::lva::WindowFit {
                window: 50.0,
                lag: 5.0,
                max_lag: 25.0,
                sectors: 4,
                min_pairs: 10,
            },
        )
        .unwrap();
        prop_assert!((lp.anisotropy(0).angles.major - 1.0).abs() < 1e-12);
    }

    // Commits 2682a91f, 08cd1954 & 59387d48: coincident samples merge consistently across
    // solvers, respect Cauchy-Schwarz under a nugget (no SK weight > 1 or negative variance),
    // and Simple Kriging rejects non-stationary power variograms.
    #[test]
    fn prop_coincident_merging_and_simple_kriging_stationarity(
        nugget in 0.05..0.5f64,
        sill in 0.5..2.0f64,
        range in 20.0..100.0f64,
        v1 in 1.0..10.0f64,
        v2 in 1.0..10.0f64,
        err1 in 0.05..0.5f64,
        err2 in 0.05..0.5f64,
    ) {
        // Under a nugget, exact duplicates merge by inverse error variance and respect Cauchy-Schwarz.
        let vg_nug = Variogram {
            nugget,
            structures: vec![Structure::new(Model::Spherical, sill, range)],
            anisotropy: None,
        };
        let mut s1 = Sample::new((0.0, 0.0, 0.0), v1);
        s1.error_variance = err1;
        let mut s2 = Sample::new((0.0, 0.0, 0.0), v2);
        s2.error_variance = err2;
        let s3 = Sample::new((15.0, 0.0, 0.0), 0.5 * (v1 + v2));
        let sk = krige(Kind::Simple { mean: 0.0 }, &(0.0, 0.0, 0.0), &[s1.clone(), s2.clone(), s3.clone()], &vg_nug).unwrap();
        prop_assert!(sk.variance >= 0.0 && sk.variance.is_finite());
        let dup_weight = sk.weights[0] + sk.weights[1];
        prop_assert!(dup_weight <= 1.0 + 1e-9, "Cauchy-Schwarz violated: dup weight {dup_weight}");
        // Inverse-variance ratio between duplicate weights
        let expected_ratio = (1.0 / err1) / (1.0 / err2);
        prop_assert!(((sk.weights[0] / sk.weights[1]) - expected_ratio).abs() < 1e-6);

        // Without nugget, near-coincident (< 1e-6 m) samples merge with equal weights.
        let vg_clean = Variogram::single(Model::Spherical, sill, range);
        let near = [
            Sample::new((0.0, 0.0, 0.0), v1),
            Sample::new((1e-8, 0.0, 0.0), v2),
            Sample::new((10.0, 5.0, 0.0), 3.0),
            Sample::new((5.0, 12.0, 0.0), 4.0),
        ];
        let ok = krige(Kind::Ordinary, &(3.0, 4.0, 0.0), &near, &vg_clean).unwrap();
        prop_assert!((ok.weights[0] - ok.weights[1]).abs() < 1e-10);
        prop_assert!((ok.weights.iter().sum::<f64>() - 1.0).abs() < 1e-10);

        // Simple kriging rejects non-stationary power variogram.
        let power = Variogram::single(Model::Power { exponent: 1.2 }, 1.0, 1.0);
        let sk_power = krige(Kind::Simple { mean: 0.0 }, &(3.0, 4.0, 0.0), &near, &power);
        let bk_power = block_krige_points(Kind::Simple { mean: 0.0 }, &[(3.0, 4.0, 0.0)], &near, &power);
        prop_assert!(sk_power.is_err());
        prop_assert!(bk_power.is_err());
    }

    // Commits 2682a91f, ae74f8e9 & f43d0854: Bayesian kriging handles zero prior variances
    // without singular inversion, rejects negative/NaN prior vars, and interprets polynomial
    // priors in world coordinates regardless of coordinate shift.
    #[test]
    fn prop_bayesian_kriging_zero_prior_var_and_world_coordinates(
        b0 in -5.0..5.0f64,
        bx in -0.2..0.2f64,
        by in -0.2..0.2f64,
        shift_x in -500.0..500.0f64,
        shift_y in -500.0..500.0f64,
    ) {
        let vg = Variogram::single(Model::Spherical, 1.0, 40.0);
        let base_pts = [(0.0, 0.0, 0.0), (15.0, 0.0, 0.0), (0.0, 15.0, 0.0), (15.0, 15.0, 0.0)];
        let target_base = (7.0, 6.0, 0.0);
        // Values exactly on the world plane b0 + bx*x + by*y
        let make = |sx: f64, sy: f64| -> Vec<Sample> {
            base_pts
                .iter()
                .map(|&(x, y, z)| {
                    let (wx, wy) = (x + sx, y + sy);
                    Sample::new((wx, wy, z), b0 + bx * wx + by * wy)
                })
                .collect()
        };
        let samples = make(shift_x, shift_y);
        let target = (target_base.0 + shift_x, target_base.1 + shift_y, 0.0);
        // Zero prior variance = exact known drift -> must NOT fail and must reproduce plane!
        let exact = krige_bayesian_polynomial(&target, &samples, 1, &vg, &[b0, bx, by], &[0.0, 0.0, 0.0]).unwrap();
        let want = b0 + bx * target.0 + by * target.1;
        prop_assert!((exact.value - want).abs() < 1e-6, "got {}, want {want}", exact.value);
        prop_assert!(exact.variance.is_finite() && exact.variance >= 0.0);

        // Negative or NaN prior variance is rejected.
        prop_assert!(krige_bayesian_polynomial(&target, &samples, 1, &vg, &[b0, bx, by], &[-1.0, 1.0, 1.0]).is_err());
        prop_assert!(krige_bayesian_polynomial(&target, &samples, 1, &vg, &[b0, bx, by], &[f64::NAN, 1.0, 1.0]).is_err());
        let drift = DriftSpec::polynomial(&samples.iter().map(|s| s.loc).collect::<Vec<_>>(), &target, 0).unwrap();
        prop_assert!(krige_bayesian(&target, &samples, &drift, &vg, &[b0], &[-0.1]).is_err());
    }

    // Commits 04e040c1 & 58673724: huge max_samples never panics, PlaneSectors > 360 is rejected,
    // and leave_one_out_at matches search::neighbors on the dataset without sample i across
    // octants, plane sectors, and per-hole caps.
    #[test]
    fn prop_search_bounds_and_loo_slot_equivalence(
        seed in 0u64..40,
        bad_sectors in prop_oneof![0usize..2, (MAX_SECTORS + 1)..10_000],
        mode in 0usize..3,
    ) {
        let samples = make_samples(25, seed);
        // Huge max_samples succeeds without capacity overflow
        let huge = Search {
            min_samples: 1,
            max_samples: usize::MAX,
            radius: 200.0,
            ..Default::default()
        };
        prop_assert!(huge.check().is_ok());
        let loo_huge = leave_one_out_many(&samples, &huge, None, |_, s| Ok(s.len()));
        prop_assert!(loo_huge.iter().all(|r| r.as_ref().is_some_and(|&n| n == samples.len() - 1)));

        // Out-of-range PlaneSectors rejected
        let bad_search = Search {
            sectors: Some(PlaneSectors { count: bad_sectors, max_per_sector: 2 }),
            ..Default::default()
        };
        prop_assert!(bad_search.check().is_err());

        // LOO neighborhood equals search::neighbors on samples without i
        let search = match mode {
            0 => Search { min_samples: 1, max_samples: 6, radius: 100.0, octant: true, max_per_octant: Some(1), ..Default::default() },
            1 => Search {
                min_samples: 1,
                max_samples: 6,
                radius: 100.0,
                sectors: Some(PlaneSectors { count: 6, max_per_sector: 1 }),
                max_empty_sectors: Some(3),
                ..Default::default()
            },
            _ => Search { min_samples: 1, max_samples: 6, radius: 100.0, max_per_hole: Some(2), min_holes: Some(2), ..Default::default() },
        };
        let which: Vec<usize> = (0..samples.len()).collect();
        let loo_locs = leave_one_out_at(&which, &samples, &search, None, |_, s| {
            Ok(s.iter().map(|x| x.loc).collect::<Vec<_>>())
        });
        for i in 0..samples.len() {
            let without: Vec<Sample> = samples
                .iter()
                .enumerate()
                .filter(|&(j, _)| j != i)
                .map(|(_, s)| s.clone())
                .collect();
            let direct = neighbors(&samples[i].loc, &without, &search, None)
                .ok()
                .map(|idx| idx.into_iter().map(|k| without[k].loc).collect::<Vec<_>>());
            prop_assert_eq!(loo_locs[i].clone(), direct, "LOO mismatch at i={}, mode={}", i, mode);
        }
    }

    // Commits f43d0854 & 0b7c69fa: drift degree > 2 rejected, IDW rejects bad powers and
    // survives huge powers without overflow, factorial rejects bad indices and drops -mu from variance.
    #[test]
    fn prop_validation_idw_high_power_and_factorial_variance(
        bad_deg in 3usize..10,
        high_power in 40.0..150.0f64,
        bad_power in prop_oneof![-10.0..-1e-6f64, Just(f64::NAN), Just(f64::INFINITY)],
        c0 in 0.1..0.5f64,
        c1 in 0.3..1.5f64,
        c2 in 0.3..1.5f64,
    ) {
        let samples = make_samples(8, 7);
        let coords: Vec<_> = samples.iter().map(|s| s.loc).collect();
        let target = (35.0, 35.0, 10.0);
        let vg = Variogram {
            nugget: c0,
            structures: vec![
                Structure::new(Model::Spherical, c1, 20.0),
                Structure::new(Model::Spherical, c2, 80.0),
            ],
            anisotropy: None,
        };

        // Drift degree > 2 rejected everywhere
        prop_assert!(check_degree(bad_deg).is_err());
        prop_assert!(DriftSpec::polynomial(&coords, &target, bad_deg).is_err());
        prop_assert!(DualKriging::new(&samples, &vg, bad_deg).is_err());
        prop_assert!(local_least_squares(&target, &samples, bad_deg, &Default::default()).is_err());

        // IDW rejects negative/non-finite power and handles huge power without overflow
        prop_assert!(inverse_distance(&target, &samples, bad_power, &Default::default()).is_err());
        let idw_hi = inverse_distance(&target, &samples, high_power, &Default::default()).unwrap();
        prop_assert!(idw_hi.value.is_finite());

        // Factorial kriging rejects out-of-range, duplicate, and empty selections
        prop_assert!(krige_factorial(&target, &samples, &vg, false, &[]).is_err());
        prop_assert!(krige_factorial(&target, &samples, &vg, false, &[2]).is_err());
        prop_assert!(krige_factorial(&target, &samples, &vg, false, &[0, 0]).is_err());

        // Factorial kriging variance equals exact quadratic form Var(Z_k - sum w_i Z_i) (no -mu!)
        let fk = krige_factorial(&target, &samples, &vg, false, &[1]).unwrap();
        prop_assert!(fk.weights.iter().sum::<f64>().abs() < 1e-9);
        let vg_k = Variogram { nugget: 0.0, structures: vec![vg.structures[1]], anisotropy: None };
        let n = samples.len();
        let mut wt_c_w = 0.0;
        let mut wt_ck = 0.0;
        for i in 0..n {
            wt_ck += fk.weights[i] * vg_k.cov_points(&samples[i].loc, &target);
            for j in 0..n {
                wt_c_w += fk.weights[i] * fk.weights[j] * vg.cov_points(&samples[i].loc, &samples[j].loc);
            }
        }
        let exact_var = (vg_k.total_sill() - 2.0 * wt_ck + wt_c_w).max(0.0);
        prop_assert!((fk.variance - exact_var).abs() < 1e-8, "fk.var={} vs exact={exact_var}", fk.variance);
    }

    // Commits 9c2e4559 & a231e4e8: 1x1x1 block kriging equals point kriging (nugget kept),
    // zero discretization / negative sizes are rejected, and multi-point block drops nugget.
    #[test]
    fn prop_block_kriging_nugget_and_validation(
        nugget in 0.1..1.0f64,
        sill in 0.5..2.0f64,
        range in 20.0..100.0f64,
        bx in 5.0..30.0f64,
    ) {
        let vg = Variogram {
            nugget,
            structures: vec![Structure::new(Model::Spherical, sill, range)],
            anisotropy: None,
        };
        let samples = make_samples(6, 11);
        let target = (25.0, 25.0, 5.0);
        let one = Discretization { nx: 1, ny: 1, nz: 1 };
        let pt = krige(Kind::Ordinary, &target, &samples, &vg).unwrap();
        let bk = block_krige(&target, &(bx, bx, bx), &samples, &one, &vg).unwrap();
        prop_assert!((bk.value - pt.value).abs() < 1e-9);
        prop_assert!((bk.variance - pt.variance).abs() < 1e-9);
        prop_assert!((bk.support_variance - vg.total_sill()).abs() < 1e-12);

        // Zero discretization & negative/NaN sizes rejected
        let zero_disc = Discretization { nx: 0, ny: 1, nz: 1 };
        prop_assert!(block_krige(&target, &(bx, bx, bx), &samples, &zero_disc, &vg).is_err());
        prop_assert!(block_krige(&target, &(-1.0, bx, bx), &samples, &one, &vg).is_err());
        prop_assert!(block_krige(&target, &(f64::NAN, bx, bx), &samples, &one, &vg).is_err());

        // Pure nugget multi-point block has support_variance == 0
        let pure = Variogram { nugget, structures: vec![], anisotropy: None };
        let multi = Discretization { nx: 2, ny: 2, nz: 2 };
        let bk_pure = block_krige(&target, &(bx, bx, bx), &samples, &multi, &pure).unwrap();
        prop_assert_eq!(bk_pure.support_variance, 0.0);
    }

    // Commits 4526e3d9, 22641708, 45b2e959 & 841df8f4: SearchTree agrees with linear scan
    // far from origin (UTM coordinates), octants follow search rotation & become 4 quadrants
    // in 2D, and soft-boundary search keeps only 1 sample per shared location (target's domain).
    #[test]
    fn prop_search_tree_scan_parity_utm_octants_and_soft_duplicates(
        utm_e in 400_000.0..700_000.0f64,
        utm_n in 6_000_000.0..8_000_000.0f64,
        az in 0.0..360.0f64,
    ) {
        // Lattice at UTM coordinates with exact distance ties
        let mut samples = Vec::new();
        for ix in 0..4 {
            for iy in 0..4 {
                samples.push(Sample::new((utm_e + ix as f64 * 10.0, utm_n + iy as f64 * 10.0, 0.0), (ix + iy) as f64));
            }
        }
        let aniso = Anisotropy::new(Angles { azimuth: az, dip: 0.0, rake: 0.0, major: 1.0, semi: 0.6, minor: 0.5 }).unwrap();
        let search = Search {
            min_samples: 1,
            max_samples: 6,
            radius: 50.0,
            octant: true,
            anisotropy: Some(aniso),
            ..Default::default()
        };
        let target = (utm_e + 15.0, utm_n + 15.0, 0.0);
        let scan = neighbors(&target, &samples, &search, None).unwrap();
        let tree = SearchTree::new(&samples, &search, None).neighbors(&target).unwrap();
        prop_assert_eq!(scan, tree);

        // Soft-boundary shared location across two domains keeps only target's domain
        let mut dom_samples: Vec<Sample> = samples
            .iter()
            .take(6)
            .enumerate()
            .map(|(i, s)| Sample { domain: Some((i % 2) as u32), ..s.clone() })
            .collect();
        let twin = (utm_e + 5.0, utm_n + 5.0, 0.0);
        dom_samples.push(Sample { domain: Some(1), ..Sample::new(twin, 10.0) });
        dom_samples.push(Sample { domain: Some(0), ..Sample::new(twin, 20.0) });
        let soft = Search {
            min_samples: 1,
            max_samples: 8,
            radius: 100.0,
            soft: Some(Soft::All(f64::INFINITY)),
            ..Default::default()
        };
        let vg = Variogram::single(Model::Spherical, 1.0, 50.0);
        let res = estimate_many(
            &[(utm_e + 6.0, utm_n + 5.0, 0.0)],
            Some(&[0]),
            &dom_samples,
            &soft,
            Some(&vg),
            |t, s| {
                let at_twin: Vec<_> = s.iter().filter(|x| x.loc == twin).collect();
                assert_eq!(at_twin.len(), 1);
                assert_eq!(at_twin[0].domain, Some(0));
                krige(Kind::Ordinary, t, s, &vg)
            },
        );
        prop_assert!(res[0].as_ref().is_some_and(|e| e.value.is_finite()));
        let scan_d = neighbors_in(&(utm_e + 6.0, utm_n + 5.0, 0.0), Some(0), &dom_samples, &soft, Some(&vg)).unwrap();
        let tree_d = SearchTree::new(&dom_samples, &soft, Some(&vg)).neighbors_in(&(utm_e + 6.0, utm_n + 5.0, 0.0), Some(0)).unwrap();
        prop_assert_eq!(scan_d, tree_d);
    }

    // Commits ab1dea8e & 9b48e838: ordinary cokriging without secondary samples equals ordinary
    // kriging; indicator kriging always returns a probability clipped to [0, 1].
    #[test]
    fn prop_cokriging_primary_only_and_indicator_clip(
        seed in 0u64..40,
        threshold in 2.0..9.0f64,
    ) {
        let samples = make_samples(8, seed);
        let vg = Variogram::single(Model::Spherical, 1.0, 40.0);
        let target = (30.0, 30.0, 10.0);

        // Ordinary cokriging with only var 0 equals OK
        let model = Coregionalization::new(
            vec![vec![0.0, 0.0], vec![0.0, 0.0]],
            vec![CoregStructure {
                model: Model::Spherical,
                range: 40.0,
                sills: vec![vec![1.0, 0.5], vec![0.5, 1.0]],
            }],
        )
        .unwrap();
        let co: Vec<CoSample> = samples.iter().map(|s| CoSample::new(s.loc, 0, s.value)).collect();
        let ck = cokrige(&target, 0, &co, &model, &CoKind::Ordinary).unwrap();
        let ok = krige(Kind::Ordinary, &target, &samples, &vg).unwrap();
        prop_assert!((ck.value - ok.value).abs() < 1e-9);
        prop_assert!((ck.variance - ok.variance).abs() < 1e-9);
        prop_assert!(cokrige(&target, 1, &co, &model, &CoKind::Ordinary).is_err());

        // Indicator kriging (including screening geometries with negative weights) stays in [0, 1]
        let screened = [
            Sample::new((0.0, 0.0, 0.0), threshold + 5.0),
            Sample::new((5.0, 0.0, 0.0), threshold - 5.0),
            Sample::new((10.0, 0.0, 0.0), threshold + 5.0),
            Sample::new((20.0, 0.0, 0.0), threshold - 5.0),
        ];
        let gauss = Variogram::single(Model::Gaussian, 1.0, 25.0);
        let ik = krige(Kind::Indicator { threshold }, &(6.0, 0.0, 0.0), &screened, &gauss).unwrap();
        prop_assert!((0.0..=1.0).contains(&ik.value), "IK escaped [0, 1]: {}", ik.value);
    }

    // Commits 55d7e1da & ea395126: MG kriging uses upper score of tied cutoffs, handles cutoffs
    // outside tails, quantile(0) at hard datum returns back(m), and high-grade threshold is in data units.
    #[test]
    fn prop_multigaussian_tied_cutoffs_tails_and_high_grade_data_units(
        n_ties in 2usize..6,
        hi_grade in 50.0..200.0f64,
    ) {
        let mut vals = vec![0.0; n_ties];
        vals.extend([1.0, 2.0, 5.0, 10.0]);
        let ns = normal_score(&vals, None).unwrap();
        let t = &ns.table;
        let c = conditional(t, &[(0.0, 1.0)], &[-5.0, 0.0, 10.0, 50.0], &[0.0, 1.0]);
        prop_assert_eq!(c.probability_above[0], 1.0);
        // Tied cutoff 0.0 uses upper score t.scores[n_ties - 1]
        let expected_p0 = phi(-t.scores[n_ties - 1]);
        prop_assert!((c.probability_above[1] - expected_p0).abs() < 1e-12);
        prop_assert_eq!(c.probability_above[2], 0.0);
        prop_assert!(c.mean_above[2].is_nan());
        prop_assert_eq!(c.probability_above[3], 0.0);

        // Hard datum (sd = 0): quantile(0) and quantile(1) both equal back(m)
        let m = t.scores[n_ties];
        let hard = conditional(t, &[(m, 0.0)], &[], &[0.0, 1.0]);
        prop_assert!((hard.quantile_values[0] - t.back(m)).abs() < 1e-12);
        prop_assert!((hard.quantile_values[1] - t.back(m)).abs() < 1e-12);

        // High-grade threshold in data units restricts unscreened outlier at far target
        let mut samples = vec![
            Sample::new((0.0, 0.0, 0.0), 1.0),
            Sample::new((10.0, 0.0, 0.0), 2.0),
            Sample::new((0.0, 10.0, 0.0), 1.5),
            Sample::new((10.0, 10.0, 0.0), 2.5),
            Sample::new((15.0, 5.0, 0.0), hi_grade),
        ];
        let vg = Variogram::single(Model::Spherical, 1.0, 50.0);
        let mg = Multigaussian { variogram: vg, tails: None };
        let plain = Search { min_samples: 1, max_samples: 10, radius: 100.0, ..Default::default() };
        let capped = Search {
            high_grade: Some(HighGrade {
                threshold: 10.0,
                radius: 3.0,
                anisotropy: None,
                mode: HighGradeMode::Drop,
            }),
            ..plain.clone()
        };
        let far = [(25.0, 5.0, 0.0)];
        let e_plain = mg.predict(&samples, None, &far, None, &[plain], &[], &[0.5]).unwrap();
        let e_capped = mg.predict(&samples, None, &far, None, &[capped], &[], &[0.5]).unwrap();
        // Dropping the high-grade sample strictly lowers the kriged median q50 = back(m).
        prop_assert!(
            e_capped.quantile_values[0][0] < e_plain.quantile_values[0][0],
            "data-unit high-grade drop did not reduce far median: {} vs {}",
            e_capped.quantile_values[0][0],
            e_plain.quantile_values[0][0]
        );
        // Also ensure krige_universal with empty drift rejects power variogram (08cd1954).
        samples.truncate(4);
        let power = Variogram::single(Model::Power { exponent: 1.0 }, 1.0, 1.0);
        let empty_drift = DriftSpec { data: vec![vec![]; 4], target: vec![] };
        prop_assert!(krige_universal(&far[0], &samples, &empty_drift, &power, None).is_err());
    }
}
