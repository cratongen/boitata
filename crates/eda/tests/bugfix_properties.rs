use eda::{Along, capping, contact, grade_tonnage, required_spacing, spatial_entropy, swath};
use proptest::prelude::*;

proptest! {
    #![proptest_config(ProptestConfig::with_cases(48))]

    // Commit b5bf7b88: spatial_entropy normalizes by ln(distinct label count), so it is
    // invariant to arbitrary label-code relabelings and always lies in [0, 1].
    #[test]
    fn prop_spatial_entropy_invariant_to_label_codes_and_in_unit_interval(
        n in 6usize..20,
        code_a in 0u32..500,
        code_b in 501u32..1500,
        code_c in 1501u32..3000,
        neighbors in 2usize..6,
    ) {
        let coords: Vec<[f64; 3]> = (0..n).map(|i| [i as f64 * 1.5, (i % 3) as f64, 0.0]).collect();
        let compact: Vec<Option<u32>> = (0..n).map(|i| Some((i % 3) as u32)).collect();
        let sparse: Vec<Option<u32>> = (0..n)
            .map(|i| Some([code_a, code_b, code_c][i % 3]))
            .collect();
        let h_compact = spatial_entropy(&coords, &compact, neighbors).unwrap();
        let h_sparse = spatial_entropy(&coords, &sparse, neighbors).unwrap();
        prop_assert!((0.0..=1.0 + 1e-12).contains(&h_compact), "h={h_compact}");
        prop_assert!((h_compact - h_sparse).abs() < 1e-12, "compact={h_compact} vs sparse={h_sparse}");

        // Two-point mixed pair with arbitrary distinct codes must have normalized entropy == 1.
        let h_pair = spatial_entropy(&[[0.0; 3], [1.0, 0.0, 0.0]], &[Some(code_a), Some(code_b)], 1).unwrap();
        prop_assert!((h_pair - 1.0).abs() < 1e-12, "h_pair={h_pair}");
    }

    // Commit fef3ab60: swath means are weighted by weight * density so mean * tonnage == metal
    // in every slice and an encompassing slice matches grade_tonnage at -inf.
    #[test]
    fn prop_swath_mean_times_tonnage_equals_metal(
        vals in prop::collection::vec(0.1..50.0f64, 4..20),
        wts in prop::collection::vec(0.2..10.0f64, 4..20),
        dens in prop::collection::vec(1.5..5.0f64, 4..20),
        width in 2.0..15.0f64,
    ) {
        let n = vals.len().min(wts.len()).min(dens.len());
        let coords: Vec<[f64; 3]> = (0..n).map(|i| [i as f64 * 1.3, 0.0, 0.0]).collect();
        let s = swath(&coords, &vals[..n], Some(&wts[..n]), Some(&dens[..n]), width, Along::Axis(0)).unwrap();
        for k in 0..s.mean.len() {
            let prod = s.mean[k] * s.tonnage[k];
            prop_assert!(
                (prod - s.metal[k]).abs() <= 1e-9 * s.metal[k].abs().max(1.0),
                "slice {k}: mean*tonnage={prod} vs metal={}",
                s.metal[k]
            );
        }
        // Single encompassing slice matches grade_tonnage(-inf).
        let big = swath(&coords, &vals[..n], Some(&wts[..n]), Some(&dens[..n]), 1000.0, Along::Axis(0)).unwrap();
        let gt = &grade_tonnage(&vals[..n], Some(&wts[..n]), Some(&dens[..n]), &[f64::NEG_INFINITY]).unwrap()[0];
        prop_assert_eq!(big.mean.len(), 1);
        prop_assert!((big.mean[0] - gt.mean_grade).abs() <= 1e-9 * gt.mean_grade.abs().max(1.0));
        prop_assert!((big.tonnage[0] - gt.tonnage).abs() <= 1e-9 * gt.tonnage);
        prop_assert!((big.metal[0] - gt.metal).abs() <= 1e-9 * gt.metal);
    }

    // Commit d7ffd451: capping rejects any cap array containing NaN and accepts +inf.
    #[test]
    fn prop_capping_rejects_nan_caps_and_allows_infinity(
        vals in prop::collection::vec(0.1..100.0f64, 3..15),
        finite_cap in 0.5..50.0f64,
        nan_pos in 0usize..3,
    ) {
        let mut caps = vec![finite_cap, finite_cap * 2.0, f64::INFINITY];
        prop_assert!(capping(&vals, None, Some(&caps)).is_ok());
        let rows = capping(&vals, None, Some(&[f64::INFINITY])).unwrap();
        prop_assert_eq!(rows[0].fraction, 0.0);
        prop_assert!(rows[0].metal_removed.abs() < 1e-12);

        caps[nan_pos] = f64::NAN;
        prop_assert!(capping(&vals, None, Some(&caps)).is_err());
    }

    // Commit 61ba3fe6: required_spacing returns NaN when curve starts above threshold,
    // (last, true) when never above, and linear interpolation in [s[j-1], s[j]] on crossing.
    #[test]
    fn prop_required_spacing_monotone_contract(
        s0 in 1.0..10.0f64,
        steps in prop::collection::vec(1.0..10.0f64, 3..10),
        u0 in 0.05..0.3f64,
        du in prop::collection::vec(0.02..0.15f64, 3..10),
        t_frac in -0.5..1.5f64,
    ) {
        let m = steps.len().min(du.len());
        let mut s = vec![s0];
        let mut u = vec![u0];
        for i in 0..m {
            s.push(s[i] + steps[i]);
            u.push(u[i] + du[i]);
        }
        let u_lo = u[0];
        let u_hi = *u.last().unwrap();
        let threshold = u_lo + t_frac * (u_hi - u_lo);
        let (r, beyond) = required_spacing(&s, &u, threshold);
        if threshold < u_lo {
            prop_assert!(r.is_nan() && !beyond, "expected (NaN, false), got ({r}, {beyond})");
        } else if threshold >= u_hi {
            prop_assert_eq!(r, *s.last().unwrap());
            prop_assert!(beyond);
        } else {
            prop_assert!(!beyond && r.is_finite());
            prop_assert!(r >= s[0] - 1e-12 && r <= *s.last().unwrap() + 1e-12);
            // Verify linear interpolation matches threshold at r.
            let j = u.iter().position(|&v| v > threshold).unwrap();
            let interp = u[j - 1] + (r - s[j - 1]) / (s[j] - s[j - 1]) * (u[j] - u[j - 1]);
            prop_assert!((interp - threshold).abs() < 1e-10);
        }
    }

    // Commit 15b59acc: contact bins never extend past [-max_distance, max_distance] and
    // count exactly the samples within max_distance of the opposite domain.
    #[test]
    fn prop_contact_bins_stop_at_max_distance(
        max_dist in 2.5..12.0f64,
        bin in 0.5..3.0f64,
        n_side in 6usize..16,
    ) {
        let total = 2 * n_side;
        let coords: Vec<[f64; 3]> = (0..total).map(|i| [0.0, 0.0, i as f64]).collect();
        let domains: Vec<u32> = (0..total).map(|i| u32::from(i >= n_side)).collect();
        let values = vec![1.0; total];
        let holes = vec![0u32; total];
        let c = contact(&coords, &values, &domains, &holes, 0, 1, max_dist, bin).unwrap();
        for &center in &c.centers {
            prop_assert!(
                center.abs() <= max_dist + 1e-12,
                "bin center {center} exceeded max_dist={max_dist}"
            );
        }
        // Nearest opposite-domain distances are 1, 2, ..., n_side on each side.
        let expected_per_side = (max_dist.floor() as usize).min(n_side);
        prop_assert_eq!(c.count.iter().sum::<usize>(), 2 * expected_per_side);
    }
}
