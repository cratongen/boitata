use std::collections::HashMap;

use drillholes::{
    Collar, CompositeParams, DesurveyMethod, PlanGrid, RunRules, SurveyStation,
    composite_intervals, desurvey_wellbore, merge_intervals, mesh_intervals, ore_runs,
    planned_holes, position_at,
};
use proptest::prelude::*;

fn collar(e: f64, n: f64, z: f64) -> Collar {
    Collar {
        hole_id: "H1".into(),
        east: e,
        north: n,
        collar_elev: z,
    }
}

fn station(depth: f64, azimuth: f64, inclination: f64) -> SurveyStation {
    SurveyStation {
        hole_id: "H1".into(),
        depth,
        azimuth,
        inclination,
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(40))]

    // Commit 771dc4dd: minimum-curvature desurvey follows exact straight-line and
    // circular-arc geometry (never tan(inc), collar uses first station's inclination).
    #[test]
    fn prop_minimum_curvature_matches_exact_straight_and_arc_geometry(
        az in 0.0..360.0f64,
        inc1 in 0.0..75.0f64,
        delta_inc in 5.0..60.0f64,
        len in 10.0..200.0f64,
        e0 in -100.0..100.0f64,
        n0 in -100.0..100.0f64,
        z0 in -100.0..100.0f64,
    ) {
        let inc2 = (inc1 + delta_inc).min(89.0);
        let d_inc = inc2 - inc1;
        prop_assume!(d_inc >= 5.0);

        // Straight inclined hole with first station at depth > 0 (tests collar segment).
        let c = collar(e0, n0, z0);
        let straight = desurvey_wellbore(
            &c,
            &[station(len, az, inc1)],
            DesurveyMethod::MinimumCurvature,
        )
        .unwrap();
        let end = straight.last().unwrap();
        let (a, i) = (az.to_radians(), inc1.to_radians());
        prop_assert!((end.east - (e0 + len * i.sin() * a.sin())).abs() < 1e-9);
        prop_assert!((end.north - (n0 + len * i.sin() * a.cos())).abs() < 1e-9);
        prop_assert!((end.elev - (z0 - len * i.cos())).abs() < 1e-9);

        // Circular arc in vertical plane of azimuth `az` from inc1 to inc2 over `len`.
        let curved = desurvey_wellbore(
            &c,
            &[station(0.0, az, inc1), station(len, az, inc2)],
            DesurveyMethod::MinimumCurvature,
        )
        .unwrap();
        let end = curved.last().unwrap();
        let beta = d_inc.to_radians();
        let r = len / beta;
        let horiz = r * (inc1.to_radians().cos() - inc2.to_radians().cos());
        let vert = -r * (inc2.to_radians().sin() - inc1.to_radians().sin());
        prop_assert!((end.east - (e0 + horiz * a.sin())).abs() < 1e-6);
        prop_assert!((end.north - (n0 + horiz * a.cos())).abs() < 1e-6);
        prop_assert!((end.elev - (z0 + vert)).abs() < 1e-6);
    }

    // Commit 997e8813: interior depths along a minimum-curvature bend follow the
    // circular arc rather than the straight chord between stations.
    #[test]
    fn prop_minimum_curvature_interpolates_on_circular_arc(
        az in 0.0..360.0f64,
        bend_deg in 20.0..90.0f64,
        len in 20.0..200.0f64,
        frac in 0.1..0.9f64,
    ) {
        let c = collar(0.0, 0.0, 0.0);
        let path = desurvey_wellbore(
            &c,
            &[station(0.0, az, 0.0), station(len, az, bend_deg)],
            DesurveyMethod::MinimumCurvature,
        )
        .unwrap();
        let (x, y, z) = position_at(&path, frac * len);
        let beta = bend_deg.to_radians();
        let r = len / beta;
        let theta = frac * beta;
        let a = az.to_radians();
        let ex = r * (1.0 - theta.cos()) * a.sin();
        let ey = r * (1.0 - theta.cos()) * a.cos();
        let ez = -r * theta.sin();
        let err = ((x - ex).powi(2) + (y - ey).powi(2) + (z - ez).powi(2)).sqrt();
        // Arc discretization is <= 1 deg so sagitta error is tiny (< 1e-4 * R).
        prop_assert!(err < 1e-3 * r, "arc err={err}, R={r}");
    }

    // Commit 311021e3: a hole surveyed only at depth 0 extends down its survey direction.
    #[test]
    fn prop_collar_only_survey_extends_along_direction(
        az in 0.0..360.0f64,
        inc in 0.0..85.0f64,
        depth in 1.0..300.0f64,
    ) {
        let c = collar(10.0, 20.0, 100.0);
        let path = desurvey_wellbore(&c, &[station(0.0, az, inc)], DesurveyMethod::MinimumCurvature).unwrap();
        let (x, y, z) = position_at(&path, depth);
        let (a, i) = (az.to_radians(), inc.to_radians());
        prop_assert!((x - (10.0 + depth * i.sin() * a.sin())).abs() < 1e-9);
        prop_assert!((y - (20.0 + depth * i.sin() * a.cos())).abs() < 1e-9);
        prop_assert!((z - (100.0 - depth * i.cos())).abs() < 1e-9);
    }

    // Commit c1e5ef10 (DH-1 & DH-2): non-finite collars/stations, negative depths, and
    // conflicting duplicate depths are rejected without panicking; identical duplicates merge.
    #[test]
    fn prop_desurvey_validates_nonfinite_negative_and_duplicate_depths(
        depth in 0.0..200.0f64,
        neg_depth in -100.0..-1e-6f64,
        az in 0.0..360.0f64,
        inc1 in 0.0..40.0f64,
        inc2 in 50.0..85.0f64,
        bad_field in 0usize..3,
    ) {
        let c = collar(0.0, 0.0, 0.0);
        // Non-finite collar
        let mut bad_c = c.clone();
        match bad_field {
            0 => bad_c.east = f64::NAN,
            1 => bad_c.north = f64::INFINITY,
            _ => bad_c.collar_elev = f64::NEG_INFINITY,
        }
        prop_assert!(desurvey_wellbore(&bad_c, &[station(0.0, az, inc1)], DesurveyMethod::MinimumCurvature).is_err());

        // Non-finite station field
        let mut bad_s = station(depth, az, inc1);
        match bad_field {
            0 => bad_s.depth = f64::NAN,
            1 => bad_s.azimuth = f64::NAN,
            _ => bad_s.inclination = f64::INFINITY,
        }
        prop_assert!(desurvey_wellbore(&c, &[station(0.0, az, inc1), bad_s], DesurveyMethod::MinimumCurvature).is_err());

        // Negative depth
        prop_assert!(desurvey_wellbore(&c, &[station(neg_depth, az, inc1)], DesurveyMethod::MinimumCurvature).is_err());

        // Duplicate depth with identical direction merges cleanly
        let merged = desurvey_wellbore(
            &c,
            &[station(depth, az, inc1), station(depth, az, inc1)],
            DesurveyMethod::MinimumCurvature,
        );
        prop_assert!(merged.is_ok());

        // Duplicate depth with conflicting direction is rejected regardless of order
        let conflict1 = desurvey_wellbore(
            &c,
            &[station(depth, az, inc1), station(depth, az, inc2)],
            DesurveyMethod::MinimumCurvature,
        );
        let conflict2 = desurvey_wellbore(
            &c,
            &[station(depth, az, inc2), station(depth, az, inc1)],
            DesurveyMethod::MinimumCurvature,
        );
        prop_assert!(conflict1.is_err() && conflict2.is_err());
    }

    // Commits 4bf337af & c1e5ef10 (DH-5): mesh_intervals rejects bad steps and terminates
    // even at tolerance == 0.0, accurately bracketing crossings.
    #[test]
    fn prop_mesh_intervals_terminates_at_zero_tolerance_and_validates_step(
        len in 10.0..100.0f64,
        z_cut in 2.0..8.0f64,
        step in 0.5..3.0f64,
    ) {
        let c = collar(0.0, 0.0, 0.0);
        let path = desurvey_wellbore(&c, &[station(len, 0.0, 0.0)], DesurveyMethod::MinimumCurvature).unwrap();
        prop_assert!(mesh_intervals(&path, 0.0, 0.01, |_| true).is_err());
        prop_assert!(mesh_intervals(&path, -1.0, 0.01, |_| true).is_err());
        prop_assert!(mesh_intervals(&path, f64::NAN, 0.01, |_| true).is_err());
        prop_assert!(mesh_intervals(&path, 1e-12, 0.01, |_| true).is_err());

        let spans = mesh_intervals(&path, step, 0.0, |p| p[2] <= -z_cut).unwrap();
        prop_assert_eq!(spans.len(), 2);
        prop_assert!(!spans[0].2 && spans[1].2);
        prop_assert!((spans[0].1 - z_cut).abs() < 1e-9);
        prop_assert!((spans[1].0 - z_cut).abs() < 1e-9);
    }

    // Commits 9fce97ba & c1e5ef10 (DH-11): composite_intervals rejects overlaps and tiny
    // non-advancing lengths, and conserves total metal on valid non-overlapping intervals.
    #[test]
    fn prop_composite_rejects_overlaps_and_conserves_metal(
        lens in prop::collection::vec(0.5..5.0f64, 3..10),
        grades in prop::collection::vec(0.0..50.0f64, 3..10),
        comp_len in 1.0..6.0f64,
    ) {
        let n = lens.len().min(grades.len());
        let mut cursor = 0.0;
        let mut assays = Vec::with_capacity(n);
        let mut expected_metal = 0.0;
        for i in 0..n {
            let from = cursor;
            let to = from + lens[i];
            cursor = to;
            expected_metal += grades[i] * lens[i];
            let mut m = HashMap::new();
            m.insert("grade".to_string(), grades[i]);
            assays.push((from, to, "ore".to_string(), m));
        }
        let params = CompositeParams {
            composite_length: comp_len,
            ..Default::default()
        };
        let comps = composite_intervals("H1", &assays, &params).unwrap();
        let comp_metal: f64 = comps
            .iter()
            .map(|c| c.attributes["grade"] * c.sampled["grade"])
            .sum();
        prop_assert!((comp_metal - expected_metal).abs() <= 1e-9 * expected_metal.max(1.0));

        // Overlap rejection
        let mut bad = assays.clone();
        bad[1].0 = bad[0].0 + 0.5 * (bad[0].1 - bad[0].0);
        prop_assert!(composite_intervals("H1", &bad, &params).is_err());

        // Tiny length exceeding 1e7 composites rejected
        let tiny = CompositeParams {
            composite_length: 1e-12,
            ..Default::default()
        };
        prop_assert!(composite_intervals("H1", &assays, &tiny).is_err());
    }

    // Commit ab358263: merge_intervals rejects any overlapping pair in table a or b, and
    // conserves covered lengths on valid non-overlapping tables.
    #[test]
    fn prop_merge_intervals_rejects_overlaps_and_preserves_coverage(
        a_lens in prop::collection::vec(1.0..5.0f64, 2..6),
        b_lens in prop::collection::vec(1.0..5.0f64, 2..6),
    ) {
        let build = |lens: &[f64]| {
            let mut cur = 0.0;
            lens.iter()
                .map(|&l| {
                    let s = (cur, cur + l);
                    cur += l;
                    s
                })
                .collect::<Vec<_>>()
        };
        let a = build(&a_lens);
        let b = build(&b_lens);
        let merged = merge_intervals(&a, &b).unwrap();
        let len_a: f64 = merged.iter().filter(|m| m.2.is_some()).map(|m| m.1 - m.0).sum();
        let len_b: f64 = merged.iter().filter(|m| m.3.is_some()).map(|m| m.1 - m.0).sum();
        prop_assert!((len_a - a_lens.iter().sum::<f64>()).abs() < 1e-9);
        prop_assert!((len_b - b_lens.iter().sum::<f64>()).abs() < 1e-9);

        // Introduce an overlap in a
        let mut bad_a = a.clone();
        bad_a[1].0 = bad_a[0].0 + 0.25 * (bad_a[0].1 - bad_a[0].0);
        prop_assert!(merge_intervals(&bad_a, &b).is_err());
        prop_assert!(merge_intervals(&b, &bad_a).is_err());
    }

    // Commit 789b2e46 (DH-10): ore_runs with edge dilution across unsampled gaps always
    // alternates ore/waste flags and conserves total metal.
    #[test]
    fn prop_ore_runs_strictly_alternate_and_conserve_metal(
        gap in 0.5..4.0f64,
        edge in 0.2..2.0f64,
        min_len in 0.5..3.0f64,
        g_ore1 in 2.0..10.0f64,
        g_ore2 in 2.0..10.0f64,
        g_waste in 0.0..0.5f64,
    ) {
        let samples = [
            (0.0, 1.5, g_ore1, true),
            (1.5, 2.5, g_waste, false),
            (2.5 + gap, 3.5 + gap, g_waste, false),
            (3.5 + gap, 5.0 + gap, g_ore2, true),
        ];
        let rules = RunRules {
            cutoff: Some(1.0),
            max_dilution: 0.0,
            edge,
            min_length: min_len,
        };
        let runs = ore_runs(&samples, &rules).unwrap();
        prop_assert!(runs.windows(2).all(|w| w[0].ore != w[1].ore), "non-alternating: {runs:?}");
        prop_assert!(runs.windows(2).all(|w| w[0].to <= w[1].from + 1e-9));
        let metal_in: f64 = samples.iter().map(|&(f, t, g, _)| g * (t - f)).sum();
        let metal_out: f64 = runs.iter().map(|r| r.grade * r.length).sum();
        prop_assert!((metal_in - metal_out).abs() <= 1e-9 * metal_in.max(1.0));
    }

    // Commit 09ccff1d: inclined planned collars slide along their hole line onto a
    // tilted ground surface so the hole still intersects its planned node at `top`.
    #[test]
    fn prop_planned_inclined_collars_slide_onto_ground_preserving_target_node(
        az in 0.0..360.0f64,
        dip in 45.0..85.0f64,
        sx in -0.15..0.15f64,
        sy in -0.15..0.15f64,
        z_ground in 15.0..40.0f64,
    ) {
        let grid = PlanGrid {
            spacing: [20.0, 20.0],
            rotation: 0.0,
            azimuth: az,
            dip,
            offset: [0.0, 0.0],
        };
        let targets = vec![[0.0, 0.0, -25.0], [20.0, 0.0, -25.0], [0.0, 20.0, -25.0]];
        let plane = |x: f64, y: f64| z_ground + sx * x + sy * y;
        let flat = planned_holes(&targets, -10.0, -40.0, &grid, |_, _| None).unwrap();
        let sloped = planned_holes(&targets, -10.0, -40.0, &grid, |x, y| Some(plane(x, y))).unwrap();
        prop_assert_eq!(sloped.len(), flat.len());
        let sin_d = dip.to_radians().sin();
        for ((_, path), (_, ref_path)) in sloped.iter().zip(&flat) {
            let (collar_pt, end_pt) = (&path[0], &path[1]);
            prop_assert!((collar_pt.elev - plane(collar_pt.east, collar_pt.north)).abs() < 1e-5);
            let frac = (collar_pt.elev - (-10.0)) / sin_d / end_pt.measured_depth;
            let e_at_top = collar_pt.east + frac * (end_pt.east - collar_pt.east);
            let n_at_top = collar_pt.north + frac * (end_pt.north - collar_pt.north);
            prop_assert!((e_at_top - ref_path[0].east).abs() < 1e-5);
            prop_assert!((n_at_top - ref_path[0].north).abs() < 1e-5);
            prop_assert!((end_pt.elev - (-40.0)).abs() < 1e-8);
        }
    }
}
