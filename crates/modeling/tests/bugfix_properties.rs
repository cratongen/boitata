use std::collections::HashMap;

use modeling::{
    ConstraintSet, HermiteKriging, HermiteSpec, Kernel, Model, Rbf, RbfSpec, ScalarGrid, TriMesh,
    ValueConstraint, ValueKind, marching_tetrahedra,
};
use proptest::prelude::*;
use variogram::Variogram;

fn unmatched_edges(mesh: &TriMesh) -> usize {
    let mut counts: HashMap<(u32, u32), usize> = HashMap::new();
    for tri in mesh.triangles.chunks_exact(3) {
        let [a, b, c] = [tri[0], tri[1], tri[2]];
        for (u, v) in [(a, b), (b, c), (c, a)] {
            *counts.entry((u.min(v), u.max(v))).or_insert(0) += 1;
        }
    }
    counts.values().filter(|&&n| n != 2).count()
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(24))]

    // Commit 3dd22305: Biharmonic RBF uses phi(r) = -r (conditionally positive definite),
    // so any smoothing > 0 shrinks spikes toward the mean rather than amplifying or blowing up.
    #[test]
    fn prop_biharmonic_rbf_ridge_shrinks_spikes_and_never_amplifies(
        spike in 0.5..20.0f64,
        base in -10.0..10.0f64,
        spacing in 0.5..10.0f64,
        lam1 in 0.05..0.5f64,
        lam2 in 0.6..5.0f64,
    ) {
        let pts = [
            [-spacing, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [spacing, 0.0, 0.0],
            [0.0, spacing, 0.0],
            [0.0, -spacing, 0.0],
        ];
        let vals = [base, base + spike, base, base, base];
        let mean = vals.iter().sum::<f64>() / vals.len() as f64;
        let fit_at = |s: f64| {
            Rbf::fit(
                &pts,
                &vals,
                &RbfSpec {
                    kernel: Kernel::Biharmonic,
                    drift_degree: 0,
                    smoothing: s,
                    ..Default::default()
                },
            )
            .unwrap()
            .value(&[0.0, 0.0, 0.0])
        };
        let v0 = fit_at(0.0);
        let v1 = fit_at(lam1);
        let v2 = fit_at(lam2);
        prop_assert!((v0 - (base + spike)).abs() < 1e-6);
        prop_assert!(v1.is_finite() && v2.is_finite());
        // Increasing ridge strictly shrinks the spike toward the mean.
        prop_assert!(v0 > v1 && v1 > v2 && v2 > mean - 1e-6, "v0={v0}, v1={v1}, v2={v2}, mean={mean}");
    }

    // Commit b1bfbf43: Rbf and HermiteKriging drop undetermined drift directions on
    // collinear points (e.g. a single drillhole), interpolating exactly with bounded predictions.
    #[test]
    fn prop_collinear_drift_is_rank_safe_and_bounded(
        dx in -1.0..1.0f64,
        dy in -1.0..1.0f64,
        dz in 0.3..1.0f64,
        slope in -2.0..2.0f64,
        intercept in -5.0..5.0f64,
    ) {
        let norm = (dx * dx + dy * dy + dz * dz).sqrt();
        let dir = [dx / norm, dy / norm, dz / norm];
        let ts = [0.0, 2.0, 5.0, 9.0, 14.0];
        let pts: Vec<[f64; 3]> = ts.iter().map(|&t| [t * dir[0], t * dir[1], t * dir[2]]).collect();
        let vals: Vec<f64> = ts.iter().map(|&t| intercept + slope * t).collect();

        let rbf = Rbf::fit(
            &pts,
            &vals,
            &RbfSpec {
                kernel: Kernel::Biharmonic,
                drift_degree: 1,
                smoothing: 0.0,
                ..Default::default()
            },
        )
        .unwrap();
        for (&p, &v) in pts.iter().zip(&vals) {
            let pred = rbf.value(&p);
            prop_assert!((pred - v).abs() < 1e-5, "pred={pred}, v={v}");
        }
        // Off-line query must stay well-behaved (not exploding to 1e12).
        let off = [pts[2][0] + 1.0, pts[2][1] - 1.0, pts[2][2]];
        let off_pred = rbf.value(&off);
        let span = vals.iter().copied().fold(0.0f64, |a, b| a.max(b.abs())) + 10.0;
        prop_assert!(off_pred.is_finite() && off_pred.abs() < 100.0 * span, "off_pred={off_pred}");

        // HermiteKriging with linear drift on collinear points also solves cleanly.
        let mut set = ConstraintSet::default();
        for (&p, &v) in pts.iter().zip(&vals) {
            set.values.push(ValueConstraint {
                at: p,
                value: v,
                kind: ValueKind::Sample,
            });
        }
        let vg = Variogram::single(Model::Cubic, 1.0, 30.0);
        let hk = HermiteKriging::new(&set, &vg, &HermiteSpec { drift_degree: 1, ..Default::default() }).unwrap();
        for (&p, &v) in pts.iter().zip(&vals) {
            prop_assert!((hk.value(&p) - v).abs() < 1e-4);
        }
        let hk_off = hk.value(&off);
        prop_assert!(hk_off.is_finite() && hk_off.abs() < 100.0 * span, "hk_off={hk_off}");
    }

    // Commit ffedd28e: ScalarGrid::blocks honors active masks: closed=true produces a
    // watertight clipped solid, all-true mask equals None, and no NaN vertices appear.
    #[test]
    fn prop_masked_isosurface_is_watertight_when_closed_and_matches_unmasked(
        cut_k in 4usize..8,
        radius in 2.5..4.2f64,
    ) {
        let n = 10usize;
        let center = 0.5 * n as f64;
        let cells: Vec<f64> = (0..n * n * n)
            .map(|c| {
                let p = [c % n, c / n % n, c / (n * n)].map(|i| i as f64 + 0.5 - center);
                radius - (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt()
            })
            .collect();
        let all = vec![true; n * n * n];
        let g_none = ScalarGrid::blocks([1.0; 3], [n; 3], &cells, None, 0.0, true).unwrap();
        let g_all = ScalarGrid::blocks([1.0; 3], [n; 3], &cells, Some(&all), 0.0, true).unwrap();
        let m_none = marching_tetrahedra(&g_none, 0.0);
        let m_all = marching_tetrahedra(&g_all, 0.0);
        prop_assert_eq!(m_none.triangles.len(), m_all.triangles.len());
        prop_assert_eq!(m_none.vertices.len(), m_all.vertices.len());

        let active: Vec<bool> = (0..n * n * n).map(|c| c / (n * n) < cut_k).collect();
        let g_closed = ScalarGrid::blocks([1.0; 3], [n; 3], &cells, Some(&active), 0.0, true).unwrap();
        let m_closed = marching_tetrahedra(&g_closed, 0.0);
        prop_assert_eq!(unmatched_edges(&m_closed), 0);
        prop_assert!(m_closed.vertices.iter().flatten().all(|v| v.is_finite()));
        prop_assert!(m_closed.vertices.iter().all(|v| v[2] <= cut_k as f64 + 0.5 + 1e-9));

        let g_open = ScalarGrid::blocks([1.0; 3], [n; 3], &cells, Some(&active), 0.0, false).unwrap();
        let m_open = marching_tetrahedra(&g_open, 0.0);
        prop_assert!(m_open.vertices.iter().flatten().all(|v| v.is_finite()));
    }
}
