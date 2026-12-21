use blocks::{
    DomainMethod, MAX_BLOCK_SAMPLES, Orientation, Reference, ShellBlock, ShellFilter, ShellLimits,
    SolidTester, Unfold, UnfoldMode, assign_domain, block_samples, extract_shell,
    vertical_distance,
};
use boitata_core::Mesh;
use proptest::prelude::*;

fn surface_mesh(nx: usize, ny: usize, span: f64, z_fn: impl Fn(f64, f64) -> f64) -> Mesh {
    let mut vertices = Vec::with_capacity((nx + 1) * (ny + 1));
    for j in 0..=ny {
        for i in 0..=nx {
            let x = span * i as f64 / nx as f64;
            let y = span * j as f64 / ny as f64;
            vertices.push([x, y, z_fn(x, y)]);
        }
    }
    let mut triangles = Vec::with_capacity(2 * nx * ny);
    let stride = (nx + 1) as u32;
    for j in 0..ny as u32 {
        for i in 0..nx as u32 {
            let a = j * stride + i;
            let b = a + 1;
            let c = a + stride;
            let d = c + 1;
            triangles.push([a, b, d]);
            triangles.push([a, d, c]);
        }
    }
    Mesh::new(vertices, triangles).unwrap()
}

fn box_mesh(lo: [f64; 3], hi: [f64; 3]) -> Mesh {
    let [x0, y0, z0] = lo;
    let [x1, y1, z1] = hi;
    let vertices = vec![
        [x0, y0, z0],
        [x1, y0, z0],
        [x1, y1, z0],
        [x0, y1, z0],
        [x0, y0, z1],
        [x1, y0, z1],
        [x1, y1, z1],
        [x0, y1, z1],
    ];
    let triangles = vec![
        [0, 2, 1],
        [0, 3, 2],
        [4, 5, 6],
        [4, 6, 7],
        [0, 1, 5],
        [0, 5, 4],
        [2, 3, 7],
        [2, 7, 6],
        [0, 4, 7],
        [0, 7, 3],
        [1, 2, 6],
        [1, 6, 5],
    ];
    Mesh::new(vertices, triangles).unwrap()
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(24))]

    // Commit 8600c681: Unfold::inverse uses Newton on the full arc-length Jacobian so
    // non-separable folds (z = a*x + b*y + c*x*y) round-trip without diverging to NaN.
    #[test]
    fn prop_unfold_round_trips_non_separable_folds(
        a in -0.2..0.2f64,
        b in -0.2..0.2f64,
        c in -0.008..0.008f64,
        thick in 5.0..20.0f64,
        px in 10.0..90.0f64,
        py in 10.0..90.0f64,
        frac in 0.1..0.9f64,
    ) {
        let z_fw = |x: f64, y: f64| a * x + b * y + c * x * y;
        let fw = surface_mesh(12, 12, 100.0, z_fw);
        let hw = surface_mesh(12, 12, 100.0, |x, y| z_fw(x, y) + thick);
        let unfold = Unfold::new(&fw, &hw, UnfoldMode::Proportional, Some(Reference::Footwall), true).unwrap();
        let pt = [px, py, z_fw(px, py) + frac * thick];
        let uv = unfold.transform(&[pt]);
        prop_assert!(uv[0].iter().all(|v| v.is_finite()), "forward gave non-finite {:?}", uv[0]);
        let back = unfold.inverse(&uv);
        prop_assert!(back[0].iter().all(|v| v.is_finite()), "inverse diverged: {:?}", back[0]);
        for axis in 0..3 {
            prop_assert!(
                (back[0][axis] - pt[axis]).abs() < 1e-3,
                "axis {axis}: got {}, want {}",
                back[0][axis],
                pt[axis]
            );
        }
    }

    // Commit 1c4bbe12 (BL-8): extract_shell infers the largest common lattice cell across
    // coprime sub-block splits (e.g. p/(p+q) and q/(p+q)) without dropping any block.
    #[test]
    fn prop_extract_shell_handles_coprime_subblock_splits(
        p in 2usize..5,
        q in 3usize..6,
        unit in 1.0..10.0f64,
    ) {
        prop_assume!(p != q);
        let parent = (p + q) as f64 * unit;
        let s1 = p as f64 * unit;
        let s2 = q as f64 * unit;
        let blocks = [
            ShellBlock {
                centroid: [0.5 * parent, 0.5 * parent, 0.5 * parent],
                size: [parent, parent, parent],
            },
            ShellBlock {
                centroid: [parent + 0.5 * s1, 0.5 * parent, 0.5 * parent],
                size: [s1, parent, parent],
            },
            ShellBlock {
                centroid: [parent + s1 + 0.5 * s2, 0.5 * parent, 0.5 * parent],
                size: [s2, parent, parent],
            },
        ];
        let shell = extract_shell(
            || blocks.iter().copied(),
            None,
            &ShellFilter::default(),
            &ShellLimits::default(),
            &Orientation::default(),
        )
        .unwrap();
        prop_assert_eq!(shell.blocks_kept, 3);
        prop_assert!(!shell.triangles.is_empty());
    }

    // Commit 1c4bbe12 (BL-1 & BL-3): block_samples rejects zero, overflowing or >MAX_BLOCK_SAMPLES
    // discretizations, and SolidTester::evaluate_block stays in [0, 1] and handles signed sizes safely.
    #[test]
    fn prop_block_samples_and_solid_proportion_bounds(
        d0 in 200usize..500,
        d1 in 200usize..500,
        d2 in 200usize..500,
        cx in -5.0..15.0f64,
        cy in -5.0..15.0f64,
        cz in -5.0..15.0f64,
        sx in 1.0..8.0f64,
        sy in 1.0..8.0f64,
        sz in 1.0..8.0f64,
    ) {
        // Product >= 8_000_000; test zero-as-one, overflow, and MAX_BLOCK_SAMPLES rejection.
        prop_assert_eq!(block_samples([0, 2, 2]).unwrap(), 4);
        prop_assert!(block_samples([usize::MAX, 2, 1]).is_err());
        if d0.saturating_mul(d1).saturating_mul(d2) > MAX_BLOCK_SAMPLES {
            prop_assert!(block_samples([d0, d1, d2]).is_err());
        } else {
            prop_assert_eq!(block_samples([d0, d1, d2]).unwrap(), d0 * d1 * d2);
        }

        let solid = SolidTester::new(&box_mesh([0.0; 3], [10.0; 3])).unwrap();
        let pos = solid.evaluate_block([cx, cy, cz], [sx, sy, sz], [3, 3, 3]);
        let neg = solid.evaluate_block([cx, cy, cz], [-sx, -sy, -sz], [3, 3, 3]);
        prop_assert!((0.0..=1.0).contains(&pos.proportion));
        prop_assert!((pos.proportion - neg.proportion).abs() < 1e-12);
    }

    // Commit e34df91a: assign_domain (Nearest and MajorityVote) is permutation-invariant
    // even under exact ties, and vertical_distance returns NaN whenever any coordinate is NaN.
    #[test]
    fn prop_assign_domain_permutation_invariant_and_vertical_distance_nan_safe(
        offset in -20.0..20.0f64,
        perm_seed in 0usize..24,
        tx in 1.0..9.0f64,
        ty in 1.0..9.0f64,
        tz in -50.0..50.0f64,
        nan_axis in 0usize..3,
    ) {
        // 4 samples at equal distance from (offset, 0, 0) with a 2-vs-2 majority tie.
        let mut samples = vec![
            ((offset - 1.0, 0.0, 0.0), "B".to_string()),
            ((offset + 1.0, 0.0, 0.0), "A".to_string()),
            ((offset, -1.0, 0.0), "B".to_string()),
            ((offset, 1.0, 0.0), "A".to_string()),
        ];
        let mut permuted = samples.clone();
        // Deterministic Fisher-Yates from perm_seed
        let mut s = perm_seed;
        for i in (1..permuted.len()).rev() {
            let j = s % (i + 1);
            s /= i + 1;
            permuted.swap(i, j);
        }
        samples.reverse();

        for method in [DomainMethod::Nearest, DomainMethod::MajorityVote] {
            let r1 = assign_domain(&[(offset, 0.0, 0.0)], &samples, method, 4, None).unwrap();
            let r2 = assign_domain(&[(offset, 0.0, 0.0)], &permuted, method, 4, None).unwrap();
            prop_assert_eq!(&r1[0].domain, &r2[0].domain);
            prop_assert_eq!(r1[0].confidence, r2[0].confidence);
        }

        // NaN-safe vertical_distance
        let surf = surface_mesh(2, 2, 10.0, |x, y| 2.0 + 0.5 * x - 0.25 * y);
        let mut nan_pt = [tx, ty, tz];
        nan_pt[nan_axis] = f64::NAN;
        let out = vertical_distance(&surf, &[(tx, ty, tz), (nan_pt[0], nan_pt[1], nan_pt[2])]).unwrap();
        let expected = tz - (2.0 + 0.5 * tx - 0.25 * ty);
        prop_assert!((out[0] - expected).abs() < 1e-9);
        prop_assert!(out[1].is_nan());
    }
}
