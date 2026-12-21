"""Property-based tests derived from historical Python-layer and binding bug fixes.

Uses a deterministic, seeded randomized property runner built on numpy.random.Generator
so tests run offline without extra dependencies and remain thread-count independent.
"""

from __future__ import annotations

import json
import math
import warnings

import boitata as bt
import matplotlib
import numpy as np
import pytest
from boitata import plot
from boitata.errors import InvalidInput

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def run_property(check, *, trials: int = 20, seed: int = 0) -> None:
    """Run `check(rng)` across `trials` deterministic seeded draws with clear failure context."""
    for trial in range(trials):
        rng = np.random.default_rng(seed * 10_003 + trial)
        try:
            check(rng)
        except Exception as exc:
            raise AssertionError(f"Property failed on trial {trial} (seed={seed * 10_003 + trial})") from exc


# ---------------------------------------------------------------------------
# Commit afe947d9: topography aligns residuals on duplicate (x, y) points
# ---------------------------------------------------------------------------
def test_prop_topography_duplicate_xy_residuals():
    def check(rng: np.random.Generator) -> None:
        # Build a 4x4 grid plus random duplicate (x, y) points (including -0.0 / +0.0)
        xs = np.repeat([0.0, 10.0, 20.0, 30.0], 4)
        ys = np.tile([0.0, 10.0, 20.0, 30.0], 4)
        slope_x = float(rng.uniform(-0.2, 0.2))
        slope_y = float(rng.uniform(-0.2, 0.2))
        z0 = float(rng.uniform(-50.0, 50.0))
        zs = z0 + slope_x * xs + slope_y * ys

        n_dups = int(rng.integers(1, 5))
        dup_idx = rng.integers(0, len(xs), size=n_dups)
        dup_x = np.where(xs[dup_idx] == 0.0, -0.0, xs[dup_idx])
        dup_y = np.where(ys[dup_idx] == 0.0, -0.0, ys[dup_idx])
        dup_z = zs[dup_idx] + rng.uniform(-0.01, 0.01, size=n_dups)

        pts = np.column_stack(
            [
                np.concatenate([xs, dup_x]),
                np.concatenate([ys, dup_y]),
                np.concatenate([zs, dup_z]),
            ]
        )
        vg = bt.Variogram(nugget=0.0, structures=[bt.Structure("spherical", 1.0, 40.0)])
        ok = bt.OrdinaryKriging(vg, bt.Search(min_samples=1, max_samples=8, radius=100.0))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            topo = bt.topography(pts, cell=5.0, estimator=ok, max_residual=5.0)
        assert len(topo.residuals) == len(pts)
        assert len(topo.mesh.coords) > 0
        assert np.all(np.isfinite(topo.mesh.coords))

    run_property(check, trials=12, seed=101)


@pytest.mark.xfail(
    strict=True,
    reason="DISCOVERY (spatial.py:138): topography(clip=None) fails when len(pts) <= 10 because data_spacing returns all-NaN",
)
def test_prop_topography_small_point_set_default_clip():
    """Documents real edge-case bug uncovered while property-testing afe947d9."""
    xs = np.repeat([0.0, 10.0, 20.0], 3)
    ys = np.tile([0.0, 10.0, 20.0], 3)
    zs = 10.0 + 0.1 * xs + 0.05 * ys
    pts = np.column_stack([xs, ys, zs])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        bt.topography(pts, cell=5.0)


# ---------------------------------------------------------------------------
# Commit e2066962: spacing_study keeps 2D levelling when stacking existing data
# ---------------------------------------------------------------------------
def test_prop_spacing_study_keeps_2d_levelling_with_existing_data():
    def check(rng: np.random.Generator) -> None:
        z_data = float(rng.uniform(-50.0, 50.0))
        z_origin = float(rng.uniform(-20.0, 20.0))
        dz = float(rng.uniform(2.0, 15.0))
        bm = bt.BlockModel(
            origin=(0.0, 0.0, z_origin),
            size=(10.0, 10.0, dz),
            count=(4, 4, 1),
        )
        # 2D existing data all on z == z_data
        coords = np.array(
            [
                [5.0, 5.0, z_data],
                [35.0, 5.0, z_data],
                [5.0, 35.0, z_data],
                [35.0, 35.0, z_data],
                [20.0, 20.0, z_data],
            ]
        )
        vals = rng.uniform(1.0, 5.0, size=len(coords))
        vg = bt.Variogram(nugget=0.0, structures=[bt.Structure("spherical", 1.0, 50.0)])
        search = bt.Search(min_samples=1, max_samples=8, radius=100.0)
        sgs = bt.SGS(vg, search).fit(coords, vals)
        tbl = bt.spacing_study(
            sgs,
            bm,
            spacings=[20.0],
            n=2,
            truths=1,
            existing=True,
            composite_length=5.0,
            seed=int(rng.integers(0, 1000)),
        )
        assert len(tbl) > 0
        assert np.all(np.isfinite(np.asarray(tbl["mee"])))

    run_property(check, trials=5, seed=102)


# ---------------------------------------------------------------------------
# Commit 60ccf1e6: IndicatorKriging CV/with_search, BlockKriging point CV,
# and weight_declustering CRS / unit checks & BlockModel rotation
# ---------------------------------------------------------------------------
def test_prop_estimation_wrapper_cv_with_search_and_declustering():
    def check(rng: np.random.Generator) -> None:
        n = 14
        coords = np.column_stack(
            [
                rng.uniform(0.0, 40.0, size=n),
                rng.uniform(0.0, 40.0, size=n),
                np.zeros(n),
            ]
        )
        vals = rng.uniform(0.5, 10.0, size=n)
        threshold = float(np.median(vals))
        vg = bt.Variogram(nugget=0.1, structures=[bt.Structure("spherical", 0.9, 30.0)])
        s1 = bt.Search(min_samples=1, max_samples=6, radius=60.0)
        s2 = bt.Search(min_samples=1, max_samples=4, radius=60.0)

        # IndicatorKriging cross_validate compares probabilities to 0/1 indicators
        ik = bt.IndicatorKriging(vg, s1, threshold=threshold).fit(coords, vals)
        cv = ik.cross_validate()
        actual = np.asarray(cv.actual)
        expected_ind = (vals <= threshold).astype(float)
        assert np.allclose(actual, expected_ind)
        assert np.all((np.asarray(cv.estimate) >= -1e-12) & (np.asarray(cv.estimate) <= 1.0 + 1e-12))

        # IndicatorKriging.with_search keeps threshold and produces valid probabilities
        ik2 = ik.with_search(s2).fit(coords, vals)
        pred2 = np.asarray(ik2.predict(coords[:3]))
        assert np.all((pred2 >= -1e-12) & (pred2 <= 1.0 + 1e-12))
        assert np.allclose(np.asarray(ik2.cross_validate().actual), expected_ind)

        # BlockKriging cross_validate runs at point support matching OrdinaryKriging
        ok_cv = bt.OrdinaryKriging(vg, s1).fit(coords, vals).cross_validate()
        bk_cv = (
            bt.BlockKriging(vg, s1, size=(10.0, 10.0, 1.0), discretization=(2, 2, 1))
            .fit(coords, vals)
            .cross_validate()
        )
        assert np.allclose(np.asarray(bk_cv.estimate), np.asarray(ok_cv.estimate), atol=1e-10)
        assert np.allclose(np.asarray(bk_cv.variance), np.asarray(ok_cv.variance), atol=1e-10)

        # weight_declustering enforces length_unit and CRS consistency
        ps_m = bt.PointSet(coords, {"g": vals}, length_unit="m", crs="EPSG:32722")
        bm_ft = bt.BlockModel(
            origin=(0.0, 0.0, 0.0),
            size=(10.0, 10.0, 1.0),
            count=(2, 2, 1),
            length_unit="ft",
            crs="EPSG:32722",
        )
        bm_crs = bt.BlockModel(
            origin=(0.0, 0.0, 0.0), size=(10.0, 10.0, 1.0), count=(2, 2, 1), length_unit="m", crs="EPSG:32723"
        )
        ok_est = bt.OrdinaryKriging(vg, s1)
        with pytest.raises(InvalidInput):
            bt.weight_declustering(ps_m, "g", bm_ft, estimator=ok_est)
        with pytest.raises(InvalidInput):
            bt.weight_declustering(ps_m, "g", bm_crs, estimator=ok_est)

    run_property(check, trials=12, seed=103)


# ---------------------------------------------------------------------------
# Commit 855278b4: __minetypes__ carries unregistered unit labels unchanged
# ---------------------------------------------------------------------------
def test_prop_minetypes_carries_opaque_unit_labels():
    class Foreign:
        def __init__(self, spec):
            self.spec = spec

        def __minetypes__(self):
            return self.spec

    def check(rng: np.random.Generator) -> None:
        tag = f"custom_{int(rng.integers(100, 9999))}%"
        coords = rng.uniform(0.0, 50.0, size=(4, 3))
        vals = rng.uniform(0.0, 10.0, size=4)
        spec = {
            "protocol": 1,
            "kind": "point_set",
            "crs": None,
            "length_unit": "m",
            "coords": coords,
            "columns": {"v": vals},
            "units": {"v": tag},
            "categories": {},
        }
        ps = bt.PointSet.from_minetypes(Foreign(spec))
        assert ps.__minetypes__()["units"]["v"] == tag
        with pytest.raises(InvalidInput):
            ps.convert_units("v", to="g/t")

    run_property(check, trials=15, seed=104)


# ---------------------------------------------------------------------------
# Commit 8a7a71a5: UnitArray cutoffs convert from the unit they carry
# ---------------------------------------------------------------------------
def test_prop_unitarray_cutoffs_convert_to_data_unit():
    def check(rng: np.random.Generator) -> None:
        # Grades in %; cutoffs given in ppm via UnitArray, text, and raw % must agree!
        grades_pct = rng.uniform(0.1, 3.0, size=25)
        cutoffs_pct = np.sort(rng.uniform(0.2, 2.5, size=3))
        cutoffs_ppm = cutoffs_pct * 1e4  # 1% == 10_000 ppm

        tbl = bt.Table({"cu": grades_pct}).with_units({"cu": "%"})
        gt_raw = bt.grade_tonnage("cu", cutoffs=cutoffs_pct, data=tbl)
        gt_ua = bt.grade_tonnage("cu", cutoffs=bt.UnitArray(cutoffs_ppm, "ppm"), data=tbl)
        gt_txt = bt.grade_tonnage("cu", cutoffs=[f"{c} ppm" for c in cutoffs_ppm], data=tbl)

        assert np.allclose(np.asarray(gt_ua["tonnage"]), np.asarray(gt_raw["tonnage"]), rtol=1e-10)
        assert np.allclose(np.asarray(gt_ua["tonnage"]), np.asarray(gt_txt["tonnage"]), rtol=1e-10)
        assert np.allclose(np.asarray(gt_ua["metal"]), np.asarray(gt_raw["metal"]), rtol=1e-10)

        # Incompatible unit raises InvalidInput
        with pytest.raises(InvalidInput):
            bt.grade_tonnage("cu", cutoffs=bt.UnitArray([1.0], "m"), data=tbl)

    run_property(check, trials=15, seed=105)


# ---------------------------------------------------------------------------
# Commit 78b9f595: hole, domain and category labels normalize int/float and None/NaN
# ---------------------------------------------------------------------------
def test_prop_label_normalization_int_float_and_missing():
    def check(rng: np.random.Generator) -> None:
        code_a = int(rng.integers(1, 50))
        code_b = code_a + int(rng.integers(1, 50))
        vals = rng.uniform(1.0, 20.0, size=6)
        int_labels = [code_a, code_a, code_b, code_b, code_a, code_b]
        float_labels_with_nan = [
            float(code_a),
            float(code_a),
            float(code_b),
            float(code_b),
            float("nan"),
            None,
        ]

        # describe_by on float labels with NaN/None must NOT create a "nan"/"None" group
        # and must normalize 1.0 -> "1"
        desc = bt.describe_by(vals, float_labels_with_nan)
        cats = list(desc["category"])
        assert "nan" not in [str(c).lower() for c in cats]
        assert "none" not in [str(c).lower() for c in cats]
        assert str(code_a) in cats and str(code_b) in cats
        assert f"{code_a}.0" not in cats

        # Unlabelled holes (None/NaN) each count as their own hole (never merged into 1 hole)
        coords = np.column_stack([np.arange(6, dtype=float) * 5.0, np.zeros(6), np.zeros(6)])
        vg = bt.Variogram(nugget=0.0, structures=[bt.Structure("spherical", 1.0, 50.0)])
        search = bt.Search(min_samples=4, max_samples=6, radius=100.0, max_per_hole=1)
        ok = bt.OrdinaryKriging(vg, search).fit(
            coords, vals, holes=[None, float("nan"), None, float("nan"), "H1", "H2"]
        )
        est = np.asarray(ok.predict([[12.5, 0.0, 0.0]]))
        # If the 4 unlabelled rows had merged into 1 hole, max_per_hole=1 could only pick 3 samples (< min_samples=4)!
        assert np.isfinite(est[0]), "Unlabelled holes merged into one hole!"

        # int vs float domain pairing in validate_model matches cleanly
        desc_int = bt.describe_by(vals[:4], int_labels[:4])
        desc_flt = bt.describe_by(vals[:4], [float(x) for x in int_labels[:4]])
        assert list(desc_int["category"]) == list(desc_flt["category"])

    run_property(check, trials=15, seed=106)


# ---------------------------------------------------------------------------
# Commits 789b2e46 (DH-7) & 5db67196: Drillholes keeps custom hole column name
# and breaks categorical composite ties in sorted order regardless of row order
# ---------------------------------------------------------------------------
def test_prop_drillholes_hole_column_name_and_sorted_category_ties():
    def check(rng: np.random.Generator) -> None:
        hole_col = f"BHID_{int(rng.integers(1, 999))}"
        labels = sorted([f"L{int(rng.integers(10, 49))}", f"L{int(rng.integers(50, 99))}"])
        first, second = labels[0], labels[1]
        # Build two identical holes except for assay row order (50/50 split between first and second)
        collars = bt.Table({hole_col: ["H1"], "X": [0.0], "Y": [0.0], "Z": [100.0]})
        surveys = bt.Table({hole_col: ["H1"], "DEPTH": [0.0], "AZIMUTH": [0.0], "DIP": [-90.0]})

        def run_with_order(pair: list[str]):
            intervals = bt.Table(
                {
                    hole_col: ["H1", "H1"],
                    "FROM": [0.0, 1.0],
                    "TO": [1.0, 2.0],
                    "au": [1.0, 3.0],
                    "lith": pair,
                }
            )
            dh = bt.Drillholes(collars, surveys, intervals, hole=hole_col)
            paths = dh.paths()
            assert paths.column_names[0] == hole_col
            comp = dh.composite(2.0, grades=["au"], categories=["lith"])
            assert comp.column_names[0] == hole_col
            return next(iter(comp["lith"]))

        c1 = run_with_order([first, second])
        c2 = run_with_order([second, first])
        assert c1 == first and c2 == first

    run_property(check, trials=15, seed=107)


# ---------------------------------------------------------------------------
# Commit 36ad16be: BlockKriging rotates its discretization along a rotated BlockModel
# ---------------------------------------------------------------------------
def test_prop_block_kriging_follows_rotated_block_model():
    def check(rng: np.random.Generator) -> None:
        az = float(rng.uniform(0.0, 360.0))
        rad = math.radians(az)
        # Rotate clockwise from North in XY: x' = x cos - y sin, y' = x sin + y cos? Use boitata's own rotation!
        bm0 = bt.BlockModel(origin=(-20.0, -5.0, 0.0), size=(40.0, 10.0, 1.0), count=(1, 1, 1))
        # Center of bm0 is (0, 0, 0.5). Build rotated bm centered at (0, 0, 0.5).
        # Using BlockModel's own axes:
        axes = plot._block_axes((az, 0.0, 0.0))
        origin_rot = -0.5 * (40.0 * axes[0] + 10.0 * axes[1] + 1.0 * axes[2]) + np.array([0.0, 0.0, 0.5])
        bm_rot = bt.BlockModel(
            origin=tuple(origin_rot),
            size=(40.0, 10.0, 1.0),
            count=(1, 1, 1),
            rotation=(az, 0.0, 0.0),
        )

        # Samples in local frame rotated into world frame by the same axes
        local_pts = np.array(
            [
                [-15.0, 2.0, 0.0],
                [15.0, -2.0, 0.0],
                [0.0, 12.0, 0.0],
                [5.0, -10.0, 0.0],
            ]
        )
        vals = rng.uniform(1.0, 10.0, size=len(local_pts))
        world_pts = local_pts @ axes

        vg = bt.Variogram(nugget=0.1, structures=[bt.Structure("spherical", 0.9, 60.0)])
        search = bt.Search(min_samples=1, max_samples=8, radius=200.0)
        bk0 = bt.BlockKriging(vg, search, size=(40.0, 10.0, 1.0), discretization=(4, 2, 1)).fit(
            local_pts, vals
        )
        bk_rot = bt.BlockKriging(vg, search, size=(40.0, 10.0, 1.0), discretization=(4, 2, 1)).fit(
            world_pts, vals
        )
        e0, v0 = bk0.predict(bm0, return_variance=True)
        er, vr = bk_rot.predict(bm_rot, return_variance=True)
        assert abs(float(e0[0]) - float(er[0])) < 1e-8
        assert abs(float(v0[0]) - float(vr[0])) < 1e-8
        _ = rad

    run_property(check, trials=15, seed=108)


# ---------------------------------------------------------------------------
# Commit eefcd91d: 2D samples on a single-layer 2D BlockModel sit on the sample plane
# ---------------------------------------------------------------------------
def test_prop_2d_samples_honored_on_single_layer_block_model():
    def check(rng: np.random.Generator) -> None:
        z_sample = float(rng.uniform(-100.0, 100.0))
        z_origin = float(rng.uniform(-50.0, 50.0))
        dz = float(rng.uniform(5.0, 40.0))
        bm = bt.BlockModel(origin=(0.0, 0.0, z_origin), size=(10.0, 10.0, dz), count=(3, 3, 1))
        # Block (1, 1, 0) has centroid (15, 15, z_origin + dz/2); place a 2D datum at (15, 15, z_sample)!
        datum_val = float(rng.uniform(1.0, 50.0))
        coords = np.array(
            [
                [15.0, 15.0, z_sample],
                [5.0, 5.0, z_sample],
                [25.0, 5.0, z_sample],
                [5.0, 25.0, z_sample],
                [25.0, 25.0, z_sample],
            ]
        )
        vals = np.array([datum_val, 1.0, 2.0, 3.0, 4.0])
        vg = bt.Variogram(nugget=0.0, structures=[bt.Structure("spherical", 1.0, 30.0)])
        search = bt.Search(min_samples=1, max_samples=8, radius=100.0)

        sk = bt.SimpleKriging(vg, search, mean=0.0).fit(coords, vals).predict(bm)
        ok = bt.OrdinaryKriging(vg, search).fit(coords, vals).predict(bm)
        # Index of (i=1, j=1, k=0) in 3x3x1 x-fastest grid is 1 + 3*1 = 4
        assert abs(float(sk[4]) - datum_val) < 1e-9, f"SK missed 2D datum: {sk[4]} vs {datum_val}"
        assert abs(float(ok[4]) - datum_val) < 1e-9, f"OK missed 2D datum: {ok[4]} vs {datum_val}"

        sgs_sum = (
            bt.SGS(vg, search).fit(coords, vals).simulate(bm, n=2, seed=int(rng.integers(0, 100)), keep=True)
        )
        reals = np.asarray(sgs_sum.realizations)
        assert np.allclose(reals[:, 4], datum_val, atol=1e-6)

    run_property(check, trials=12, seed=109)


# ---------------------------------------------------------------------------
# Commits 4e8d8780 & 61ba3fe6: Capping unreachable metal_removed warning,
# uncertainty_curve P50/P90 columns and required_spacing warning
# ---------------------------------------------------------------------------
def test_prop_capping_warning_and_required_spacing_contract():
    def check(rng: np.random.Generator) -> None:
        vals = rng.uniform(5.0, 20.0, size=20)
        # Max removable metal by capping at min(vals)
        max_rem = float(np.sum(vals - np.min(vals)) / np.sum(vals))
        unreachable = min(0.99, max_rem + float(rng.uniform(0.05, 0.2)))
        if unreachable < 1.0 and unreachable > max_rem + 1e-4:
            with pytest.warns(UserWarning, match="out of reach"):
                bt.Capping(metal_removed=unreachable).fit(vals)

        # uncertainty_curve uses P50/P90 column names and required_spacing warns when beyond range
        s = np.linspace(5.0, 50.0, 24)
        u = 0.002 * s + rng.uniform(0.0, 0.005, size=len(s))
        curve = bt.uncertainty_curve(s, u, quantiles=[0.5, 0.9], bins=6, min_count=1)
        assert "P50" in curve.column_names and "P90" in curve.column_names
        # Threshold below curve start -> NaN
        assert math.isnan(bt.required_spacing(curve, column="P90", threshold=-1.0))
        # Threshold above entire curve -> returns last spacing + UserWarning
        with pytest.warns(UserWarning, match="beyond the tested range"):
            r_hi = bt.required_spacing(curve, column="P90", threshold=10.0)
        assert abs(r_hi - float(np.asarray(curve["spacing"])[-1])) < 1e-12

    run_property(check, trials=12, seed=110)


# ---------------------------------------------------------------------------
# Commits 17c0cd32, c718f657 & 917e60ea: plot y-section horizontal sign,
# plot.section with NaN values, and plot.uncertain with Categories scheme
# ---------------------------------------------------------------------------
def test_prop_plot_y_section_sign_nan_blocks_and_uncertain_categories():
    def check(rng: np.random.Generator) -> None:
        az = float(rng.uniform(0.0, 360.0))
        bm = bt.BlockModel(
            origin=(0.0, 0.0, 0.0),
            size=(10.0, 10.0, 5.0),
            count=(3, 3, 2),
            rotation=(az, 0.0, 0.0),
        )
        # 17c0cd32: y-section horizontal axis (u) must align positively with model's rotated +x axis
        axes = plot._block_axes((az, 0.0, 0.0))
        origin, sec_az, sec_dip = plot._axis_plane(bm, "y", 1)
        _, u_axis, _, _ = plot._frame((origin, sec_az, sec_dip))
        assert float(np.dot(u_axis, axes[0])) > 0.999, f"y-section flipped horizontal sign at az={az}"

        # c718f657: plot.section with NaN block values draws without error and places non-NaN blocks
        vals = rng.uniform(1.0, 10.0, size=len(bm))
        vals[rng.choice(len(bm), size=len(bm) // 2, replace=False)] = np.nan
        bm_v = bm.with_column("g", vals)
        fig, ax = plt.subplots()
        plot.section(bm_v, "g", axis="z", index=0, ax=ax)
        plt.close(fig)

        # 917e60ea: plot.uncertain supports Categories scheme
        scheme = bt.Categories(["A", "B", "C"])
        codes = rng.integers(0, 3, size=(4, 4)).astype(float)
        unc = rng.uniform(0.0, 1.0, size=(4, 4))
        fig, ax = plt.subplots()
        plot.uncertain(codes, unc, scheme=scheme, label="Facies", ax=ax)
        plt.close(fig)

    run_property(check, trials=10, seed=111)


# ---------------------------------------------------------------------------
# Commits 042c9fef, 97cfe6a4 & c52163a2: DSS clamp share over simulated nodes,
# open Mesh repr, and readable error for future model JSON format versions
# ---------------------------------------------------------------------------
def test_prop_open_mesh_repr_and_future_format_error():
    def check(rng: np.random.Generator) -> None:
        # 97cfe6a4: open mesh repr reports "open" and exact boundary edges without crashing
        n_tris = int(rng.integers(1, 6))
        verts = [[0.0, 0.0, 0.0]]
        tris = []
        for k in range(n_tris):
            a = 2.0 * math.pi * k / (n_tris + 2)
            b = 2.0 * math.pi * (k + 1) / (n_tris + 2)
            verts.append([math.cos(a), math.sin(a), 0.0])
            verts.append([math.cos(b), math.sin(b), 0.0])
            tris.append([0, 2 * k + 1, 2 * k + 2])
        m = bt.Mesh(np.array(verts), np.array(tris, dtype=np.uint32))
        rep = repr(m)
        assert "open" in rep and "boundary" in rep

        # c52163a2: future format number raises readable InvalidInput mentioning upgrade
        future_fmt = int(rng.integers(99, 10_000))
        payload = json.dumps({"type": "Variogram", "format": future_fmt})
        with pytest.raises(InvalidInput, match="upgrade"):
            bt.Variogram.from_json(payload)

    run_property(check, trials=15, seed=112)


# ---------------------------------------------------------------------------
# Commit 042c9fef: DSS clamp share denominator counts simulated (non-NaN) nodes
# ---------------------------------------------------------------------------
def test_prop_dss_clamp_share_over_simulated_nodes():
    def check(rng: np.random.Generator) -> None:
        # Skewed positive grades with a nugget trigger DSS clamping; add unsimulated grid nodes
        # outside the search radius (NaN) and verify any clamp warning stays in (0%, 100%].
        coords = np.array(
            [
                [0.0, 0.0, 0.0],
                [5.0, 0.0, 0.0],
                [0.0, 5.0, 0.0],
                [5.0, 5.0, 0.0],
                [2.5, 2.5, 0.0],
            ]
        )
        vals = np.array([0.0, 0.0, 0.0, 0.1, float(rng.uniform(20.0, 100.0))])
        vg = bt.Variogram(nugget=0.5, structures=[bt.Structure("spherical", 0.5, 15.0)])
        search = bt.Search(min_samples=1, max_samples=5, radius=10.0)
        targets = np.vstack(
            [
                np.column_stack([rng.uniform(0.5, 4.5, size=6), rng.uniform(0.5, 4.5, size=6), np.zeros(6)]),
                # Far nodes outside search radius -> NaN in DSS realizations
                np.column_stack([np.full(14, 500.0), np.arange(14, dtype=float), np.zeros(14)]),
            ]
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            summary = (
                bt.DSS(vg, search).fit(coords, vals).simulate(targets, n=3, seed=int(rng.integers(0, 100)))
            )
        assert np.all(np.isfinite(np.asarray(summary.mean)[:6]))
        for w in caught:
            msg = str(w.message)
            if "% of simulated nodes" in msg:
                pct = float(msg.split("%")[0])
                assert 0.0 < pct <= 100.0

    run_property(check, trials=8, seed=113)
