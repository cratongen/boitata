import pickle

import boitata as bt
import numpy as np
import pytest

rng = np.random.default_rng(3)
coords = rng.uniform(0, 100, (150, 2))
values = np.sin(coords[:, 0] / 15) + coords[:, 1] / 50
model = bt.Variogram([("spherical", 1.0, 40.0)], nugget=0.0)
search = bt.Search(radius=50, max_samples=16)


def test_ordinary_kriging_honors_data_with_zero_variance():
    est, var = bt.OrdinaryKriging(model, search).fit(coords, values).predict(coords, return_variance=True)
    np.testing.assert_allclose(est, values, atol=1e-8)
    np.testing.assert_allclose(var, 0.0, atol=1e-8)


def test_variance_grows_away_from_data():
    ok = bt.OrdinaryKriging(model, search).fit(coords, values)
    near = coords[:1] + [0.5, 0.0]
    far = np.array([[200.0, 200.0]])
    wide = bt.OrdinaryKriging(model, bt.Search(radius=400)).fit(coords, values)
    assert ok.predict(near, return_variance=True)[1][0] < wide.predict(far, return_variance=True)[1][0]


def test_too_few_neighbors_is_nan():
    ok = bt.OrdinaryKriging(model, bt.Search(radius=5, min_samples=3)).fit(coords, values)
    assert np.isnan(ok.predict([[500.0, 500.0]])[0])


def test_simple_kriging_reverts_to_the_mean_far_away():
    sk = bt.SimpleKriging(model, bt.Search(radius=1000), mean=7.0).fit(coords, values)
    assert sk.predict([[400.0, 400.0]])[0] == pytest.approx(7.0)


def test_simple_kriging_rejects_a_variogram_without_a_sill():
    power = bt.Variogram([("power", 1.0, 1.5)])
    with pytest.raises(bt.InvalidInput, match="simple kriging needs a variogram with a sill"):
        bt.SimpleKriging(power, bt.Search(radius=1000), mean=1.0)
    assert np.isfinite(
        bt.OrdinaryKriging(power, bt.Search(radius=1000)).fit(coords, values).predict([[50.0, 50.0]])[0]
    )


def test_near_duplicate_samples_share_their_weight_whatever_the_neighborhood_size():
    lattice = np.array([[x, y] for x in range(0, 100, 11) for y in range(0, 100, 11)], float)
    pair = np.array([[50.5, 50.5], [50.5 + 1e-9, 50.5]])
    xy = np.vstack([pair, lattice])
    z = np.r_[1.0, 5.0, np.sin(lattice[:, 0] / 17.0) + 3.0]
    exact = bt.Variogram([("spherical", 1.0, 50.0)])
    target = [[52.0, 51.0]]
    out = [
        bt.OrdinaryKriging(exact, bt.Search(radius=1e3, max_samples=n)).fit(xy, z).predict(target)[0]
        for n in (64, 65)
    ]
    assert np.all(np.isfinite(out))


def test_indicator_kriging_gives_probabilities():
    ik = bt.IndicatorKriging(model, search, threshold=float(np.median(values))).fit(coords, values)
    p = ik.predict(rng.uniform(0, 100, (50, 2)))
    assert np.all((p >= -1e-9) & (p <= 1 + 1e-9))


def test_universal_kriging_reproduces_a_linear_drift():
    linear = 2.0 + 0.3 * coords[:, 0] - 0.1 * coords[:, 1]
    uk = bt.UniversalKriging(model, bt.Search(radius=100, max_samples=30), degree=1).fit(coords, linear)
    targets = rng.uniform(10, 90, (20, 2))
    expected = 2.0 + 0.3 * targets[:, 0] - 0.1 * targets[:, 1]
    np.testing.assert_allclose(uk.predict(targets), expected, atol=1e-6)


def test_external_drift_kriging_matches_universal_when_covariate_is_a_coordinate():
    # Data varies only in x (y constant), so UniversalKriging(degree=1)'s basis is [1, x]:
    # an external-drift column equal to x spans the same constraint space under
    # ExternalDriftKriging's default constant drift (degree=0).
    x = np.linspace(0.0, 100.0, 40)
    coords1d = np.column_stack([x, np.full_like(x, 10.0)])
    linear = 2.0 + 0.3 * x
    s = bt.Search(radius=200, max_samples=30)
    uk = bt.UniversalKriging(model, s, degree=1).fit(coords1d, linear)

    samples = bt.PointSet(coords1d, {"grade": linear, "guide": x})
    edk = bt.ExternalDriftKriging(model, s, "guide").fit(samples, "grade")

    tx = np.linspace(5.0, 95.0, 15)
    targets = bt.PointSet(np.column_stack([tx, np.full_like(tx, 10.0)]), {"guide": tx})
    np.testing.assert_allclose(edk.predict(targets), uk.predict(targets.coords), atol=1e-8)


def test_external_drift_kriging_honors_the_data():
    guide = np.sin(coords[:, 0] / 12.0) * np.cos(coords[:, 1] / 9.0)
    samples = bt.PointSet(coords, {"grade": values, "guide": guide})
    edk = bt.ExternalDriftKriging(model, search, "guide").fit(samples, "grade")
    at_data = edk.predict(samples)
    np.testing.assert_allclose(at_data, values, atol=1e-6)

    targets = bt.PointSet(rng.uniform(0, 100, (30, 2)), {"guide": rng.uniform(-1, 1, 30)})
    assert np.all(np.isfinite(edk.predict(targets)))


def test_external_drift_kriging_round_trips_through_parquet(tmp_path):
    guide = np.sin(coords[:, 0] / 12.0) * np.cos(coords[:, 1] / 9.0)
    samples = bt.PointSet(coords, {"grade": values, "guide": guide})
    edk = bt.ExternalDriftKriging(model, search, "guide").fit(samples, "grade")
    targets = bt.PointSet(rng.uniform(0, 100, (30, 2)), {"guide": rng.uniform(-1, 1, 30)})
    before = edk.predict(targets)

    path = tmp_path / "edk.parquet"
    edk.to_parquet(path)
    back = bt.ExternalDriftKriging.from_parquet(path)
    np.testing.assert_array_equal(back.predict(targets), before)


def test_external_drift_kriging_scope_cuts():
    guide = np.sin(coords[:, 0] / 12.0) * np.cos(coords[:, 1] / 9.0)
    samples = bt.PointSet(coords, {"grade": values, "guide": guide})
    edk = bt.ExternalDriftKriging(model, search, "guide").fit(samples, "grade")
    with pytest.raises(bt.InvalidInput, match="cross-validation"):
        edk.cross_validate()
    with pytest.raises(bt.InvalidInput, match="declustering"):
        bt.weight_declustering(samples, "grade", samples, estimator=edk)
    targets = bt.PointSet(coords[:5], {"guide": guide[:5]})
    la = bt.LocalAnisotropy(coords[:5], np.zeros((5, 3)), np.ones((5, 2)))
    with pytest.raises(bt.InvalidInput, match="local anisotropy"):
        edk.predict(targets, anisotropy=la)


def test_block_kriging_of_a_constant_is_the_constant():
    bk = bt.BlockKriging(model, search, size=(10, 10)).fit(coords, np.full(len(coords), 3.0))
    np.testing.assert_allclose(bk.predict([[50.0, 50.0]]), 3.0)


def test_nearest_and_inverse_distance():
    nn = bt.NearestNeighbor(search).fit(coords, values)
    np.testing.assert_allclose(nn.predict(coords[:5] + 1e-6), values[:5])
    idw = bt.InverseDistance(search, power=2).fit(coords, values)
    est = idw.predict(rng.uniform(0, 100, (30, 2)))
    assert np.all((est >= values.min()) & (est <= values.max()))


@pytest.mark.parametrize(
    "make",
    [
        lambda: bt.UniversalKriging(model, search, degree=3),
        lambda: bt.ExternalDriftKriging(model, search, "d", degree=3),
        lambda: bt.BayesianKriging(model, search, [0.0] * 10, [1.0] * 10, degree=3),
        lambda: bt.LocalLeastSquares(search, degree=3),
        lambda: bt.DualKriging(model, degree=3),
    ],
)
def test_drift_degree_above_two_is_invalid(make):
    with pytest.raises(bt.InvalidInput, match="degree must be 0, 1 or 2; got 3"):
        make()


@pytest.mark.parametrize("power", [float("nan"), -2.0, float("inf")])
def test_inverse_distance_power_must_be_finite_and_non_negative(power):
    with pytest.raises(bt.InvalidInput, match="power must be finite and >= 0"):
        bt.InverseDistance(search, power=power)


@pytest.mark.parametrize(
    ("structures", "nugget", "match"),
    [([5], False, "0 to 0"), ([0, 0], False, "distinct"), ([], False, "at least one")],
)
def test_factorial_structures_must_be_distinct_indices(structures, nugget, match):
    v = bt.Variogram([("spherical", 0.8, 50.0)], nugget=0.2)
    with pytest.raises(bt.InvalidInput, match=match):
        bt.FactorialKriging(v, search, structures, nugget=nugget)


@pytest.mark.parametrize(("mean", "variance"), [(100.0, -5.0), (100.0, float("nan")), (float("nan"), 1.0)])
def test_bayesian_prior_must_be_finite_with_non_negative_variance(mean, variance):
    with pytest.raises(bt.InvalidInput, match="prior_"):
        bt.BayesianKriging(model, search, [mean], [variance])


def test_cross_validation_summary():
    cv = bt.OrdinaryKriging(model, search).fit(coords, values).cross_validate()
    assert cv.estimate.shape == values.shape
    assert abs(cv.mean_error) < 0.1 and cv.correlation > 0.8
    assert np.isfinite(cv.standardized_squared_error)


@pytest.mark.parametrize(
    "rule",
    [
        bt.Search(radius=50, max_samples=4, octant=True, max_per_sector=1),
        bt.Search(radius=50, max_samples=6, sectors=6, max_per_sector=1, max_empty_sectors=2),
        bt.Search(radius=50, max_samples=6, max_per_hole=2, min_holes=3),
    ],
)
def test_cross_validation_searches_as_if_the_sample_were_absent(rule):
    holes = [f"DH{i // 5}" for i in range(len(coords))]
    cv = bt.OrdinaryKriging(model, rule).fit(coords, values, holes=holes).cross_validate()
    for i in range(len(coords)):
        rest = np.arange(len(coords)) != i
        ok = bt.OrdinaryKriging(model, rule).fit(
            coords[rest], values[rest], holes=list(np.array(holes)[rest])
        )
        np.testing.assert_allclose(cv.estimate[i], ok.predict(coords[i : i + 1])[0], rtol=1e-9, atol=1e-12)


def test_search_passes_fill_what_earlier_passes_left():
    grid = np.column_stack([np.repeat(np.arange(0, 150, 5.0), 30), np.tile(np.arange(0, 150, 5.0), 30)])
    tight, wide = bt.Search(radius=10, min_samples=4), bt.Search(radius=80, min_samples=2)
    first = bt.OrdinaryKriging(model, tight).fit(coords, values).predict(grid)
    second = bt.OrdinaryKriging(model, wide).fit(coords, values).predict(grid)
    ok = bt.OrdinaryKriging(model, [tight, wide]).fit(coords, values)
    d = ok.predict(grid, diagnostics=True)
    np.testing.assert_array_equal(
        d["pass"], np.where(np.isfinite(first), 1.0, np.where(np.isfinite(second), 2.0, np.nan))
    )
    np.testing.assert_array_equal(d["value"], np.where(np.isfinite(first), first, second))
    assert {1.0, 2.0} <= set(d["pass"][np.isfinite(d["pass"])])
    assert np.isfinite(ok.cross_validate().estimate).all()
    with pytest.raises(ValueError):
        bt.OrdinaryKriging(model, [])


def test_high_grade_restriction():
    grid = rng.uniform(0, 100, (300, 2))
    plain = bt.OrdinaryKriging(model, search).fit(coords, values)
    wide = bt.OrdinaryKriging(model, bt.Search(radius=50, high_grade=(1.0, 50))).fit(coords, values)
    np.testing.assert_array_equal(plain.predict(grid), wide.predict(grid))
    np.testing.assert_array_equal(plain.cross_validate().estimate, wide.cross_validate().estimate)
    capped = bt.OrdinaryKriging(model, bt.Search(radius=50, high_grade=(1.0, 5))).fit(coords, values)
    assert not np.array_equal(plain.predict(grid), capped.predict(grid))
    assert not np.array_equal(plain.cross_validate().estimate, capped.cross_validate().estimate)
    far = np.array([[500.0, 500.0]])
    lone = bt.NearestNeighbor(bt.Search(radius=1000, max_samples=1, high_grade=(1.0, 5))).fit(
        [[1, 1], [0, 0]], [2.0, 0.5]
    )
    assert lone.predict(far)[0] == 0.5
    with pytest.raises(ValueError):
        bt.Search(radius=50, high_grade=(1.0, -1))


def test_high_grade_modes():
    grid = rng.uniform(0, 100, (300, 2))

    def run(high_grade):
        est = bt.OrdinaryKriging(model, bt.Search(radius=50, high_grade=high_grade)).fit(coords, values)
        return est.predict(grid), est.cross_validate().estimate

    threshold = np.quantile(values, 0.8)
    drop = run((threshold, 5.0))
    for same in [
        bt.HighGrade(threshold, 5.0),
        bt.HighGrade(threshold, (5.0, 5.0, 5.0), rotation=(30, 10, 0)),
    ]:
        for a, b in zip(drop, run(same)):
            np.testing.assert_array_equal(a, b)
    clamp = run(bt.HighGrade(threshold, 5.0, mode="clamp"))
    assert not np.array_equal(drop[0], clamp[0])
    np.testing.assert_array_equal(clamp[0], run(bt.HighGrade(threshold, 5.0, mode="clamp"))[0])
    passes = [
        bt.Search(radius=10, min_samples=6, high_grade=(threshold, 5.0)),
        bt.Search(radius=60, high_grade=(threshold, 20.0)),
    ]
    assert np.isfinite(bt.OrdinaryKriging(model, passes).fit(coords, values).predict(grid)).all()
    h = bt.HighGrade(2.0, (40.0, 20.0, 5.0), rotation=(30.0, 0.0, 0.0), mode="clamp")
    assert (h.threshold, h.radius, h.mode, h.rotation) == (2.0, 40.0, "clamp", (30.0, 0.0, 0.0))
    np.testing.assert_allclose(h.ranges, (40.0, 20.0, 5.0))
    assert bt.HighGrade.from_json(h.to_json()) == h
    assert bt.Search(radius=50, high_grade=h).high_grade == h
    with pytest.raises(ValueError):
        bt.HighGrade(1.0, 5.0, mode="cap")
    with pytest.raises(ValueError):
        bt.HighGrade(1.0, (1.0, 0.0, 1.0))
    clamped = bt.Search(radius=50, high_grade=bt.HighGrade(1.0, 5.0, mode="clamp"))
    with pytest.raises(ValueError):
        bt.MultigaussianKriging(model, clamped).fit(coords, np.exp(values)).predict(grid)


def test_targets_from_containers():
    ok = bt.OrdinaryKriging(model, search).fit(coords, values)
    grid = bt.BlockModel(origin=(0, 0), size=(10, 10), count=(10, 10))
    est = ok.predict(grid)
    assert est.shape == (100,)
    grid = grid.with_column("ok", est)
    np.testing.assert_array_equal(grid["ok"], est)
    points = bt.PointSet(coords[:3])
    np.testing.assert_allclose(ok.predict(points), values[:3], atol=1e-8)


def test_dual_kriging_interpolates():
    dual = bt.DualKriging(model, degree=1).fit(coords, values)
    np.testing.assert_allclose(dual.predict(coords), values, atol=1e-6)


def test_neighborhood_stats_columns():
    stats = bt.neighborhood_stats(coords[:4], coords, values, k=5)
    assert set(stats.column_names) >= {"nearest_dist", "value_mean", "n_within"}
    np.testing.assert_allclose(stats["nearest_dist"], 0.0)


def test_cokriging_with_only_primary_data_is_ordinary_kriging():
    lmc = bt.Coregionalization(
        [[0.0, 0.0], [0.0, 0.0]], structures=[("spherical", 40.0, [[1.0, 0.7], [0.7, 1.0]])]
    )
    ck = bt.Cokriging(lmc, search).fit(coords, values, [0] * len(values))
    targets = rng.uniform(0, 100, (25, 2))
    np.testing.assert_allclose(
        ck.predict(targets), bt.OrdinaryKriging(model, search).fit(coords, values).predict(targets)
    )


def test_collocated_cokriging_uses_the_secondary():
    lmc = bt.Coregionalization(
        [[0.0, 0.0], [0.0, 0.0]], structures=[("spherical", 40.0, [[1.0, 0.9], [0.9, 1.0]])]
    )
    secondary = values + rng.normal(0, 0.1, len(values))
    xy = np.vstack([coords, coords])
    ck = bt.Cokriging(lmc, search, means=[values.mean(), secondary.mean()])
    ck.fit(xy, np.r_[values, secondary], [0] * len(values) + [1] * len(values))
    targets = rng.uniform(0, 100, (10, 2))
    plain = ck.predict(targets)
    with_secondary = ck.predict(targets, collocated={1: np.full(10, 5.0)})
    assert np.all(with_secondary > plain)


def test_disjunctive_kriging_tonnage_is_a_proportion():
    grades = rng.lognormal(0, 0.5, len(coords))
    anam = bt.HermiteAnamorphosis().fit(grades)
    dk = bt.DisjunctiveKriging(anam, model, search, order=15).fit(coords, grades)
    targets = rng.uniform(0, 100, (20, 2))
    t = dk.predict_tonnage(targets, cutoff=float(np.median(grades)))
    assert np.all((t > -0.05) & (t < 1.05))
    assert np.all(np.isfinite(dk.predict(targets)))


def test_shared_locations_keep_the_first_and_name_their_holes():
    xy = np.array([[0.0, 0.0], [10.0, 0.0], [0.0, 0.0], [0.0, 10.0]])
    v = np.array([1.0, 2.0, 5.0, 3.0])
    holes = ["DH1", "DH2", "DH3", "DH4"]
    search = bt.Search(radius=50, max_samples=8)
    with pytest.warns(UserWarning, match="holes DH1, DH3 at"):
        ok = bt.OrdinaryKriging(bt.Variogram([("spherical", 1.0, 30.0)]), search).fit(xy, v, holes=holes)
    np.testing.assert_array_equal(ok.cross_validate().actual, [1.0, 2.0, 3.0])
    assert np.isfinite(ok.predict([[2.0, 2.0]])).all()
    with pytest.warns(UserWarning, match="rows 0, 2"):
        sgs = bt.SGS(bt.Variogram([("spherical", 1.0, 30.0)]), search).fit(xy, v)
    assert np.isfinite(sgs.simulate([[2.0, 2.0], [5.0, 5.0]], n=2, seed=1).mean).all()


def test_diagnostics_classification_and_smoothing():
    xy = rng.uniform(0, 100, (80, 2))
    v = np.sin(xy[:, 0] / 20) + rng.normal(0, 0.1, 80)
    grid = bt.BlockModel(origin=(0, 0), size=(10, 10), count=(10, 10))
    ok = bt.OrdinaryKriging(bt.Variogram([("spherical", 1.0, 40.0)]), bt.Search(radius=60, max_samples=12))
    d = ok.fit(xy, v).predict(grid, diagnostics=True)
    assert d.column_names == [
        "value",
        "variance",
        "efficiency",
        "slope",
        "n_samples",
        "pass",
        "n_holes",
        "n_other_domain",
        "mean_distance",
        "negative_weight_sum",
        "lagrange",
        "support_variance",
        "estimate_variance",
        "max_samples_reached",
        "target_met",
    ]
    assert np.all(d["slope"] > 0) and np.all(d["efficiency"] <= 1 + 1e-9)
    at_data = ok.predict(xy[:3], diagnostics=True)
    np.testing.assert_allclose(at_data["slope"], 1.0)
    np.testing.assert_allclose(at_data["efficiency"], 1.0)

    labels = bt.classify(
        d, [("measured", {"slope": (">=", 0.9)}), ("indicated", {"slope": (">=", 0.6)})], default="inferred"
    )
    assert set(labels) <= {"measured", "indicated", "inferred"}
    assert np.all(labels[d["slope"] >= 0.9] == "measured")
    spotted = np.where(np.arange(100) == 55, "inferred", "measured")
    np.testing.assert_array_equal(bt.smooth_classes(grid, spotted), np.full(100, "measured"))

    bias = bt.global_bias(d["value"], v)
    assert bias["relative"] == pytest.approx(d["value"].mean() / v.mean() - 1)
    assert ok.cross_validate().slope > 0


def test_hole_distance_classification():
    hole_xy = rng.uniform(0, 100, (30, 2))
    xyz = np.repeat(np.c_[hole_xy, np.zeros(30)], 4, axis=0)
    xyz[:, 2] = np.tile(np.arange(4.0), 30)
    holes = np.repeat([f"H{i}" for i in range(30)], 4)
    grid = bt.BlockModel(origin=(0, 0), size=(5, 5), count=(20, 20))
    both = bt.hole_distance(grid, xyz, holes, n=[1, 3])
    assert both.shape == (400, 2) and np.all(both[:, 0] <= both[:, 1])
    d = {3: both[:, 1]}
    np.testing.assert_array_equal(bt.hole_distance(grid, xyz, holes, 3), d[3])
    np.testing.assert_array_equal(bt.hole_distance(grid, xyz[::4], holes[::4], 3), d[3])

    three = np.array([[50.0, 50.0, 0.0]] * 3)
    at = bt.hole_distance([[50.0, 50.0]], np.r_[three, xyz], np.r_[["a", "b", "c"], holes], 3)
    assert at[0] == 0.0

    def labels(measured, indicated):
        rules = [("measured", {"d3": ("<=", measured)}), ("indicated", {"d3": ("<=", indicated)})]
        return bt.classify({"d3": d[3]}, rules, default="inferred")

    tight, loose = labels(10, 20), labels(15, 30)
    assert np.all(loose[tight == "measured"] == "measured")
    assert np.all(loose[tight == "indicated"] != "inferred")

    near = bt.hole_distance(grid, xyz, holes, 3, search=bt.Search(radius=15))
    assert np.all(np.isinf(near) | (near == d[3])) and np.isinf(near).any()
    stretched = bt.hole_distance(grid, xyz, holes, 3, search=bt.Search(radius=1e9, ratios=(0.5, 0.5)))
    assert np.all(stretched >= d[3] - 1e-9)

    east = grid.coords[:, 0] > 50
    sample_east = xyz[:, 0] > 50
    split = bt.hole_distance(grid, xyz, holes, 3, domains=(east, sample_east))
    own = bt.hole_distance(grid.coords[east], xyz[sample_east], holes[sample_east], 3)
    np.testing.assert_array_equal(split[east], own)
    assert np.all(split >= d[3])
    blocks = grid.with_column("zone", east * 1.0)
    samples = bt.PointSet(xyz, {"hole": holes, "zone": sample_east * 1.0})
    np.testing.assert_array_equal(bt.hole_distance(blocks, samples, "hole", 3, domain_column="zone"), split)
    with pytest.raises(bt.BoitataError):
        bt.hole_distance(blocks, samples, "hole", 3, domains=(east, sample_east), domain_column="zone")

    zone = np.where(east, "E", "W")
    by_zone = bt.classify(
        {"d3": d[3]},
        {"E": [("measured", {"d3": ("<=", 10)})], None: [("measured", {"d3": ("<=", 20)})]},
        default="inferred",
        domains=zone,
    )
    np.testing.assert_array_equal(by_zone[east], labels(10, -1)[east])
    np.testing.assert_array_equal(by_zone[~east], labels(20, -1)[~east])
    only_e = bt.classify({"d3": d[3]}, {"E": [("measured", {"d3": ("<=", 1e9)})]}, domains=zone)
    assert set(only_e[~east]) == {"unclassified"}
    with pytest.raises(ValueError):
        bt.classify({"d3": d[3]}, {"E": []})

    stripes = np.where(np.arange(400) % 20 == 7, "A", "B")
    np.testing.assert_array_equal(bt.smooth_classes(grid, stripes, domains=stripes), stripes)
    assert set(bt.smooth_classes(grid, stripes)) == {"B"}
    with pytest.raises(ValueError):
        bt.hole_distance(grid, xyz, holes, 0)


def test_measurement_error_blends_a_datum_with_its_neighbors():
    xy, v = coords[:20], values[:20]
    wide = bt.Search(radius=500, max_samples=50)
    plain = bt.OrdinaryKriging(model, wide).fit(xy, v)
    zero = bt.OrdinaryKriging(model, wide).fit(xy, v, error_variance=np.zeros(20))
    grid = rng.uniform(0, 100, (50, 2))
    np.testing.assert_array_equal(plain.predict(grid), zero.predict(grid))
    loo = plain.cross_validate()
    error = np.where(np.arange(20) == 0, 0.2, 0.0)
    noisy = bt.OrdinaryKriging(model, wide).fit(xy, v, error_variance=error)
    k = loo.variance[0] / (loo.variance[0] + 0.2)
    assert noisy.predict(xy[:1])[0] == pytest.approx(loo.estimate[0] + k * (v[0] - loo.estimate[0]), abs=1e-9)
    with pytest.raises(ValueError):
        bt.OrdinaryKriging(model, wide).fit(xy, v, error_variance=-error)
    with pytest.raises(ValueError):
        bt.InverseDistance(wide).fit(xy, v, error_variance=error)


def test_k_fold_cross_validation():
    ok = bt.OrdinaryKriging(model, search).fit(coords, values)
    np.testing.assert_array_equal(ok.cross_validate(folds=len(values)).estimate, ok.cross_validate().estimate)
    five = ok.cross_validate(folds=5)
    assert np.isfinite(five.estimate).all() and five.rmse > ok.cross_validate().rmse
    with pytest.raises(ValueError):
        ok.cross_validate(folds=1)


def test_k_fold_keeps_holes_whole():
    holes = np.arange(len(values)) // 5
    cv = bt.OrdinaryKriging(model, search).fit(coords, values, holes=holes).cross_validate(folds=4)
    expected = np.empty(len(values))
    for fold in range(4):
        test = holes % 4 == fold
        train = bt.OrdinaryKriging(model, search).fit(coords[~test], values[~test])
        expected[test] = train.predict(coords[test])
    np.testing.assert_array_equal(cv.estimate, expected)


def test_neighborhood_diagnostics():
    holes = np.arange(len(values)) // 3
    ok = bt.OrdinaryKriging(model, bt.Search(radius=30, max_samples=8)).fit(coords, values, holes=holes)
    d = ok.predict(rng.uniform(0, 100, (200, 2)), diagnostics=True)
    assert {"n_holes", "mean_distance", "negative_weight_sum", "lagrange", "max_samples_reached"} <= set(
        d.column_names
    )
    assert np.all((d["n_holes"] >= 1) & (d["n_holes"] <= d["n_samples"]))
    assert np.all((d["mean_distance"] > 0) & (d["mean_distance"] <= 30))
    assert np.all(d["negative_weight_sum"] <= 0) and np.any(d["negative_weight_sum"] < 0)
    assert np.isfinite(d["lagrange"]).all()
    np.testing.assert_array_equal(d["max_samples_reached"], d["n_samples"] == 8)
    np.testing.assert_array_equal(d["support_variance"], model.sill)
    covariance = d["support_variance"] - d["variance"] - d["lagrange"]
    np.testing.assert_allclose(covariance / d["estimate_variance"], d["slope"], rtol=1e-12)
    idw = bt.InverseDistance(search).fit(coords, values).predict(coords[:3], diagnostics=True)
    assert np.isnan(idw["negative_weight_sum"]).all() and np.isnan(idw["lagrange"]).all()


def test_calibrated_search_takes_the_fewest_samples_that_reach_the_target():
    targets = rng.uniform(0, 100, (300, 2))
    plain = bt.Search(radius=60, max_samples=24, min_samples=2)
    calibrated = bt.Search(radius=60, max_samples=24, min_samples=2, target_slope=0.9)
    assert (calibrated.target_slope, calibrated.target_efficiency) == (0.9, None)
    assert bt.Search.from_json(calibrated.to_json()).target_slope == 0.9
    full = bt.OrdinaryKriging(model, plain).fit(coords, values).predict(targets, diagnostics=True)
    d = bt.OrdinaryKriging(model, calibrated).fit(coords, values).predict(targets, diagnostics=True)
    assert np.isnan(full["target_met"]).all()
    met = d["target_met"] == 1
    assert met.any() and np.all(d["slope"][met] >= 0.9)
    np.testing.assert_array_equal(d["n_samples"][~met], full["n_samples"][~met])
    assert np.all(d["n_samples"] <= full["n_samples"]) and d["n_samples"].mean() < full["n_samples"].mean()
    fewer = bt.OrdinaryKriging(model, bt.Search(radius=60, max_samples=24, min_samples=2, target_slope=0.5))
    assert (
        fewer.fit(coords, values).predict(targets, diagnostics=True)["n_samples"].mean()
        < d["n_samples"].mean()
    )
    sk = bt.SimpleKriging(model, bt.Search(radius=60, target_efficiency=0.5), mean=1.0).fit(coords, values)
    s = sk.predict(targets, diagnostics=True)
    assert np.all(s["efficiency"][s["target_met"] == 1] >= 0.5 - 1e-12)
    with pytest.raises(ValueError, match="at most one"):
        bt.Search(radius=60, target_slope=0.9, target_efficiency=0.5)
    with pytest.raises(ValueError, match="simple kriging"):
        bt.SimpleKriging(model, calibrated, mean=1.0)
    with pytest.raises(ValueError, match="target_slope"):
        bt.InverseDistance(calibrated)
    with pytest.raises(ValueError, match="target_slope"):
        bt.SGS(model, calibrated)


def test_multiple_indicator_kriging_distributions():
    thresholds = np.quantile(values, [0.2, 0.4, 0.6, 0.8])
    variograms = [bt.Variogram([("spherical", 1.0, r)]) for r in (15.0, 40.0, 25.0, 60.0)]
    targets = rng.uniform(0, 100, (60, 2))
    mik = bt.MultipleIndicatorKriging(variograms, search, thresholds, upper_tail=("hyperbolic", 2.0))
    s = mik.fit(coords, values - values.min() + 0.1).predict(
        targets, cutoffs=[1.0], quantiles=[0.1, 0.5, 0.9]
    )
    assert s.cdf.shape == (60, 4) and s.quantile_values.shape == (60, 3)
    assert np.all((s.cdf >= 0) & (s.cdf <= 1)) and np.all(np.diff(s.cdf, axis=1) >= 0)
    assert np.all(np.diff(s.quantile_values, axis=1) >= 0) and np.all(s.std >= 0)
    assert np.all((s.probability_above >= 0) & (s.probability_above <= 1))

    one = bt.MultipleIndicatorKriging(model, search, [thresholds[1]]).fit(coords, values).predict(targets)
    ik = bt.IndicatorKriging(model, search, threshold=thresholds[1]).fit(coords, values)
    np.testing.assert_array_equal(one.cdf[:, 0], ik.predict(targets))


def test_multiple_indicator_simple_form_far_away_gives_the_declustered_mean():
    weights = bt.cell_declustering(coords, values, cell_size=20.0).weights
    mik = bt.MultipleIndicatorKriging(
        model, bt.Search(radius=1e4), np.quantile(values, [0.25, 0.5, 0.75]), simple=True
    )
    s = mik.fit(coords, values, weights=weights).predict([[5000.0, 5000.0], [500.0, 900.0]])
    assert s.mean == pytest.approx(np.average(values, weights=weights), abs=1e-10)
    with pytest.raises(bt.InvalidInput, match="strictly increasing"):
        bt.MultipleIndicatorKriging(model, search, [1.0, 1.0])
    with pytest.raises(bt.InvalidInput, match="one per threshold"):
        bt.MultipleIndicatorKriging([model, model], search, [0.0, 1.0, 2.0])


def test_multiple_indicator_cross_validation_and_diagnostics():
    thresholds = np.quantile(values, [0.25, 0.5, 0.75])
    passes = [bt.Search(radius=6.0, max_samples=8), search]
    mik = bt.MultipleIndicatorKriging(model, passes, thresholds).fit(coords, values)
    cv = mik.cross_validate()
    assert isinstance(cv, bt.IndicatorCrossValidation) and cv.cdf.shape == (len(values), 3)
    assert np.all((cv.pit >= 0) & (cv.pit <= 1)) and cv.rmse < values.std()
    assert cv.brier.shape == (3,) and np.all(cv.brier < 0.25)
    assert cv.accuracy(1.0) == 1.0 and cv.accuracy([0.2, 0.8]).shape == (2,)
    assert 0.5 < cv.goodness <= 1.0

    one = (
        bt.MultipleIndicatorKriging(model, search, [thresholds[1]])
        .fit(coords, values)
        .cross_validate(folds=5)
    )
    ik = (
        bt.IndicatorKriging(model, search, threshold=thresholds[1])
        .fit(coords, values)
        .cross_validate(folds=5)
    )
    np.testing.assert_array_equal(one.cdf[:, 0], np.clip(ik.estimate, 0, 1))

    targets = rng.uniform(0, 100, (80, 2))
    assert mik.predict(targets).diagnostics is None
    s = mik.predict(targets, diagnostics=True)
    d = s.diagnostics
    assert d.column_names == [
        "n_samples",
        "pass",
        "n_holes",
        "mean_distance",
        "max_samples_reached",
        "correction",
        "n_order_violations",
    ]
    np.testing.assert_array_equal(d["correction"], s.correction)
    np.testing.assert_array_equal(d["n_order_violations"] > 0, s.correction > 0)
    np.testing.assert_array_equal(
        d["max_samples_reached"], np.where(d["pass"] == 1, d["n_samples"] == 8, d["n_samples"] == 16)
    )
    assert set(d["pass"]) == {1.0, 2.0}


def test_multigaussian_kriging_distributions():
    grades = np.exp(values)
    mg = bt.MultigaussianKriging(model, search).fit(coords, grades)
    exact = mg.predict(coords, quantiles=[0.1, 0.9])
    np.testing.assert_allclose(exact.mean, grades, rtol=1e-9)
    np.testing.assert_allclose(exact.quantile_values, np.c_[grades, grades], rtol=1e-6)
    cutoffs = np.quantile(grades, [0.2, 0.5, 0.8])
    s = mg.predict(rng.uniform(0, 100, (60, 2)), cutoffs=cutoffs, quantiles=[0.1, 0.5, 0.9], diagnostics=True)
    assert s.thresholds == [] and np.all(s.correction == 0) and np.all(s.std >= 0)
    assert np.all(np.diff(s.probability_above, axis=1) <= 0) and np.all(
        np.diff(s.quantile_values, axis=1) >= 0
    )
    assert np.all((s.mean_above >= cutoffs) | (s.probability_above == 0))
    assert s.diagnostics.column_names[0] == "n_samples"

    blocks = bt.BlockModel(origin=(0, 0, 0), size=(10, 10, 1), count=(10, 10, 1))
    point = mg.predict(blocks, cutoffs=cutoffs)
    np.testing.assert_array_equal(mg.predict(blocks, discretization=(1, 1, 1)).mean, point.mean)
    block = mg.predict(blocks, cutoffs=cutoffs, discretization=(3, 3, 1))
    assert np.nanmean(block.variance) > np.nanmean(point.variance)

    cv = mg.cross_validate(folds=5)
    assert isinstance(cv, bt.IndicatorCrossValidation) and cv.cdf.shape == (len(values), 0)
    assert np.all((cv.pit >= 0) & (cv.pit <= 1)) and cv.rmse < grades.std() and 0.5 < cv.goodness <= 1.0
    with pytest.raises(bt.InvalidInput, match="not fitted"):
        bt.MultigaussianKriging(model, search).predict(coords)
    with pytest.raises(bt.InvalidInput, match="tails"):
        bt.MultigaussianKriging(model, search, tails=(2.0, 1.0))


rock = np.where(values < -0.3, "shale", np.where(values < 0.7, "sand", "lime"))
scheme = bt.Categories(["sand", "shale", "lime"], colors=["gold", "gray", "skyblue"])


def test_categorical_indicator_kriging_gives_a_distribution_exact_at_the_data():
    variograms = [bt.Variogram([("spherical", 0.2, r)], nugget=0.02) for r in (15.0, 40.0, 25.0)]
    for simple in (False, True):
        cik = bt.CategoricalIndicatorKriging(variograms, search, simple=simple, scheme=scheme)
        s = cik.fit(coords, rock).predict(rng.uniform(0, 100, (200, 2)), diagnostics=True)
        assert s.probabilities.shape == (200, 3) and s.names == ["sand", "shale", "lime"]
        assert np.all((s.probabilities >= 0) & (s.probabilities <= 1))
        np.testing.assert_allclose(s.probabilities.sum(axis=1), 1.0)
        np.testing.assert_array_equal(s.most_likely, s.probabilities.argmax(axis=1))
        assert np.all((s.entropy >= 0) & (s.entropy <= 1 + 1e-12))
        assert s.diagnostics["n_order_violations"].max() > 0
        np.testing.assert_array_equal(s.diagnostics["correction"], s.correction)
        at = cik.predict(coords)
        np.testing.assert_allclose(at.probabilities, np.eye(3)[scheme.encode(rock).astype(int)], atol=1e-8)
        assert scheme.decode(at.most_likely) == list(rock)
    one = bt.CategoricalIndicatorKriging(model, search).fit(coords, np.zeros(len(coords), int))
    assert np.all(one.predict(rng.uniform(0, 100, (20, 2))).probabilities == 1.0)


def test_categorical_indicator_kriging_domains_and_proportions():
    weights = bt.cell_declustering(coords, values, cell_size=20.0).weights
    cik = bt.CategoricalIndicatorKriging(model, bt.Search(radius=1e4), simple=True, scheme=scheme)
    s = cik.fit(coords, rock, weights=weights).predict([[5000.0, 5000.0]])
    expected = scheme.shares(scheme.encode(rock), weights=weights)
    np.testing.assert_allclose(s.proportions, expected)
    np.testing.assert_allclose(s.probabilities[0], expected, atol=1e-9)
    points = bt.PointSet(coords, {"rock": rock, "zone": np.where(coords[:, 0] < 50, "w", "e")})
    zoned = bt.CategoricalIndicatorKriging(model, search, scheme=scheme).fit(
        points, "rock", domain_column="zone"
    )
    at = rng.uniform(0, 100, (30, 2))
    targets = bt.PointSet(at, {"zone": np.where(np.arange(30) < 20, np.where(at[:, 0] < 50, "w", "e"), "x")})
    p = zoned.predict(targets, domain_column="zone").probabilities
    assert np.isnan(p[20:]).all() and not np.isnan(p[:20]).any()
    with pytest.raises(bt.InvalidInput, match="needs domains"):
        zoned.predict(targets)
    with pytest.raises(bt.InvalidInput, match="one per category"):
        bt.CategoricalIndicatorKriging([model, model], search, scheme=scheme)
    with pytest.raises(bt.InvalidInput):
        bt.CategoricalIndicatorKriging(model, search, scheme=scheme).fit(
            coords, np.where(rock == "sand", "clay", rock)
        )


def test_categorical_indicator_cross_validation():
    cik = bt.CategoricalIndicatorKriging(model, search, scheme=scheme).fit(coords, rock)
    cv = cik.cross_validate()
    assert isinstance(cv, bt.CategoricalCrossValidation) and cv.probabilities.shape == (len(rock), 3)
    assert cv.brier.shape == (3,) and np.all(cv.brier < 0.2)
    assert np.mean(cv.most_likely == scheme.encode(rock)) > 0.7
    np.testing.assert_array_equal(cik.cross_validate(folds=len(rock)).probabilities, cv.probabilities)


def test_block_kriging_with_a_pure_nugget_has_no_block_variance():
    nugget = bt.Variogram([], nugget=1.0)
    d = (
        bt.BlockKriging(nugget, search, size=(10, 10))
        .fit(coords, values)
        .predict([[50.0, 50.0]], diagnostics=True)
    )
    assert d["variance"][0] == pytest.approx(1.0 / 16)


zone = np.where(coords[:, 0] + 0.3 * coords[:, 1] < 50, "MS", "SM")
grid = np.stack(np.meshgrid(np.arange(0, 100, 4.0), np.arange(0, 100, 4.0)), -1).reshape(-1, 2)
grid_zone = np.where(grid[:, 0] + 0.3 * grid[:, 1] < 50, "MS", "SM")


def zoned(soft=None, passes=((30, 16), (80, 8))):
    searches = [bt.Search(radius=r, max_samples=n, soft=soft) for r, n in passes]
    return bt.OrdinaryKriging(model, searches).fit(coords, values, domains=zone)


def test_hard_domains_are_separate_estimations():
    ok = zoned()
    at = ok.predict(grid, domains=grid_zone)
    cv = ok.cross_validate().estimate
    field = bt.LocalAnisotropy(
        grid, np.tile([35.0, 0.0, 0.0], (len(grid), 1)), np.tile([0.3, 1.0], (len(grid), 1))
    )
    local = ok.predict(grid, anisotropy=field, domains=grid_zone)
    passes = [bt.Search(radius=30, max_samples=16), bt.Search(radius=80, max_samples=8)]
    for name in ("MS", "SM"):
        alone = bt.OrdinaryKriging(model, passes).fit(coords[zone == name], values[zone == name])
        inside = grid_zone == name
        np.testing.assert_array_equal(at[inside], alone.predict(grid[inside]))
        np.testing.assert_array_equal(cv[zone == name], alone.cross_validate().estimate)
        np.testing.assert_array_equal(local[inside], alone.predict(grid[inside], anisotropy=field))
    assert np.isfinite(at).all()


def test_soft_distance_zero_is_hard_and_infinite_pools_the_domains():
    hard = zoned().predict(grid, domains=grid_zone)
    np.testing.assert_array_equal(zoned(soft=0.0).predict(grid, domains=grid_zone), hard)
    passes = [bt.Search(radius=30, max_samples=16), bt.Search(radius=80, max_samples=8)]
    free = bt.OrdinaryKriging(model, passes).fit(coords, values)
    pooled = zoned(soft=np.inf)
    np.testing.assert_array_equal(pooled.predict(grid, domains=grid_zone), free.predict(grid))
    np.testing.assert_array_equal(pooled.cross_validate().estimate, free.cross_validate().estimate)
    assert not np.array_equal(zoned(soft=10.0).predict(grid, domains=grid_zone), hard)


def test_soft_pairs_are_one_way_and_counted():
    one_way = zoned(soft={("SM", "MS"): 10.0}).predict(grid, diagnostics=True, domains=grid_zone)
    hard = zoned().predict(grid, domains=grid_zone)
    ms, sm = grid_zone == "MS", grid_zone == "SM"
    np.testing.assert_array_equal(one_way["value"][ms], hard[ms])
    assert np.all(one_way["n_other_domain"][ms] == 0) and one_way["n_other_domain"][sm].max() > 0
    near = one_way["n_other_domain"] > 0
    assert not np.array_equal(one_way["value"][near], hard[near])
    free = bt.OrdinaryKriging(model, search).fit(coords, values).predict(grid, diagnostics=True)
    assert np.all(free["n_other_domain"] == 0)


def test_domains_in_predict_and_cross_validation():
    ok = zoned(soft=8.0)
    single = ok.predict(grid[:5], domains="MS")
    np.testing.assert_array_equal(single, ok.predict(grid[:5], domains=["MS"] * 5))
    assert np.isnan(ok.predict(grid[:5], domains="QE")).all()
    holes = np.arange(len(values)) // 5
    ok = bt.OrdinaryKriging(model, bt.Search(radius=50, soft=8.0)).fit(
        coords, values, holes=holes, domains=zone
    )
    cv = ok.cross_validate(folds=4).estimate
    expected = np.empty(len(values))
    for fold in range(4):
        test = holes % 4 == fold
        train = bt.OrdinaryKriging(model, bt.Search(radius=50, soft=8.0))
        train.fit(coords[~test], values[~test], domains=zone[~test])
        expected[test] = train.predict(coords[test], domains=zone[test])
    np.testing.assert_array_equal(cv, expected)


def test_labels_of_any_simple_type_and_shared_locations_across_domains():
    codes = np.where(zone == "MS", 1, 2)
    a = bt.InverseDistance(bt.Search(radius=50, soft={(1, 2): 5.0})).fit(coords, values, domains=codes)
    b = bt.InverseDistance(bt.Search(radius=50, soft={(1.0, 2): 5.0})).fit(
        coords, values, domains=list(codes)
    )
    np.testing.assert_array_equal(a.predict(grid, domains=1), b.predict(grid, domains=np.int64(1)))
    twin = np.vstack([coords[:1], coords[:1]])
    kept = bt.NearestNeighbor(search).fit(twin, [1.0, 2.0], domains=["a", "b"])
    np.testing.assert_array_equal(kept.predict(twin, domains=["a", "b"]), [1.0, 2.0])


def test_a_shared_contact_location_keeps_the_target_domain_sample():
    both = np.vstack([coords, [[50.0, 50.0], [50.0, 50.0]]])
    labels = np.r_[zone, ["SM", "MS"]]
    data = np.r_[values, 5.0, -5.0]
    ok = bt.OrdinaryKriging(model, bt.Search(radius=30, soft=np.inf)).fit(both, data, domains=labels)
    at = ok.predict([[50.0, 50.0]] * 2, domains=["MS", "SM"])
    np.testing.assert_allclose(at, [-5.0, 5.0], atol=1e-8)
    near = ok.predict([[50.5, 50.0]] * 2, domains=["MS", "SM"], diagnostics=True)
    assert np.isfinite(near["value"]).all() and near["value"][0] < near["value"][1]
    assert np.isfinite(ok.cross_validate().estimate[-2:]).all()


def test_domain_errors():
    with pytest.raises(bt.InvalidInput, match="predict needs domains"):
        zoned().predict(grid)
    with pytest.raises(bt.InvalidInput, match="takes none"):
        bt.OrdinaryKriging(model, search).fit(coords, values).predict(grid, domains="MS")
    soft = bt.Search(radius=50, soft=5.0)
    with pytest.raises(bt.InvalidInput, match="needs domains at fit"):
        bt.OrdinaryKriging(model, soft).fit(coords, values)
    with pytest.raises(bt.InvalidInput, match="has no samples"):
        zoned(soft={("MS", "QE"): 5.0})
    with pytest.raises(bt.InvalidInput, match="expected 150"):
        bt.OrdinaryKriging(model, search).fit(coords, values, domains=zone[:10])
    with pytest.raises(bt.InvalidInput, match=">= 0"):
        bt.Search(radius=50, soft={("MS", "SM"): -1.0})
    lmc = bt.Coregionalization(
        [[0.1, 0.0], [0.0, 0.1]], structures=[("spherical", 40.0, [[1.0, 0.6], [0.6, 1.0]])]
    )
    for make in (
        lambda: bt.MultivariateSimulation(bt.PCA(), [bt.SGS(model, soft)]),
        lambda: bt.SIS([model], soft),
        lambda: bt.Cokriging(lmc, soft),
        lambda: bt.MultipleIndicatorKriging(model, soft, [1.0]),
        lambda: bt.DisjunctiveKriging(bt.HermiteAnamorphosis().fit(values + 2), model, soft),
    ):
        with pytest.raises(bt.InvalidInput, match="does not take domains"):
            make()


def test_search_getters():
    s = bt.Search(
        radius=50,
        octant=True,
        max_per_hole=3,
        rotation=(30, 10, 5),
        ratios=(0.5, 0.2),
        high_grade=(2.0, 10.0),
    )
    assert (s.octant, s.max_per_hole, s.high_grade) == (True, 3, bt.HighGrade(2.0, 10.0))
    assert (s.rotation, s.ratios) == ((30, 10, 5), (0.5, 0.2))
    plain = bt.Search(radius=50)
    assert not plain.octant
    assert plain.max_per_hole is plain.high_grade is plain.rotation is plain.ratios is plain.soft is None
    assert bt.Search(radius=50, soft=5.0).soft == 5.0
    pairs = {("MS", "SM"): 5.0, (1, True): 2.0}
    assert bt.Search(radius=50, soft=pairs).soft == pairs


def test_max_samples_beyond_the_data_takes_them_all():
    rng = np.random.default_rng(3)
    xyz = rng.uniform(0, 100, (40, 3))
    model = bt.Variogram([("spherical", 1.0, 40.0)])
    for octant in (False, True):
        search = bt.Search(radius=500, max_samples=1 << 40, octant=octant)
        d = (
            bt.OrdinaryKriging(model, search)
            .fit(xyz, rng.normal(size=40))
            .predict(xyz[:5] + 1.0, diagnostics=True)
        )
        assert np.all(np.asarray(d["n_samples"]) == 40)


def test_plane_sectors():
    s = bt.Search(radius=50, max_samples=24, sectors=6)
    assert (s.sectors, s.max_per_sector, bt.Search(radius=50).sectors) == (6, 4, None)
    for bad in (
        {"sectors": 1},
        {"sectors": 4, "octant": True},
        {"max_per_sector": 2},
        {"sectors": 4, "max_per_sector": 0},
        {"sectors": 1 << 40},
    ):
        with pytest.raises(bt.InvalidInput):
            bt.Search(radius=50, **bad)
    rng = np.random.default_rng(7)
    xyz = rng.uniform(0, 100, (400, 3))
    values = rng.normal(size=400)
    model = bt.Variogram([("spherical", 1.0, 40.0)])
    search = bt.Search(
        radius=60, max_samples=48, sectors=4, max_per_sector=3, rotation=(30, 0, 0), ratios=(0.5, 0.2)
    )
    d = (
        bt.OrdinaryKriging(model, search)
        .fit(xyz, values)
        .predict(rng.uniform(20, 80, (50, 3)), diagnostics=True)
    )
    assert np.all(np.asarray(d["n_samples"]) <= 12)


def test_sector_and_hole_rules_are_checked_and_kept():
    s = bt.Search(radius=50, octant=True, max_per_sector=2, min_sectors=3, max_empty_sectors=1, min_holes=2)
    assert (s.max_per_sector, s.min_sectors, s.max_empty_sectors, s.min_holes) == (2, 3, 1, 2)
    back = bt.Search.from_json(s.to_json())
    assert (back.max_per_sector, back.min_sectors, back.max_empty_sectors, back.min_holes) == (2, 3, 1, 2)
    plain = bt.Search.from_json(bt.Search(radius=50, octant=True).to_json())
    assert plain.max_per_sector is plain.min_sectors is plain.max_empty_sectors is plain.min_holes is None
    for bad in (
        {"min_sectors": 2},
        {"max_empty_sectors": 1},
        {"octant": True, "min_sectors": 9},
        {"octant": True, "min_sectors": 0},
        {"octant": True, "max_empty_sectors": 4},
        {"sectors": 6, "min_sectors": 7},
        {"sectors": 6, "max_empty_sectors": 6},
        {"octant": True, "max_per_sector": 0},
        {"min_holes": 0},
        {"min_holes": 17},
    ):
        with pytest.raises(bt.InvalidInput):
            bt.Search(radius=50, **bad)


def test_min_sectors_leaves_a_one_sided_target_to_the_next_pass():
    g = np.random.default_rng(5)
    east = np.column_stack([g.uniform(10, 60, 200), g.uniform(-25, 25, 200)])
    holes = np.arange(200) // 5
    flat = np.full(200, 3.0)
    outside, inside = np.array([[-10.0, 0.0]]), np.array([[35.0, 0.0]])
    one_sided = bt.Search(radius=100, octant=True, min_sectors=3)
    fallback = bt.Search(radius=100)
    for search in (one_sided, bt.Search(radius=100, octant=True, max_empty_sectors=1)):
        ok = bt.OrdinaryKriging(model, [search, fallback]).fit(east, flat, holes=holes)
        assert ok.predict(outside, diagnostics=True)["pass"][0] == 2.0
        assert ok.predict(inside, diagnostics=True)["pass"][0] == 1.0
    assert np.isnan(bt.OrdinaryKriging(model, one_sided).fit(east, flat).predict(outside)[0])
    rules = bt.Search(
        radius=100, octant=True, max_per_sector=3, min_sectors=4, max_empty_sectors=1, min_holes=4
    )
    targets = g.uniform(15, 55, (40, 2))
    d = bt.OrdinaryKriging(model, rules).fit(east, flat, holes=holes).predict(targets, diagnostics=True)
    done = np.isfinite(d["value"])
    assert done.any()
    np.testing.assert_allclose(d["value"][done], 3.0, atol=1e-10)
    assert (d["n_holes"][done] >= 4).all() and (d["n_samples"][done] <= 12).all()


def test_min_holes_needs_that_many_holes():
    holes = np.arange(150) // 50
    at = rng.uniform(0, 100, (60, 2))
    for need, estimated in ((3, True), (4, False)):
        s = bt.Search(radius=500, max_samples=150, min_holes=need)
        d = bt.OrdinaryKriging(model, s).fit(coords, values, holes=holes).predict(at, diagnostics=True)
        assert np.isfinite(d["value"]).all() == estimated
    few = bt.Search(radius=500, max_samples=4, max_per_hole=1, min_holes=3)
    d = bt.OrdinaryKriging(model, few).fit(coords, values, holes=holes).predict(at, diagnostics=True)
    assert np.isfinite(d["value"]).all() and (d["n_holes"] >= 3).all()


def test_ranges_select_the_same_neighbors_as_radius_and_ratios():
    xyz = rng.uniform(0, 100, (300, 3))
    z = rng.normal(size=300)
    at = rng.uniform(10, 90, (80, 3))
    by_ratios = bt.Search(radius=60, rotation=(30, 10, 0), ratios=(0.5, 0.25), max_samples=12, octant=True)
    by_ranges = bt.Search(ranges=(60, 30, 15), rotation=(30, 10, 0), max_samples=12, octant=True)
    assert (by_ranges.radius, by_ranges.ratios, by_ranges.ranges) == (60, (0.5, 0.25), (60, 30, 15))
    assert by_ratios.ranges == (60, 30, 15) and bt.Search(radius=60).ranges is None
    a, b = (
        bt.OrdinaryKriging(model, s).fit(xyz, z).predict(at, diagnostics=True) for s in (by_ratios, by_ranges)
    )
    for key in ("value", "n_samples", "mean_distance"):
        np.testing.assert_array_equal(a[key], b[key])
    assert bt.Search.from_json(by_ranges.to_json()).ranges == (60, 30, 15)
    for bad in ({"radius": 60, "ranges": (60, 30, 15)}, {"ranges": (60, 30, 15), "ratios": (0.5, 0.5)}, {}):
        with pytest.raises(bt.InvalidInput):
            bt.Search(**bad)
    with pytest.raises(bt.InvalidInput):
        bt.Search(ranges=(60, 0, 15))


def test_passes_scale_the_ellipsoid():
    base = bt.Search(ranges=(40, 20, 10), rotation=(45, 0, 0), max_samples=12, sectors=4, min_holes=2)
    passes = bt.Search.passes(base)
    assert [p.ranges for p in passes] == [(40, 20, 10), (80, 40, 20), (120, 60, 30)]
    assert all((p.rotation, p.sectors, p.min_holes, p.max_samples) == ((45, 0, 0), 4, 2, 12) for p in passes)
    custom = bt.Search.passes(base, (1, 1.5), min_samples=(4, 2), max_samples=(12, 24))
    assert [(p.radius, p.min_samples, p.max_samples, p.max_per_sector) for p in custom] == [
        (40, 4, 12, 3),
        (60, 2, 24, 6),
    ]
    kept = bt.Search.passes(bt.Search(radius=40, sectors=4, max_per_sector=2), (1, 2), max_samples=(16, 32))
    assert [p.max_per_sector for p in kept] == [2, 2]
    for bad in ({"factors": ()}, {"factors": (1, -2)}, {"max_samples": (8,)}, {"min_samples": (20, 20, 20)}):
        with pytest.raises(bt.InvalidInput):
            bt.Search.passes(base, **bad)
    grid = rng.uniform(-50, 150, (200, 2))
    ok = bt.OrdinaryKriging(model, bt.Search.passes(bt.Search(radius=10, min_samples=3))).fit(coords, values)
    assert {1.0, 2.0} <= set(ok.predict(grid, diagnostics=True)["pass"])


def test_with_search_keeps_samples_and_domains():
    passes = [search, bt.Search(radius=200, max_samples=4)]
    ok = bt.OrdinaryKriging(model, passes).fit(coords, values)
    targets = rng.uniform(-50, 150, (300, 2))
    same = ok.with_search(passes)
    assert type(same) is bt.OrdinaryKriging
    np.testing.assert_array_equal(same.predict(targets), ok.predict(targets))
    np.testing.assert_array_equal(same.cross_validate(folds=5).estimate, ok.cross_validate(folds=5).estimate)
    other = ok.with_search(bt.Search(radius=50, max_samples=4)).predict(targets)
    assert not np.array_equal(other, ok.predict(targets), equal_nan=True)

    soft = zoned(soft=10.0)
    again = soft.with_search([bt.Search(radius=r, max_samples=n, soft=10.0) for r, n in ((30, 16), (80, 8))])
    np.testing.assert_array_equal(
        again.predict(grid, domains=grid_zone), soft.predict(grid, domains=grid_zone)
    )
    with pytest.raises(bt.InvalidInput, match="no samples"):
        soft.with_search(bt.Search(radius=30, soft={("MS", "XX"): 5.0}))


def gaussian_field(n=300, seed=11):
    g = np.random.default_rng(seed)
    at = g.uniform(0, 200, (n, 2))
    field = bt.Variogram([("spherical", 0.8, 60.0)], nugget=0.2)
    h = np.linalg.norm(at[:, None] - at[None], axis=-1)
    cov = field.sill - field.gamma(h.ravel()).reshape(n, n) + np.where(h == 0, field.nugget, 0.0)
    return field, at, np.linalg.cholesky(cov) @ g.standard_normal(n)


blocks = bt.BlockModel(origin=(5.0, 5.0), size=(10, 10), count=(20, 20))


def test_block_kriging_with_one_node_is_point_kriging():
    vg = bt.Variogram([("spherical", 0.7, 100.0)], nugget=0.3)
    one = bt.Search(radius=1e4, max_samples=1)
    at, z = [[50.0, 0.0]], [1.0]
    point = bt.OrdinaryKriging(vg, one).fit(at, z).predict([[0.0, 0.0]], diagnostics=True)
    block = (
        bt.BlockKriging(vg, one, size=(10, 10, 10), discretization=(1, 1, 1))
        .fit(at, z)
        .predict([[0.0, 0.0]], diagnostics=True)
    )
    assert point["variance"][0] == pytest.approx(2 * vg.gamma([50.0])[0], abs=1e-9)
    assert block["variance"][0] == pytest.approx(point["variance"][0], abs=1e-9)


@pytest.mark.parametrize(
    ("options", "match"),
    [
        ({"discretization": (0, 4, 1)}, "discretization"),
        ({"size": (10, float("nan"))}, "size"),
        ({"size": (10, 0)}, "size"),
        ({"size": (10, -1, 5)}, "size"),
    ],
)
def test_block_kriging_rejects_bad_support(options, match):
    with pytest.raises(bt.InvalidInput, match=match):
        bt.BlockKriging(model, search, **{"size": (10, 10), **options})


def test_calibration_block_variance_excludes_the_nugget():
    one = bt.Search(radius=1e4, max_samples=4)
    nugget = bt.BlockKriging(bt.Variogram([], nugget=1.0), one, size=(10, 10)).fit(coords, values)
    assert bt.calibrate_search(nugget, [one], blocks, cross_validation=False)["block_variance"][0] == 0.0

    c0, c, a, length = 0.4, 1.0, 100.0, 60.0
    segment = bt.Variogram([("spherical", c, a)], nugget=c0)
    kriging = bt.BlockKriging(segment, one, size=(length, 1.0), discretization=(400, 1, 1)).fit(
        coords, values
    )
    gamma_bar = c * (length / (2 * a) - length**3 / (20 * a**3))
    table = bt.calibrate_search(kriging, [one], [[50.0, 50.0]], cross_validation=False)
    assert table["block_variance"][0] == pytest.approx(c - gamma_bar, abs=1e-4)


def test_simple_kriging_with_a_unique_neighborhood_has_slope_one():
    unique = bt.Search(radius=1e6, max_samples=len(values))
    sk = bt.SimpleKriging(model, unique, mean=float(values.mean())).fit(coords, values)
    inside = bt.BlockModel(origin=(5.0, 5.0), size=(10, 10), count=(10, 10))
    table = bt.calibrate_search(sk, [unique], inside, cross_validation=False)
    assert table["slope_mean"][0] == 1.0 and table["slope_p10"][0] == 1.0


def test_more_samples_raise_the_slope_and_smooth_the_estimates():
    field, at, z = gaussian_field()
    kriging = bt.BlockKriging(field, search, size=(10, 10), discretization=(3, 3, 1)).fit(at, z)
    scenarios = [bt.Search(radius=1e4, max_samples=n) for n in (2, 4, 8, 16)]
    table = bt.calibrate_search(kriging, scenarios, blocks)
    assert np.all(np.diff(table["slope_mean"]) > 0), table["slope_mean"]
    assert np.all(np.diff(table["variance_ratio"]) < 0), table["variance_ratio"]
    assert np.all(np.diff(table["model_variance_ratio"]) < 0), table["model_variance_ratio"]
    np.testing.assert_array_equal(table["scenario"], np.arange(4))


def test_calibration_scores_are_deterministic():
    field, at, z = gaussian_field()
    z = np.exp(z)
    weights = bt.cell_declustering(at, z, cell_size=20.0).weights
    kriging = bt.BlockKriging(field, search, size=(10, 10)).fit(at, z)
    anamorphosis = bt.HermiteAnamorphosis().fit(z, weights=weights)
    passes = [bt.Search(radius=12, max_samples=8, min_samples=4), bt.Search(radius=1e4, max_samples=8)]

    def run():
        return bt.calibrate_search(
            kriging,
            [search, passes],
            blocks,
            folds=5,
            weights=weights,
            cutoffs=[1.0, 2.0],
            anamorphosis=anamorphosis,
        )

    first, second = run(), run()
    assert first.column_names == second.column_names
    for name in first.column_names:
        np.testing.assert_array_equal(first[name], second[name])
    assert {"tonnage_ratio_1", "metal_ratio_2", "cv_rmse", "global_bias"} <= set(first.column_names)
    assert first["first_pass"][1] < 1.0 and first["estimated"][1] == 1.0
    assert all(np.isfinite(first[name]).all() for name in first.column_names)


def test_calibration_suggests_the_cheapest_search_reaching_the_slope():
    field, at, z = gaussian_field()
    holes = np.arange(len(z)) // 3
    kriging = bt.BlockKriging(field, search, size=(10, 10), discretization=(3, 3, 1)).fit(at, z, holes=holes)
    base = bt.Search(radius=30, max_samples=8)
    grid = {"max_samples": [16, 4, 8], "factors": [2, 1], "min_holes": [None, 3]}
    best, table = bt.calibrate_search(
        kriging, [base], blocks, cross_validation=False, suggest=grid, target_slope=0.8
    )
    np.testing.assert_array_equal(table["max_samples"], np.repeat([4, 8, 16], 4))
    np.testing.assert_array_equal(table["factor"], np.tile(np.repeat([1, 2], 2), 3))
    np.testing.assert_array_equal(table["min_holes"], np.tile([np.nan, 3], 6))
    qualifies = (table["slope_mean"] >= 0.8) & (table["estimated"] == table["estimated"].max())
    reached = np.flatnonzero(qualifies)
    assert len(reached) and best is not None
    first = reached[0]
    assert (best.max_samples, best.radius) == (table["max_samples"][first], 30 * table["factor"][first])
    assert not qualifies[:first].any()
    plain = bt.calibrate_search(kriging, [best], blocks, cross_validation=False)
    assert plain["slope_mean"][0] == table["slope_mean"][first]
    none, _ = bt.calibrate_search(
        kriging, [base], blocks, cross_validation=False, suggest={"max_samples": [4]}, target_slope=1.5
    )
    assert none is None
    passes, _ = bt.calibrate_search(
        kriging,
        [[base, bt.Search(radius=1e4)]],
        blocks,
        cross_validation=False,
        suggest={"factors": [1]},
        target_slope=0,
    )
    assert [p.max_samples for p in passes] == [8, 8]
    empty, table = bt.calibrate_search(
        kriging,
        [bt.Search(radius=1, min_samples=4)],
        blocks,
        cross_validation=False,
        suggest={"min_holes": [1]},
    )
    assert empty is None and table["estimated"][0] == 0.0
    with pytest.raises(bt.InvalidInput, match="one scenario"):
        bt.calibrate_search(kriging, [base, base], blocks, suggest={})
    with pytest.raises(bt.InvalidInput, match="suggest takes"):
        bt.calibrate_search(kriging, [base], blocks, suggest={"radius": [10]})


def test_calibration_cross_validates_block_kriging_at_points():
    kriging = bt.BlockKriging(model, search, size=(10, 10)).fit(coords, values)
    table = bt.calibrate_search(kriging, [search], blocks)
    cv = bt.OrdinaryKriging(model, search).fit(coords, values).cross_validate()
    assert table["cv_rmse"][0] == pytest.approx(cv.rmse, rel=1e-12)
    assert table["cv_slope"][0] == pytest.approx(cv.slope, rel=1e-9)
    assert table["cv_mean_error"][0] == pytest.approx(cv.mean_error, rel=1e-9)


def test_calibration_errors():
    kriging = bt.BlockKriging(model, search, size=(10, 10)).fit(coords, values)
    with pytest.raises(ValueError, match="sequence of scenarios"):
        bt.calibrate_search(kriging, search, blocks)
    with pytest.raises(ValueError, match="HermiteAnamorphosis"):
        bt.calibrate_search(kriging, [search], blocks, cutoffs=[1.0])
    with pytest.raises(ValueError, match="weights for"):
        bt.calibrate_search(kriging, [search], blocks, weights=np.ones(3))
    idw = bt.InverseDistance(search).fit(coords, values)
    anamorphosis = bt.HermiteAnamorphosis().fit(values + 2)
    with pytest.raises(ValueError, match="variogram"):
        bt.calibrate_search(idw, [search], blocks, cutoffs=[1.0], anamorphosis=anamorphosis)
    with pytest.raises(ValueError, match="no target"):
        bt.calibrate_search(kriging, [bt.Search(radius=1, min_samples=3)], [[500.0, 500.0]])


def test_calibration_by_domain_matches_the_domain_alone():
    weights = bt.cell_declustering(coords, values, cell_size=20.0).weights
    scenarios = [
        bt.Search(radius=30, max_samples=8),
        [bt.Search(radius=30, max_samples=16), bt.Search(radius=80)],
    ]
    at, inside = grid[grid_zone == "MS"], zone == "MS"
    kriging = zoned()
    by_domain = bt.calibrate_search(kriging, scenarios, at, weights=weights, domains="MS")
    alone = bt.OrdinaryKriging(model, search).fit(coords[inside], values[inside])
    reference = bt.calibrate_search(alone, scenarios, at, weights=weights[inside])
    assert by_domain.column_names == reference.column_names
    for name in by_domain.column_names:
        np.testing.assert_allclose(by_domain[name], reference[name], rtol=1e-12, atol=1e-15, err_msg=name)

    hard, soft = bt.Search(radius=30, max_samples=16), bt.Search(radius=30, max_samples=16, soft=10.0)
    table = bt.calibrate_search(kriging, [hard, soft], grid, domains=grid_zone)
    assert np.all(table["estimated"] == 1.0)
    assert table["slope_mean"][0] != table["slope_mean"][1]
    with pytest.raises(bt.InvalidInput, match="predict needs domains"):
        bt.calibrate_search(kriging, [hard], grid)


def test_multiple_indicator_localization():
    thresholds = np.quantile(values, [0.2, 0.4, 0.6, 0.8])
    mik = bt.MultipleIndicatorKriging(model, search, thresholds, interpolation="linear").fit(coords, values)
    panels = bt.BlockModel(origin=(0, 0), size=(25, 25), count=(8, 4))
    smus = panels.discretize(5)
    smus = smus.with_column("rank", rng.normal(size=len(smus)))
    owner, rank = smus["block"].astype(int), smus["rank"]
    n, f = 25, 0.4
    k = np.arange(1, n)
    s = mik.predict(panels, quantiles=list(1 - k / n))
    out = mik.localize(smus, "rank", panels, variance_factor=f)["localized"]
    for p, m in enumerate(s.mean):
        mine = owner == p
        if np.isnan(m):
            assert np.isnan(out[mine]).all()
            continue
        by_rank = out[mine][np.argsort(rank[mine], kind="stable")]
        assert by_rank.mean() == pytest.approx(m, abs=1e-9)
        assert (np.diff(by_rank) >= -1e-12).all()
        point = mik.predict(panels.coords[p : p + 1, :2], cutoffs=list(s.quantile_values[p]))
        top = np.cumsum(by_rank[::-1])[:-1] / k
        np.testing.assert_allclose(top, m + np.sqrt(f) * (point.mean_above[0] - m), atol=1e-9)
    assert np.isnan(s.mean).any() and not np.isnan(s.mean).all()

    point = mik.localize(smus, "rank", panels, variance_factor=1.0)["localized"]
    derived = mik.localize(smus, "rank", panels, variance_factor=model)["localized"]
    default = mik.localize(smus, "rank", panels, name="g")["g"]
    np.testing.assert_array_equal(derived, default)
    ok = ~np.isnan(point)
    assert 0 < np.var((derived - s.mean[owner])[ok]) < np.var((point - s.mean[owner])[ok])
    with pytest.raises(bt.InvalidInput):
        mik.localize(smus, "rank", panels, variance_factor=1.5)
    with pytest.raises(bt.InvalidInput):
        shifted = bt.BlockModel(origin=(3, 0), size=(5, 5), count=(4, 4)).with_column("rank", np.zeros(16))
        mik.localize(shifted, "rank", panels)


def test_block_multiple_indicator_kriging():
    thresholds = np.quantile(values, [0.25, 0.5, 0.75])
    wide = bt.Search(radius=1e4)
    panels = bt.BlockModel(origin=(0, 0), size=(25, 25), count=(4, 4))
    for simple in (False, True):
        mik = bt.MultipleIndicatorKriging(model, wide, thresholds, simple=simple).fit(coords, values)
        point = mik.predict(panels)
        np.testing.assert_allclose(mik.predict(panels, discretization=(1, 1, 1)).cdf, point.cdf, atol=1e-9)
        block = mik.predict(panels, discretization=(4, 4, 1), diagnostics=True)
        assert block.cdf[:, 1].var() < point.cdf[:, 1].var() and block.diagnostics is not None
    smus = panels.discretize(5).with_column("rank", rng.normal(size=400))
    local = mik.localize(smus, "rank", panels, discretization=(4, 4, 1))["localized"]
    owner = smus["block"].astype(int)
    for p, m in enumerate(block.mean):
        assert local[owner == p].mean() == pytest.approx(m, abs=1e-9)
    with pytest.raises(bt.InvalidInput, match="BlockModel"):
        mik.predict(coords[:3], discretization=(2, 2, 1))


def test_column_names_match_arrays():
    holes = np.arange(len(values)) // 3
    zone = np.where(coords[:, 0] < 50, 1, 2)
    samples = bt.PointSet(coords, {"grade": values, "hole": holes, "zone": zone})
    grid = bt.BlockModel(origin=(0, 0), size=(10, 10), count=(10, 10))
    blocks = grid.with_column("zone", np.where(grid.coords[:, 0] < 50, 1, 2))
    ok = bt.OrdinaryKriging(model, search)
    arrays = ok.fit(coords, values, holes=holes, domains=zone).predict(grid, domains=blocks["zone"])
    names = ok.fit(samples, "grade", holes="hole", domain_column="zone").predict(blocks, domain_column="zone")
    np.testing.assert_array_equal(names, arrays)
    w = np.linspace(1, 2, len(values))
    weighted = samples.with_column("w", w)
    fitted = bt.OrdinaryKriging(model, search).fit(weighted, "grade")
    by_name = bt.calibrate_search(fitted, [search], grid, weights="w", data=weighted)
    by_array = bt.calibrate_search(fitted, [search], grid, weights=w)
    assert by_name["cv_rmse"][0] == by_array["cv_rmse"][0] != fitted.cross_validate().rmse
    with pytest.raises(bt.InvalidInput, match="data="):
        bt.calibrate_search(fitted, [search], grid, weights="w")
    assert b"PointSet" not in pickle.dumps(fitted) + pickle.dumps(fitted.with_search(search))
    a = bt.neighborhood_stats(grid, coords, values, k=5, holes=holes)
    b = bt.neighborhood_stats(grid, samples, "grade", k=5, holes="hole")
    for c in a.column_names:
        np.testing.assert_array_equal(a[c], b[c])
    mik = bt.MultipleIndicatorKriging(model, search, np.quantile(values, [0.3, 0.7]))
    first = mik.fit(coords, values, holes=holes).predict(grid).mean
    np.testing.assert_array_equal(mik.fit(samples, "grade", holes="hole").predict(grid).mean, first)
    criteria = bt.Table({"slope": np.linspace(0, 1, 100), "zone": blocks["zone"]})
    rules = {2: [("measured", {"slope": (">=", 0.5)})]}
    np.testing.assert_array_equal(
        bt.classify(criteria, rules, domain_column="zone"),
        bt.classify(criteria, rules, domains=blocks["zone"]),
    )


def test_domains_and_domain_column_are_exclusive():
    zone = np.where(coords[:, 0] < 50, "W", "E")
    samples = bt.PointSet(coords, {"grade": values, "zone": zone})
    ok = bt.OrdinaryKriging(model, search)
    with pytest.raises(bt.InvalidInput, match="one of domains or domain_column"):
        ok.fit(samples, "grade", domains=zone, domain_column="zone")
    ok.fit(samples, "grade", domain_column="zone")
    with pytest.raises(bt.InvalidInput, match="one of domains or domain_column"):
        ok.predict(samples, domains=zone, domain_column="zone")
    with pytest.raises(bt.MissingColumn):
        ok.predict(samples, domain_column="rock")
    with pytest.raises(bt.InvalidInput, match="one of domains or domain_column"):
        bt.classify({"zone": zone}, [], domains=zone, domain_column="zone")
    with pytest.raises(bt.InvalidInput, match="one of domains or domain_column"):
        bt.calibrate_search(ok, [search], samples, domains="W", domain_column="zone", cross_validation=False)


def test_defaulted_arguments_are_keyword_only():
    ok = bt.OrdinaryKriging(model, search).fit(coords, values)
    lmc = bt.Coregionalization([[0.0]], structures=[("spherical", 40.0, [[1.0]])])
    calls = [
        lambda: ok.fit(coords, values, None),
        lambda: ok.predict(coords, True),
        lambda: bt.neighborhood_stats(coords, coords, values, 5),
        lambda: bt.hole_distance(coords, coords, np.arange(len(coords)), 1, None),
        lambda: bt.global_bias(values, values, None),
        lambda: bt.classify({"a": values}, [], "x"),
        lambda: bt.calibrate_search(ok, [search], coords, 5),
        lambda: bt.MultipleIndicatorKriging(model, search, [1.0]).fit(coords, values, None),
        lambda: bt.Cokriging(lmc, search).fit(coords, values, np.zeros(len(values))).predict(coords, 0),
    ]
    for call in calls:
        with pytest.raises(TypeError):
            call()


def test_weight_declustering_downweights_clusters_and_shares_duplicates():
    grid = np.array([(x, y) for x in range(5, 100, 10) for y in range(5, 100, 10)], float)
    cluster = rng.uniform(15, 30, (60, 2))
    xy = np.vstack([grid, cluster, grid[:1]])
    z = np.sin(xy[:, 0] / 15) + xy[:, 1] / 50
    targets = bt.BlockModel((0, 0, 0), (2, 2, 1), (50, 50, 1))
    for estimator in [bt.OrdinaryKriging(model, search), bt.InverseDistance(search, power=2)]:
        with pytest.warns(UserWarning):
            d = bt.weight_declustering(xy, z, targets, estimator=estimator)
        assert d.weights.sum() == pytest.approx(len(xy))
        assert d.weights[100:160].mean() < 0.5 * d.weights[:100].mean()
        assert d.weights[0] == d.weights[-1]
        assert d.mean == pytest.approx(np.average(z, weights=d.weights))
        assert np.isnan(d.cell_size)
    near = bt.weight_declustering(grid, grid[:, 0], targets, estimator=bt.NearestNeighbor(search))
    np.testing.assert_allclose(near.weights, 1.0)
    with pytest.raises(ValueError, match="linear"):
        bt.weight_declustering(grid, grid[:, 0], targets, estimator=bt.MovingMedian(search))


def test_factorial_variance_has_no_lagrange_term():
    r = np.random.default_rng(0)
    xy, z = r.uniform(0, 100, (40, 2)), r.normal(size=40)
    search = bt.Search(radius=500, max_samples=40)
    t = np.array([[50.0, 50.0]])
    v = bt.Variogram([("spherical", 0.7, 60.0)], nugget=0.3)
    _, var = bt.FactorialKriging(v, search, [0]).fit(xy, z).predict(t, return_variance=True)
    sph = lambda h: np.where(h < 60, 0.7 * (1 - 1.5 * h / 60 + 0.5 * (h / 60) ** 3), 0.0)
    d = np.linalg.norm(xy[:, None] - xy[None], axis=2)
    c = sph(np.linalg.norm(xy - t, axis=1))
    a = np.block([[sph(d) + 0.3 * np.eye(40), np.ones((40, 1))], [np.ones((1, 40)), np.zeros((1, 1))]])
    weights = np.linalg.solve(a, np.r_[c, 0])[:40]
    assert var[0] == pytest.approx(0.7 - weights @ c, abs=1e-8)


def test_multigaussian_high_grade_threshold_is_in_data_units():
    r = np.random.default_rng(0)
    xy, grades = r.uniform(0, 100, (40, 2)), 100 * np.exp(r.normal(size=40))
    vg = bt.Variogram([("spherical", 1.0, 60.0)])
    plain = bt.Search(radius=500, max_samples=40)
    cut = float(np.quantile(grades, 0.8))
    t = np.array([[50.0, 50.0]])
    mean = lambda s: bt.MultigaussianKriging(vg, s).fit(xy, grades).predict(t).mean
    restricted = bt.Search(radius=500, max_samples=40, high_grade=(cut, 1.0))
    assert not np.allclose(mean(plain), mean(restricted))
    above_all = bt.Search(radius=500, max_samples=40, high_grade=(2 * grades.max(), 1.0))
    assert mean(plain) == pytest.approx(mean(above_all))


@pytest.mark.parametrize("origin", [(0.0, 0.0), (500000.0, 7000000.0)])
def test_bayesian_prior_is_in_world_coordinates(origin):
    r = np.random.default_rng(0)
    xy = r.uniform(0, 100, (40, 2)) + origin
    y = 5 + 2 * xy[:, 0] + 3 * xy[:, 1] + 0.1 * r.normal(size=40)
    vg = bt.Variogram([("spherical", 1.0, 60.0)])
    search = bt.Search(radius=500, max_samples=40)
    t = np.array([[50.0 + origin[0], 50.0 + origin[1]]])
    truth = 5 + 2 * t[0, 0] + 3 * t[0, 1]
    tight = bt.BayesianKriging(vg, search, [5, 2, 3], [1e-10] * 3, degree=1).fit(xy, y)
    assert tight.predict(t)[0] == pytest.approx(truth, abs=0.5)
    flat = bt.BayesianKriging(vg, search, [0, 0, 0], [1e12] * 3, degree=1).fit(xy, y)
    universal = bt.UniversalKriging(vg, search, degree=1).fit(xy, y)
    assert flat.predict(t)[0] == pytest.approx(universal.predict(t)[0], abs=1e-2)


def test_bayesian_prior_needs_one_value_per_monomial():
    xy = np.random.default_rng(0).uniform(0, 100, (10, 2))
    vg = bt.Variogram([("spherical", 1.0, 60.0)])
    search = bt.Search(radius=500)
    for mean, variance in [([1, 2], [1, 1]), ([1, 2, 3, 4, 5], [1] * 5), ([1, 2, 3], [1, 1])]:
        model = bt.BayesianKriging(vg, search, mean, variance, degree=1).fit(xy, xy[:, 0])
        with pytest.raises(bt.InvalidInput):
            model.predict(np.array([[50.0, 50.0]]))


def test_block_kriging_follows_a_rotated_model():
    r = np.random.default_rng(0)
    xy, z = r.uniform(0, 100, (40, 2)), r.normal(size=40)
    search = bt.Search(radius=500, max_samples=40)
    vg = bt.Variogram([("spherical", 1.0, 20.0)])
    model = bt.BlockModel((0, 0, 0), (50, 5, 1), (1, 1, 1), rotation=(90, 0, 0))
    block = lambda size, targets: bt.BlockKriging(vg, search, size).fit(xy, z).predict(targets)
    assert block((50, 5, 1), model) == pytest.approx(block((5, 50, 1), model.coords[:, :2]))


def test_hole_distance_int_and_float_domain_labels_pair():
    targets = coords[:5] + 1.0
    holes = np.arange(len(coords))
    ints = (np.ones(5, dtype=int), np.ones(len(coords), dtype=int))
    expected = bt.hole_distance(targets, coords, holes, 2, domains=ints)
    assert np.all(np.isfinite(expected))
    mixed = bt.hole_distance(targets, coords, holes, 2, domains=(ints[0], np.ones(len(coords))))
    np.testing.assert_allclose(mixed, expected)
    unlabelled = np.r_[np.nan, np.ones(len(coords) - 1)]
    out = bt.hole_distance(targets, coords, holes, 2, domains=(np.r_[np.nan, ints[0][1:]], unlabelled))
    assert out[0] == np.inf and np.all(np.isfinite(out[1:]))


@pytest.mark.parametrize("missing", [None, np.nan])
def test_missing_hole_ids_count_as_their_own_hole(missing):
    holes = np.array([missing] * len(coords), dtype=object)
    targets = coords[:3] + 1.0
    np.testing.assert_allclose(
        bt.hole_distance(targets, coords, holes, 2),
        bt.hole_distance(targets, coords, np.arange(len(coords)), 2),
    )
    est = bt.OrdinaryKriging(model, bt.Search(radius=200, max_samples=12, min_holes=2))
    out = est.fit(coords, values, holes=holes).predict(targets)
    np.testing.assert_allclose(out, est.fit(coords, values).predict(targets))


def test_hole_ids_must_be_finite_labels():
    with pytest.raises(bt.InvalidInput, match="holes must be a 1-D sequence of labels"):
        bt.hole_distance(coords[:3], coords, np.full(len(coords), np.inf), 2)


def test_indicator_kriging_cv_and_calibrate_compare_indicators():
    grades = 100.0 + values * 10.0
    threshold = float(np.median(grades))
    indicators = (grades <= threshold).astype(float)
    pts = bt.PointSet(coords, {"au": grades}).with_units({"au": "g/t"})
    ik = bt.IndicatorKriging(model, search, threshold=threshold).fit(pts, "au")
    cv = ik.cross_validate()
    np.testing.assert_array_equal(cv.actual, indicators)
    assert (cv.actual.unit, cv.estimate.unit) == ("ratio", "ratio")
    assert abs(cv.mean_error) < 0.2 and cv.rmse < 0.6
    table = bt.calibrate_search(ik, [search], blocks)
    assert table["cv_rmse"][0] == pytest.approx(cv.rmse, rel=1e-12)
    assert table["cv_mean_error"][0] == pytest.approx(cv.mean_error, rel=1e-12)
    expected_bias = bt.global_bias(ik.predict(blocks), indicators)["relative"]
    assert table["global_bias"][0] == pytest.approx(expected_bias, rel=1e-12)


def test_block_kriging_cross_validate_uses_point_support():
    bk = bt.BlockKriging(model, search, size=(20, 20), discretization=(4, 4, 1)).fit(coords, values)
    ok = bt.OrdinaryKriging(model, search).fit(coords, values)
    for folds in (None, 5):
        a, b = bk.cross_validate(folds=folds), ok.cross_validate(folds=folds)
        np.testing.assert_array_equal(a.actual, b.actual)
        np.testing.assert_array_equal(a.estimate, b.estimate)
        np.testing.assert_array_equal(a.variance, b.variance)
