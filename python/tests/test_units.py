import boitata as bt
import matplotlib
import numpy as np
import pytest

matplotlib.use("Agg")

points = bt.PointSet(np.zeros((3, 3)), {"au": [1.0, np.nan, 34.285714], "d": [2.7, 2.8, 2.9]}).with_units(
    {"au": "g/t", "d": "t/m3"}
)


def test_units_convert_and_round_trip(tmp_path):
    assert points.units == {"au": "g/t", "d": "t/m3"}
    oz = points.convert_units("au", to="oz/t")
    np.testing.assert_allclose(oz["au"], [1 / 34.285714, np.nan, 1.0], rtol=1e-6)
    assert oz.units["au"] == "oz/t"
    back = oz.convert_units("au", to="ppb").convert_units("au", to="g/t")
    np.testing.assert_allclose(back["au"], points["au"])
    assert points.convert_units("d", to="g/cm3")["d"].tolist() == points["d"].tolist()
    path = tmp_path / "p.parquet"
    bt.write_parquet(path, points)
    assert bt.read_parquet(path).units == points.units
    assert points.attributes.units == points.units


def test_units_are_dropped_with_replaced_values_and_refused_across_kinds():
    assert points.with_column("au", [1.0, 2.0, 3.0]).units == {"d": "t/m3"}
    assert points.with_units({"d": None}).units == {"au": "g/t"}
    with pytest.raises(bt.InvalidInput, match="cannot convert grade"):
        points.convert_units("au", to="m")
    with pytest.raises(bt.InvalidInput, match=r"cannot convert grade \(%\) to ratio \(ratio%\)"):
        points.with_units({"au": "%"}).convert_units("au", to="ratio%")
    with pytest.raises(bt.InvalidInput, match="cannot convert metal"):
        bt.Table({"m": [1.0]}).with_units({"m": "kg metal"}).convert_units("m", to="t")
    with pytest.raises(bt.InvalidInput, match="cannot convert USD"):
        bt.Table({"c": [1.0]}).with_units({"c": "USD"}).convert_units("c", to="BRL")
    with pytest.raises(bt.InvalidInput, match="unknown unit `ppn`; did you mean `ppm`"):
        points.with_units({"au": "ppn"})
    with pytest.raises(bt.InvalidInput, match="has no unit"):
        points.with_units({"au": None}).convert_units("au", to="ppm")


def test_compound_units_convert():
    t = bt.Table({"d": [2700.0], "c": [2.0], "m": [1.0]}).with_units(
        {"d": "kg/m3", "c": "kUSD/m", "m": "Moz metal"}
    )
    assert t.convert_units("d", to="t/m3")["d"].tolist() == pytest.approx([2.7])
    assert t.convert_units("c", to="USD/ft")["c"].tolist() == pytest.approx([609.6])
    assert t.convert_units("m", to="t metal")["m"].tolist() == pytest.approx([31.1034768])


def test_csv_headers_carry_units_and_unknown_stored_units_stay_opaque(tmp_path):
    path = tmp_path / "s.csv"
    path.write_text("hole (DDH),au [g/t],cu (%),dens\nA,1,2,2.7\n")
    table = bt.read_csv(path, units={"dens": "t/m3", "cu": "ppm"})
    assert table.column_names == ["hole (DDH)", "au", "cu", "dens"]
    assert table.units == {"au": "g/t", "cu": "%", "dens": "t/m3"}
    with pytest.raises(bt.InvalidInput, match="unknown unit"):
        bt.read_csv(path, units={"dens": "tm3"})
    pq = pytest.importorskip("pyarrow.parquet")
    stored = tmp_path / "opaque.parquet"
    bt.write_parquet(stored, bt.Table({"au": [1.0]}))
    raw = pq.read_table(stored)
    field = raw.schema.field("au").with_metadata({b"unit": b"dwt"})
    pq.write_table(raw.cast(raw.schema.set(0, field)), stored, compression="none")
    opaque = bt.read_parquet(stored)
    assert opaque.units == {"au": "dwt"}
    with pytest.raises(bt.InvalidInput, match="the unit `dwt` of column `au` is not understood"):
        opaque.convert_units("au", to="g/t")


def test_project_units_fill_missing_units_only(tmp_path):
    bt.write_parquet(tmp_path / "p.parquet", points)
    try:
        bt.set_units(columns={"au": "g/t", "cu": "%"})
        assert bt.Table({"au": [1.0], "x": [0.0]}).units == {"au": "g/t"}
        assert bt.PointSet(np.zeros((1, 3)), {"cu": [1.0]}).units == {"cu": "%"}
        with bt.units(columns={"au": "ppb", "cu": None}):
            assert bt.Table({"au": [1.0], "cu": [1.0]}).units == {"au": "ppb"}
        assert bt.Table({"au": [1.0], "cu": [1.0]}).units == {"au": "g/t", "cu": "%"}
        assert bt.read_parquet(tmp_path / "p.parquet").units == points.units
        with pytest.raises(bt.InvalidInput, match="unknown unit"):
            bt.set_units(columns={"au": "gpt"})
    finally:
        bt.set_units(columns={"au": None, "cu": None})
    assert bt.Table({"au": [1.0]}).units == {}


def test_plots_label_axes_with_units():
    _, ax = bt.plot.histogram("au", data=points)
    assert ax.get_xlabel() == "au (g/t)"
    _, ax = bt.plot.scatter("au", "d", data=points)
    assert (ax.get_xlabel(), ax.get_ylabel()) == ("au (g/t)", "d (t/m3)")
    _, ax = bt.plot.histogram([1.0, 2.0])
    assert ax.get_xlabel() == ""


rng = np.random.default_rng(5)
samples = bt.PointSet(rng.uniform(0, 100, (60, 3)) * [1, 1, 0], {"au": rng.lognormal(0, 0.5, 60)}).with_units(
    {"au": "g/t"}
)
grid = bt.BlockModel((0, 0, 0), (20, 20, 1), (5, 5, 1))
variogram = bt.Variogram([("spherical", 0.25, 40.0)])
search = bt.Search(radius=60, max_samples=12)


def test_columns_carry_units_until_arithmetic():
    au = samples["au"]
    assert isinstance(au, bt.UnitArray) and au.unit == "g/t" and au[:3].unit == "g/t"
    assert (
        type(au * 2) is np.ndarray and type(np.log(au)) is np.ndarray and type(au.mean()) is not bt.UnitArray
    )
    assert samples.with_column("copy", au).units["copy"] == "g/t"
    assert "copy" not in samples.with_column("copy", au * 1.0).units
    assert samples.with_column("copy", au * 1000, unit="ppb").units["copy"] == "ppb"
    assert samples.with_columns({"a": au, "b": au * 1.0}).units == {"au": "g/t", "a": "g/t"}
    assert bt.Table({"a": au}).units == {"a": "g/t"}
    import pickle

    assert pickle.loads(pickle.dumps(au)).unit == "g/t"


def test_estimates_take_the_unit_of_the_values():
    ok = bt.OrdinaryKriging(variogram, search).fit(samples, "au")
    estimate, variance = ok.predict(grid, return_variance=True)
    assert ok.unit == "g/t" and estimate.unit == "g/t" and variance.unit == "(g/t)^2"
    assert grid.with_column("au", estimate).units == {"au": "g/t"}
    diagnostics = ok.predict(grid, diagnostics=True)
    assert diagnostics.units == {"value": "g/t", "variance": "(g/t)^2"}
    cv = ok.cross_validate()
    assert (cv.actual.unit, cv.estimate.unit) == ("g/t", "g/t")
    idw = bt.InverseDistance(search).fit(samples.coords, samples["au"])
    assert idw.predict(grid).unit == "g/t"
    ik = bt.IndicatorKriging(variogram, search, threshold=1.0).fit(samples, "au")
    assert ik.predict(grid).unit == "ratio"
    unknown = bt.OrdinaryKriging(variogram, search).fit(samples.coords, np.asarray(samples["au"]))
    assert not hasattr(unknown.predict(grid), "unit")


def test_transforms_and_simulations_carry_units():
    ns = bt.NormalScore().fit(samples["au"])
    scores = ns.transform(samples["au"])
    assert not hasattr(scores, "unit")
    assert ns.inverse_transform(scores).unit == "g/t"
    assert bt.NormalScore.from_json(ns.to_json()).inverse_transform(scores).unit == "g/t"
    assert bt.Capping(cap=2.0).fit(samples["au"]).transform(samples["au"]).unit == "g/t"
    sgs = bt.SGS(variogram, search).fit(samples, "au")
    s = sgs.simulate(grid, n=3, seed=1, keep=True, cutoffs=[1.0])
    assert (s.mean.unit, s.variance.unit, s.realizations.unit, s.mean_above.unit) == (
        "g/t",
        "(g/t)^2",
        "g/t",
        "g/t",
    )
    assert not hasattr(s.probability_above, "unit")


def test_regularize_and_composites_keep_units():
    fine = grid.with_column("au", np.linspace(0, 1, len(grid)), unit="g/t")
    coarse = bt.BlockModel((0, 0, 0), (50, 50, 1), (2, 2, 1))
    assert fine.regularize(coarse).units == {"au": "g/t", "fraction": "ratio"}
    collar = {"HOLE_ID": ["A"], "X": [0.0], "Y": [0.0], "Z": [0.0]}
    survey = {"HOLE_ID": ["A"], "DEPTH": [0.0], "AZIMUTH": [0.0], "DIP": [90.0]}
    intervals = bt.Table({"HOLE_ID": ["A", "A"], "FROM": [0.0, 1.0], "TO": [1.0, 2.0], "AU": [1.0, 3.0]})
    holes = bt.Drillholes(collar, survey, intervals.with_units({"AU": "g/t"}))
    assert holes.composite(2.0, ["AU"]).units == {"AU": "g/t"}


FT = 0.3048


def test_containers_declare_convert_and_store_length_units(tmp_path):
    m = bt.PointSet([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]], length_unit="m")
    ft = m.to_length_unit("ft")
    assert ft.length_unit == "ft"
    np.testing.assert_allclose(ft.coords[1], [10 / FT, 0, 0])
    bt.write_parquet(tmp_path / "p.parquet", ft)
    assert bt.read_parquet(tmp_path / "p.parquet").length_unit == "ft"
    model = bt.BlockModel((0, 0, 0), (10, 10, 5), (2, 2, 1), length_unit="m", crs="EPSG:31982")
    with pytest.raises(bt.InvalidInput, match="give their CRS in ft"):
        model.to_length_unit("ft")
    moved = model.to_length_unit("ft", crs="local")
    np.testing.assert_allclose(moved.size, [10 / FT, 10 / FT, 5 / FT])
    bt.write_parquet(tmp_path / "b.parquet", moved)
    assert bt.read_parquet(tmp_path / "b.parquet").length_unit == "ft"
    with pytest.raises(bt.InvalidInput, match="declare the length unit"):
        bt.PointSet([[0.0, 0.0, 0.0]]).to_length_unit("m")
    with pytest.raises(bt.InvalidInput, match="need a length unit"):
        bt.PointSet([[0.0, 0.0, 0.0]], length_unit="g/t")
    with bt.units(length="ft"):
        assert bt.PointSet([[0.0, 0.0, 0.0]]).length_unit == "ft"
        assert bt.read_parquet(tmp_path / "p.parquet").length_unit == "ft"
    assert bt.PointSet([[0.0, 0.0, 0.0]]).length_unit is None


def test_kriging_with_parameters_in_feet_matches_kriging_in_metres():
    """Theory check: lengths in another unit change no estimate once converted."""
    data = bt.PointSet(samples.coords, samples.attributes, length_unit="m")
    targets = bt.BlockModel((0, 0, 0), (20, 20, 1), (5, 5, 1), length_unit="m")
    metres = bt.OrdinaryKriging(variogram, search).fit(data, "au").predict(targets)
    in_feet = bt.Variogram([("spherical", 0.25, 40.0 / FT)], length_unit="ft")
    search_feet = bt.Search(radius=60 / FT, max_samples=12, length_unit="ft")
    feet = bt.OrdinaryKriging(in_feet, search_feet).fit(data, "au").predict(targets)
    np.testing.assert_allclose(feet, metres, rtol=1e-10)
    with pytest.raises(bt.InvalidInput, match="samples are in m and targets in ft"):
        bt.OrdinaryKriging(variogram, search).fit(data, "au").predict(targets.to_length_unit("ft"))
    with pytest.raises(bt.InvalidInput, match="give them one"):
        bt.OrdinaryKriging(in_feet, bt.Search(radius=60, length_unit="m"))
    # Coordinates without a unit are taken as they are, in the unit of the parameters.
    undeclared = bt.OrdinaryKriging(in_feet, search_feet).fit(samples.coords, samples["au"])
    assert np.isfinite(undeclared.predict(targets.coords)).any()


def test_variograms_carry_length_and_value_units():
    data = bt.PointSet(samples.coords, samples.attributes, length_unit="m")
    experimental = bt.experimental_variogram(data, "au", 10.0, 60.0)
    assert (experimental.length_unit, experimental.unit) == ("m", "g/t")
    fitted = bt.Variogram.fit(experimental)
    assert (fitted.length_unit, fitted.unit) == ("m", "g/t")
    back = bt.Variogram.from_json(fitted.to_json())
    assert (back.length_unit, back.unit) == ("m", "g/t")
    assert bt.Variogram.from_json(variogram.to_json()).length_unit is None
    _, ax = bt.plot.variogram(experimental, variogram=fitted)
    assert (ax.get_xlabel(), ax.get_ylabel()) == ("Lag distance (m)", "γ(h) (g/t)²")


def test_containers_in_different_units_do_not_meet():
    data = bt.PointSet(samples.coords, samples.attributes, length_unit="m")
    sgs = bt.SGS(variogram, search).fit(data, "au")
    feet_grid = bt.BlockModel((0, 0, 0), (20, 20, 1), (5, 5, 1), length_unit="ft")
    with pytest.raises(bt.InvalidInput, match="samples are in m and targets in ft"):
        sgs.simulate(feet_grid, n=1, seed=1)
    with pytest.raises(bt.InvalidInput, match="variogram and search lengths are in ft and samples in m"):
        bt.SGS(bt.Variogram([("spherical", 1.0, 30.0)], length_unit="ft"), search).fit(data, "au")
    fine = bt.BlockModel((0, 0, 0), (10, 10, 1), (4, 4, 1), length_unit="m").with_column("v", np.ones(16))
    with pytest.raises(bt.InvalidInput, match="source blocks are in m and target blocks in ft"):
        fine.regularize(feet_grid)
    cube = bt.Mesh(
        [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]],
        [
            [0, 2, 1],
            [0, 3, 2],
            [4, 5, 6],
            [4, 6, 7],
            [0, 1, 5],
            [0, 5, 4],
            [1, 2, 6],
            [1, 6, 5],
            [2, 3, 7],
            [2, 7, 6],
            [3, 0, 4],
            [3, 4, 7],
        ],
        length_unit="ft",
    )
    with pytest.raises(bt.InvalidInput, match="mesh vertices are in ft and points in m"):
        cube.contains(data)


WKT = 'PROJCRS["SIRGAS 2000 / UTM zone 22S", BASEGEOGCRS["SIRGAS 2000", ID["EPSG",4674]], ID["EPSG",31982]]'


def test_containers_in_different_crs_do_not_meet():
    data = bt.PointSet(samples.coords, samples.attributes, crs="EPSG:31982")
    grid = bt.BlockModel((0, 0, 0), (20, 20, 1), (5, 5, 1), crs=WKT)
    other = bt.BlockModel((0, 0, 0), (20, 20, 1), (5, 5, 1), crs="EPSG:32722")
    kriging = bt.OrdinaryKriging(variogram, search).fit(data, "au")
    assert np.isfinite(kriging.predict(grid)).any()
    assert np.isfinite(kriging.predict(grid.coords)).any()
    with pytest.raises(bt.InvalidInput, match="samples are in CRS EPSG:31982 and targets in EPSG:32722"):
        kriging.predict(other)
    with pytest.raises(bt.InvalidInput, match="samples are in CRS"):
        bt.SGS(variogram, search).fit(data, "au").simulate(other, n=1, seed=1)
    fine = bt.BlockModel((0, 0, 0), (10, 10, 1), (4, 4, 1), crs="EPSG:31982").with_column("v", np.ones(16))
    assert fine.regularize(grid) is not None
    with pytest.raises(bt.InvalidInput, match="source blocks are in CRS"):
        fine.regularize(other)
    square = bt.Mesh(
        [[0, 0, 0], [99, 0, 0], [99, 99, 0], [0, 99, 0]], [[0, 1, 2], [0, 2, 3]], crs="EPSG:32722"
    )
    with pytest.raises(bt.InvalidInput, match="mesh vertices are in CRS"):
        square.vertical_distance(data)
    with pytest.raises(bt.InvalidInput, match="another object"):
        bt.BlockModel.from_extents(data, square, size=(10, 10, 1))
    assert bt.BlockModel.from_extents(data, grid, size=(10, 10, 1)).crs == "EPSG:31982"
    collar = {"HOLE_ID": ["A"], "X": [10.0], "Y": [10.0], "Z": [5.0]}
    survey = {"HOLE_ID": ["A"], "DEPTH": [0.0], "AZIMUTH": [0.0], "DIP": [90.0]}
    holes = bt.LocalGrid(crs="EPSG:31982").apply(bt.Drillholes(collar, survey))
    with pytest.raises(bt.InvalidInput, match="drill holes are in CRS EPSG:31982 and the surface"):
        bt.snap_to_surface(holes, square)


def test_drillholes_carry_their_length_unit():
    collar = {"HOLE_ID": ["A"], "X": [0.0], "Y": [0.0], "Z": [0.0]}
    survey = {"HOLE_ID": ["A"], "DEPTH": [0.0], "AZIMUTH": [0.0], "DIP": [90.0]}
    intervals = {"HOLE_ID": ["A", "A"], "FROM": [0.0, 1.0], "TO": [1.0, 2.0], "AU": [1.0, 3.0]}
    holes = bt.Drillholes(collar, survey, intervals, length_unit="ft")
    composites = holes.composite(2.0, ["AU"])
    assert (
        holes.length_unit == "ft" and composites.length_unit == "ft" and holes.samples().length_unit == "ft"
    )
    assert composites.units == {"from": "ft", "to": "ft", "length": "ft", "AU_length": "ft"}


def _model(grade_unit):
    model = bt.BlockModel((0, 0, 0), (10, 10, 5), (4, 4, 1), length_unit="m")
    au = np.linspace(0.5, 4.0, len(model))
    return model.with_column("au", au, unit=grade_unit).with_column(
        "dens", np.full(len(model), 2.7), unit="t/m3"
    )


def test_grade_tonnage_balances_metal_in_auto_scaled_units():
    """Theory check: Σ volume × density × grade equals the metal column converted back to grams."""
    model = _model("g/t")
    gt = bt.grade_tonnage("au", [0.0, 2.0], data=model, density="dens")
    assert gt.units == {"cutoff": "g/t", "tonnage": "kt", "mean_grade": "g/t", "metal": "kg metal"}
    metal = gt.convert_units("metal", to="g metal")["metal"]
    expected = np.sum(model.volumes * model["dens"] * model["au"])
    assert metal[0] == pytest.approx(expected, rel=1e-12)
    assert gt.convert_units("tonnage", to="t")["tonnage"][0] == pytest.approx(16 * 500 * 2.7)
    with pytest.raises(bt.InvalidInput, match="cannot convert metal"):
        gt.convert_units("metal", to="t")
    bare = bt.grade_tonnage("au", [0.0], data=model, density=2.7)
    assert bare.units == {"cutoff": "g/t", "mean_grade": "g/t"}
    assert bare["tonnage"][0] == pytest.approx(16 * 500 * 2.7)


def test_metal_reads_in_the_units_of_its_grade():
    gold = bt.grade_tonnage("au", [0.0], data=_model("oz/t"), density="dens")
    assert gold.units["metal"] == "koz metal"
    copper = bt.grade_tonnage("au", [0.0], data=_model("%"), density="dens")
    assert copper.units["metal"] == "t metal"
    model = _model("g/t").with_column("other", np.linspace(0.4, 3.0, 16), unit="g/t")
    compared = bt.compare_models(model, ["au", "other"], [0.0], density="dens")
    assert compared.units["tonnage_diff"] == "ratio" and compared.units["metal"] == "kg metal"


def test_recoveries_and_simulated_curves_carry_units():
    hermite = bt.HermiteAnamorphosis(degree=12).fit(samples["au"])
    recovery = hermite.grade_tonnage([0.5, 1.0])
    assert recovery.units == {
        "cutoff": "g/t",
        "tonnage": "ratio",
        "mean_grade": "g/t",
        "metal": "g/t",
        "benefit": "g/t",
    }
    assert hermite.inverse_transform([0.0]).unit == "g/t"
    data = bt.PointSet(samples.coords, samples.attributes, length_unit="m")
    blocks = bt.BlockModel((0, 0, 0), (20, 20, 5), (5, 5, 1), length_unit="m")
    summary = (
        bt.SGS(variogram, search)
        .fit(data, "au")
        .simulate(
            blocks.with_column("dens", np.full(25, 2.7), unit="t/m3"),
            n=4,
            seed=2,
            grade_tonnage_cutoffs=[0.0, 1.0],
            density="dens",
        )
    )
    curves = summary.grade_tonnage()
    assert (curves.units["tonnage"], curves.units["metal"], curves.units["probability"]) == (
        "kt",
        "kg metal",
        "ratio",
    )


def test_parameters_take_text_with_units():
    """Theory check: a parameter in another unit gives the result of its value converted."""
    data = bt.PointSet(samples.coords, samples.attributes, length_unit="m")
    targets = bt.BlockModel((0, 0, 0), (20, 20, 1), (5, 5, 1), length_unit="m")
    metres = bt.OrdinaryKriging(variogram, search).fit(data, "au").predict(targets)
    feet_variogram = bt.Variogram([("spherical", 0.25, f"{40 / FT} ft")])
    feet_search = bt.Search(radius=f"{60 / FT} ft", max_samples=12)
    assert (feet_variogram.length_unit, feet_search.length_unit) == ("ft", "ft")
    feet = bt.OrdinaryKriging(feet_variogram, feet_search).fit(data, "au").predict(targets)
    np.testing.assert_allclose(feet, metres, rtol=1e-10)
    with pytest.raises(bt.InvalidInput, match="the variogram declare no length unit"):
        bt.OrdinaryKriging(variogram, feet_search).fit(data, "au")
    ppb = samples.convert_units("au", to="ppb")
    model = _model("g/t")
    assert (
        bt.grade_tonnage("au", ["1 g/t"], data=model)["tonnage"][0]
        == bt.grade_tonnage("au", [1.0], data=model)["tonnage"][0]
    )
    assert bt.grade_tonnage("au", ["1000 ppb"], data=model)["mean_grade"][0] == pytest.approx(
        bt.grade_tonnage("au", [1.0], data=model)["mean_grade"][0]
    )
    dense = bt.grade_tonnage("au", [0.0], data=model, density="2.7 t/m3")
    assert dense.units["tonnage"] == "kt"
    with pytest.raises(bt.InvalidInput, match="cutoffs: cannot convert length"):
        bt.grade_tonnage("au", ["1 m"], data=model)
    with pytest.raises(bt.InvalidInput, match="the data have no unit"):
        bt.grade_tonnage([1.0, 2.0], ["1 g/t"])
    ik = bt.IndicatorKriging(variogram, search, threshold="1000 ppb").fit(samples, "au")
    same = bt.IndicatorKriging(variogram, search, threshold=1.0).fit(samples, "au")
    np.testing.assert_array_equal(ik.predict(grid), same.predict(grid))
    assert (
        bt.IndicatorKriging(variogram, search, threshold="1 g/t").fit(ppb, "au").predict(grid).unit == "ratio"
    )
    experimental = bt.experimental_variogram(data, "au", "10 m", f"{60 / FT} ft")
    assert experimental.lags.max() < 60
    sgs = bt.SGS(variogram, search).fit(samples, "au")
    s = sgs.simulate(grid, n=2, seed=1, cutoffs=["1000 ppb"])
    np.testing.assert_array_equal(
        s.probability_above, sgs.simulate(grid, n=2, seed=1, cutoffs=[1.0]).probability_above
    )


def test_drillhole_parameters_take_text_with_units():
    collar = {"HOLE_ID": ["A"], "X": [0.0], "Y": [0.0], "Z": [0.0]}
    survey = {"HOLE_ID": ["A"], "DEPTH": [0.0], "AZIMUTH": [0.0], "DIP": [90.0]}
    intervals = bt.Table(
        {"HOLE_ID": ["A"] * 4, "FROM": [0.0, 1, 2, 3], "TO": [1.0, 2, 3, 4], "AU": [1.0, 3, 0.1, 2]}
    )
    holes = bt.Drillholes(collar, survey, intervals.with_units({"AU": "g/t"}), length_unit="m")
    assert len(holes.composite(f"{2 / FT} ft", ["AU"])) == len(holes.composite(2.0, ["AU"])) == 2
    assert holes.runs("AU", cutoff="1000 ppb").to_polars().equals(holes.runs("AU", cutoff=1.0).to_polars())


def test_drilling_costs_and_budgets_take_currencies():
    from boitata.estimation import _costs

    assert _costs("2 MUSD", "120 USD/m", "m") == (pytest.approx(2e6), 120.0)
    assert _costs("2 MUSD", "120 USD/ft", "m")[0] == pytest.approx(2e6 * FT)
    assert _costs("5000 ft", None, "m") == (pytest.approx(5000 * FT), None)
    with pytest.raises(bt.InvalidInput, match="cannot convert BRL"):
        _costs("1 MBRL", "120 USD/m", "m")
    with pytest.raises(bt.InvalidInput, match="give the candidates a length_unit"):
        _costs(None, "120 USD/m", None)


def test_every_estimator_takes_the_unit_of_its_values():
    au = samples["au"]
    lmc = bt.Coregionalization(
        [[0.0, 0.0], [0.0, 0.0]], structures=[("spherical", 40.0, [[1.0, 0.5], [0.5, 1.0]])]
    )
    variables = samples.with_column("var", np.arange(len(samples)) % 2)
    estimate, var = bt.Cokriging(lmc, search).fit(variables, "au", "var").predict(grid, return_variance=True)
    assert (estimate.unit, var.unit) == ("g/t", "(g/t)^2")
    hermite = bt.HermiteAnamorphosis(degree=10).fit(au)
    dk = bt.DisjunctiveKriging(hermite, variogram, search).fit(samples, "au")
    assert dk.predict(grid).unit == "g/t"
    assert dk.predict_tonnage(grid, 1.0).unit == "ratio"
    mik = bt.MultipleIndicatorKriging(variogram, search, [0.8, 1.5]).fit(samples, "au")
    summary = mik.predict(grid, cutoffs=[1.0], quantiles=[0.5])
    assert (summary.mean.unit, summary.variance.unit, summary.quantile_values.unit) == (
        "g/t",
        "(g/t)^2",
        "g/t",
    )
    smus = bt.BlockModel((0, 0, 0), (10, 10, 1), (10, 10, 1)).with_column("rank", np.arange(100.0))
    assert mik.localize(smus, "rank", grid).units["localized"] == "g/t"
    mg = bt.MultigaussianKriging(variogram, search).fit(samples, "au").predict(grid)
    assert mg.mean.unit == "g/t"
    assert bt.DualKriging(variogram).fit(samples, "au").predict(grid.coords).unit == "g/t"


def test_saved_estimators_keep_their_units(tmp_path):
    data = bt.PointSet(samples.coords, samples.attributes, length_unit="m")
    feet = bt.OrdinaryKriging(
        bt.Variogram([("spherical", 0.25, f"{40 / FT} ft")]),
        bt.Search(radius=f"{60 / FT} ft", max_samples=12),
    ).fit(data, "au")
    feet.to_parquet(tmp_path / "ok.parquet")
    back = bt.OrdinaryKriging.from_parquet(tmp_path / "ok.parquet")
    targets = bt.BlockModel((0, 0, 0), (20, 20, 1), (5, 5, 1), length_unit="m")
    restored = back.predict(targets)
    assert restored.unit == "g/t"
    np.testing.assert_array_equal(restored, feet.predict(targets))


def test_transforms_restore_units_and_conditioning_keeps_them():
    table = bt.Table({"cu": samples["au"] * 0.1, "zn": samples["au"] * 0.3}).with_units(
        {"cu": "%", "zn": "%"}
    )
    for transform in [bt.PCA(), bt.StepwiseConditional(), bt.PPMT(iterations=3)]:
        fitted = transform.fit(table)
        assert fitted.inverse_transform(fitted.transform(table)).unit == "%"
    mixed = table.with_units({"zn": "ppm"})
    assert not hasattr(bt.PCA().fit(mixed).inverse_transform(np.zeros((1, 2))), "unit")
    box = bt.BoxCox().fit(samples["au"])
    assert box.inverse_transform(box.transform(samples["au"])).unit == "g/t"
    hermite = bt.HermiteAnamorphosis(degree=10).fit(samples["au"])
    panels = grid.with_column("au", np.full(len(grid), 1.2), unit="g/t").with_column(
        "dens", np.full(len(grid), 2.7), unit="t/m3"
    )
    panels = bt.BlockModel((0, 0, 0), (20, 20, 1), (5, 5, 1), length_unit="m", attributes=panels.attributes)
    uc = bt.UniformConditioning(hermite, 0.8, r_panel=0.6)
    curve = uc.grade_tonnage(panels, "au", ["0.5 g/t", "1 g/t"], density="dens")
    assert (curve.units["tonnage"], curve.units["metal"], curve.units["cutoff"]) == ("kt", "kg metal", "g/t")
    smus = bt.BlockModel((0, 0, 0), (10, 10, 1), (10, 10, 1)).with_column("rank", np.arange(100.0))
    assert uc.localize(smus, "rank", panels, "au").units["localized"] == "g/t"


def test_multivariate_simulation_carries_each_variable_unit():
    table = samples.with_columns({"cu": samples["au"] * 0.1}).with_units({"cu": "%"})
    sim = bt.MultivariateSimulation(bt.PCA(), [bt.SGS(variogram, search)] * 2).fit(table, ["au", "cu"])
    au, cu = sim.simulate(grid, n=2, seed=1)
    assert (au.mean.unit, cu.mean.unit) == ("g/t", "%")


def test_tables_carry_units_and_compare_in_one_unit():
    model = _model("g/t")
    swath = bt.swath(model, "au", 10.0, axis="x", density="dens")
    assert swath.units["center"] == "m" and swath.units["mean"] == "g/t" and swath.units["tonnage"] == "kt"
    points = bt.PointSet(model.coords, {"au": model["au"] * 1000}).with_units({"au": "ppb"})
    validation = bt.validate_model(model, "au", points, "au", density="dens")
    rows = validation.to_polars()
    model_mean = rows.filter(rows["source"] == "model")["mean"][0]
    naive_mean = rows.filter(rows["source"] == "naive")["mean"][0]
    assert naive_mean == pytest.approx(model_mean)
    assert validation.units["mean"] == "g/t" and validation.units["mean_diff"] == "ratio"
    boot = bt.spatial_bootstrap(samples, "au", variogram, n=5, quantiles=[0.5], cutoffs=["1000 ppb"])
    assert boot.units["mean"] == "g/t" and boot.units["above 1"] == "ratio"
    despiked = bt.despike(samples, "au")
    assert despiked.unit == "g/t"
    sgs = bt.SGS(variogram, search).fit(samples, "au")
    summary = sgs.simulate(samples, n=3, seed=1, cutoffs=[1.0], quantiles=[0.05, 0.95])
    truth = bt.Table({"t": samples["au"] * 1000}).with_units({"t": "ppb"})
    checked = summary.validate("t", data=truth, cutoff="1000 ppb", confidence=0.9)
    assert checked.units["truth"] == "g/t"
    np.testing.assert_allclose(checked["truth"], samples["au"])


def test_gis_readers_take_the_project_length_unit(tmp_path):
    points = bt.PointSet([[0.0, 0.0, 0.0], [1.0, 2.0, 3.0]], {"v": [1.0, 2.0]})
    bt.write_shapefile(tmp_path / "p.shp", points)
    with bt.units(length="ft"):
        assert bt.read_shapefile(tmp_path / "p.shp").length_unit == "ft"
    assert bt.read_shapefile(tmp_path / "p.shp", length_unit="m").length_unit == "m"


def test_remaining_parameters_take_text_with_units():
    ppb = samples.convert_units("au", to="ppb")
    capped = bt.Capping(cap="2 g/t").fit(ppb["au"]).transform(ppb["au"])
    assert capped.max() == pytest.approx(2000.0) and capped.unit == "ppb"
    with pytest.raises(bt.InvalidInput, match="no unit to convert them"):
        bt.Capping(cap="2 g/t").fit(np.asarray(ppb["au"]))
    data = bt.PointSet(samples.coords, samples.attributes, length_unit="m")
    np.testing.assert_allclose(
        bt.swath(data, "au", f"{20 / FT} ft", axis="x")["mean"], bt.swath(data, "au", 20.0, axis="x")["mean"]
    )
    np.testing.assert_allclose(
        bt.cell_declustering(data, "au", cell_size=f"{25 / FT} ft").weights,
        bt.cell_declustering(data, "au", cell_size=25.0).weights,
    )
    model = bt.BlockModel.from_extents(data, size=("10 ft", "10 ft"))
    assert model.length_unit == "ft"
    in_metres = bt.BlockModel.from_extents(data, size=(f"{10 * FT} m", 10 * FT), length_unit="m")
    np.testing.assert_allclose(in_metres.size[:2], [10 * FT, 10 * FT])
    plain = bt.BlockModel.from_extents(data, size=(5, 5, 5), buffer=(50, 50, 10 * FT), length_unit="m")
    buffered = bt.BlockModel.from_extents(data, size=(5, 5, 5), buffer=["50 m", "50 m", "10 ft"])
    assert buffered.length_unit == "m"
    np.testing.assert_allclose(buffered.origin, plain.origin)
    np.testing.assert_array_equal(buffered.count, plain.count)
    assert bt.BlockModel.from_extents(data, size=(5, 5), buffer="10 ft").length_unit == "ft"
    for bad in ("50 kg", "50 parsecs-ish"):
        with pytest.raises(bt.InvalidInput, match="buffer"):
            bt.BlockModel.from_extents(data, size=(5, 5), buffer=bad, length_unit="m")
    mik = bt.MultipleIndicatorKriging(variogram, search, [0.8, 1.5]).fit(samples, "au")
    np.testing.assert_array_equal(
        mik.predict(grid, cutoffs=["1000 ppb"]).probability_above,
        mik.predict(grid, cutoffs=[1.0]).probability_above,
    )
    collar = {"HOLE_ID": ["A"], "X": [0.0], "Y": [0.0], "Z": [0.0]}
    survey = {"HOLE_ID": ["A"], "DEPTH": [0.0], "AZIMUTH": [0.0], "DIP": [90.0]}
    intervals = bt.Table(
        {"HOLE_ID": ["A"] * 4, "FROM": [0.0, 1, 2, 3], "TO": [1.0, 2, 3, 4], "AU": [1.0, 3, 0.1, 2]}
    )
    holes = bt.Drillholes(collar, survey, intervals.with_units({"AU": "g/t"}), length_unit="m")
    assert (
        holes.runs("AU", cutoff=1.0, max_dilution=f"{1 / FT} ft")
        .to_polars()
        .equals(holes.runs("AU", cutoff=1.0, max_dilution=1.0).to_polars())
    )


def test_streamed_simulation_writes_its_units(tmp_path):
    blocks = bt.BlockModel((0, 0, 0), (20, 20, 1), (5, 5, 1), length_unit="m")
    bt.write_parquet(tmp_path / "in.parquet", blocks)
    tb = bt.TurningBands(variogram, bands=20).fit(samples, "au")
    tb.simulate_to_parquet(
        tmp_path / "in.parquet",
        tmp_path / "out.parquet",
        n=2,
        cutoffs=["1000 ppb"],
        quantiles=[0.5],
        keep=True,
    )
    out = bt.read_parquet(tmp_path / "out.parquet")
    assert out.units == {
        "mean": "g/t",
        "variance": "(g/t)^2",
        "p_above_1": "ratio",
        "mean_above_1": "g/t",
        "q0.5": "g/t",
        "realization_0": "g/t",
        "realization_1": "g/t",
    }
    assert out.length_unit == "m"


def test_unit_array_cutoffs_are_converted():
    v = bt.UnitArray(np.array([0.5, 1.5, 2.5]), "%")

    def tonnage(cutoffs):
        return np.asarray(bt.grade_tonnage(v, cutoffs)["tonnage"], dtype=float)

    text = tonnage(["10000 ppm"])
    for cutoffs in (
        bt.UnitArray(np.array([10000.0]), "ppm"),
        [bt.UnitArray(np.float64(10000.0), "ppm")],
        bt.UnitArray(np.float64(10000.0), "ppm"),
    ):
        np.testing.assert_allclose(tonnage(cutoffs), text)
    np.testing.assert_allclose(tonnage(bt.UnitArray([1.0], "%")), text)
    np.testing.assert_allclose(tonnage(np.array([1.0])), text)
    with pytest.raises(bt.InvalidInput, match="cutoffs is in ppm, but the data have no unit"):
        bt.grade_tonnage([0.5, 1.5], bt.UnitArray([10000.0], "ppm"))
    with pytest.raises(bt.InvalidInput, match="cutoffs: cannot convert"):
        bt.grade_tonnage(v, bt.UnitArray([1.0], "m"))


def test_indicator_kriging_with_search_keeps_string_threshold():
    ppb = samples.convert_units("au", to="ppb")
    wider = bt.Search(radius=80, max_samples=16)
    expected = bt.IndicatorKriging(variogram, wider, threshold=1000.0).fit(ppb, "au").predict(grid)
    unfitted = bt.IndicatorKriging(variogram, search, threshold="1 g/t").with_search(wider).fit(ppb, "au")
    np.testing.assert_allclose(unfitted.predict(grid), expected)
    refitted = (
        bt.IndicatorKriging(variogram, search, threshold="1 g/t")
        .fit(samples, "au")
        .with_search(wider)
        .fit(ppb, "au")
    )
    np.testing.assert_allclose(refitted.predict(grid), expected)


def test_calibrate_search_and_weight_declustering_check_units_crs_and_rotation():
    data_m = bt.PointSet(samples.coords, samples.attributes, length_unit="m", crs="EPSG:31982")
    targets_m = bt.BlockModel((0, 0, 0), (20, 20, 1), (5, 5, 1), length_unit="m", crs="EPSG:31982")
    vg_m = bt.Variogram([("spherical", 0.25, 40.0)], length_unit="m")
    s_m = bt.Search(radius=60.0, max_samples=12, length_unit="m")
    vg_ft = bt.Variogram([("spherical", 0.25, 40.0 / FT)], length_unit="ft")
    s_ft = bt.Search(radius=60.0 / FT, max_samples=12, length_unit="ft")

    ok_m = bt.OrdinaryKriging(vg_m, s_m).fit(data_m, "au")
    ok_ft = bt.OrdinaryKriging(vg_ft, s_ft).fit(data_m, "au")
    cal_m = bt.calibrate_search(ok_m, [s_m], targets_m)
    cal_ft = bt.calibrate_search(ok_ft, [s_ft], targets_m)
    for col in cal_m.column_names:
        np.testing.assert_allclose(cal_ft[col], cal_m[col], rtol=1e-10, atol=1e-12)

    w_m = bt.weight_declustering(data_m, "au", targets_m, estimator=bt.OrdinaryKriging(vg_m, s_m))
    w_ft = bt.weight_declustering(data_m, "au", targets_m, estimator=bt.OrdinaryKriging(vg_ft, s_ft))
    np.testing.assert_allclose(w_ft.weights, w_m.weights, rtol=1e-10)

    targets_ft = targets_m.to_length_unit("ft", crs="EPSG:31982")
    other_crs = bt.BlockModel((0, 0, 0), (20, 20, 1), (5, 5, 1), length_unit="m", crs="EPSG:32722")
    for bad, match in ((targets_ft, "samples are in m and targets in ft"), (other_crs, "samples are in CRS")):
        with pytest.raises(bt.InvalidInput, match=match):
            bt.calibrate_search(ok_m, [s_m], bad)
        with pytest.raises(bt.InvalidInput, match=match):
            bt.weight_declustering(data_m, "au", bad, estimator=bt.OrdinaryKriging(vg_m, s_m))

    r = np.random.default_rng(0)
    xy, z = r.uniform(0, 100, (40, 2)), r.normal(size=40)
    vg = bt.Variogram([("spherical", 1.0, 20.0)])
    s = bt.Search(radius=500, max_samples=40)
    rotated = bt.BlockModel((0, 0, 0), (50, 5, 1), (1, 1, 1), rotation=(90, 0, 0))
    got = bt.weight_declustering(xy, z, rotated, estimator=bt.BlockKriging(vg, s, (50, 5, 1))).weights
    expected = bt.weight_declustering(
        xy, z, rotated.coords[:, :2], estimator=bt.BlockKriging(vg, s, (5, 50, 1))
    ).weights
    unrotated = bt.weight_declustering(
        xy, z, rotated.coords[:, :2], estimator=bt.BlockKriging(vg, s, (50, 5, 1))
    ).weights
    np.testing.assert_allclose(got, expected, rtol=1e-12)
    assert not np.allclose(got, unrotated)
