import boitata as bt
import numpy as np
import pytest

rng = np.random.default_rng(2)
parts = bt.closure(rng.uniform(0.1, 5, (40, 4)))


def test_closure_sums_to_total():
    np.testing.assert_allclose(bt.closure(parts * 7, total=100).sum(axis=1), 100)


SIGNS = [[1, 1, -1, -1], [1, -1, 0, 0], [0, 0, 1, -1]]


@pytest.mark.parametrize(
    "cls, options",
    [(bt.CLR, {}), (bt.ALR, {}), (bt.ALR, {"reference": 0}), (bt.ILR, {}), (bt.ILR, {"basis": SIGNS})],
)
def test_log_ratio_transformers_invert_to_the_closed_composition(cls, options):
    raw = parts * rng.uniform(1, 9, (40, 1))
    step = cls(total=100.0, **options)
    back = step.inverse_transform(step.fit_transform(raw))
    np.testing.assert_allclose(back, bt.closure(raw, total=100), atol=1e-10)
    names = ["cu", "pb", "zn", "rest"]
    points = bt.PointSet(
        rng.uniform(0, 9, (40, 3)), {"hole": ["a"] * 40, **dict(zip(names, raw.T, strict=True))}
    )
    step = cls(parts=names, **options)
    coords = step.fit_transform(points)
    assert coords.attributes.column_names[0] == "hole" and "cu" not in coords.attributes.column_names
    back = step.inverse_transform(coords)
    assert back.attributes.column_names == ["hole", *names]
    np.testing.assert_allclose(np.column_stack([back[n] for n in names]), bt.closure(raw), atol=1e-10)


def test_transformer_names_basis_and_missing_parts():
    data = {"a": [1.0, 2.0, np.nan], "b": [2.0, 1.0, 1.0], "c": [3.0, 3.0, 1.0], "d": [1.0, 1.0, 1.0]}
    ilr = bt.ILR(parts=["a", "b", "c", "d"], basis=SIGNS).fit_transform(data)
    assert list(ilr) == ["ilr_1", "ilr_2", "ilr_3"] and np.isnan(ilr["ilr_1"][2])
    np.testing.assert_allclose(
        np.column_stack([ilr[k] for k in ilr])[:2],
        bt.ilr(np.column_stack([data[k] for k in "abcd"])[:2], basis=bt.partition_basis(SIGNS)),
    )
    assert list(bt.ALR(parts=["a", "b", "c"], reference="b").fit_transform(data)) == ["alr_a", "alr_c", "d"]
    with pytest.raises(bt.InvalidInput, match="sequential binary partition"):
        bt.ILR(basis=[[1, -1, 0, 0], [1, 0, -1, 0], [0, 0, 1, -1]])
    pipe = bt.Pipeline([("ilr", bt.ILR(parts=["a", "b", "c", "d"], basis=SIGNS))]).fit(data)
    again = bt.Pipeline.from_json(pipe.to_json())
    np.testing.assert_array_equal(again.transform(data)["ilr_2"], ilr["ilr_2"])


def test_replacement_keeps_row_totals_and_detected_ratios():
    x = np.array([[0.0, 2.0, 0.003, 5.0, 3.0], [1.0, 2.0, 3.0, 4.0, 0.0]])
    r = bt.replace_below_detection(x, detection_limit=[0.01, 0.01, 0.005, 0.01, 0.01])
    np.testing.assert_allclose(r.sum(axis=1), x.sum(axis=1))
    np.testing.assert_allclose(r[0, [0, 2]], [0.0065, 0.00325])
    np.testing.assert_allclose(r[0, 1] / r[0, 3], 0.4)
    assert (bt.replace_below_detection(x, detection_limit=0.01, fraction=0.5)[1, 4]) == 0.005
    with pytest.raises(bt.InvalidInput, match="exceed"):
        bt.replace_below_detection([[0.0, 0.001]], detection_limit=1.0)


def test_replacement_converts_text_limits_to_each_part_unit():
    x = np.array([[0.0, 2.0, 5.0], [1.0, 0.0, 4.0]])
    table = bt.Table({"au": x[:, 0], "cu": x[:, 1], "zn": x[:, 2]}).with_units(
        {"au": "g/t", "cu": "%", "zn": "%"}
    )
    mixed = bt.replace_below_detection(table, detection_limit=["0.01 g/t", "100 ppm", "0.01 %"])
    np.testing.assert_allclose(mixed, bt.replace_below_detection(x, detection_limit=[0.01, 0.01, 0.01]))
    assert not isinstance(mixed, bt.UnitArray)
    ppb = bt.replace_below_detection(bt.UnitArray(1000 * x, "ppb"), detection_limit="0.01 g/t")
    assert ppb.unit == "ppb" and ppb[0, 0] == pytest.approx(6.5)
    with pytest.raises(bt.InvalidInput, match="detection_limit"):
        bt.replace_below_detection(bt.UnitArray(x, "g/t"), detection_limit="0.01 m")
    with pytest.raises(bt.InvalidInput, match="no unit to convert"):
        bt.replace_below_detection(x, detection_limit="0.01 g/t")


def test_compositional_statistics():
    w = rng.uniform(0.5, 2, len(parts))
    center = bt.composition_center(parts, weights=w)
    geometric = np.exp(np.average(np.log(parts), axis=0, weights=w))
    np.testing.assert_allclose(center, geometric / geometric.sum())
    t = bt.variation_matrix(parts)
    log_ratio = np.log(parts[:, 0] / parts[:, 1])
    assert t[0, 1] == pytest.approx(log_ratio.var()) and t.shape == (4, 4)
    assert bt.total_variance(parts) == pytest.approx(bt.clr(parts).var(axis=0).sum())


def test_ternary_and_biplot_draw():
    import matplotlib

    matplotlib.use("Agg")
    data = dict(zip(["cu", "pb", "zn", "rest"], parts.T, strict=True))
    _, ax = bt.plot.ternary(data, parts=["cu", "pb", "zn"])
    points = ax.collections[0].get_offsets()
    sub = bt.closure(parts[:, :3])
    np.testing.assert_allclose(points[:, 0], sub[:, 1] + sub[:, 2] / 2)
    assert [t.get_text() for t in ax.texts] == ["cu", "pb", "zn"]
    with pytest.raises(bt.InvalidInput, match="3 parts"):
        bt.plot.ternary(parts)
    _, ax = bt.plot.biplot(data)
    assert [t.get_text() for t in ax.texts if t.get_text()] == ["cu", "pb", "zn", "rest"]
    assert ax.get_xlabel().startswith("PC1")
