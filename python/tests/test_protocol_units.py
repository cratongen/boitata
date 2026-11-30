"""Unit labels through the protocol: carried and compared as written, converted only on request."""

import boitata as bt
import numpy as np
import pytest
from boitata.errors import InvalidInput

LABELS = ("wt%", "flag", "index", "1/t", "code", "ct", "kcal/kg", "pH", "vol%")
NAMES = [f"c{i}" for i in range(len(LABELS))]
UNITS = dict(zip(NAMES, LABELS, strict=True))


def columns(rows):
    return {n: np.arange(rows, dtype=np.float64) + i for i, n in enumerate(NAMES)}


def header(kind, **extra):
    spec = {"protocol": 1, "kind": kind, "crs": None, "length_unit": "m", "categories": {}}
    return {**spec, **extra}


def specs():
    cell = {
        "origin": [0.0, 0.0, 0.0],
        "size": [1.0, 1.0, 1.0],
        "count": [2, 1, 1],
        "rotation": [0.0, 0.0, 0.0],
    }
    coords = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    interval = {
        "hole_index": np.array([0, 0], dtype=np.int32),
        "from_depth": np.array([0.0, 5.0]),
        "to_depth": np.array([5.0, 10.0]),
        "columns": columns(2),
        "units": dict(UNITS),
        "categories": {},
    }
    return {
        "table": header("table", rows=2, columns=columns(2), units=dict(UNITS), length_unit=None),
        "point_set": header("point_set", coords=coords, columns=columns(2), units=dict(UNITS)),
        "grid": header("grid", **cell, columns=columns(2), units=dict(UNITS)),
        "block_model": header(
            "block_model",
            **cell,
            layout="regular",
            index=None,
            parent=None,
            offset=None,
            scale=None,
            subgrid=None,
            columns=columns(2),
            units=dict(UNITS),
        ),
        "drillholes": header(
            "drillholes",
            columns={},
            units={},
            holes=["A"],
            coords=np.array([[0.0, 0.0, 100.0]]),
            survey=None,
            path_coords=np.array([[0.0, 0.0, 100.0], [0.0, 0.0, 90.0]]),
            path_depths=np.array([0.0, 10.0]),
            path_offsets=np.array([0, 2], dtype=np.uint32),
            method="minimum_curvature",
            intervals=interval,
            tables={},
        ),
    }


class Foreign:
    def __init__(self, spec):
        self.spec = spec

    def __minetypes__(self):
        return self.spec


BUILD = {
    "table": bt.Table.from_minetypes,
    "point_set": bt.PointSet.from_minetypes,
    "grid": bt.BlockModel.from_minetypes,
    "block_model": bt.BlockModel.from_minetypes,
    "drillholes": bt.Drillholes.from_minetypes,
}


def sent_units(spec):
    return spec["intervals"]["units"] if spec["kind"] == "drillholes" else spec["units"]


@pytest.mark.parametrize("kind", list(BUILD))
def test_unregistered_labels_survive_consume_and_produce_as_written(kind):
    spec = specs()[kind]
    back = BUILD[kind](Foreign(spec)).__minetypes__()
    assert sent_units(back) == UNITS
    for name, label in sent_units(back).items():
        assert type(label) is str and label.encode() == UNITS[name].encode()
    again = BUILD[kind](Foreign(back)).__minetypes__()
    assert sent_units(again) == UNITS


def test_mesh_vertex_and_face_labels_survive():
    v = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], float)
    f = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]])
    d = (
        bt.Mesh(v, f)
        .with_vertex_column("H", np.arange(4.0))
        .with_face_column("Q", np.ones(4))
        .__minetypes__()
    )
    d = {**d, "vertex_units": {"H": "index"}, "face_units": {"Q": "pH"}}
    back = bt.Mesh.from_minetypes(Foreign(d)).__minetypes__()
    assert (back["vertex_units"], back["face_units"]) == ({"H": "index"}, {"Q": "pH"})


def test_equal_opaque_labels_compare_equal():
    a = bt.Table.from_minetypes(Foreign(specs()["table"]))
    b = bt.PointSet.from_minetypes(Foreign(specs()["point_set"]))
    assert a.units == b.units == UNITS
    assert a.__minetypes__()["units"] == b.__minetypes__()["units"]
    assert bt.Table.from_minetypes(a).units == a.units


@pytest.mark.parametrize("name", NAMES)
def test_conversion_of_an_opaque_column_names_column_and_label(name):
    label = UNITS[name]
    made = [BUILD[k](Foreign(s)) for k, s in specs().items() if k != "drillholes"]
    made.append(BUILD["drillholes"](Foreign(specs()["drillholes"])).composite(5.0, grades=[name]))
    for obj in made:
        with pytest.raises(InvalidInput) as raised:
            obj.convert_units(name, to="g/t")
        message = str(raised.value)
        assert f"`{name}`" in message and f"`{label}`" in message, message


def test_registered_labels_keep_todays_behaviour():
    spec = specs()["point_set"]
    spec = {**spec, "columns": {"au": np.array([1.0, 2.0])}, "units": {"au": "g/t"}}
    points = bt.PointSet.from_minetypes(Foreign(spec))
    assert points.units == {"au": "g/t"} and points.__minetypes__()["units"] == {"au": "g/t"}
    np.testing.assert_allclose(points.convert_units("au", to="ppb")["au"], [1000.0, 2000.0])
    assert points.with_units({"au": "g/t"}).units == points.units


def test_the_direct_api_still_refuses_unknown_labels_with_a_suggestion():
    with pytest.raises(InvalidInput, match="unknown unit `ppn`; did you mean `ppm`"):
        bt.Table({"au": [1.0]}).with_units({"au": "ppn"})
    with pytest.raises(InvalidInput, match="unknown unit `wt%`"):
        bt.Table({"au": [1.0]}).with_units({"au": "wt%"})
