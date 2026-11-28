"""Every boitatá function that takes a mesh takes any object with ``__minetypes__`` of kind ``mesh``.

The protocol objects here are hand-built dicts behind a class of their own, so no other library is needed. The
expected values are closed forms of axis-aligned boxes and flat planes: volumes, areas, depths and section
lengths. The deprecated mesh readers and writers still work and warn, naming the wireframes call.
"""

import ast
import inspect
import re
import warnings
from pathlib import Path

import boitata as bt
import numpy as np
import pytest

STUB = Path(bt.__file__).with_name("_boitata.pyi")


class Foreign:
    """A mesh from another library: it has only the protocol method."""

    def __init__(self, spec):
        self.spec = spec

    def __minetypes__(self):
        return self.spec


def _spec(coords, triangles):
    coords = np.ascontiguousarray(coords, dtype=np.float64)
    triangles = np.ascontiguousarray(triangles, dtype=np.uint32)
    for a in (coords, triangles):
        a.flags.writeable = False
    return {
        "protocol": 1,
        "kind": "mesh",
        "columns": {},
        "units": {},
        "categories": {},
        "crs": None,
        "length_unit": "m",
        "coords": coords,
        "triangles": triangles,
        "vertex_columns": {},
        "vertex_units": {},
        "vertex_categories": {},
        "face_columns": {},
        "face_units": {},
        "face_categories": {},
    }


SIDES = [[0, 2, 1], [1, 2, 3], [4, 5, 6], [5, 7, 6], [0, 1, 4], [1, 5, 4],
         [2, 6, 3], [3, 6, 7], [0, 4, 2], [2, 4, 6], [1, 3, 5], [3, 7, 5]]  # fmt: skip


def box(lo, hi):
    """Closed box, wound counter-clockwise seen from outside, as a foreign protocol object."""
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    corners = [
        [(lo, hi)[i][0], (lo, hi)[j][1], (lo, hi)[k][2]] for k in (0, 1) for j in (0, 1) for i in (0, 1)
    ]
    return Foreign(_spec(corners, SIDES))


def plane(z, lo=-1000.0, hi=1000.0):
    """Flat square at elevation `z`, facing up."""
    corners = [[lo, lo, z], [hi, lo, z], [lo, hi, z], [hi, hi, z]]
    return Foreign(_spec(corners, [[0, 1, 2], [1, 3, 2]]))


def signed_volume(spec):
    o = spec["coords"][0]
    a, b, c = (spec["coords"][spec["triangles"][:, i]] - o for i in range(3))
    return np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6


def native(foreign):
    return bt.Mesh(foreign.spec["coords"], foreign.spec["triangles"].astype(np.int64))


def test_boxes_are_closed_and_wound_outward():
    assert signed_volume(box((0, 0, 0), (10, 20, 30)).spec) == pytest.approx(6000.0)
    assert bt.Mesh.from_minetypes(box((0, 0, 0), (10, 20, 30))).volume == pytest.approx(6000.0)
    assert bt.Mesh.from_minetypes(box((0, 0, 0), (10, 20, 30))).area == pytest.approx(2200.0)


def test_mesh_booleans_take_a_foreign_mesh():
    a = native(box((0, 0, 0), (10, 10, 10)))
    b = box((5, 0, 0), (15, 10, 10))
    assert isinstance(a.overlap(b), bt.Mesh)
    assert a.overlap(b).volume == pytest.approx(500.0)
    assert a.merge(b).volume == pytest.approx(1500.0)
    assert a.subtract(b).volume == pytest.approx(500.0)


def test_block_models_from_foreign_meshes():
    ore = box((0, 0, 0), (10, 10, 10))
    model = bt.BlockModel.from_meshes((-10, -10, -10), (5, 5, 5), (6, 6, 6), [(ore, "inside", "ore")], 2)
    inside = np.array([d == "ore" for d in model["domain"]])
    assert model.volumes[inside].sum() == pytest.approx(1000.0)
    parents = bt.BlockModel((-10, -10, -10), (5, 5, 5), (6, 6, 6))
    split = parents.subblock([(ore, "inside", "ore")], 2)
    assert split.volumes[np.array([d == "ore" for d in split["domain"]])].sum() == pytest.approx(1000.0)
    theirs = bt.BlockModel.from_extents(ore, size=(2, 2, 2), buffer=4)
    ours = bt.BlockModel.from_extents(native(ore), size=(2, 2, 2), buffer=4)
    assert (theirs.origin, theirs.count) == (ours.origin, ours.count) == ([-4.0] * 3, [9] * 3)


def _hole(x, y, z, depth):
    collar = {"HOLE_ID": ["A"], "X": [x], "Y": [y], "Z": [z]}
    survey = {"HOLE_ID": ["A"], "DEPTH": [0.0], "AZIMUTH": [0.0], "DIP": [90.0]}
    return bt.Drillholes(collar, survey, {"HOLE_ID": ["A"], "FROM": [0.0], "TO": [depth]})


def test_drill_holes_cross_a_foreign_solid_and_snap_to_a_foreign_surface():
    runs = _hole(5.0, 5.0, 20.0, 30.0).mesh_intervals(box((0, 0, 0), (10, 10, 10)), tolerance=1e-6)
    inside = runs.to_polars().filter(INSIDE=True)
    assert len(inside) == 1
    assert inside["FROM"][0] == pytest.approx(10.0, abs=1e-5)
    assert inside["TO"][0] == pytest.approx(20.0, abs=1e-5)
    snapped, _ = bt.snap_to_surface(_hole(5.0, 5.0, 20.0, 30.0), plane(100.0))
    assert snapped.__minetypes__()["coords"][0, 2] == pytest.approx(100.0)


def test_planned_holes_start_on_a_foreign_topography():
    targets = np.array([[0.0, 0.0, -50.0], [40.0, 0.0, -50.0]])
    holes = bt.planned_drillholes(targets, 40.0, topography=plane(25.0))
    np.testing.assert_allclose(holes.__minetypes__()["coords"][:, 2], 25.0)


def test_domains_inside_a_foreign_solid():
    points = np.array([[5.0, 5.0, 5.0], [15.0, 5.0, 5.0], [9.9, 0.1, 9.9]])
    labels, _ = bt.assign_domain(points, method="solid", mesh=box((0, 0, 0), (10, 10, 10)))
    assert list(labels) == ["inside", "outside", "inside"]


def test_unfolding_between_foreign_surfaces():
    unfold = bt.Unfold(plane(0.0), plane(10.0))
    np.testing.assert_allclose(unfold.transform(np.array([[3.0, 4.0, 2.5]])), [[3.0, 4.0, 0.25]])
    with pytest.raises(TypeError, match="footwall must be a Mesh"):
        bt.Unfold(object(), plane(10.0))


def test_local_anisotropy_and_local_grid_take_a_foreign_mesh():
    surface = plane(0.0)
    targets = np.array([[0.0, 0.0, 1.0], [5.0, 5.0, -1.0]])
    ours = bt.LocalAnisotropy.from_mesh(native(surface), targets)
    theirs = bt.LocalAnisotropy.from_mesh(surface, targets)
    np.testing.assert_array_equal(theirs.angles, ours.angles)
    np.testing.assert_array_equal(theirs.ratios, np.tile([1.0, 0.2], (2, 1)))
    moved = bt.LocalGrid(shift=(100.0, -50.0), z_shift=3.0).apply(box((0, 0, 0), (10, 10, 10)))
    assert isinstance(moved, bt.Mesh)
    np.testing.assert_allclose(moved.coords.min(axis=0), [100.0, -50.0, 3.0])
    assert moved.volume == pytest.approx(1000.0)


def test_section_plots_trace_a_foreign_mesh():
    from matplotlib.collections import LineCollection

    _, ax = bt.plot.slab(
        np.empty((0, 3)), plane=((5, 5, 5), 90, 90), thickness=1, meshes=box((0, 0, 0), (10, 10, 10))
    )
    (traces,) = [c for c in ax.collections if isinstance(c, LineCollection)]
    length = sum(np.linalg.norm(s[1] - s[0]) for s in traces.get_segments())
    assert length == pytest.approx(40.0)


def test_scenes_draw_a_foreign_mesh():
    foreign = box((0, 0, 0), (10, 10, 10))
    scene = bt.plot3d.Scene()
    scene.add(foreign)
    assert scene._layers[-1]["kind"] == "mesh"
    assert bt.plot3d.plot(foreign)._layers[-1]["kind"] == "mesh"


def test_every_mesh_parameter_is_covered():
    stub = ast.parse(STUB.read_text())
    found = set()
    for node in ast.walk(stub):
        if isinstance(node, ast.ClassDef):
            for item in node.body:
                if isinstance(item, ast.FunctionDef):
                    found |= _mesh_args(f"{node.name}.{item.name}", item)
    for node in stub.body:
        if isinstance(node, ast.FunctionDef):
            found |= _mesh_args(node.name, node)
    for module in (bt, bt.plot, bt.plot3d):
        for name, value in vars(module).items():
            if inspect.isclass(value) and value.__module__.startswith("boitata."):
                members = [(f"{name}.{k}", v) for k, v in vars(value).items() if inspect.isfunction(v)]
            elif inspect.isfunction(value) and value.__module__.startswith("boitata."):
                members = [(name, value)]
            else:
                continue
            for qualified, func in members:
                found |= {f"{qualified}.{arg}" for arg in _documented_mesh_args(inspect.getdoc(func) or "")}
    assert found - COVERED == set(), "a mesh parameter has no foreign-mesh test"


COVERED = {
    "BlockModel.subblock.meshes",
    "BlockModel.from_meshes.meshes",
    "BlockModel.from_extents.objects",
    "Drillholes.mesh_intervals.mesh",
    "snap_to_surface.surface",
    "planned_drillholes.topography",
    "Mesh.merge.other",
    "Mesh.overlap.other",
    "Mesh.subtract.other",
    "Unfold.__init__.footwall",
    "Unfold.__init__.hangingwall",
    "assign_domain.mesh",
    "LocalAnisotropy.from_mesh.mesh",
    "write_mesh.mesh",
    "write_vtk.data",
    "slab.meshes",
    "Scene.add.data",
    "plot.data",
    "spacing_study.topography",
}


def _mesh_args(qualified, func):
    args = [*func.args.posonlyargs, *func.args.args, *func.args.kwonlyargs]
    args += [a for a in (func.args.vararg, func.args.kwarg) if a is not None]
    return {
        f"{qualified}.{a.arg}"
        for a in args
        if a.annotation is not None and re.search(r"\bMesh\b", ast.unparse(a.annotation))
    }


def _documented_mesh_args(doc):
    section, out = None, set()
    lines = doc.splitlines()
    for i, line in enumerate(lines):
        if i + 1 < len(lines) and set(lines[i + 1].strip()) == {"-"} and line.strip():
            section = line.strip()
        match = re.match(r"^(\w+(?:, \w+)*) : (.*)$", line)
        if section == "Parameters" and match and re.search(r"\bMesh\b", match[2]):
            out |= set(match[1].split(", "))
    return out


def test_spacing_study_takes_a_foreign_topography():
    rng = np.random.default_rng(5)
    coords = np.c_[rng.uniform(0, 50, (30, 2)), rng.uniform(0, 10, 30)]
    sgs = bt.SGS(bt.Variogram([("spherical", 1.0, 30.0)]), bt.Search(radius=40, max_samples=8))
    sgs = sgs.fit(coords, rng.normal(size=30))
    grid = bt.BlockModel((0, 0, 0), (5, 5, 5), (10, 10, 2))
    options = {"spacings": [20.0], "truths": 1, "n": 2, "composite_length": np.inf}
    ours = bt.spacing_study(sgs, grid, topography=native(plane(10.0)), **options)
    theirs = bt.spacing_study(sgs, grid, topography=plane(10.0), **options)
    for name in ours.column_names:
        np.testing.assert_array_equal(theirs[name], ours[name], err_msg=name)


def test_mesh_files_still_round_trip_and_warn_naming_wireframes(tmp_path):
    solid = box((0, 0, 0), (10, 10, 10))
    for name in ("box.stl", "box.obj", "box.ply", "box.off", "box.msh", "box.dxf"):
        path = tmp_path / name
        with pytest.warns(DeprecationWarning, match=r"wireframes\.write\(path, mesh\)") as wrote:
            bt.write_mesh(path, solid)
        with pytest.warns(DeprecationWarning, match=r"wireframes\.read_mesh\(path\)") as read:
            back = bt.read_mesh(path)
        assert wrote[0].filename == read[0].filename == __file__
        assert back.volume == pytest.approx(1000.0)
        assert back.area == pytest.approx(600.0)


def test_only_the_mesh_path_of_vtk_files_warns(tmp_path):
    with pytest.warns(DeprecationWarning, match=r"wireframes\.write\(path, mesh\)") as wrote:
        bt.write_vtk(tmp_path / "box.vtp", box((0, 0, 0), (10, 10, 10)))
    with pytest.warns(DeprecationWarning, match=r"wireframes\.read_mesh\(path\)") as read:
        back = bt.read_vtk(tmp_path / "box.vtp")
    assert wrote[0].filename == read[0].filename == __file__
    assert isinstance(back, bt.Mesh) and back.volume == pytest.approx(1000.0)
    points = bt.PointSet(np.arange(9.0).reshape(3, 3), {"G": np.arange(3.0)})
    model = bt.BlockModel((0, 0, 0), (1, 1, 1), (2, 2, 2), attributes={"G": np.arange(8.0)})
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        for name, data in (("points.vtp", points), ("model.vti", model)):
            bt.write_vtk(tmp_path / name, data)
            np.testing.assert_array_equal(bt.read_vtk(tmp_path / name)["G"], data["G"])
