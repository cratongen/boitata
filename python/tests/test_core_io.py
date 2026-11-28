import itertools
import math
import struct
import sys

import boitata as bt
import numpy as np
import pytest

pytestmark = pytest.mark.filterwarnings(
    r"ignore:boitata\.(read|write)_(mesh|vtk) .*deprecated:DeprecationWarning"
)


@pytest.fixture
def samples(tmp_path):
    path = tmp_path / "samples.csv"
    path.write_text("X,Y,au,rock\n1,3,0.5,ox\n2,4,-999,fr\n")
    return path


def test_read_csv_maps_nodata_to_null(samples):
    table = bt.read_csv(samples)
    assert table.column_names == ["X", "Y", "au", "rock"]
    au = table["au"]
    assert au[0] == 0.5 and math.isnan(au[1])
    assert list(table["rock"]) == ["ox", "fr"]


def test_pointset_from_table_and_back(samples):
    points = bt.PointSet.from_table(bt.read_csv(samples), crs="EPSG:32611")
    np.testing.assert_array_equal(points.coords, [[1, 3, 0], [2, 4, 0]])
    assert len(points) == 2 and points.crs == "EPSG:32611"
    assert points.to_table().column_names == ["x", "y", "z", "au", "rock"]


def test_pointset_accepts_2d_coords_and_dict():
    points = bt.PointSet([[0, 0], [1, 1]], {"v": [1.0, np.nan]})
    assert points.coords.shape == (2, 3)
    assert math.isnan(points["v"][1])


def test_invalid_input_is_value_error_and_boitata_error():
    with pytest.raises(bt.InvalidInput) as info:
        bt.PointSet([[0, 0, 0]], {"v": [1.0, 2.0]})
    assert isinstance(info.value, ValueError) and isinstance(info.value, bt.BoitataError)
    with pytest.raises(bt.FileError):
        bt.read_csv("missing.csv")


def test_blockmodel_rotation_mask_and_regular():
    model = bt.BlockModel(
        origin=(100, 200),
        size=(10, 5),
        count=(3, 2),
        rotation=(90, 0, 0),
        attributes={"v": np.arange(6.0)},
    )
    assert model.count == [3, 2, 1] and len(model) == 6
    np.testing.assert_allclose(model.coords[0], [102.5, 195.0, 0.5])

    masked = model.filter(np.array([True, False, True, False, False, True]))
    np.testing.assert_array_equal(masked.index, [0, 2, 5])
    back = masked.to_regular()
    assert back.index is None
    np.testing.assert_array_equal(np.isnan(back["v"]), [False, True, False, True, True, False])


def test_to_crs_round_trips_and_keeps_regular_models():
    points = bt.PointSet(np.array([[-51.3, -23.4, 600.0]]), {"au": [1.0]}, crs="EPSG:4618")
    utm = points.to_crs("EPSG:31982")
    assert utm.crs == "EPSG:31982" and utm.length_unit == "m"
    np.testing.assert_allclose(utm.coords, [[469296.7753, 7412114.7039, 600.0]], atol=1e-3)
    np.testing.assert_allclose(utm.to_crs("EPSG:4618").coords, points.coords, atol=1e-9)
    model = bt.BlockModel((0, 0, 0), (10, 10, 10), (2, 2, 1), crs="EPSG:31982", length_unit="m")
    assert isinstance(model.to_crs("EPSG:32722"), bt.BlockModel)
    centroids = model.to_crs("EPSG:4326")
    assert isinstance(centroids, bt.PointSet) and len(centroids) == 4
    with pytest.raises(bt.InvalidInput, match="SIRGAS 2000"):
        points.to_crs("EPSG:27700")


def test_discretize_keeps_each_node_in_its_block():
    model = bt.BlockModel(origin=(100, 200, 0), size=(10, 5, 2), count=(3, 2, 2), rotation=(30, 20, 10))
    masked = model.filter(np.arange(12) % 3 != 1)
    nodes = masked.discretize((2, 3, 2))
    assert len(nodes) == 12 * len(masked) and nodes.size == pytest.approx([5, 5 / 3, 1])
    block = nodes["block"].astype(int)
    np.testing.assert_allclose(np.bincount(block, nodes.volumes), masked.volumes)
    np.testing.assert_allclose(np.bincount(block, weights=nodes.coords[:, 0]) / 12, masked.coords[:, 0])
    flat = bt.BlockModel(origin=(0, 0), size=(10, 10), count=(2, 2)).discretize(4)
    assert flat.count == [8, 8, 1]
    parent = np.array([0, 0], dtype=np.uint64)
    sub = bt.BlockModel.subblocked(
        (0, 0), (10, 10), (2, 2), parent, [[0, 0, 0, 0.3, 1, 1], [0.3, 0, 0, 1, 1, 1]]
    )
    np.testing.assert_allclose(
        np.bincount(sub.discretize(3)["block"].astype(int), sub.discretize(3).volumes), [30, 70]
    )
    with pytest.raises(bt.InvalidInput):
        model.discretize(0)


def test_gslib_round_trip(tmp_path):
    source = tmp_path / "grid.dat"
    source.write_text("grid\n2\nau\ncu\n1 -999\n0.25 3\n")
    table = bt.read_gslib(source)
    bt.write_gslib(tmp_path / "out.dat", table, nodata=-1.0)
    assert "-1" in (tmp_path / "out.dat").read_text().split()
    back = bt.read_gslib(tmp_path / "out.dat", nodata=[-1])
    np.testing.assert_array_equal(back["cu"], table["cu"])


def test_nodata_numbers_match_numerically_and_strings_as_tokens(tmp_path):
    path = tmp_path / "v.csv"
    path.write_text("v,rock\n-999.0,ox\n-999,none\n1,fr\n")
    numeric = bt.read_csv(path, nodata=[-999, "none"])
    assert np.isnan(numeric["v"][:2]).all() and list(numeric["rock"]) == ["ox", None, "fr"]
    assert np.isnan(bt.read_csv(path, nodata=["-999"])["v"]).tolist() == [False, True, False]
    with pytest.raises(TypeError):
        bt.read_csv(path, [-999])
    with pytest.raises(TypeError):
        bt.write_gslib(path, bt.read_csv(path), -1.0)


def test_arrow_interop():
    pa = pytest.importorskip("pyarrow")
    pl = pytest.importorskip("polars")
    pytest.importorskip("pandas")
    points = bt.PointSet([[0, 0], [1, 2]], {"v": [1.0, 2.0]})
    assert pa.table(points).column_names == ["x", "y", "z", "v"]
    assert pl.DataFrame(points)["v"].to_list() == [1.0, 2.0]
    back = bt.Table(pa.table({"a": [1.5, None]}))
    assert back.num_rows == 2 and math.isnan(back["a"][1])
    assert points.attributes.to_pandas()["v"].tolist() == [1.0, 2.0]


def test_parquet_round_trips_containers(tmp_path):
    points = bt.PointSet([[0, 0, 1], [1, 2, 3]], {"v": [1.0, np.nan]}, crs="EPSG:32611")
    bt.write_parquet(tmp_path / "p.parquet", points)
    back = bt.read_parquet(tmp_path / "p.parquet")
    assert isinstance(back, bt.PointSet) and back.crs == "EPSG:32611"
    np.testing.assert_array_equal(back.coords, points.coords)
    assert math.isnan(back["v"][1])

    model = bt.BlockModel(
        origin=(0, 0), size=(10, 10), count=(4, 3), rotation=(30, 0, 0), attributes={"g": np.arange(12.0)}
    )
    masked = model.filter(np.arange(12) % 5 == 0)
    bt.write_parquet(tmp_path / "b.parquet", masked)
    back = bt.read_parquet(tmp_path / "b.parquet")
    assert isinstance(back, bt.BlockModel) and back.rotation == [30.0, 0.0, 0.0]
    np.testing.assert_array_equal(back.index, masked.index)
    np.testing.assert_array_equal(back["g"], masked["g"])


def test_parquet_is_readable_by_other_tools(tmp_path):
    pl = pytest.importorskip("polars")
    bt.write_parquet(
        tmp_path / "b.parquet",
        bt.BlockModel(origin=(0, 0), size=(1, 1), count=(2, 2), attributes={"g": [1.0, 2, 3, 4]}),
    )
    assert pl.read_parquet(tmp_path / "b.parquet")["g"].to_list() == [1, 2, 3, 4]
    assert isinstance(bt.read_parquet(tmp_path / "b.parquet"), bt.BlockModel)


def test_subblocked_model(tmp_path):
    parent = np.array([0, 0, 3], dtype=np.uint64)
    extents = [[0, 0, 0, 0.5, 1, 1], [0.5, 0, 0, 1, 1, 1], [0, 0, 0, 1, 1, 1]]
    model = bt.BlockModel.subblocked(
        (0, 0), (10, 10), (2, 2), parent, extents, subgrid=(2, 1, 1), attributes={"g": [1.0, 3.0, 5.0]}
    )
    np.testing.assert_allclose(model.volumes, [50, 50, 100])
    np.testing.assert_allclose(model.coords[1], [7.5, 5, 0.5])
    regular = model.to_regular()
    np.testing.assert_allclose(regular["g"][[0, 3]], [2.0, 5.0])
    bt.write_parquet(tmp_path / "s.parquet", model)
    back = bt.read_parquet(tmp_path / "s.parquet")
    np.testing.assert_allclose(back.extents, model.extents)
    with pytest.raises(bt.InvalidInput):
        bt.BlockModel.subblocked((0, 0), (10, 10), (2, 2), parent, extents, subgrid=(3, 1, 1))


def test_mesh_files_round_trip(tmp_path):
    vertices = [[0, 0, 0], [1.5, 0, 0], [0, 1, 0], [0, 0, 1]]
    tetra = bt.Mesh(vertices, [[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]])
    tetra = tetra.with_face_column("layer", ["a", "a", "b", "b"])
    for name in ("m.obj", "m.stl", "m.ply", "m.off", "m.dxf"):
        bt.write_mesh(tmp_path / name, tetra)
        back = bt.read_mesh(tmp_path / name)
        np.testing.assert_array_equal(back.coords[back.triangles], tetra.coords[tetra.triangles])
        assert back.is_closed and back.volume == pytest.approx(tetra.volume)
    assert list(back.face_attributes["layer"]) == ["a", "a", "b", "b"]
    bt.write_mesh(tmp_path / "a.stl", tetra, ascii=True)
    assert (tmp_path / "a.stl").read_text().startswith("solid")
    np.testing.assert_array_equal(
        bt.read_mesh(tmp_path / "a.stl").coords, bt.read_mesh(tmp_path / "m.stl").coords
    )
    graded = tetra.with_vertex_column("grade", [1.5, np.nan, 3.0, 4.0]).with_face_column(
        "domain", [1, 2, 2, 3]
    )
    for name, ascii in itertools.product(("g.ply", "g.msh"), (False, True)):
        bt.write_mesh(tmp_path / name, graded, ascii=ascii)
        back = bt.read_mesh(tmp_path / name)
        np.testing.assert_array_equal(back.coords[back.triangles], tetra.coords[tetra.triangles])
        np.testing.assert_array_equal(back.vertex_attributes["grade"], [1.5, np.nan, 3.0, 4.0])
        np.testing.assert_array_equal(back.face_attributes["domain"], [1, 2, 2, 3])
    grouped = tetra.with_face_column("physical", ["lid", "side", "side", "lid"])
    bt.write_mesh(tmp_path / "p.msh", grouped)
    assert list(bt.read_mesh(tmp_path / "p.msh").face_attributes["physical"]) == [
        "lid",
        "side",
        "side",
        "lid",
    ]
    with pytest.raises(bt.InvalidInput):
        bt.write_mesh(tmp_path / "m.vtk", tetra)
    with pytest.raises(bt.FileError):
        bt.read_mesh(tmp_path / "missing.obj")


def test_mesh_dxf_polyface_and_obj_groups(tmp_path):
    vertices = [[0, 0, 0], [1.5, 0, 0], [0, 1, 0], [0, 0, 1]]
    tetra = bt.Mesh(vertices, [[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]])
    layered = tetra.with_face_column("layer", ["a", "a", "b", "b"])
    bt.write_mesh(tmp_path / "p.dxf", layered, dxf_entity="polyface")
    assert "AcDbPolyFaceMesh" in (tmp_path / "p.dxf").read_text()
    back = bt.read_mesh(tmp_path / "p.dxf")
    np.testing.assert_array_equal(back.coords[back.triangles], tetra.coords[tetra.triangles])
    assert list(back.face_attributes["layer"]) == ["a", "a", "b", "b"]
    with pytest.raises(ValueError):
        bt.write_mesh(tmp_path / "p.dxf", tetra, dxf_entity="mesh")
    bt.write_mesh(tmp_path / "plain.obj", tetra)
    assert "group" not in bt.read_mesh(tmp_path / "plain.obj").face_attributes.column_names
    grouped = tetra.with_face_column("group", ["lid", "side", "side", "lid"])
    bt.write_mesh(tmp_path / "g.obj", grouped)
    back = bt.read_mesh(tmp_path / "g.obj")
    assert list(back.face_attributes["group"]) == ["lid", "side", "side", "lid"]


def test_untrusted_mesh_and_raster_headers_are_invalid_input(tmp_path):
    ply = (
        "ply\nformat ascii 1.0\nelement vertex 4\nproperty float x\nproperty float y\n"
        "property float z\nelement face 1\nproperty list uchar int vertex_indices\n"
        "end_header\n0 0 0\n1 0 0\n0 1 0\n0 0 1\n"
    )
    for body in ("3 1 2 -1\n", "3 1.9 2 3\n"):
        (tmp_path / "bad.ply").write_text(ply + body)
        with pytest.raises(bt.InvalidInput, match="whole number"):
            bt.read_mesh(tmp_path / "bad.ply")
    (tmp_path / "huge.ply").write_text("ply\nformat ascii 1.0\nelement foo 1000000000000\nend_header\n")
    with pytest.raises(bt.InvalidInput, match="no properties"):
        bt.read_mesh(tmp_path / "huge.ply")
    (tmp_path / "huge.msh").write_text(
        "$MeshFormat\n2.2 0 8\n$EndMeshFormat\n$Nodes\n3\n1 0 0 0\n2 1 0 0\n3 0 1 0\n"
        "$EndNodes\n$Elements\n1\n1 2 2 0 0 1 2 3\n$EndElements\n"
        '$NodeData\n1\n"a"\n0\n3\n0\n1000000\n0\n$EndNodeData\n'
    )
    with pytest.raises(bt.InvalidInput, match="from 1 to 9"):
        bt.read_mesh(tmp_path / "huge.msh")
    tags = [
        (256, 4, 1, 200_000),
        (257, 4, 1, 200_000),
        (258, 3, 1, 32),
        (259, 3, 1, 1),
        (262, 3, 1, 1),
        (273, 4, 1, 230),
        (277, 3, 1, 1),
        (278, 4, 1, 200_000),
        (279, 4, 1, 4),
        (339, 3, 1, 3),
        (33550, 12, 3, 158),
        (33922, 12, 6, 182),
    ]
    tiff = b"II*\0" + struct.pack("<IH", 8, len(tags))
    for tag, kind, count, value in tags:
        packed = struct.pack("<HH", value, 0) if kind == 3 else struct.pack("<I", value)
        tiff += struct.pack("<HHI", tag, kind, count) + packed
    tiff += struct.pack("<I9df", 0, 1.0, 1.0, *[0.0] * 7, 1.5)
    (tmp_path / "huge.tif").write_bytes(tiff)
    with pytest.raises(bt.InvalidInput, match="bytes of image data"):
        bt.read_geotiff(tmp_path / "huge.tif")


def test_shapefile_round_trip(tmp_path):
    points = bt.PointSet(
        [[500000.5, 7000000.25, 350.0], [500010.0, 7000020.0, -12.5]],
        {"au": [0.1 + 0.2, float("nan")], "rock": ["óxido", "fresh"]},
        crs='PROJCS["SIRGAS 2000 / UTM zone 22S"]',
    )
    bt.write_shapefile(tmp_path / "collars.shp", points)
    back = bt.read_shapefile(tmp_path / "collars.shp")
    np.testing.assert_array_equal(back.coords, points.coords)
    np.testing.assert_array_equal(back["au"], points["au"])
    assert list(back["rock"]) == list(points["rock"]) and back.crs == points.crs
    with pytest.raises(bt.InvalidInput):
        bt.write_shapefile(tmp_path / "long.shp", points.with_column("a_long_column", [1, 2]))


def test_geojson_round_trip_in_longitude_latitude(tmp_path):
    points = bt.PointSet(
        [[500000.5, 7000000.25, 350.0], [500010.0, 7000020.0, -12.5]],
        {"rock": ["óxido", None], "au": [0.3, float("nan")]},
        crs="EPSG:31982",
    )
    bt.write_geojson(tmp_path / "collars.geojson", points)
    back = bt.read_geojson(tmp_path / "collars.geojson")
    assert back.crs == "EPSG:4326" and back.column_names == ["rock", "au"]
    np.testing.assert_allclose(back.to_crs("EPSG:31982").coords, points.coords, atol=1e-6)
    assert np.isnan(back["au"][1]) and list(back["rock"]) == ["óxido", None]
    pit = [[-51.0, -20.0], [-50.9, -20.0], [-50.9, -19.9], [-51.0, -19.9]]
    hole = [[-50.96, -19.96], [-50.94, -19.96], [-50.94, -19.94], [-50.96, -19.94]]
    lines = bt.Polylines([pit, hole, pit[:2]], closed=[True, True, False], features=[0, 0, 1])
    bt.write_geojson(tmp_path / "pit.geojson", lines)
    back = bt.read_geojson(tmp_path / "pit.geojson")
    assert len(back) == 2 and list(back.closed) == [True, True, False]
    np.testing.assert_allclose(back.area(), lines.area(), equal_nan=True)


def test_polylines_parts_features_and_points():
    pit = [[0, 0], [10, 0], [10, 10], [0, 10]]
    hole = [[4, 4], [6, 4], [6, 6], [4, 6]]
    section = [[20, 0, 5], [30, 0, 5], [40, 5, 5]]
    lines = bt.Polylines(
        [pit, hole, section],
        closed=[True, True, False],
        features=[0, 0, 1],
        attributes={"name": ["pit", "s1"]},
    )
    assert len(lines) == 2 and lines.feature.tolist() == [0, 0, 1]
    assert lines.closed.tolist() == [True, True, False] and lines.coords.shape == (11, 3)
    np.testing.assert_array_equal(lines.parts[2], section)
    points = lines.to_points()
    assert list(points["name"]) == ["pit"] * 8 + ["s1"] * 3
    assert points["part"].tolist() == [0] * 4 + [1] * 4 + [2] * 3
    assert lines.with_column("id", [1, 2])["id"].tolist() == [1, 2]
    with pytest.raises(bt.InvalidInput):
        bt.Polylines([pit[:2]], closed=True)
    with pytest.raises(bt.InvalidInput):
        bt.Polylines([pit, hole], features=[1, 1])


def test_geotiff_round_trip(tmp_path):
    au = [0.1, float("nan"), 3.0, 4.0, 5.0, 6.0]
    cu = np.arange(6, dtype=np.float32)
    grid = bt.BlockModel(
        origin=(500000.0, 7000000.0),
        size=(2.5, 4.0),
        count=(3, 2),
        attributes={"au": au, "cu": cu},
        crs="EPSG:31982",
    )
    bt.write_geotiff(tmp_path / "grid.tif", grid)
    back = bt.read_geotiff(tmp_path / "grid.tif")
    assert (back.origin, back.size, back.count, back.crs) == (grid.origin, grid.size, grid.count, grid.crs)
    np.testing.assert_array_equal(back["au"], grid["au"])
    np.testing.assert_array_equal(back["cu"], grid["cu"])

    turned = bt.BlockModel(
        origin=(10, 20), size=(1, 2), count=(4, 3), rotation=(30, 0, 0), attributes={"v": np.arange(12.0)}
    )
    bt.write_geotiff(tmp_path / "turned.tif", turned)
    back = bt.read_geotiff(tmp_path / "turned.tif")
    np.testing.assert_allclose(back.coords, turned.coords)
    np.testing.assert_array_equal(back["v"], turned["v"])
    assert np.isnan(bt.read_geotiff(tmp_path / "turned.tif", nodata=0)["v"][0])

    with pytest.raises(bt.InvalidInput):
        bt.write_geotiff(
            tmp_path / "deep.tif", bt.BlockModel(origin=(0, 0, 0), size=(1, 1, 1), count=(2, 2, 2))
        )
    with pytest.raises(bt.InvalidInput):
        bt.write_geotiff(tmp_path / "clash.tif", turned, nodata=5.0)


def test_jpeg_round_trip(tmp_path):
    x, y = np.meshgrid(np.arange(32), np.arange(16))
    gray = np.round(127.5 + 100 * np.sin(x.ravel() / 5) * np.cos(y.ravel() / 4))
    photo = bt.BlockModel(
        origin=(500000.0, 7000000.0),
        size=(0.5, 0.5),
        count=(32, 16),
        rotation=(30, 0, 0),
        attributes={"r": gray, "g": 255 - gray, "b": np.full(512, 128.0)},
        crs="EPSG:31982",
    )
    bt.write_jpeg(tmp_path / "photo.jpg", photo, quality=100)
    assert (tmp_path / "photo.jgw").exists()
    back = bt.read_jpeg(tmp_path / "photo.jpg")
    np.testing.assert_allclose(back.coords, photo.coords)
    assert back.crs == photo.crs
    np.testing.assert_allclose(back["band_1"], photo["r"], atol=3)
    np.testing.assert_allclose(back["band_3"], photo["b"], atol=3)

    with pytest.raises(bt.InvalidInput):
        bt.write_jpeg(tmp_path / "bad.jpg", photo.with_column("r", gray + 0.5))
    with pytest.raises(bt.InvalidInput):
        bt.read_jpeg(tmp_path / "missing.jpg")


def test_segy_round_trip(tmp_path):
    amplitude = np.arange(60, dtype=np.float32) - 20
    amplitude[[4, 31]] = np.nan
    cube = bt.BlockModel(
        origin=(500000.0, 7000000.0, -50.0),
        size=(25.0, 12.5, 4.0),
        count=(3, 4, 5),
        attributes={"amplitude": amplitude},
    )
    bt.write_segy(tmp_path / "cube.sgy", cube, "amplitude", nodata=-999.0)
    back = bt.read_segy(tmp_path / "cube.sgy", nodata=-999.0)
    assert (back.size, back.count, back.rotation) == (cube.size, cube.count, cube.rotation)
    np.testing.assert_allclose(back.origin, cube.origin)
    np.testing.assert_array_equal(back["amplitude"], cube["amplitude"])
    bt.write_segy(tmp_path / "again.sgy", back, "amplitude", nodata=-999.0)
    again = bt.read_segy(tmp_path / "again.sgy", column="vp", nodata=-999.0)
    np.testing.assert_allclose(again.coords, back.coords)
    np.testing.assert_array_equal(again["vp"], back["amplitude"])

    turned = bt.BlockModel(origin=(0, 0, 0), size=(1, 1, 1), count=(2, 2, 2), rotation=(30, 10, 0))
    with pytest.raises(bt.InvalidInput):
        bt.write_segy(tmp_path / "dip.sgy", turned.with_column("v", np.zeros(8)), "v")
    with pytest.raises(bt.InvalidInput):
        bt.read_segy(tmp_path / "cube.sgy", x_byte=239)


def test_polylines_shapefile_round_trip(tmp_path):
    pit = [[0, 0, 1], [0, 10, 1], [10, 10, 1], [10, 0, 1]]
    hole = [[4, 4, 2], [6, 4, 2], [6, 6, 2], [4, 6, 2]]
    pits = bt.Polylines(
        [pit, hole], closed=True, features=[0, 0], attributes={"name": ["pit"]}, crs="EPSG:31982"
    )
    bt.write_shapefile(tmp_path / "pit.shp", pits)
    back = bt.read_shapefile(tmp_path / "pit.shp")
    assert isinstance(back, bt.Polylines) and back.crs == pits.crs and list(back["name"]) == ["pit"]
    np.testing.assert_array_equal(back.coords, pits.coords)
    assert back.closed.tolist() == [True, True] and back.feature.tolist() == [0, 0]
    with pytest.raises(bt.InvalidInput):
        bt.write_shapefile(tmp_path / "mixed.shp", bt.Polylines([pit, hole[:2]], closed=[True, False]))


def test_polylines_arrow_long_table_and_parquet(tmp_path):
    pl = pytest.importorskip("polars")
    pit = [[0, 0, 1], [10, 0, 1], [10, 10, 1], [0, 10, 1]]
    hole = [[4, 4, 1], [6, 4, 1], [6, 6, 1], [4, 6, 1]]
    pits = bt.Polylines(
        [pit, hole, pit[:3]], closed=True, features=[0, 0, 1], attributes={"ID": ["a", "b"]}, crs="EPSG:31982"
    )
    frame = pl.DataFrame(pits)
    assert frame.height == 2 and frame["closed"].to_list() == [[True, True], [True]]
    assert frame["geometry"][0][1][0] == {"x": 4.0, "y": 4.0, "z": 1.0}

    long = pl.DataFrame(pits.to_points()).drop("feature").rename({"x": "X", "y": "Y"})
    back = bt.Polylines.from_table(long, z="z", part="part", closed=True, crs=pits.crs)
    assert pl.DataFrame(back).equals(frame) and back.crs == pits.crs

    bt.write_parquet(tmp_path / "pits.parquet", pits)
    back = bt.read_parquet(tmp_path / "pits.parquet")
    assert isinstance(back, bt.Polylines) and back.crs == pits.crs
    assert pl.DataFrame(back).equals(frame)


@pytest.mark.parametrize(
    "method, missing, packages",
    [
        ("to_polars", "polars", "polars"),
        ("to_pyarrow", "pyarrow", "pyarrow"),
        ("to_pandas", "pandas", "pandas pyarrow"),
        ("to_pandas", "pyarrow", "pandas pyarrow"),
    ],
)
def test_table_conversion_without_the_package_names_pip_and_conda(monkeypatch, method, missing, packages):
    monkeypatch.setitem(sys.modules, missing, None)
    table = bt.PointSet(np.zeros((1, 3)), {"v": [1.0]}).attributes
    hint = (
        f"Table.{method} needs {packages}: pip install {packages} or conda install -c conda-forge {packages}"
    )
    with pytest.raises(ImportError, match=f"^{hint}$"):
        getattr(table, method)()


def test_write_parquet_keeps_float32(tmp_path):
    pq = pytest.importorskip("pyarrow.parquet")
    values = np.arange(10, dtype=np.float32)
    bt.write_parquet(tmp_path / "t.parquet", {"v": values})
    assert pq.read_schema(tmp_path / "t.parquet").field("v").type == "float"
    np.testing.assert_array_equal(np.asarray(bt.read_parquet(tmp_path / "t.parquet")["v"]), values)


def test_write_parquet_keeps_nan_as_null(tmp_path):
    pq = pytest.importorskip("pyarrow.parquet")
    bt.write_parquet(tmp_path / "t.parquet", {"v": np.array([1.0, np.nan], dtype=np.float32)})
    assert pq.read_table(tmp_path / "t.parquet")["v"].null_count == 1


def test_stl_welds_negative_zero(tmp_path):
    corners = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)]
    lines = ["solid a"]
    n = 0
    for tri in [(0, 2, 1), (0, 1, 3), (1, 2, 3), (0, 3, 2)]:
        lines += ["facet normal 0 0 1", "outer loop"]
        for j in tri:
            x, y, z = corners[j]
            n += 1
            lines.append(f"vertex {'-0.0' if n == 1 else float(x)} {float(y)} {float(z)}")
        lines += ["endloop", "endfacet"]
    path = tmp_path / "a.stl"
    path.write_text("\n".join([*lines, "endsolid a", ""]))
    assert bt.read_mesh(path).is_closed


def test_a_crs_name_that_is_not_ascii_is_invalid_not_a_panic():
    points = bt.PointSet(np.zeros((1, 3)), crs="Amap\u00e1")
    with pytest.raises(bt.InvalidInput):
        points.to_crs("EPSG:4326")
