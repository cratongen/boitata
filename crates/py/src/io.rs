use std::collections::HashMap;
use std::path::PathBuf;

use arrow_array::RecordBatch;

use boitata_io::{CsvOptions, Nodata, Shapes, Vtk};
use numpy::PyArray2;
use pyo3::prelude::*;
use pyo3::types::PyBytes;

use crate::blocks::Mesh;
use crate::containers::{PyBlockModel, PyPointSet, PyPolylines, coords_array};
use crate::table::{Table, fill_units, to_batch, to_batches};
use crate::{deprecated, error, invalid};

const READ_MESH_DEPRECATED: &str = "boitata.read_mesh is deprecated and goes away in 0.9.0: read the file with wireframes.read_mesh(path), whose Mesh every boitatá function takes as it is";
const WRITE_MESH_DEPRECATED: &str = "boitata.write_mesh is deprecated and goes away in 0.9.0: write the mesh with wireframes.write(path, mesh)";
const READ_VTK_DEPRECATED: &str = "boitata.read_vtk of a mesh file is deprecated and goes away in 0.9.0: read it with wireframes.read_mesh(path), whose Mesh every boitatá function takes as it is";
const WRITE_VTK_DEPRECATED: &str = "boitata.write_vtk of a Mesh is deprecated and goes away in 0.9.0: write it with wireframes.write(path, mesh)";

pub(crate) fn io_error(e: boitata_io::Error) -> PyErr {
    match e {
        boitata_io::Error::Io(e) => error("FileError", e),
        e => invalid(e),
    }
}

fn nodata(values: Option<Vec<Bound<PyAny>>>) -> PyResult<Vec<Nodata>> {
    let Some(values) = values else {
        return Ok(boitata_io::default_nodata());
    };
    values
        .iter()
        .map(|v| match v.extract::<String>() {
            Ok(s) => Ok(Nodata::Text(s)),
            Err(_) => v
                .extract::<f64>()
                .map(Nodata::Number)
                .map_err(|_| invalid("nodata must hold numbers or strings")),
        })
        .collect()
}

/// Reads a headed CSV; numbers become float64, `nodata` values become null.
///
/// Parameters
/// ----------
/// path : str or Path
///     The file.
/// nodata : sequence of float or str, optional
///     Values read as null. Numbers match numerically (-999 matches
///     ``-999.0``), strings match tokens case-insensitively. Default -99,
///     -999, 1e21 and text such as ``NA``, ``N/A`` or ``NULL``. Empty cells
///     are always null.
/// delimiter : str, default ","
///     Single-byte field separator.
/// units : dict of str to str, optional
///     Column name to unit for columns that have none; the defaults of
///     `set_units` fill the rest.
///
/// Notes
/// -----
/// A header such as ``au [g/t]`` or ``au (g/t)`` reads as column ``au`` with
/// unit ``g/t`` when the bracket holds a unit.
#[pyfunction]
#[pyo3(signature = (path, *, nodata=None, delimiter=",", units=None))]
fn read_csv(
    py: Python,
    path: PathBuf,
    nodata: Option<Vec<Bound<PyAny>>>,
    delimiter: &str,
    units: Option<HashMap<String, String>>,
) -> PyResult<Table> {
    let &[delimiter] = delimiter.as_bytes() else {
        return Err(invalid("delimiter must be a single byte"));
    };
    let options = CsvOptions {
        delimiter,
        nodata: self::nodata(nodata)?,
    };
    let batch = py
        .detach(|| boitata_io::read_csv(path, &options))
        .map_err(io_error)?;
    Ok(Table(fill_units(batch, units.as_ref())?))
}

/// Writes a headed CSV.
#[pyfunction]
#[pyo3(signature = (path, table))]
fn write_csv(py: Python, path: PathBuf, table: &Bound<PyAny>) -> PyResult<()> {
    let batch = to_batch(table)?;
    py.detach(|| boitata_io::write_csv(path, &batch))
        .map_err(io_error)
}

/// Reads a GSLIB file; the title is kept in the schema metadata and
/// `nodata` values, as in `read_csv`, become null. `units` gives columns their
/// units as in `read_csv`.
#[pyfunction]
#[pyo3(signature = (path, *, nodata=None, units=None))]
fn read_gslib(
    py: Python,
    path: PathBuf,
    nodata: Option<Vec<Bound<PyAny>>>,
    units: Option<HashMap<String, String>>,
) -> PyResult<Table> {
    let nodata = self::nodata(nodata)?;
    let batch = py
        .detach(|| boitata_io::read_gslib(path, &nodata))
        .map_err(io_error)?;
    Ok(Table(fill_units(batch, units.as_ref())?))
}

/// Writes numeric columns as GSLIB; nulls are written as `nodata`.
#[pyfunction]
#[pyo3(signature = (path, table, *, nodata=-999.0))]
fn write_gslib(py: Python, path: PathBuf, table: &Bound<PyAny>, nodata: f64) -> PyResult<()> {
    let batch = to_batch(table)?;
    py.detach(|| boitata_io::write_gslib(path, &batch, nodata))
        .map_err(io_error)
}

/// Writes a PointSet, a BlockModel, Polylines or any table to Parquet;
/// containers keep their geometry, layout and CRS in the file metadata.
/// Polylines are stored one row per feature, as ``Polylines.to_table``.
#[pyfunction]
#[pyo3(signature = (path, data))]
fn write_parquet(py: Python, path: PathBuf, data: &Bound<PyAny>) -> PyResult<()> {
    if let Ok(points) = data.cast::<PyPointSet>() {
        let points = &points.get().0;
        return py
            .detach(|| boitata_io::write_points(path, points))
            .map_err(io_error);
    }
    if let Ok(lines) = data.cast::<PyPolylines>() {
        let lines = &lines.get().0;
        return py
            .detach(|| boitata_io::write_polylines(path, lines))
            .map_err(io_error);
    }
    if let Ok(model) = data.cast::<PyBlockModel>() {
        let model = &model.get().0;
        return py
            .detach(|| boitata_io::write_block_model(path, model))
            .map_err(io_error);
    }
    let (schema, batches) = to_batches(data)?;
    py.detach(|| boitata_io::write_parquet_batches(path, schema, &batches))
        .map_err(io_error)
}

/// Reads Parquet as the PointSet, BlockModel or Polylines it was written
/// from, or a Table. `units` gives columns their units as in `read_csv`;
/// units stored in the file are kept as written, even when not understood.
/// `length_unit` is the unit of coordinates the file does not give one, by
/// default that of `set_units`.
#[pyfunction]
#[pyo3(signature = (path, *, units=None, length_unit=None))]
fn read_parquet(
    py: Python,
    path: PathBuf,
    units: Option<HashMap<String, String>>,
    length_unit: Option<String>,
) -> PyResult<Py<PyAny>> {
    let fill = |batch: &RecordBatch| fill_units(batch.clone(), units.as_ref());
    let length = |stored: Option<String>| match stored {
        Some(u) => Ok(Some(u)),
        None => crate::table::length_unit(length_unit.clone()),
    };
    let stored = py
        .detach(|| boitata_io::read_parquet(path))
        .map_err(io_error)?;
    Ok(match stored {
        boitata_io::Stored::Polylines(l) => {
            let mut l = l.with_attributes(fill(l.attributes())?).map_err(invalid)?;
            l.length_unit = length(l.length_unit)?;
            Py::new(py, PyPolylines(l))?.into_any()
        }
        boitata_io::Stored::Points(p) => {
            let mut p = p.with_attributes(fill(p.attributes())?).map_err(invalid)?;
            p.length_unit = length(p.length_unit)?;
            PyPointSet(p).into_pyobject(py)?.into_any().unbind()
        }
        boitata_io::Stored::Blocks(b) => {
            let mut b = b.with_attributes(fill(b.attributes())?).map_err(invalid)?;
            b.length_unit = length(b.length_unit)?;
            PyBlockModel(b).into_pyobject(py)?.into_any().unbind()
        }
        boitata_io::Stored::Table(t) => Table(fill(&t)?).into_pyobject(py)?.into_any().unbind(),
    })
}

/// Reads a `.obj`, `.stl`, `.dxf`, `.ply`, `.off` or `.msh` mesh.
///
/// Deprecated: wireframes reads meshes, with `wireframes.read_mesh(path)`,
/// and every boitatá function takes its Mesh. `read_mesh` goes away in
/// 0.9.0, once wireframes also reads Gmsh `.msh`.
///
/// Parameters
/// ----------
/// path : str or Path
///     The file. OBJ `g` groups become a face column `group` when the file
///     has any. PLY (ASCII or binary) vertex and face properties other than
///     positions and vertex indices become float columns, NaN as null. Gmsh
///     MSH (4.1 ASCII or binary, 2.2 ASCII) reads triangles and quadrangles,
///     physical groups as a face column `physical` and node and element data
///     as float columns, one per component, null where the data has no
///     value. DXF reads `3DFACE`, polyface `POLYLINE` and `MESH` (level-0
///     cage, ASCII files only) entities as triangles with a face column
///     `layer`; `MESH` faces come last.
///
/// Returns
/// -------
/// Mesh
///
/// Warns
/// -----
/// DeprecationWarning
///     On every call, naming `wireframes.read_mesh`.
#[pyfunction]
#[pyo3(signature = (path, *, length_unit=None))]
fn read_mesh(py: Python, path: PathBuf, length_unit: Option<String>) -> PyResult<Mesh> {
    deprecated(py, READ_MESH_DEPRECATED.into())?;
    let mut mesh = py
        .detach(|| boitata_io::read_mesh(path))
        .map_err(io_error)?;
    mesh.length_unit = crate::table::length_unit(length_unit)?;
    Ok(Mesh::from_core(mesh))
}

/// Writes a `.obj`, `.stl`, `.ply`, `.off`, Gmsh 4.1 `.msh` or ASCII R2000
/// `.dxf` mesh.
///
/// Deprecated: wireframes writes meshes, with `wireframes.write(path, mesh)`.
/// `write_mesh` goes away in 0.9.0, once wireframes also writes Gmsh `.msh`.
///
/// Parameters
/// ----------
/// path : str or Path
///     The file; its extension picks the format.
/// mesh : Mesh
///     The mesh. OBJ writes the face column `group` as `g` lines; PLY writes
///     numeric vertex and face columns as properties, nulls as NaN; MSH
///     writes them as node and element data, nulls left out, and the face
///     column `physical` as physical groups; DXF puts faces on the layer
///     named by the face column `layer`, else `0`.
/// ascii : bool, default False
///     Write ASCII instead of binary STL, PLY or MSH.
/// dxf_entity : {"3dface", "polyface"}, default "3dface"
///     One `3DFACE` per triangle, or one polyface `POLYLINE` with shared
///     vertices per layer, split past 32767 vertices or faces.
///
/// Warns
/// -----
/// DeprecationWarning
///     On every call, naming `wireframes.write`.
#[pyfunction]
#[pyo3(signature = (path, mesh, *, ascii=false, dxf_entity="3dface"))]
fn write_mesh(
    py: Python,
    path: PathBuf,
    mesh: PyRef<Mesh>,
    ascii: bool,
    dxf_entity: &str,
) -> PyResult<()> {
    deprecated(py, WRITE_MESH_DEPRECATED.into())?;
    let dxf_entity = match dxf_entity {
        "3dface" => boitata_io::DxfEntity::Face3D,
        "polyface" => boitata_io::DxfEntity::Polyface,
        other => {
            return Err(invalid(format!(
                "dxf_entity must be '3dface' or 'polyface', got '{other}'"
            )));
        }
    };
    let mesh = &mesh.mesh;
    py.detach(|| boitata_io::write_mesh(path, mesh, ascii, dxf_entity))
        .map_err(io_error)
}

/// Reads a shapefile as a PointSet or Polylines.
///
/// Parameters
/// ----------
/// path : str or Path
///     The `.shp` file; the `.dbf` beside it holds the attributes and an
///     optional `.prj` the CRS.
/// nodata : sequence of float or str, optional
///     Values read as null, as in `read_csv`; blank fields are always null.
///
/// Returns
/// -------
/// PointSet or Polylines
///     Point files give one point per shape, and one per member of a
///     multipoint, which repeats its row. Line files give open parts, polygon
///     files closed parts without the repeated closing vertex; a null shape is
///     a feature without parts. 2D shapes get z = 0, M values are dropped.
///     Numeric fields are float64, logical fields bool, the rest text. The
///     `.prj` text is the CRS.
#[pyfunction]
#[pyo3(signature = (path, *, nodata=None, length_unit=None))]
fn read_shapefile(
    py: Python,
    path: PathBuf,
    nodata: Option<Vec<Bound<PyAny>>>,
    length_unit: Option<String>,
) -> PyResult<Py<PyAny>> {
    let shapes = boitata_io::read_shapefile(path, &self::nodata(nodata)?).map_err(io_error)?;
    shapes_to_py(py, shapes, length_unit)
}

fn shapes_to_py(py: Python, shapes: Shapes, length_unit: Option<String>) -> PyResult<Py<PyAny>> {
    let length_unit = crate::table::length_unit(length_unit)?;
    Ok(match shapes {
        Shapes::Points(mut p) => {
            p.length_unit = length_unit;
            Py::new(py, PyPointSet(p))?.into_any()
        }
        Shapes::Polylines(mut l) => {
            l.length_unit = length_unit;
            Py::new(py, PyPolylines(l))?.into_any()
        }
    })
}

/// Reads a GeoJSON file as a PointSet or Polylines.
///
/// Parameters
/// ----------
/// path : str or Path
///     A feature collection, a feature or a geometry.
/// nodata : sequence of float or str, optional
///     Property values read as null, as in `read_csv`; JSON null is always
///     null.
/// length_unit : str, optional
///     The unit of the coordinates, for files in a projected CRS.
///
/// Returns
/// -------
/// PointSet or Polylines
///     Points and multipoints give a PointSet, a multipoint repeating its
///     properties per point. Lines and polygons give Polylines, polygon rings
///     as closed parts without the repeated closing vertex and a null geometry
///     as a feature without parts. Positions without z get z = 0. Properties
///     become columns in file order: numbers float64, booleans bool, the rest
///     text. The CRS is the one a ``crs`` member names, else ``EPSG:4326``
///     as RFC 7946 says.
#[pyfunction]
#[pyo3(signature = (path, *, nodata=None, length_unit=None))]
fn read_geojson(
    py: Python,
    path: PathBuf,
    nodata: Option<Vec<Bound<PyAny>>>,
    length_unit: Option<String>,
) -> PyResult<Py<PyAny>> {
    let shapes = boitata_io::read_geojson(path, &self::nodata(nodata)?).map_err(io_error)?;
    shapes_to_py(py, shapes, length_unit)
}

/// Writes a PointSet or Polylines as a GeoJSON feature collection.
///
/// Parameters
/// ----------
/// path : str or Path
///     The file to write.
/// data : PointSet or Polylines
///     Points are written as 3D Point features. Polylines features of open
///     parts are written as LineString or MultiLineString, of closed parts as
///     Polygon or MultiPolygon, exteriors counter-clockwise and holes
///     clockwise; a feature without parts has a null geometry and one mixing
///     open and closed parts is rejected. Attributes are properties: numbers
///     (NaN as null), booleans, and other columns as text. Coordinates with a
///     CRS are converted to longitude and latitude on WGS 84 with `to_crs`, as
///     RFC 7946 requires; without a CRS they are written as they are.
#[pyfunction]
fn write_geojson(path: PathBuf, data: &Bound<PyAny>) -> PyResult<()> {
    if let Ok(lines) = data.cast::<PyPolylines>() {
        return boitata_io::write_polylines_geojson(path, &lines.get().0).map_err(io_error);
    }
    let points = data
        .cast::<PyPointSet>()
        .map_err(|_| invalid("data must be a PointSet or Polylines"))?;
    boitata_io::write_geojson(path, &points.get().0).map_err(io_error)
}

/// Writes a PointSet or Polylines as a 3D shapefile.
///
/// Parameters
/// ----------
/// path : str or Path
///     The `.shp` file; `.shx`, `.dbf`, `.cpg` and, with a CRS, `.prj` are
///     written beside it.
/// data : PointSet or Polylines
///     Points are written as PointZ. Polylines with all parts open are written
///     as PolyLineZ, with all parts closed as PolygonZ, rings wound outer
///     clockwise and holes counter-clockwise; split mixed ones by ``closed``.
///     Attribute names must be ASCII of at most 10 characters; numeric, bool
///     and text columns are written, nulls as blanks. The CRS is written
///     verbatim to the `.prj`, which GIS software expects as WKT.
#[pyfunction]
fn write_shapefile(path: PathBuf, data: &Bound<PyAny>) -> PyResult<()> {
    if let Ok(lines) = data.cast::<PyPolylines>() {
        return boitata_io::write_polylines_shapefile(path, &lines.get().0).map_err(io_error);
    }
    let points = data
        .cast::<PyPointSet>()
        .map_err(|_| invalid("data must be a PointSet or Polylines"))?;
    boitata_io::write_shapefile(path, &points.get().0).map_err(io_error)
}

/// Reads a VTK XML `.vtp`, `.vtu`, `.vti`, `.vtr` or `.vts` file.
///
/// Parameters
/// ----------
/// path : str or Path
///     The file, in ASCII, binary or appended encoding, zlib-compressed or not.
/// point_data : bool, default False
///     Return the points (grid nodes) with the point data as a PointSet,
///     whatever the cells.
/// nodata : sequence of float, optional
///     Values read as null, default -99, -999 and 1e21. NaN is always null.
/// length_unit : str, optional
///     Unit of the coordinates.
///
/// Returns
/// -------
/// PointSet, Polylines, Mesh or BlockModel
///     In `.vtp` and `.vtu` files, surface cells (triangles, strips, quads,
///     polygons) give a Mesh with point data as vertex columns and cell data
///     as face columns. Otherwise line cells give Polylines, one part per
///     cell, closed when it ends where it starts; cells sharing a ``feature``
///     value form one feature and cell data become feature columns. Otherwise
///     cells that are all hexahedra or voxels are read as blocks, and anything
///     else gives the points with their point data.
///
///     Grid files and hexahedra give a BlockModel of the cell data when the
///     cells are equal boxes on a lattice, rotated by the grid axes (the
///     ``Direction`` of a `.vti`). The model is masked when cells are missing
///     or hidden by ``vtkGhostType``. Other grids give a PointSet of the cell
///     centers. A grid file with point data and no cell data gives the
///     PointSet of its nodes: point values are never taken as cell values. A
///     flat axis (one node layer) makes cells one spacing thick (1 in `.vtr`
///     and `.vts`) centered on the nodes.
///
///     Arrays with several components become ``name_0``, ``name_1``, ...;
///     float32 arrays stay float32, the rest become float64. Values whose
///     ``<name>_valid`` array is 0 are null.
///
/// Warns
/// -----
/// DeprecationWarning
///     When the file gives a Mesh: wireframes reads mesh files, with
///     `wireframes.read_mesh(path)`, and the mesh path of `read_vtk` goes
///     away in 0.9.0. Points, polylines and block models stay.
#[pyfunction]
#[pyo3(signature = (path, *, point_data=false, nodata=None, length_unit=None))]
fn read_vtk(
    py: Python,
    path: PathBuf,
    point_data: bool,
    nodata: Option<Vec<f64>>,
    length_unit: Option<String>,
) -> PyResult<Py<PyAny>> {
    let length_unit = crate::table::length_unit(length_unit)?;
    let nodata = match nodata {
        Some(v) => v.into_iter().map(Nodata::Number).collect(),
        None => boitata_io::default_nodata(),
    };
    Ok(
        match py
            .detach(|| boitata_io::read_vtk(path, point_data, &nodata))
            .map_err(io_error)?
        {
            Vtk::Blocks(mut b) => {
                b.length_unit = length_unit;
                Py::new(py, PyBlockModel(b))?.into_any()
            }
            Vtk::Points(mut p) => {
                p.length_unit = length_unit;
                Py::new(py, PyPointSet(p))?.into_any()
            }
            Vtk::Polylines(mut l) => {
                l.length_unit = length_unit;
                Py::new(py, PyPolylines(l))?.into_any()
            }
            Vtk::Mesh(mut m) => {
                deprecated(py, READ_VTK_DEPRECATED.into())?;
                m.length_unit = length_unit;
                Py::new(py, Mesh::from_core(m))?.into_any()
            }
        },
    )
}

/// Writes a PointSet, Polylines, Mesh or BlockModel as a VTK XML file.
///
/// Parameters
/// ----------
/// path : str or Path
///     The `.vtp`, `.vtu` or `.vti` file; its extension picks the format.
/// data : PointSet, Polylines, Mesh or BlockModel
///     Points become vertex cells with their columns as point data. Each
///     polyline part becomes a polyline cell, closed parts repeating their
///     first point, with the feature columns and a ``feature`` index as cell
///     data. A mesh writes its triangles with vertex columns as point data and
///     face columns as cell data. A BlockModel goes to `.vti` as image data
///     (regular or masked, its rotation as ``Direction``, absent cells hidden
///     by ``vtkGhostType``) or to `.vtu` as one hexahedron per row (any
///     layout), its columns as cell data. Numeric and bool columns are
///     written, float32 as Float32 and the rest as Float64; a column with
///     nulls writes them as NaN plus a UInt8 ``<name>_valid`` array.
/// ascii : bool, default False
///     Write ASCII arrays instead of appended raw binary.
///
/// Warns
/// -----
/// DeprecationWarning
///     When `data` is a Mesh: wireframes writes meshes, with
///     `wireframes.write(path, mesh)`, and the mesh path of `write_vtk` goes
///     away in 0.9.0. Points, polylines and block models stay.
///
/// Raises
/// ------
/// InvalidInput
///     For text columns, a BlockModel in a `.vtp`, any other container or a
///     sub-blocked model in a `.vti`, and `.vtr` or `.vts` files.
#[pyfunction]
#[pyo3(signature = (path, data, *, ascii=false))]
fn write_vtk(py: Python, path: PathBuf, data: &Bound<PyAny>, ascii: bool) -> PyResult<()> {
    let data = if let Ok(p) = data.cast::<PyPointSet>() {
        Vtk::Points(p.get().0.clone())
    } else if let Ok(l) = data.cast::<PyPolylines>() {
        Vtk::Polylines(l.get().0.clone())
    } else if let Ok(m) = data.cast::<Mesh>() {
        deprecated(py, WRITE_VTK_DEPRECATED.into())?;
        Vtk::Mesh(m.get().mesh.clone())
    } else if let Ok(b) = data.cast::<PyBlockModel>() {
        Vtk::Blocks(b.get().0.clone())
    } else {
        return Err(invalid(
            "data must be a PointSet, Polylines, Mesh or BlockModel",
        ));
    };
    py.detach(|| boitata_io::write_vtk(path, &data, ascii))
        .map_err(io_error)
}

/// Decodes GeoPackage geometry blobs (None for null) into the WKB kind of each
/// row (0 for null), the vertices, part offsets, and the row and closed flag
/// of each part.
#[pyfunction]
#[allow(clippy::type_complexity)]
fn _decode_geometries<'py>(
    py: Python<'py>,
    blobs: Vec<Option<Bound<'py, PyBytes>>>,
) -> PyResult<(
    Vec<u32>,
    Bound<'py, PyArray2<f64>>,
    Vec<usize>,
    Vec<usize>,
    Vec<bool>,
)> {
    let (mut kinds, mut vertices, mut offsets, mut rows, mut closed) =
        (vec![], vec![], vec![0], vec![], vec![]);
    for (row, blob) in blobs.iter().enumerate() {
        let Some(blob) = blob else {
            kinds.push(0);
            continue;
        };
        let g = boitata_io::decode_geometry(blob.as_bytes()).map_err(io_error)?;
        kinds.push(g.kind);
        for (part, c) in g.parts {
            vertices.extend(part);
            offsets.push(vertices.len());
            rows.push(row);
            closed.push(c);
        }
    }
    Ok((kinds, coords_array(py, &vertices), offsets, rows, closed))
}

/// GeoPackage geometry type name and one blob per point or feature (None for
/// a feature without parts) of a PointSet or Polylines.
#[pyfunction]
fn _encode_geometries<'py>(
    py: Python<'py>,
    data: &Bound<'py, PyAny>,
    srs_id: i32,
) -> PyResult<(&'static str, Vec<Option<Bound<'py, PyBytes>>>)> {
    if let Ok(points) = data.cast::<PyPointSet>() {
        let blobs = points.get().0.coords().iter();
        let blobs = blobs.map(|&p| Some(PyBytes::new(py, &boitata_io::encode_point(p, srs_id))));
        return Ok(("POINT", blobs.collect()));
    }
    let lines = &data
        .cast::<PyPolylines>()
        .map_err(|_| invalid("data must be a PointSet or Polylines"))?
        .get()
        .0;
    let polygon = lines.closed().iter().any(|&c| c);
    if polygon && !lines.closed().iter().all(|&c| c) {
        return Err(invalid("parts mix open and closed; split by `closed`"));
    }
    let blobs = (0..lines.len()).map(|f| {
        let parts: Vec<&[[f64; 3]]> = lines.feature_parts(f).map(|p| lines.part(p)).collect();
        (!parts.is_empty())
            .then(|| PyBytes::new(py, &boitata_io::encode_parts(&parts, polygon, srs_id)))
    });
    let name = if polygon {
        "MULTIPOLYGON"
    } else {
        "MULTILINESTRING"
    };
    Ok((name, blobs.collect()))
}

/// Reads a GeoTIFF raster as a 2D BlockModel.
///
/// Parameters
/// ----------
/// path : str or Path
///     A stripped or tiled GeoTIFF, uncompressed or compressed with deflate,
///     LZW or PackBits, with integer or float samples.
/// nodata : float, optional
///     Pixel value read as null, replacing the file's `GDAL_NODATA`. NaN
///     pixels are always null.
///
/// Returns
/// -------
/// BlockModel
///     A regular grid with nz = 1 and one column per band, named from the band
///     descriptions or `band_1`, `band_2`, ... float32 bands stay float32, the
///     rest become float64. The geometry comes from the pixel scale and tie
///     point or from the model transformation, rotation included; cell
///     centers fall on the tie points of pixel-is-point rasters. An EPSG code
///     in the GeoKeys becomes the CRS `"EPSG:<code>"`, otherwise the citation.
#[pyfunction]
#[pyo3(signature = (path, *, nodata=None, length_unit=None))]
fn read_geotiff(
    path: PathBuf,
    nodata: Option<f64>,
    length_unit: Option<String>,
) -> PyResult<PyBlockModel> {
    let mut model = boitata_io::read_geotiff(path, nodata).map_err(io_error)?;
    model.length_unit = crate::table::length_unit(length_unit)?;
    Ok(PyBlockModel(model))
}

/// Writes a 2D BlockModel as a deflate-compressed GeoTIFF.
///
/// Parameters
/// ----------
/// path : str or Path
///     The `.tif` file.
/// model : BlockModel
///     A regular or masked grid with nz = 1, rotated by azimuth only. Each
///     numeric column becomes a band named after it: float32 when every column
///     is float32, float64 otherwise. Absent cells of a masked model are
///     nodata. An `"EPSG:<code>"` CRS is written as GeoKeys, any other as the
///     citation.
/// nodata : float, default -9999.0
///     Value written for nulls and stored in `GDAL_NODATA`; a column holding
///     it raises `InvalidInput`.
///
/// Raises
/// ------
/// InvalidInput
///     For sub-blocked or 3D (nz > 1) models, dip or rake rotations and text
///     columns.
#[pyfunction]
#[pyo3(signature = (path, model, *, nodata=-9999.0))]
fn write_geotiff(path: PathBuf, model: PyRef<PyBlockModel>, nodata: f64) -> PyResult<()> {
    boitata_io::write_geotiff(path, &model.0, nodata).map_err(io_error)
}

/// Reads a georeferenced JPEG as a 2D BlockModel.
///
/// Parameters
/// ----------
/// path : str or Path
///     A `.jpg` or `.jpeg` with a world file of the same stem (`.jgw`, else
///     `.wld`) and optionally a `<path>.aux.xml` sidecar holding the CRS.
///
/// Returns
/// -------
/// BlockModel
///     A regular grid with nz = 1: one float64 column `band_1` for grayscale,
///     `band_1` to `band_3` (red, green, blue) otherwise, values 0 to 255 and
///     never null. The world file gives the pixel size, the rotation (as
///     azimuth) and the center of the top-left pixel; the sidecar's `SRS` is
///     the CRS.
///
/// Raises
/// ------
/// InvalidInput
///     Without a world file, or for skewed or mirrored world files.
#[pyfunction]
#[pyo3(signature = (path, *, length_unit=None))]
fn read_jpeg(path: PathBuf, length_unit: Option<String>) -> PyResult<PyBlockModel> {
    let mut model = boitata_io::read_jpeg(path).map_err(io_error)?;
    model.length_unit = crate::table::length_unit(length_unit)?;
    Ok(PyBlockModel(model))
}

/// Writes a 2D BlockModel as a JPEG with a `.jgw` world file.
///
/// JPEG is lossy and 8-bit: values come back close to, not equal to, what was
/// written, even at `quality=100`. Scale or classify data to 0-255 first.
///
/// Parameters
/// ----------
/// path : str or Path
///     The `.jpg` file; the world file and sidecar go next to it.
/// model : BlockModel
///     A regular grid with nz = 1, rotated by azimuth only, with one column
///     (grayscale) or three (red, green, blue) of whole numbers from 0 to 255
///     and no nulls. A CRS goes to the `SRS` of a `<path>.aux.xml` sidecar,
///     which is removed when the model has none.
/// quality : int, default 95
///     JPEG quality from 1 to 100. Chroma is never subsampled.
///
/// Raises
/// ------
/// InvalidInput
///     For nulls, masked, sub-blocked or 3D models, dip or rake rotations,
///     values outside 0-255 or with a fraction, and other column counts.
#[pyfunction]
#[pyo3(signature = (path, model, *, quality=95))]
fn write_jpeg(path: PathBuf, model: PyRef<PyBlockModel>, quality: u8) -> PyResult<()> {
    boitata_io::write_jpeg(path, &model.0, quality).map_err(io_error)
}

/// Reads a post-stack SEG-Y cube as a 3D BlockModel.
///
/// Parameters
/// ----------
/// path : str or Path
///     A SEG-Y file with one trace per inline and crossline, in sample format
///     1 (IBM float), 2, 3, 5, 6, 8, 10, 11 or 16 and either byte order.
/// column : str, default "amplitude"
///     Name of the float32 column holding the samples.
/// inline_byte, crossline_byte : int, default 189 and 193
///     1-based trace-header bytes of the 4-byte inline and crossline numbers.
/// x_byte, y_byte : int, default 181 and 185
///     1-based trace-header bytes of the 4-byte CDP x and y, scaled by the
///     coordinate scalar at byte 71 (negative divides).
/// nodata : float, optional
///     Sample value read as null. NaN samples are always null.
///
/// Returns
/// -------
/// BlockModel
///     A regular grid with x along the inlines and y along the crosslines,
///     each from the smallest to the largest line number in steps of the gcd
///     of their gaps; positions without a trace are null. Cell sizes, origin
///     and azimuth (that of the crossline axis) are a least-squares fit of the
///     CDP coordinates; a left-handed survey has its inlines reversed. z is
///     minus the sample time (ms) or depth, the sample interval divided by
///     1000, so the first sample is the top cell.
///
/// Raises
/// ------
/// InvalidInput
///     For truncated or non-SEG-Y files, unsupported sample formats, two
///     traces at one position (prestack gathers) and skewed surveys.
#[pyfunction]
#[pyo3(signature = (
    path, *, column="amplitude", inline_byte=189, crossline_byte=193, x_byte=181,
    y_byte=185, nodata=None, length_unit=None
))]
#[allow(clippy::too_many_arguments)]
fn read_segy(
    path: PathBuf,
    column: &str,
    inline_byte: usize,
    crossline_byte: usize,
    x_byte: usize,
    y_byte: usize,
    nodata: Option<f64>,
    length_unit: Option<String>,
) -> PyResult<PyBlockModel> {
    let options = boitata_io::SegyOptions {
        column: column.into(),
        inline_byte,
        crossline_byte,
        x_byte,
        y_byte,
        nodata,
    };
    let mut model = boitata_io::read_segy(path, &options).map_err(io_error)?;
    model.length_unit = crate::table::length_unit(length_unit)?;
    Ok(PyBlockModel(model))
}

/// Writes one column of a BlockModel as SEG-Y revision 1.
///
/// Parameters
/// ----------
/// path : str or Path
///     The `.sgy` file: big-endian IEEE floats (format 5), an EBCDIC textual
///     header and one trace per (x, y) column.
/// model : BlockModel
///     A regular or masked grid rotated by azimuth only. Inline `i + 1` and
///     crossline `j + 1` go to trace bytes 189 and 193 and the cell-center
///     CDP x and y to bytes 181 and 185. The cell height times 1000 is the
///     sample interval and minus the top cell-center z the delay; both must
///     be stored exactly.
/// column : str
///     Numeric column to write, as float32, top cell first.
/// nodata : float, default 0.0
///     Value written for nulls and absent cells of a masked model.
///
/// Raises
/// ------
/// InvalidInput
///     For sub-blocked models, dip or rake rotations, missing or text
///     columns, and cell heights or tops that SEG-Y cannot hold exactly.
#[pyfunction]
#[pyo3(signature = (path, model, column, *, nodata=0.0))]
fn write_segy(
    path: PathBuf,
    model: PyRef<PyBlockModel>,
    column: &str,
    nodata: f64,
) -> PyResult<()> {
    boitata_io::write_segy(path, &model.0, column, nodata).map_err(io_error)
}

/// A block model file read in chunks, for models larger than memory.
#[pyclass(module = "boitata", name = "BlockModelFile", frozen)]
pub struct BlockModelFile(boitata_io::BlockModelReader);

#[pymethods]
impl BlockModelFile {
    #[new]
    fn new(path: PathBuf) -> PyResult<Self> {
        Ok(Self(
            boitata_io::BlockModelReader::open(path).map_err(io_error)?,
        ))
    }

    #[getter]
    fn origin(&self) -> [f64; 3] {
        self.0.geometry().origin
    }

    #[getter]
    fn size(&self) -> [f64; 3] {
        self.0.geometry().size
    }

    #[getter]
    fn count(&self) -> [usize; 3] {
        self.0.geometry().count
    }

    #[getter]
    fn rotation(&self) -> [f64; 3] {
        self.0.geometry().rotation
    }

    #[getter]
    fn crs(&self) -> Option<String> {
        self.0.crs().map(str::to_string)
    }

    #[getter]
    fn column_names(&self) -> Vec<String> {
        self.0.column_names().to_vec()
    }

    /// BlockModel pieces of at most `rows` blocks with the chosen `columns`
    /// (all by default); pieces of a regular model are masked to their cells.
    #[pyo3(signature = (*, rows=1_000_000, columns=None))]
    fn chunks(&self, rows: usize, columns: Option<Vec<String>>) -> PyResult<BlockChunkIterator> {
        let names: Option<Vec<&str>> = columns
            .as_ref()
            .map(|c| c.iter().map(String::as_str).collect());
        Ok(BlockChunkIterator(
            self.0.chunks(rows, names.as_deref()).map_err(io_error)?,
        ))
    }

    fn __len__(&self) -> usize {
        self.0.len()
    }
}

#[pyclass(module = "boitata", unsendable)]
pub struct BlockChunkIterator(boitata_io::BlockChunks);

#[pymethods]
impl BlockChunkIterator {
    fn __iter__(slf: PyRef<Self>) -> PyRef<Self> {
        slf
    }

    fn __next__(&mut self) -> PyResult<Option<PyBlockModel>> {
        self.0
            .next()
            .transpose()
            .map(|chunk| chunk.map(PyBlockModel))
            .map_err(io_error)
    }
}

struct StreamError(PyErr);

impl From<boitata_io::Error> for StreamError {
    fn from(e: boitata_io::Error) -> Self {
        Self(io_error(e))
    }
}

/// Streams the block model file `path` to `out` in chunks of `rows` blocks:
/// `func(chunk)` returns a dict of new columns, written with the chunk's
/// layout and, when `keep`, its columns. Memory stays bounded by `rows`.
#[pyfunction]
#[pyo3(signature = (path, out, func, *, rows=1_000_000, keep=true))]
fn map_blocks(
    path: PathBuf,
    out: PathBuf,
    func: &Bound<PyAny>,
    rows: usize,
    keep: bool,
) -> PyResult<()> {
    boitata_io::stream_map::<StreamError>(path, out, rows, keep, |chunk| {
        let columns = func
            .call1((PyBlockModel(chunk.clone()),))
            .and_then(|result| to_batch(&result))
            .map_err(StreamError)?;
        if columns.num_rows() != chunk.len() {
            return Err(StreamError(invalid(format!(
                "func returned {} rows for a chunk of {}",
                columns.num_rows(),
                chunk.len()
            ))));
        }
        let schema = columns.schema();
        Ok(schema
            .fields()
            .iter()
            .zip(columns.columns())
            .map(|(f, c)| (f.name().clone(), c.clone()))
            .collect())
    })
    .map_err(|e| e.0)
}

pub fn register(m: &Bound<PyModule>) -> PyResult<()> {
    m.add_class::<BlockModelFile>()?;
    m.add_function(wrap_pyfunction!(map_blocks, m)?)?;
    m.add_function(wrap_pyfunction!(write_parquet, m)?)?;
    m.add_function(wrap_pyfunction!(read_parquet, m)?)?;
    m.add_function(wrap_pyfunction!(read_csv, m)?)?;
    m.add_function(wrap_pyfunction!(write_csv, m)?)?;
    m.add_function(wrap_pyfunction!(read_gslib, m)?)?;
    m.add_function(wrap_pyfunction!(write_gslib, m)?)?;
    m.add_function(wrap_pyfunction!(read_mesh, m)?)?;
    m.add_function(wrap_pyfunction!(write_mesh, m)?)?;
    m.add_function(wrap_pyfunction!(read_shapefile, m)?)?;
    m.add_function(wrap_pyfunction!(write_shapefile, m)?)?;
    m.add_function(wrap_pyfunction!(read_geojson, m)?)?;
    m.add_function(wrap_pyfunction!(write_geojson, m)?)?;
    m.add_function(wrap_pyfunction!(read_vtk, m)?)?;
    m.add_function(wrap_pyfunction!(write_vtk, m)?)?;
    m.add_function(wrap_pyfunction!(_decode_geometries, m)?)?;
    m.add_function(wrap_pyfunction!(_encode_geometries, m)?)?;
    m.add_function(wrap_pyfunction!(read_geotiff, m)?)?;
    m.add_function(wrap_pyfunction!(write_geotiff, m)?)?;
    m.add_function(wrap_pyfunction!(read_jpeg, m)?)?;
    m.add_function(wrap_pyfunction!(write_jpeg, m)?)?;
    m.add_function(wrap_pyfunction!(read_segy, m)?)?;
    m.add_function(wrap_pyfunction!(write_segy, m)?)?;
    Ok(())
}
