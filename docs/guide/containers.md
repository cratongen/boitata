# Containers, Arrow and I/O

A `boitatá` container holds typed columns in Apache Arrow memory alongside the 3D geometry that locates each row. Because every container exposes the Arrow C stream interface, Polars, pandas, and PyArrow read it directly with no manual conversion.

## Object model

Five object kinds cover the library. Each kind exposes a consistent set of methods.

<figure class="bt-figure">
--8<-- "svg/g-api-map.svg"
<figcaption><b>Figure 1.</b> Data enters through readers, lives in containers, passes through functions, transforms, and estimators, and leaves as plots or files. The Rust core executes the numerical work in double precision.</figcaption>
</figure>

| Kind | Examples | Primary calls | Saved format |
| --- | --- | --- | --- |
| Container | `Table`, `PointSet`, `Drillholes`, `BlockModel`, `Mesh`, `Polylines` | `with_column`, `filter`, `["V"]`, `coords` | Parquet |
| Value object | `Variogram`, `Structure`, `Search`, `Categories`, `HighGrade` | Properties, `to_json` | JSON |
| Transform | `NormalScore`, `Capping`, `PPMT`, `PCA`, `MAF`, `ILR` | `fit`, `transform`, `inverse_transform` | JSON |
| Estimator | `OrdinaryKriging`, `BlockKriging`, `MultipleIndicatorKriging` | `fit`, `predict`, `cross_validate` | Parquet |
| Simulator | `SGS`, `DSS`, `TurningBands`, `SIS`, `SNESIM` | `fit`, `simulate` | Parquet |

Every optional parameter is keyword-only, so `bt.Search(radius=60, max_samples=24)` succeeds while `bt.Search(60, 24)` raises `TypeError`. Containers never mutate in place. Calling `with_column`, `with_columns`, or `filter` returns a new container, so always assign the result.

## Six spatial containers

| Container | One row represents | Geometry stored |
| --- | --- | --- |
| `Table` | A non-spatial record | None |
| `PointSet` | A point sample | `(n, 3)` coordinates |
| `Drillholes` | A hole and its intervals | Collar, survey, and interval tables |
| `BlockModel` | A block or sub-block | Origin, size, count, rotation, layout |
| `Mesh` | A vertex or a triangle | Vertices and triangle indices |
| `Polylines` | A line or polygon feature | Vertex parts |

All geometry is 3D in a right-handed frame with `z` pointing up. Passing 2D `(n, 2)` coordinates sets `z = 0`. A 2D estimation grid is a `BlockModel` with one layer in `z`. Rotations use one `(azimuth, dip, rake)` triple in degrees, with azimuth clockwise from north and dip positive downward.

## Columns, missing values and units

Columns hold 64-bit floats, strings, or booleans. File readers convert common mining sentinels (`-99`, `-999`, `1e21`, `NA`, `NULL`, empty cells) into Arrow nulls. In NumPy, numeric nulls appear as `NaN` and missing strings appear as `None`. Pass `nodata=` to override the default sentinel list.

Statistics such as `describe` ignore nulls automatically. Estimators, transforms, and variograms reject nulls with `InvalidInput` so silent row dropping cannot mask a data problem. Filter missing assays explicitly before fitting:

```python
import numpy as np

assayed = samples.filter(~np.isnan(samples["Au"]))
```

Columns can carry physical units parsed from headers such as `Au [g/t]`, passed via `units=`, or configured globally with `bt.set_units`. Call `convert_units` to rescale a column within its physical dimension. Converting between incompatible dimensions, such as `%` to `ratio%` or `kg` to `t`, raises `InvalidInput`.

## Block model layouts

A `BlockModel` fixes its grid with four properties: `origin` (the outer corner of the first block), `size`, `count`, and `rotation`. Rows iterate along `x` first, then `y`, then `z`.

<figure class="bt-figure">
--8<-- "svg/g-block-grid.svg"
<figcaption><b>Figure 2.</b> A rotated <code>BlockModel</code> turns clockwise around its origin corner. Flat row order follows x, then y, then z.</figcaption>
</figure>

The same `BlockModel` class supports three storage layouts:

| Layout | Storage | Typical use | Builder |
| --- | --- | --- | --- |
| Regular | Dense grid, no stored index | Standard estimation grids | `BlockModel(...)`, `from_extents` |
| Masked | Subset of blocks with sorted parent indices | Blocks inside a solid or lease | `model.filter(mask)` |
| Sub-blocked | Smaller cells inside split parent blocks | Thin veins and geological contacts | `model.subblock(...)`, `from_meshes` |

Use `to_regular()` to expand a masked model back to the full grid and `regularize(target)` to volume-average sub-blocks onto parent blocks. For models larger than RAM, read and write chunks with `BlockModelFile(path).chunks(columns=[...])` or transform them out of core with `bt.map_blocks`.

## Saving and loading

Parameters save as plain JSON strings and tabular objects save as Parquet files with a `boitata` JSON metadata header. Both formats are open and reproduce results bit for bit.

```python
from pathlib import Path
import boitata as bt

variogram = bt.Variogram([("spherical", 0.9, 40.0)], nugget=0.1)
Path("variogram.json").write_text(variogram.to_json())
reloaded = bt.Variogram.from_json(Path("variogram.json").read_text())

bt.write_parquet("grid.parquet", grid)
grid_back = bt.read_parquet("grid.parquet")

kriging.to_parquet("kriging.parquet")
kriging_back = bt.OrdinaryKriging.from_parquet("kriging.parquet")
```

Use `write_csv`, `write_gslib`, `write_vtk`, `write_geojson`, `write_shapefile`, or `write_geopackage` when exchanging data with external software. Keep working models in Parquet because CSV drops block size, rotation, CRS, units, and sub-block extents.

See the [quick tour and I/O example](../examples/workflows/01-quick-tour-and-io/example_01.md) and the [block models and solids example](../examples/workflows/03-block-models-and-solids/example_03.md) for runnable code.
