# Saving models

boitatá saves in two open formats: JSON for objects that hold parameters, Parquet for objects that hold columns. Both read back to the same object, and a rerun from the saved files reproduces the numbers bit for bit.

## Which object saves how

The kind of object sets the format. Parameters fit in a short JSON string; columns go to Parquet.

<div class="bt-compare" markdown>

| Object | Format | Write | Read |
| --- | --- | --- | --- |
| Value objects: `Variogram`, `Structure`, `Coregionalization`, `Search`, `HighGrade`, `Categories` | JSON | `obj.to_json()` | `Variogram.from_json(text)` |
| Fitted transforms: `NormalScore`, `Capping`, `PPMT`, `PCA`, `MAF`, … and `Declustering`, `Trend` | JSON | `obj.to_json()` | `NormalScore.from_json(text)` |
| Containers: `PointSet`, `BlockModel`, `Polylines`, `Table` | Parquet | `bt.write_parquet(path, data)` | `bt.read_parquet(path)` |
| Fitted estimators and simulators: `OrdinaryKriging`, `SGS`, …, `ImplicitModel`, `LocalAnisotropy` | Parquet | `obj.to_parquet(path)` | `OrdinaryKriging.from_parquet(path)` |
| Results: `SimulationSummary`, `CategoricalIndicatorSummary`, … | Parquet | `obj.to_parquet(path)` | `SimulationSummary.from_parquet(path)` |
| `Mesh` | OBJ, STL, PLY, OFF, DXF, VTK XML, with wireframes | `wf.write(path, wf.Mesh.from_minetypes(mesh))` | `wf.read_mesh(path)` |
| `PointSet`, `Polylines`, `BlockModel` | VTK XML (`.vtp`, `.vtu`, `.vti`; reads `.vtr`, `.vts`) | `bt.write_vtk(path, data)` | `bt.read_vtk(path)` |

</div>

Mesh files belong to wireframes (`import wireframes as wf`). Every boitatá function takes the mesh `wf.read_mesh` returns as it is, and `bt.Mesh.from_minetypes` makes it a boitatá `Mesh` when you want its methods. boitatá's `read_mesh`, `write_mesh` and the mesh path of `read_vtk` and `write_vtk` still work and raise a `DeprecationWarning` that names the wireframes call. They go away in 0.9.0, once wireframes also reads and writes Gmsh `.msh`; until then `bt.read_mesh` and `bt.write_mesh` are the way to that format.

`Drillholes` has no file of its own: keep the collar, survey and interval tables you built it from, and save composites as a `PointSet`.

## JSON for parameters

`to_json` returns a string you can write wherever you like. The class's `from_json` builds the object back:

```python
from pathlib import Path

import boitata as bt
import numpy as np

variogram = bt.Variogram([("spherical", 0.9, 40.0)], nugget=0.1, rotation=(160, 0, 0), ratios=(0.35, 1.0))
Path("variogram.json").write_text(variogram.to_json())
print(Path("variogram.json").read_text())

same = bt.Variogram.from_json(Path("variogram.json").read_text())
print(same.to_json() == variogram.to_json())
```

```text
{"type":"Variogram","format":1,"nugget":0.1,"structures":[{"model":"Spherical","sill":0.9,"range":40.0}],"anisotropy":{"azimuth":160.0,"dip":0.0,"rake":0.0,"major":1.0,"semi":0.35,"minor":1.0}}
True
```

The file is plain text with a `type` and a `format` number. Read it as the wrong class and `from_json` raises an error and builds nothing:

```python
bt.Search.from_json(variogram.to_json())
```

```text
InvalidInput: expected a Search, found "Variogram"
```

A fitted transform keeps what it learned, so a reloaded `NormalScore` gives the same scores as the original. These objects also pickle through the same JSON, so they pass between processes.

## Parquet for columns

`write_parquet` saves a container's columns as an ordinary Parquet file, with its geometry, layout and CRS as JSON in the file's metadata. `read_parquet` returns the same kind of container:

```python
grid = bt.BlockModel(origin=(2.5, 2.5), size=(5, 5), count=(52, 60), crs="EPSG:32611")
grid = grid.with_column("V", np.arange(len(grid), dtype=float))
bt.write_parquet("grid.parquet", grid)

back = bt.read_parquet("grid.parquet")
print(back)
print(back.crs, back.size, back.count)
```

```text
BlockModel  regular, 3,120 blocks
  count   52 × 60 × 1
  size    5 × 5 × 1
  origin  2.5, 2.5, 0
  crs     EPSG:32611
  bounds  x 2.5 to 262.5, y 2.5 to 302.5, z 0 to 1
  column  type     unit  nulls  min    mean   max
  V       float64            0    0  1559.5  3119
EPSG:32611 [5.0, 5.0, 1.0] [52, 60, 1]
```

Any Parquet reader opens the file as a table. The geometry sits under the `boitata` metadata key:

```text
{"count":[52,60,1],"crs":"EPSG:32611","kind":"block_model","layout":"regular","origin":[2.5,2.5,0.0],"rotation":[0.0,0.0,0.0],"size":[5.0,5.0,1.0]}
```

A regular model stores no coordinates: the row number is the block number. A masked model adds its block index as a column, and a sub-blocked model adds the parent index and extents.

A fitted estimator saves the same way. Its samples become columns; its variogram, search and options go into the metadata as JSON:

```python
samples = bt.datasets.clustered_metal_survey()
kriging = bt.OrdinaryKriging(variogram, bt.Search(radius=60)).fit(samples, "V")
kriging.to_parquet("kriging.parquet")
again = bt.OrdinaryKriging.from_parquet("kriging.parquet")
print(np.array_equal(again.predict(grid), kriging.predict(grid), equal_nan=True))
```

```text
True
```

!!! key "Key idea"
    Parameters go to JSON with `to_json`; anything with columns goes to Parquet. Both formats are open, so other tools read your files without boitatá.

!!! pitfall "Pitfall"
    `write_csv` keeps the block centers and the columns and drops block size, rotation, CRS and layout. Use CSV to hand data to someone else, and Parquet to keep your own work.

The getting-started examples rerun [a saved five-piece workflow](../examples/01-getting-started/03-saving-and-loading/example_01_03.md) to the same estimate and [store masked models, fitted estimators, categorical results and polylines in Parquet](../examples/01-getting-started/04-parquet/example_01_04.md). [Models larger than memory](../examples/03-geometry-and-block-models/03-large-models/example_03_03.md) processes a Parquet block model chunk by chunk, and [mesh files](../examples/03-geometry-and-block-models/13-mesh-files/example_03_13.md) covers OBJ, STL, PLY, OFF, MSH and DXF.
