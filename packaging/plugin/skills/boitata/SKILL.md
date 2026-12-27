---
name: boitata
description: Write correct geostatistics and mineral resource estimation code with boitata (`import boitata as bt`). Use for drill holes, compositing, declustering, capping, variograms, kriging, SGS/DSS/SIS/TurningBands/SNESIM/ImageQuilting simulation, recoverable resources, compositional transforms, implicit modeling, spacing studies, and model validation in Python, even when the user does not name boitata. Do not use for synthetic truth deposits (`orebodies`), Markov/HMM facies (`transiograms`), mesh booleans (`wireframes`), forward geophysics (`geophysics`), pit or stope optimization (`mineplanning`), production scheduling (`minescheduling`), or out-of-core SEG-Y (`segyrs`).
---

# boitata

Import `boitata` as `bt`. Install with `pip install "boitata[all]"` (Python 3.11 or newer; NumPy is the only core dependency).

```python
import boitata as bt

print(bt.__version__)
```

Read the bundled reference files when you need deeper coverage:

- Read [references/api-catalog.md](references/api-catalog.md) when you need the complete list of all 219 `bt.__all__` symbols plus `bt.datasets`, `bt.plot`, and `bt.plot3d`.
- Read [references/workflows-and-siblings.md](references/workflows-and-siblings.md) when you need advanced recipes (compositions, uniform conditioning, MPS, implicit modeling, out-of-core streaming, spacing studies) or cross-library `__minetypes__` handoffs to any sibling package.

## Scope and sibling boundaries

`boitata` belongs to the eight-library `cratongen` family. None imports another; containers cross through the `__minetypes__` v1 protocol, Arrow streams, and NumPy arrays.

| Library | Import | Owns |
| --- | --- | --- |
| boitata | `import boitata as bt` | Geostatistics: drill holes, compositing, declustering, variography, kriging, simulation, recoverable resources, implicit models, model checks |
| geophysics | `import geophysics as gp` | Forward geophysical modeling: gravity, magnetics, seismic FDTD/reflectivity, DC/IP, EM, MT, GPR, rock physics |
| mineplanning | `import mineplanning as mp` | Economic block valuation, slope precedence, ultimate pit, nested shells, pushbacks, stope optimization, pit design |
| minescheduling | `import minescheduling as ms` | Open-pit and underground production scheduling, stockpiles, blending, stochastic scheduling |
| orebodies | `import orebodies as ob` | Seeded synthetic deposits with known truth grids, multi-phase drilling campaigns, blastholes, reconciliation |
| segyrs | `import segyrs` | Reading, writing, editing, and slicing SEG-Y files larger than memory |
| transiograms | `import transiograms as tg` | Markov chains, hidden Markov models, transiograms, T-PROGS and MCRF categorical simulation |
| wireframes | `import wireframes as wf` | Solids, surfaces, and strings: exact mesh booleans, repair, loft, extrude, DTM, exact block fractions |

## Task to API routing

### Containers, cleaning, I/O, and units

| Task | Primary API | Minimal call shape |
| --- | --- | --- |
| Tabular, point, polyline, mesh, grid data | `bt.Table`, `bt.PointSet`, `bt.Polylines`, `bt.Mesh`, `bt.BlockModel` | `bt.BlockModel(origin, size, count, length_unit="m")` |
| Desurvey and composite drill holes | `bt.Drillholes`, `bt.Drillholes.from_tables`, `bt.check_drillholes`, `bt.fix_drillholes` | `bt.Drillholes.from_tables(data, intervals="assays").composite(2.0, ["CU_PCT"])` |
| Clean columns in a reproducible chain | `bt.Pipeline`, `bt.ToNull`, `bt.DropNull`, `bt.RenameColumns`, `bt.Replace` | `bt.Pipeline([("nulls", bt.ToNull([-99])), ("cap", bt.Capping(cap=20.0), "au")])` |
| Save and load containers losslessly | `bt.write_parquet`, `bt.read_parquet` | `bt.write_parquet(path, grid); bt.read_parquet(path)` |
| Stream models larger than RAM | `bt.BlockModelFile`, `bt.map_blocks` | `bt.map_blocks(src, dst, func, rows=100_000)` |
| Exchange formats | `bt.read_csv`, `bt.read_gslib`, `bt.read_mesh`, `bt.read_geotiff`, `bt.read_segy`, `bt.read_geopackage`, `bt.read_vtk` | `bt.read_gslib(path)` |
| Tag and convert units | `bt.set_units`, `bt.units`, `bt.UnitArray`, `.with_units`, `.convert_units` | `with bt.units(columns={"V": "ppm"}, length="m"): ...` |

### EDA, declustering, variography, and transforms

| Task | Primary API | Minimal call shape |
| --- | --- | --- |
| Weighted statistics and comparisons | `bt.describe`, `bt.describe_by`, `bt.correlation`, `bt.capping_report`, `bt.grade_tonnage` | `bt.describe("V", data=samples, weights=w)` |
| Decluster preferential sampling | `bt.cell_declustering`, `bt.polygon_declustering`, `bt.weight_declustering` | `bt.cell_declustering(samples, "V")` |
| Variograms and LMC | `bt.experimental_variogram`, `bt.variogram_map`, `bt.variogram_volume`, `bt.Variogram`, `bt.Coregionalization` | `bt.experimental_variogram(samples, "V", 10.0, 120.0).fit("spherical")` |
| Univariate transforms | `bt.NormalScore`, `bt.Capping`, `bt.BoxCox`, `bt.HermiteAnamorphosis`, `bt.despike` | `bt.NormalScore().fit("V", data=samples, weights=w)` |
| Multivariate decorrelation | `bt.PPMT`, `bt.PCA`, `bt.MAF`, `bt.StepwiseConditional`, `bt.GaussianImputer` | `bt.PPMT(seed=0).fit(samples, columns=["Cu", "Au"])` |
| Compositional log-ratios | `bt.ALR`, `bt.CLR`, `bt.ILR`, `bt.closure`, `bt.replace_below_detection` | `bt.ILR(parts=["Co", "Cr", "Ni"], total=100.0).fit_transform(pts)` |

### Estimators and recoverable resources

| Task | Primary API | Minimal call shape |
| --- | --- | --- |
| Point and block kriging | `bt.OrdinaryKriging`, `bt.SimpleKriging`, `bt.BlockKriging`, `bt.UniversalKriging`, `bt.ExternalDriftKriging` | `bt.BlockKriging(vgm, search, size).fit(samples, "V").predict(grid)` |
| Multivariate and specialized kriging | `bt.Cokriging`, `bt.BayesianKriging`, `bt.FactorialKriging`, `bt.DualKriging` | `bt.Cokriging(lmc, search).fit(samples, ["Cu", "Au"]).predict(grid)` |
| Indicator and conditional distributions | `bt.IndicatorKriging`, `bt.MultipleIndicatorKriging`, `bt.CategoricalIndicatorKriging`, `bt.DisjunctiveKriging`, `bt.MultigaussianKriging` | `bt.MultipleIndicatorKriging(vgms, search, thresholds).fit(samples, "V").predict(grid)` |
| Non-kriging baselines | `bt.InverseDistance`, `bt.NearestNeighbor`, `bt.MovingAverage`, `bt.MovingMedian`, `bt.LocalLeastSquares` | `bt.InverseDistance(search, power=2.0).fit(samples, "V").predict(grid)` |
| Change of support and UC | `bt.change_of_support`, `bt.UniformConditioning`, `bt.affine_correction`, `bt.indirect_lognormal_correction`, `bt.localize` | `r_smu, block_anam = bt.change_of_support(anam, vgm, smu_size)` |

### Simulators, MPS, implicit geometry, and checks

| Task | Primary API | Minimal call shape |
| --- | --- | --- |
| Continuous Gaussian and direct simulation | `bt.SGS`, `bt.DSS`, `bt.TurningBands`, `bt.MultivariateSimulation` | `bt.SGS(vgm_ns, search).fit(samples, "V").simulate(grid, n=100, seed=0)` |
| Categorical and MPS simulation | `bt.SIS`, `bt.Plurigaussian`, `bt.SNESIM`, `bt.ImageQuilting` | `bt.SNESIM(ti, "facies").simulate(grid, n=20, seed=0)` |
| Implicit surfaces, unfolding, topography | `bt.ImplicitModel`, `bt.Unfold`, `bt.LocalAnisotropy`, `bt.topography`, `bt.outline` | `bt.ImplicitModel().fit(coords, values).predict(grid)` |
| Search calibration and spacing studies | `bt.calibrate_search`, `bt.spacing_study`, `bt.uncertainty_curve`, `bt.required_spacing` | `bt.calibrate_search(krig, searches, grid, weights=w)` |
| Model and realization validation | `bt.global_bias`, `bt.swath`, `bt.validate_model`, `bt.check_realizations`, `bt.compare_models`, `bt.classify` | `bt.check_realizations(grid, summary, samples, "V", weights=w)` |
| GPU compute control | `bt.gpu_available`, `bt.gpu_info`, `bt.default_device`, `bt.set_default_device` | `sim.simulate(grid, n=100, seed=0, device="auto")` |

## Conventions and silent failure traps

- **Options go to the constructor, data to `fit`, targets to `predict`, `transform`, or `simulate`.** Options are keyword-only (`bt.Search(radius=60, max_samples=24)`, never `bt.Search(60, 24)`). `fit` returns `self`.
- **Transforms and estimators order `fit` arguments differently.** Estimators and simulators take `fit(container, "col")`. Univariate transforms (`NormalScore`, `Capping`, `BoxCox`, `HermiteAnamorphosis`) take `fit("col", data=container)` or `fit(array)`.
- **Containers are immutable and `filter` requires a NumPy boolean array.** Always assign `grid = grid.with_column(...)`. Pass `np.asarray(mask, dtype=bool)` to `.filter(mask)`; a Python `list` raises `TypeError`.
- **Geometry is right-handed 3D ENU (`z` up) with x-fastest block order.** A 2D `(n, 2)` input gets `z = 0`. `BlockModel.origin` is the outer minimum corner of cell `(0, 0, 0)`, not its center. Flat index is `ix + nx * (iy + ny * iz)`; reshape a regular column with `.reshape(nz, ny, nx)`.
- **Drillhole dip sign trap.** `bt.Variogram`, `bt.Search`, and `bt.BlockModel` use `(azimuth, dip, rake)` in degrees with azimuth clockwise from north and dip positive downward. `bt.Drillholes(..., dip="DIP")` also treats **positive dip as downward** (`+90` points straight down; `-90` points straight up). External CSVs and `orebodies` often store vertical-down dip as `-90`: negate `DIP` before passing to `bt.Drillholes`, pass `dip=None, inclination="INC"` (angle from vertical down, `0` straight down), or load via `bt.Drillholes.from_minetypes(...)` which converts protocol negative-down dip automatically.
- **Unit registry and `wt%` trap.** `.with_units(...)`, `bt.set_units(...)`, and `bt.units(...)` validate against boitata's unit registry (`g/t`, `ppm`, `ppb`, `%`, `kg/t`, `oz/t`, `lb/st`, `t/m3`, `m`, `ft`, `deg`, etc.) and raise `bt.InvalidInput` on unknown labels such as `wt%` or `pH`. Use `%` for mass-fraction grade in percent. `from_minetypes` carries foreign labels like `wt%` as written and raises `bt.InvalidInput` only if you call `.convert_units(...)` on that column. `bt.UnitArray` preserves `.unit` on indexing and drops back to a plain `ndarray` on arithmetic.
- **Missing values and errors.** Readers turn `-99`, `-999`, `1e21`, `NA`, `NULL`, and blanks into `NaN`. `bt.describe` skips `NaN`, while estimators, transforms, and variograms raise `bt.InvalidInput`. Filter finite rows first and report the dropped count. All custom exceptions derive from `bt.BoitataError`: `bt.InvalidInput` (`ValueError`), `bt.MissingColumn` (`KeyError`), and `bt.FileError` (`OSError`).
- **Determinism and serialization.** Simulations take integer `seed` and give identical results at any thread count. Save value objects and fitted transforms as JSON (`to_json` / `from_json`), containers with `bt.write_parquet` / `bt.read_parquet`, and fitted estimators or summaries with `to_parquet` / `from_parquet`. `bt.write_csv` drops block geometry, rotation, CRS, and units.

## Verified end-to-end recipes

### Drillholes to block kriging and Parquet round-trip

```python
import tempfile
from pathlib import Path
import numpy as np
import boitata as bt

data = bt.datasets.tailings_reprocessing()
holes = bt.Drillholes.from_tables(data, intervals="assays")
comps = holes.composite(2.0, ["AU_GPT"])
comps = comps.filter(~np.isnan(comps["AU_GPT"]))

decl = bt.cell_declustering(comps, "AU_GPT")
vgm = bt.experimental_variogram(comps, "AU_GPT", 25.0, 250.0).fit("spherical")
search = bt.Search(radius=150.0, max_samples=24, min_samples=4)

lo, hi = comps.bounds
size = (40.0, 40.0, 4.0)
count = tuple(max(1, int(np.ceil((hi[i] - lo[i]) / size[i]))) for i in range(3))
grid = bt.BlockModel(lo, size, count, length_unit="m")

krig = bt.BlockKriging(vgm, search, size).fit(comps, "AU_GPT")
est, var = krig.predict(grid, return_variance=True)
grid = grid.with_column("AU_GPT", est).with_column("AU_GPT_var", var)

with tempfile.TemporaryDirectory() as tmp:
    out = Path(tmp) / "tailings.parquet"
    bt.write_parquet(out, grid)
    reloaded = bt.read_parquet(out)
    assert len(reloaded) == len(grid)
    assert np.allclose(reloaded["AU_GPT"], est, equal_nan=True)
assert np.isfinite(decl.mean) and int(np.isfinite(est).sum()) > 0
```

### Sequential Gaussian simulation, units, and representative realizations

```python
import numpy as np
import boitata as bt

samples = bt.datasets.clustered_metal_survey()
ns = bt.NormalScore().fit("V", data=samples)
pts = samples.with_column("V_ns", ns.transform("V", data=samples))
vgm_ns = bt.experimental_variogram(pts, "V_ns", 10.0, 120.0).fit("spherical")
search = bt.Search(radius=60.0, max_samples=24, min_samples=4)
model = bt.BlockModel(origin=(2.5, 2.5), size=(10.0, 10.0), count=(26, 30))

sim = bt.SGS(vgm_ns, search).fit(samples, "V")
summary = sim.simulate(model, n=12, seed=42, cutoffs=[200.0], keep=[0, 1, 2, 3, 4])
picked = bt.select_realizations(summary, 3)

with bt.units(columns={"V": "ppm"}, length="m"):
    tagged = bt.PointSet(samples.coords, {"V": samples["V"]})
    assert tagged.units == {"V": "ppm"} and tagged.length_unit == "m"
    arr = tagged["V"]
    assert isinstance(arr, bt.UnitArray) and arr.unit == "ppm"
    assert not isinstance(arr * 2.0, bt.UnitArray)

assert summary.mean.shape == (len(model),)
assert summary.realizations.shape == (5, len(model))
assert len(picked) == 3
```

## Quantitative self-checks

Before reporting any estimate or simulation, run quantitative checks on the actual outputs and report the numbers in data units: `cross_validate()` for kriging, `global_bias()` and `swath()` against declustered samples for block models, and `check_realizations()` for simulations.

```python
import numpy as np
import boitata as bt

samples = bt.datasets.clustered_metal_survey()
decl = bt.cell_declustering(samples, "V")
search = bt.Search(radius=60.0, max_samples=24, min_samples=4)
model = bt.BlockModel(origin=(2.5, 2.5), size=(10.0, 10.0), count=(26, 30))

vgm = bt.experimental_variogram(samples, "V", 10.0, 120.0).fit("spherical")
krig = bt.OrdinaryKriging(vgm, search).fit(samples, "V")
est = krig.predict(model)
cv = krig.cross_validate()
bias = bt.global_bias(est, samples["V"], data_weights=decl.weights)
sw = bt.swath(model, est, 40.0, axis="x")

ns = bt.NormalScore().fit("V", data=samples, weights=decl.weights)
vgm_ns = bt.experimental_variogram(
    samples.with_column("V_ns", ns.transform("V", data=samples)), "V_ns", 10.0, 120.0
).fit("spherical")
summary = bt.SGS(vgm_ns, search).fit(samples, "V", weights=decl.weights).simulate(
    model, n=10, seed=0, keep=[0, 1, 2, 3]
)
check = bt.check_realizations(
    model, summary, samples, "V", weights=decl.weights, variogram=vgm_ns, lag=10.0, max_lag=80.0
)

assert abs(cv.mean_error) < 50.0 and cv.correlation > 0.5 and np.isfinite(cv.slope)
assert abs(bias["relative"]) < 0.25
assert len(sw) > 0 and len(check.statistics) == 5
```

## Performance, memory, and GPU guardrails

- **Do not keep realizations nobody reads.** `simulate` defaults to `keep=False` and streams statistics (`summary.mean`, `summary.std`, `summary.cv`, `cutoffs=`, `grade_tonnage_cutoffs=`, `blocks=`, `groups=`, `window=`) without holding `(n, targets)` in memory. Pass `keep=[0, 1, 2]` for a few realizations to inspect, or rank all realizations from `summary.realization_mean` first and re-run with the same `seed` and `keep=[indices]`. `quantiles=` and `tolerances=` buffer every realization internally, so request them only when needed.
- **Keep the shared multigrid path in `SGS` and `DSS`.** Pass the `BlockModel` itself (or a masked `grid.filter(mask)`), never `grid.coords`, so neighbor indices and kriging weights are solved once per batch. `octant=True`, `sectors=`, `high_grade=`, `soft=`, `min_holes=`, sub-blocked targets, or simulated `(n, targets)` `domains=` fall back to a random path per realization (as do `anisotropy=`, trends, fitted domains, and secondary variables in `DSS`).
- **One Rust call, never a Python loop.** Fit once and reuse (`krig.with_search(search)` swaps searches without refitting). Pass `domain_column=` to estimate all domains in one call; filter `grid.filter(mask)` before `predict` instead of estimating air or waste blocks. Never call `simulate(n=1)` inside a loop.
- **Stream large models.** Use `bt.BlockModelFile(path).chunks(columns=[...], rows=...)` or `bt.map_blocks(src, dst, func, rows=...)` for models larger than memory.
- **GPU execution.** `SGS`, `DSS`, `TurningBands`, `SIS`, `Plurigaussian`, `SNESIM`, and `ImageQuilting` accept `device="cpu" | "gpu" | "auto"` (global default via `bt.set_default_device(...)`, inspect with `bt.gpu_available()` and `bt.gpu_info()`). Leave `memory`, `batch`, and `path` at their defaults unless constrained.
- **Never promise an unmeasured speed.** Report timings only after measuring them on the user's workload.

## Cross-library `__minetypes__` handoffs

All seven core containers (`Table`, `PointSet`, `Polylines`, `Mesh`, `BlockModel`, `Drillholes`, `Categories`) implement `__minetypes__()` (protocol v1) and `Class.from_minetypes(obj)`. Every public `boitata` function and method automatically coerces foreign `__minetypes__` objects of matching kind.

| Sibling | Exchange path |
| --- | --- |
| `orebodies` | `bt.BlockModel.from_minetypes(grid)` and `bt.Drillholes.from_minetypes(tables)` (keep truth out of fitting) |
| `transiograms` | `bt.BlockModel.from_minetypes(real)` for simulated grids; `tg.MarkovChain.fit` accepts `bt.Drillholes` directly |
| `wireframes` | `bt.Mesh.from_minetypes(solid)` and `wf.Mesh.from_minetypes(mesh)`; `solid.block_fraction(bt_model)` |
| `geophysics` | `gp.from_earth_model(bt_model)` converts regular unrotated `bt.BlockModel` columns directly to SI fields |
| `mineplanning` | Pass `bt.BlockModel` directly to `mp.evaluate_economics` and `mp.build_slope_precedence` |
| `minescheduling` | Pass `bt.BlockModel` directly as `block_model=` in `ms.schedule_openpit_dbs` |
| `segyrs` | Reshape x-fastest `bt.BlockModel` column via `.reshape(nz, ny, nx)` for `(traces, samples)` SEG-Y or use `bt.read_segy` / `bt.write_segy` |

```python
import numpy as np
import boitata as bt

model = bt.BlockModel((0.0, 0.0, 0.0), (10.0, 10.0, 5.0), (3, 3, 2), length_unit="m")
model = model.with_column("au", np.linspace(0.2, 2.5, len(model))).with_units({"au": "g/t"})
proto = model.__minetypes__()
assert proto["protocol"] == 1 and proto["kind"] == "block_model" and proto["units"]["au"] == "g/t"
rebuilt = bt.BlockModel.from_minetypes(proto)
assert np.allclose(rebuilt["au"], model["au"]) and rebuilt.units == {"au": "g/t"}
```

See [references/workflows-and-siblings.md](references/workflows-and-siblings.md) for runnable per-sibling recipes across all seven libraries.

## Anti-patterns and live introspection

| Avoid | Use instead |
| --- | --- |
| Passing `grid.coords` to `SGS.simulate` or `predict` | Pass the `BlockModel` or `grid.filter(mask)` to keep the shared path and geometry |
| Passing `keep=True` when only means, cutoffs, or panel averages are needed | Omit `keep` and use `cutoffs=`, `blocks=`, `groups=`, or `grade_tonnage_cutoffs=` |
| Passing negative-down `-90` dips straight into `bt.Drillholes(..., dip="DIP")` | Negate to positive-down `+90`, pass `dip=None, inclination=...`, or use `bt.Drillholes.from_minetypes(...)` |
| Calling `.with_units({"fe": "wt%"})` | Use `"%"` for mass-percent grade (`wt%` is outside the unit registry) |
| Calling `bt.NormalScore().fit(samples, "V")` | Call `bt.NormalScore().fit("V", data=samples)` |
| Looping over domains, blocks, or `simulate(n=1)` in Python | Pass `domain_column=`, the full container, and `n=` in one Rust call |
| Saving working block models with `bt.write_csv` | Use `bt.write_parquet` so origin, block size, rotation, CRS, and units survive |

Always inspect the installed package before calling an unfamiliar symbol:

```sh
python -c "import boitata as bt, inspect, pathlib; print(bt.__version__, pathlib.Path(bt.__file__).with_name('_boitata.pyi')); print(inspect.signature(bt.BlockKriging))"
```

If a symbol is not in `bt.__all__` or `bt.datasets`, `bt.plot`, `bt.plot3d`, it does not exist. Report that plainly and offer the closest real symbol.
