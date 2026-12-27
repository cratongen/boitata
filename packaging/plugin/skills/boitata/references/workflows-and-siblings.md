# boitata advanced workflows and sibling handoffs

Every core `boitata` recipe below is self-contained and runnable. Cross-library handoff blocks are tagged with `# sibling: <pkg>` so automated tests run them when that sibling package is installed.

## Contents

- [Compositions and pipelines](#compositions-and-pipelines)
- [Recoverable resources with uniform conditioning](#recoverable-resources-with-uniform-conditioning)
- [Multiple-point statistics (SNESIM and ImageQuilting)](#multiple-point-statistics-snesim-and-imagequilting)
- [Implicit modeling and mesh sub-blocking](#implicit-modeling-and-mesh-sub-blocking)
- [Out-of-core block models](#out-of-core-block-models)
- [Search calibration and drill-hole spacing studies](#search-calibration-and-drill-hole-spacing-studies)
- [Sibling handoffs across cratongen](#sibling-handoffs-across-cratongen)

## Compositions and pipelines

Use `bt.ILR`, `bt.CLR`, or `bt.ALR` inside a `bt.Pipeline` so forward log-ratio transformation and inverse closure round-trip cleanly and serialize to JSON.

```python
import numpy as np
import boitata as bt

soil = bt.datasets.topsoil_metals()["prediction"]
parts = ["Co", "Cr", "Ni"]
clean = soil.filter(np.all([np.isfinite(soil[p]) & (soil[p] > 0) for p in parts], axis=0))

pipe = bt.Pipeline([("ilr", bt.ILR(parts=parts, total=100.0))])
transformed = pipe.fit_transform(clean)
restored = pipe.inverse_transform(transformed)
reloaded = bt.Pipeline.from_json(pipe.to_json())

assert np.allclose(sum(restored[p] for p in parts), 100.0)
assert len(reloaded.steps) == 1
```

## Recoverable resources with uniform conditioning

`bt.change_of_support` returns `(r, block_anamorphosis)`. Pass `r_smu` and `r_panel` to `bt.UniformConditioning`, then evaluate `grade_tonnage` on a `BlockModel` holding the kriged panel estimates.

```python
import numpy as np
import boitata as bt

samples = bt.datasets.clustered_metal_survey()
decl = bt.cell_declustering(samples, "V")
vgm = bt.experimental_variogram(samples, "V", 10.0, 120.0).fit("spherical")
anam = bt.HermiteAnamorphosis(degree=20).fit("V", data=samples, weights=decl.weights)

r_smu, anam_smu = bt.change_of_support(anam, vgm, (10.0, 10.0, 1.0))
r_panel, anam_panel = bt.change_of_support(anam, vgm, (40.0, 40.0, 1.0))
uc = bt.UniformConditioning(anam, r_smu, r_panel=r_panel)

panels = bt.BlockModel((0.0, 0.0), (40.0, 40.0), (6, 7))
search = bt.Search(radius=80.0, max_samples=24, min_samples=4)
panel_est = bt.BlockKriging(vgm, search, (40.0, 40.0, 1.0)).fit(samples, "V").predict(panels)
panels = panels.with_column("V", panel_est)

gt = uc.grade_tonnage(panels, "V", [150.0, 300.0])
assert len(gt) == 2 and 0.0 < r_panel <= r_smu <= 1.0
assert anam_panel.variance_ <= anam_smu.variance_
```

## Multiple-point statistics (SNESIM and ImageQuilting)

Train `bt.SNESIM` or `bt.ImageQuilting` on a training-image `BlockModel` and simulate onto a target `BlockModel`.

```python
import boitata as bt

ti = bt.datasets.channel_training_image()
target = bt.BlockModel((0.0, 0.0), (1.0, 1.0), (20, 20))

snesim = bt.SNESIM(ti, "facies", template_size=12, n_levels=2)
snesim_summary = snesim.simulate(target, n=2, seed=0, keep=[0])

iq = bt.ImageQuilting(ti, "facies", patch_size=(8, 8, 1), overlap=(2, 2, 0))
iq_summary = iq.simulate(target, n=2, seed=0, keep=[0])

assert snesim_summary.realizations.shape == (1, len(target))
assert iq_summary.realizations.shape == (1, len(target))
```

## Implicit modeling and mesh sub-blocking

Fit an implicit scalar field with `bt.ImplicitModel` and sub-block a parent `BlockModel` against prioritized closed meshes with `BlockModel.subblock`.

```python
import numpy as np
import boitata as bt

lens1 = bt.datasets.stacked_sulphide_lenses()["lens_1"]
lo, _ = lens1.bounds
bm = bt.BlockModel(lo, (40.0, 40.0, 25.0), (5, 5, 4))
sub = bm.subblock([(lens1, "inside", "ore")], subgrid=(2, 2, 2), fill="waste")
assert "domain" in sub.column_names and len(sub) >= len(bm)

pts = np.array([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [10.0, 10.0, 0.0], [5.0, 5.0, 2.0]])
vals = np.array([0.0, 0.0, 0.0, 0.0, 1.0])
imp = bt.ImplicitModel().fit(pts, vals)
grid = bt.BlockModel((0.0, 0.0, -2.0), (2.0, 2.0, 1.0), (5, 5, 5))
field = imp.predict(grid)
assert field.shape == (len(grid),) and np.isfinite(field).all()
```

## Out-of-core block models

Use `bt.map_blocks` and `bt.BlockModelFile.chunks` to transform and scan Parquet block models larger than RAM.

```python
import tempfile
from pathlib import Path
import numpy as np
import boitata as bt

with tempfile.TemporaryDirectory() as tmp:
    src = Path(tmp) / "in.parquet"
    dst = Path(tmp) / "out.parquet"
    model = bt.BlockModel(
        (0.0, 0.0, 0.0), (10.0, 10.0, 10.0), (4, 4, 2), attributes={"au": np.linspace(0.1, 3.0, 32)}
    )
    bt.write_parquet(src, model)
    bt.map_blocks(src, dst, lambda c: {"au_cut": np.where(c["au"] >= 1.0, c["au"], 0.0)}, rows=16)
    reader = bt.BlockModelFile(dst)
    total = sum(len(chunk) for chunk in reader.chunks(columns=["au_cut"], rows=16))
    assert total == 32
```

## Search calibration and drill-hole spacing studies

Compare candidate searches with `bt.calibrate_search`, then evaluate candidate drill-hole spacings on simulated truths with `bt.spacing_study`, `bt.uncertainty_curve`, and `bt.required_spacing`.

```python
import numpy as np
import boitata as bt

samples = bt.datasets.clustered_metal_survey()
decl = bt.cell_declustering(samples, "V")
vgm = bt.experimental_variogram(samples, "V", 10.0, 120.0).fit("spherical")

s_tight = bt.Search(radius=45.0, max_samples=12, min_samples=4)
s_wide = bt.Search(radius=75.0, max_samples=24, min_samples=4)
ok = bt.OrdinaryKriging(vgm, s_tight).fit(samples, "V")
grid = bt.BlockModel((20.0, 20.0), (20.0, 20.0), (10, 10))
scores = bt.calibrate_search(ok, [s_tight, s_wide], grid, weights=decl.weights, folds=5)
assert len(scores) == 2

ns = bt.NormalScore().fit("V", data=samples)
vgm_ns = bt.experimental_variogram(
    samples.with_column("V_ns", ns.transform("V", data=samples)), "V_ns", 15.0, 120.0
).fit("spherical")
sgs = bt.SGS(vgm_ns, s_wide).fit(samples, "V")
study = bt.spacing_study(sgs, grid, spacings=[40.0, 80.0], truths=2, n=4, seed=0, composite_length=np.inf)
curve = bt.uncertainty_curve("spacing", "mee", data=study)
req = bt.required_spacing(curve, column="P90", threshold=0.5)
assert len(study) > 0 and len(curve) > 0 and (np.isnan(req) or req > 0)
```

## Sibling handoffs across cratongen

### orebodies

Load `orebodies` campaigns with `bt.Drillholes.from_minetypes` and truth grids with `bt.BlockModel.from_minetypes`. `boitata` preserves foreign unit labels like `wt%` on import through `from_minetypes`; convert units only on columns with registry units (`g/t`, `%`, `ppm`, `t/m3`). Fit solely on campaign assays, then score against `grid` in `orebodies.reconcile_factors`.

```python
# sibling: orebodies
import numpy as np
import boitata as bt
import orebodies as ob

deposit = ob.OrogenicGold(20261112)
grid = deposit.blocks((0.0, 0.0, 100.0), (20.0, 20.0, 10.0), (20, 20, 21))
truth = bt.BlockModel.from_minetypes(grid)

tables = deposit.campaign(count_x=3, count_y=3, regular=True)
holes = bt.Drillholes.from_minetypes(tables)
comps = holes.composite(2.0, ["au"])
comps = comps.filter(~np.isnan(comps["au"]))
vgm = bt.experimental_variogram(comps, "au", 20.0, 200.0).fit("spherical")
search = bt.Search(radius=150.0, max_samples=24, min_samples=4)
est = bt.OrdinaryKriging(vgm, search).fit(comps, "au").predict(truth)

tonnes = np.asarray(grid.volume) * np.asarray(grid.density)
factors = ob.reconcile_factors(tonnes, np.asarray(grid.au), np.nan_to_num(est), 1.0)
assert np.isfinite(factors["f2_metal"])
```

### transiograms

Pass lithology intervals from `boitata` into `transiograms` Markov chains (with `on_empty_row="uniform"` because upward reads terminate at the capping unit), and import simulated `tg.Realizations` back into `bt.BlockModel` via `bt.BlockModel.from_minetypes`.

```python
# sibling: transiograms
import numpy as np
import boitata as bt
import transiograms as tg

lith = bt.datasets.stacked_sulphide_lenses()["lithology"]
labels = np.asarray(lith["LITH"])
cats = tg.Categories.from_labels(labels)
codes = cats.encode(labels)
chain = tg.MarkovChain(on_empty_row="uniform").fit(
    codes,
    holes=np.asarray(lith["HOLE_ID"]),
    from_=np.asarray(lith["FROM"], dtype=float),
    to=np.asarray(lith["TO"], dtype=float),
)
grid = tg.Grid((0.0, 0.0, 0.0), (10.0, 10.0, 2.0), (4, 4, 3))
model = tg.TransitionModel.from_geology(chain.proportions, [[20.0] * len(cats.names)] * 3)
reals = tg.mcrf_simulate(model, grid, np.empty((0, 3)), np.empty(0, dtype=np.int64), n=2, seed=0)
bt_model = bt.BlockModel.from_minetypes(reals)
assert "realization_0" in bt_model.column_names
```

### wireframes

Exchange `Mesh`, `Polylines`, and `PointSet` through `from_minetypes`, or pass a `bt.BlockModel` straight to `wf.Mesh.block_fraction`.

```python
# sibling: wireframes
import numpy as np
import boitata as bt
import wireframes as wf

lens = bt.datasets.stacked_sulphide_lenses()["lens_1"]
solid = wf.Mesh.from_minetypes(lens)
back = bt.Mesh.from_minetypes(solid)
assert len(back.triangles) == len(lens.triangles)

box = wf.datasets.box([0, 0, 0], [10, 20, 5])
model = bt.BlockModel((0.0, 0.0, 0.0), (5.0, 10.0, 5.0), (2, 2, 1), length_unit="m")
fractions = box.block_fraction(model)
assert np.allclose(fractions, 1.0)
```

### geophysics

Pass a regular unrotated `bt.BlockModel` directly to `gp.from_earth_model` to generate consistent SI physical property fields for gravity, magnetic, or seismic forward modeling.

```python
# sibling: geophysics
import numpy as np
import boitata as bt
import geophysics as gp

model = bt.BlockModel(
    (-100.0, -100.0, -200.0),
    (25.0, 25.0, 25.0),
    (8, 8, 8),
    length_unit="m",
    attributes={
        "density": np.full(512, 2.75),
        "cu": np.full(512, 0.8),
    },
).with_units({"density": "t/m3", "cu": "%"})
earth = gp.from_earth_model(model, background_density=2670.0)
stations = np.column_stack([np.linspace(-150.0, 150.0, 5), np.zeros(5), np.ones(5)])
gz = gp.gravity(earth.grid, stations, density=earth.density_contrast)["g_z"]
assert gz.shape == (5,) and np.isfinite(gz).all()
```

### mineplanning

Pass a `bt.BlockModel` directly to `mp.build_slope_precedence`, `mp.evaluate_economics`, and `mp.solve_ultimate_pit`.

```python
# sibling: mineplanning
import numpy as np
import boitata as bt
import mineplanning as mp

model = bt.BlockModel(
    (0.0, 0.0, 0.0),
    (10.0, 10.0, 10.0),
    (4, 4, 3),
    length_unit="m",
    attributes={"density": np.full(48, 2.7), "cu": np.full(48, 0.9), "domain": np.ones(48, np.int32)},
)
slopes = mp.SlopeSectorTable([mp.SlopeSectorRow(1, 0.0, 65.0, 10.0, 5.3, 4.0)])
graph = mp.build_slope_precedence(model, slopes, max_bench_span=3)
econ = mp.EconomicModel(
    [
        mp.Destination("waste", kind="waste", mining_cost_per_t=2.5),
        mp.Destination(
            "mill", grade_attr="cu", price=8500.0, selling_cost=500.0, recovery=0.88,
            grade_scale=0.01, mining_cost_per_t=2.5, processing_cost_per_t=14.0,
        ),
    ]
)
pit = mp.solve_ultimate_pit(model, graph, econ)
assert graph.is_closed(pit.mask)
```

### minescheduling

Pass a regular or masked `bt.BlockModel` directly as `block_model=` into `ms.schedule_openpit_dbs`.

```python
# sibling: minescheduling
import numpy as np
import boitata as bt
import minescheduling as ms

model = bt.BlockModel(
    (0.0, 0.0, 0.0),
    (10.0, 10.0, 10.0),
    (6, 4, 3),
    length_unit="m",
    attributes={"density": np.full(72, 2.7), "cu": np.linspace(0.2, 1.2, 72)},
)
arcs = ms.datasets.cone_arcs(model.count)
horizon = ms.Horizon([1.0, 1.0], discount_rate=0.10)
dests = [
    ms.DestinationRule(
        "mill", "mill", metal_attribute="cu", recovery=0.88, net_price=80.0,
        processing_cost_per_t=14.0, mining_cost_per_t=2.5,
    ),
    ms.DestinationRule("waste", "waste", mining_cost_per_t=2.5),
]
caps = [ms.CapacityLimit("mining", "total_tonnes", upper=[1.0e5, 1.0e5])]
sched = ms.schedule_openpit_dbs(arcs, horizon, dests, caps, block_model=model, seed=0)
assert sched.verify_balance() <= 1e-9
```

### segyrs

Reshape an x-fastest `bt.BlockModel` column to `(nz, ny, nx)` and transpose into `(traces, samples)` float32 before writing with `segyrs.create`, using `tempfile.TemporaryDirectory()` for scratch files.

```python
# sibling: segyrs
import tempfile
from pathlib import Path
import numpy as np
import boitata as bt
import segyrs

cube = bt.datasets.seismic_cube()
nx, ny, nz = cube.count
volume = np.asarray(cube["amplitude"]).reshape(nz, ny, nx)
traces = np.ascontiguousarray(volume.reshape(nz, -1).T, dtype=np.float32)

with tempfile.TemporaryDirectory() as tmp:
    path = Path(tmp) / "amplitude.sgy"
    segyrs.create(path, traces, sample_format="ieee_float32", sample_interval_us=4000)
    back = segyrs.open(path).numpy()

flat = np.asarray(back, dtype=np.float64).T.reshape(-1)
rebuilt = bt.BlockModel(cube.origin, cube.size, cube.count).with_column("amplitude", flat)
assert np.allclose(rebuilt["amplitude"], cube["amplitude"], atol=1e-5)
```
