# Quick tour and I/O

Run one complete estimation loop from raw samples to a validated block model, then save and reload the variogram,
fitted estimator, and block model in JSON and Parquet.

<details><summary>Python</summary>

```python
import tempfile

import boitata as bt
import matplotlib.pyplot as plt
import numpy as np
from common import ACCENT, GRAY, INK, map_axes, save

samples = bt.datasets.clustered_metal_survey()
truth = bt.datasets.clustered_metal_survey_exhaustive()["V"].reshape(300, 260)
print(samples)
```

</details>

```text
PointSet  470 points
  bounds  x 8 to 252, y 8 to 292, z 0 to 0
  column  type     unit  nulls  min   mean     max
  ID      float64            0    1  235.5     470
  V       float64            0    0  427.7  1547.1
  U       float64          195  2.5  883.2    8839
  T       float64            0    1  1.819       2
```

## Declustering and capping

Infill drilling targets high-grade zones, so the unweighted mean overstates the deposit. Cell declustering corrects
the histogram, and `Capping` clips extreme values above the declustered 99th percentile.

<details><summary>Python</summary>

```python
declustering = bt.cell_declustering(samples, "V", sizes=np.arange(2.5, 102.5, 2.5))
weights = declustering.weights
naive = bt.describe(samples["V"])
declustered = bt.describe(samples["V"], weights=weights)
exhaustive = bt.describe(truth.ravel())
print(f"cell size {declustering.cell_size:.1f} m")
print(
    f"mean (ppm): naive {naive['mean']:.0f}, declustered {declustered['mean']:.0f}, truth {exhaustive['mean']:.0f}"
)

capping = bt.Capping(quantile=0.99).fit(samples["V"], weights=weights)
samples = samples.with_column("V_cut", capping.transform(samples["V"]))
print(
    f"cap {capping.caps_:.0f} ppm: {(samples['V'] > capping.caps_).sum()} cut, "
    f"{capping.metal_removed_:.1%} metal removed"
)
assert abs(declustered["mean"] - exhaustive["mean"]) < 15.0
```

</details>

```text
cell size 22.5 m
mean (ppm): naive 428, declustered 285, truth 280
cap 1004 ppm: 12 cut, 0.4% metal removed
```

## Directional variogram and ordinary kriging

Fit a two-structure anisotropic variogram across eight azimuths, then estimate a 5 m block grid aligned with the
fitted major axis.

<details><summary>Python</summary>

```python
azimuths = np.arange(0, 180, 22.5)
directional = [bt.experimental_variogram(samples, "V_cut", 10.0, 120.0, azimuth=a) for a in azimuths]
model = bt.Variogram.fit_directional(
    directional, [(a, 0) for a in azimuths], ["spherical", "spherical"], weighting="count/gamma"
)
print(model)

grid = bt.BlockModel(origin=(3, 3), size=(5, 5), count=(52, 60), crs="EPSG:32611")
search = bt.Search(radius=80, max_samples=24, min_samples=4, rotation=model.rotation, ratios=(0.5, 1.0))
kriging = bt.OrdinaryKriging(model, search).fit(samples, "V_cut")
nodes = grid.coords.astype(int)
grid = grid.with_columns(
    {"estimate": kriging.predict(grid), "truth": truth[nodes[:, 1] - 1, nodes[:, 0] - 1]}
)

cv = kriging.cross_validate()
score = bt.compare("estimate", "truth", data=grid)
print(f"cross-validation: RMSE {cv.rmse:.0f} ppm, slope {cv.slope:.2f}")
print(f"against truth: RMSE {score['rmse']:.0f} ppm, correlation {score['correlation']:.2f}")
assert 0.9 <= cv.slope <= 1.15
assert score["correlation"] > 0.80

extent = (0.5, 260.5, 0.5, 300.5)
fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.4), layout="constrained")
for ax, col, title in ((axes[0], "estimate", "Ordinary kriging"), (axes[1], "truth", "Exhaustive truth")):
    im = ax.imshow(grid.grid(col)[0], origin="lower", extent=extent, vmin=0, vmax=1500)
    map_axes(ax, title)
axes[0].scatter(*samples.coords[:, :2].T, s=2, color=INK, linewidths=0)
fig.colorbar(im, ax=axes, shrink=0.8, label="V (ppm)")
save(fig, "estimate")
```

</details>

```text
Variogram  sill 74258.9, 2 structures
  rotation  azimuth 1.736°, dip 0°, rake 0°
  ratios    semi/major 0.3774, minor/major 1
  structure     sill  major   semi  minor
  nugget      5414.1
  spherical  17514.9  12.59   4.75  12.59
  spherical  51329.9  115.6  43.64  115.6
cross-validation: RMSE 150 ppm, slope 1.04
against truth: RMSE 137 ppm, correlation 0.84
```

![estimate](estimate.png)

## Reproducible persistence in JSON and Parquet

Parameters serialize to JSON and tabular objects serialize to Parquet with embedded metadata. Reloading reproduces
the variogram, estimator predictions, CRS, and block geometry bit for bit.

<details><summary>Python</summary>

```python
with tempfile.TemporaryDirectory() as folder:
    root = Path(folder)
    (root / "variogram.json").write_text(model.to_json(), encoding="utf-8")
    reloaded_model = bt.Variogram.from_json((root / "variogram.json").read_text(encoding="utf-8"))

    kriging.to_parquet(root / "kriging.parquet")
    reloaded_kriging = bt.OrdinaryKriging.from_parquet(root / "kriging.parquet")

    bt.write_parquet(root / "grid.parquet", grid)
    reloaded_grid = bt.read_parquet(root / "grid.parquet")

    assert reloaded_model.to_json() == model.to_json()
    assert reloaded_grid.crs == "EPSG:32611"
    assert np.array_equal(reloaded_kriging.predict(reloaded_grid), grid["estimate"], equal_nan=True)
    print(f"round-trip verified: {len(reloaded_grid)} blocks, CRS {reloaded_grid.crs}")

fig, ax = plt.subplots(figsize=(6.4, 3.4), layout="constrained")
series = [
    bt.swath(samples, "V_cut", 20.0, axis="y", weights=weights),
    bt.swath(grid, "estimate", 20.0, axis="y"),
    bt.swath(grid, "truth", 20.0, axis="y"),
]
bt.plot.swath(series, labels=["Declustered samples", "Estimate", "Truth"], ax=ax)
for line, color in zip(ax.lines, (GRAY, ACCENT, INK), strict=True):
    line.set_color(color)
ax.legend()
ax.set(title="Swath along northing", xlabel="Northing (m)", ylabel="V (ppm)")
save(fig, "swath")
```

</details>

```text
round-trip verified: 3120 blocks, CRS EPSG:32611
```

![swath](swath.png)

Full script: [`example_01.py`](example_01.py)
