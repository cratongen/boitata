# Declustering and top cuts

Compare cell, polygonal, and estimation-weight declustering on preferentially drilled boreholes, then evaluate
candidate top cuts by metal removed and probability plots.

<details><summary>Python</summary>

```python
import boitata as bt
import matplotlib.pyplot as plt
import numpy as np
from common import ACCENT, GRAY, HIGHLIGHT, INK, LIGHT, map_axes, save

data = bt.datasets.coal_seam_thickness()
holes, lease, grid = data["boreholes"], data["boundary"], data["grid"]
thickness = holes["THICKNESS_M"]
cells = grid.coords[grid["INSIDE"] == 1]
```

</details>

## Cell, polygonal, and weight declustering

Infill drilling concentrates where the seam is thick, inflating the naive mean. Cell declustering scans cell sizes
across shifted origins; polygonal declustering weights by Voronoi area; weight declustering sums kriging weights
across the target grid.

<details><summary>Python</summary>

```python
cell = bt.cell_declustering(holes, "THICKNESS_M", sizes=np.arange(100.0, 3100.0, 100.0))
poly = bt.polygon_declustering(holes, "THICKNESS_M")
variogram = bt.experimental_variogram(holes, "THICKNESS_M", 300.0, 4000.0).fit("spherical")
ok = bt.OrdinaryKriging(variogram, bt.Search(radius=5000, max_samples=16))
weight = bt.weight_declustering(holes, "THICKNESS_M", cells, estimator=ok)

means = {
    "Naive": thickness.mean(),
    "Cell": cell.mean,
    "Polygonal": poly.mean,
    "OK weights": weight.mean,
}
for label, value in means.items():
    print(f"{label:<12}: {value:.2f} m")
assert cell.mean < thickness.mean() - 0.2
assert abs(cell.weights.mean() - 1.0) < 1e-6

fig, (a, b) = plt.subplots(1, 2, figsize=(10.2, 3.8), layout="constrained")
bt.plot.declustering(cell, naive=thickness.mean(), ax=a, color=ACCENT, lw=1.6)
a.set(title="Cell declustering curve", xlabel="Cell size (m)", ylabel="Mean thickness (m)")
drawn = b.scatter(
    holes.x, holes.y, c=cell.weights, s=14, cmap="cividis", vmin=0, vmax=np.percentile(cell.weights, 98)
)
b.plot(*lease.coords[:, :2].T, color=GRAY, lw=0.8)
map_axes(b, f"Cell weights ({cell.cell_size:.0f} m cells)")
fig.colorbar(drawn, ax=b, shrink=0.8, label="Weight")
save(fig, "declustering")
```

</details>

```text
Naive       : 2.01 m
Cell        : 1.75 m
Polygonal   : 1.71 m
OK weights  : 1.77 m
```

![declustering](declustering.png)

## Top-cut sensitivity on skewed grades

On the clustered metal survey, `bt.capping` reports how many samples each candidate cap cuts and what fraction of
total metal it removes. `bt.Capping` fits the chosen rule and transforms values reproducibly.

<details><summary>Python</summary>

```python
samples = bt.datasets.clustered_metal_survey()
w = bt.cell_declustering(samples, "V", sizes=np.arange(2.5, 102.5, 2.5)).weights
table = bt.capping("V", weights=w, data=samples)
for cap, frac, removed in zip(table["cap"], table["fraction"], table["metal_removed"], strict=True):
    print(f"cap {cap:7.1f} ppm: {frac:5.1%} cut, {removed:5.1%} metal removed")

capper = bt.Capping(quantile=0.98).fit(samples["V"], weights=w)
capped = capper.transform(samples["V"])
assert capped.max() <= capper.caps_ + 1e-9

fig, (a, b) = plt.subplots(1, 2, figsize=(9.6, 3.6), layout="constrained")
bt.plot.histogram("V", weights=w, data=samples, bins=30, ax=a, color=LIGHT, edgecolor=GRAY)
a.axvline(capper.caps_, color=HIGHLIGHT, lw=1.4, label=f"P98 cap ({capper.caps_:.0f} ppm)")
a.set(title="Declustered histogram", xlabel="V (ppm)")
a.legend(loc="upper right")
bt.plot.probability("V", weights=w, data=samples, log=True, ax=b, color=INK, ms=3)
b.axvline(capper.caps_, color=HIGHLIGHT, lw=1.2, ls="--")
b.set(title="Log-probability plot", xlabel="V (ppm)")
save(fig, "capping")
```

</details>

```text
cap   676.1 ppm: 10.0% cut,  5.2% metal removed
cap   787.4 ppm:  5.0% cut,  2.2% metal removed
cap   877.1 ppm:  2.6% cut,  1.1% metal removed
cap  1004.1 ppm:  1.0% cut,  0.4% metal removed
cap  1060.3 ppm:  0.5% cut,  0.2% metal removed
cap  1335.9 ppm:  0.1% cut,  0.1% metal removed
```

![capping](capping.png)

Full script: [`example_04.py`](example_04.py)
