# Validation, swaths and classification

Validate a coal seam block model using cross-validation, global bias against declustered holes, easting swaths,
grade-tonnage reporting, and rule-based resource classification smoothed with a majority filter.

<details><summary>Python</summary>

```python
import boitata as bt
import matplotlib.pyplot as plt
import numpy as np
from common import ACCENT, GRAY, INK, LIGHT, save

data = bt.datasets.coal_seam_thickness()
holes, grid, lease = data["boreholes"], data["grid"], data["boundary"]
blocks = grid.filter(grid["INSIDE"] == 1)
xy, thickness = holes.coords, holes["THICKNESS_M"]
```

</details>

## Fit, cross-validate, and check global bias

Fit a directional variogram and block-krige seam thickness onto the 100 m lease cells. Compare the block mean
against the cell-declustered boreholes and inspect cross-validation slope and RMSE.

<details><summary>Python</summary>

```python
declust = bt.cell_declustering(xy[:, :2], thickness, sizes=np.arange(100, 3100, 100))
azimuths = np.arange(0, 180, 45.0)
curves = [bt.experimental_variogram(xy, thickness, 250.0, 4000.0, azimuth=a) for a in azimuths]
model = bt.Variogram.fit_directional(
    curves, [(a, 0.0) for a in azimuths], ["spherical"], weighting="count/gamma"
)
search = bt.Search(radius=3000, max_samples=16, min_samples=4, rotation=model.rotation, ratios=(0.5, 1.0))

kriging = bt.BlockKriging(model, search, size=(100, 100), discretization=(4, 4, 1)).fit(xy, thickness)
diag = kriging.predict(blocks, diagnostics=True)
blocks = blocks.with_column("thickness", diag["value"])
cv = kriging.cross_validate()
bias = bt.global_bias(blocks["thickness"], thickness, data_weights=declust.weights)

print(f"cross-validation: mean error {cv.mean_error:+.3f} m, RMSE {cv.rmse:.3f} m, slope {cv.slope:.2f}")
print(
    f"global bias: model {bias['estimate_mean']:.2f} m vs declustered {bias['data_mean']:.2f} m ({bias['relative']:+.1%})"
)
assert abs(bias["relative"]) < 0.08
```

</details>

```text
cross-validation: mean error +0.005 m, RMSE 0.425 m, slope 1.00
global bias: model 1.76 m vs declustered 1.75 m (+0.6%)
```

## Classify blocks and smooth isolated cells

Combine equivalent drill spacing (`data_spacing`) with kriging slope of regression and kriging efficiency in
`classify`, then apply a 3 x 3 majority filter with `smooth_classes`.

<details><summary>Python</summary>

```python
spacing = bt.data_spacing(blocks, holes, None)
criteria = {"slope": diag["slope"], "efficiency": diag["efficiency"], "spacing": spacing}
rules = [
    ("measured", {"slope": (">=", 0.95), "efficiency": (">=", 0.75), "spacing": ("<=", 500)}),
    ("indicated", {"slope": (">=", 0.90), "efficiency": (">=", 0.60), "spacing": ("<=", 800)}),
]
raw_classes = bt.classify(criteria, rules, default="inferred")
classes = bt.smooth_classes(blocks, raw_classes, window=(3, 3, 1))
names = ["measured", "indicated", "inferred"]

blocks = blocks.with_column("class_label", classes)
gt = bt.grade_tonnage(
    "thickness",
    cutoffs=[0.0, 1.5],
    weights=np.full(len(blocks), 100.0 * 100.0),
    density=1.4,
    categories="class_label",
    data=blocks,
)
print(f"{'class':<12}{'cutoff':>8}{'Mt (vol*1.4)':>14}{'mean m':>9}")
for cat, cut, ton, grd in zip(gt["category"], gt["cutoff"], gt["tonnage"], gt["mean_grade"], strict=True):
    print(f"{cat:<12}{cut:8.1f}{ton / 1e6:14.1f}{grd:9.2f}")
assert np.mean(classes != raw_classes) < 0.05
```

</details>

```text
class         cutoff  Mt (vol*1.4)   mean m
indicated        0.0          57.2     1.50
indicated        1.5          26.4     1.73
inferred         0.0           7.8     1.33
inferred         1.5           1.8     1.57
measured         0.0          35.8     2.29
measured         1.5          34.4     2.33
all              0.0         100.8     1.76
all              1.5          62.5     2.05
```

## Swath and classification map

<details><summary>Python</summary>

```python
samples = bt.PointSet(xy, {"thickness": thickness, "weight": declust.weights})
swaths = [
    bt.swath(samples, "thickness", 1000.0, axis="x", weights="weight"),
    bt.swath(blocks, "thickness", 1000.0, axis="x"),
]
scheme = bt.Categories(names, colors=[ACCENT, "#9ebad6", LIGHT])
cmap, norm = bt.plot.category_colors(scheme)
(x0, y0, _), (x1, y1, _) = grid.bounds

fig, (a, b) = plt.subplots(1, 2, figsize=(11.2, 4.0), layout="constrained")
bt.plot.swath(swaths, labels=["Declustered holes", "Block kriging"], ax=a)
a.set(title="Easting swath", xlabel="Easting (m)", ylabel="Thickness (m)")
b.imshow(
    blocks.grid(scheme.encode(classes))[0], origin="lower", extent=(x0, x1, y0, y1), cmap=cmap, norm=norm
)
b.plot(*lease.coords[:, :2].T, color=INK, lw=0.7)
b.scatter(holes.x, holes.y, s=2, color=GRAY, linewidths=0)
b.set(title="Smoothed resource classes", aspect="equal", xticks=[], yticks=[])
bt.plot.category_legend(scheme, b, loc="upper right", fontsize=8)
save(fig, "validation-and-classes")
```

</details>

![validation-and-classes](validation-and-classes.png)

Full script: [`example_14.py`](example_14.py)
