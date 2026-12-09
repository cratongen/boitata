# Search calibration

`calibrate_search` scores candidate searches for block kriging of the metal survey `V` on 10 × 10 m blocks, keeping the
variogram and samples. It picks no winner unless asked, and the exhaustive grid checks every score.

<details><summary>Python</summary>

```python
import boitata as bt
import matplotlib.pyplot as plt
import numpy as np
from common import ACCENT, GRAY, save

samples = bt.datasets.clustered_metal_survey()
truth = bt.datasets.clustered_metal_survey_exhaustive()["V"].reshape(300, 260)
xy, v = samples.coords, samples["V"]
azimuths = np.arange(0, 180, 22.5)
directional = [bt.experimental_variogram(xy, v, 10.0, 120.0, azimuth=a) for a in azimuths]
model = bt.Variogram.fit_directional(
    directional, [(a, 0) for a in azimuths], ["spherical", "spherical"], weighting="count/gamma"
)
weights = bt.cell_declustering(xy, v, sizes=np.arange(2.5, 102.5, 2.5)).weights

blocks = bt.BlockModel(origin=(0.5, 0.5), size=(10, 10), count=(26, 30))
search = bt.Search(radius=80, max_samples=24, min_samples=4, rotation=model.rotation, ratios=(0.5, 1.0))
kriging = bt.BlockKriging(model, search, size=(10, 10), discretization=(5, 5, 1)).fit(xy, v)
true_blocks = truth.reshape(30, 10, 26, 10).mean(axis=(1, 3)).ravel()
```

</details>

Each candidate re-estimates the blocks and gets scores for the variance of the estimates against the block variance
(sill minus the mean variogram within a block, nugget excluded), slope and efficiency (mean and 10th percentile),
negative weights, the share of blocks each pass fills, declustered cross-validation at the samples
([cross-validation](../../11-validation-and-reporting/02-cross-validation/README.md)), and the global bias. With cutoffs and a
Hermite anamorphosis it adds tonnage and metal above each cutoff, against those of the discrete Gaussian model's block
distribution ([discrete Gaussian model](../../09-estimation/16-discrete-gaussian-model/README.md)). Here
the candidates differ only in `max_samples`.

<details><summary>Python</summary>

```python
counts = (4, 8, 12, 16, 24, 32, 48)
candidates = [
    bt.Search(radius=80, max_samples=n, min_samples=4, rotation=model.rotation, ratios=(0.5, 1.0))
    for n in counts
]
anamorphosis = bt.HermiteAnamorphosis().fit(v, weights=weights)
scores = bt.calibrate_search(
    kriging, candidates, blocks, weights=weights, cutoffs=[500], anamorphosis=anamorphosis
)
true_scores = {"slope": [], "variance": [], "tonnage": []}
for candidate in candidates:
    estimate = kriging.with_search(candidate).predict(blocks)
    true_scores["slope"].append(bt.compare(estimate, true_blocks)["slope"])
    true_scores["variance"].append(estimate.var() / true_blocks.var())
    true_scores["tonnage"].append(np.mean(estimate >= 500) / np.mean(true_blocks >= 500))
print(f"{'':7} {'slope of regression':^20} {'variance ratio':^13} {'tonnage >= 500':^13} {'negative':>8}")
print(
    f"{'samples':>7}"
    + "".join(f"{h:>7}" for h in ("mean", "CV", "true", "scores", "true", "scores", "true"))
    + "  weights"
)
for i, n in enumerate(counts):
    row = (scores["slope_mean"][i], scores["cv_slope"][i], true_scores["slope"][i])
    row += (scores["variance_ratio"][i], true_scores["variance"][i])
    row += (scores["tonnage_ratio_500"][i], true_scores["tonnage"][i])
    print(f"{n:7d}" + "".join(f"{x:7.2f}" for x in row) + f"{scores['negative_weight_sum'][i]:9.3f}")
```

</details>

```text
        slope of regression  variance ratio tonnage >= 500 negative
samples   mean     CV   true scores   true scores   true  weights
      4   0.86   0.92   0.93   0.97   0.95   1.13   1.01    0.000
      8   0.94   0.97   0.99   0.87   0.86   1.06   0.94   -0.000
     12   0.97   1.00   1.01   0.84   0.82   1.01   0.89   -0.005
     16   0.98   1.00   1.02   0.82   0.80   0.94   0.83   -0.014
     24   0.98   0.99   1.02   0.82   0.80   0.92   0.82   -0.035
     32   0.98   0.99   1.02   0.82   0.80   0.92   0.82   -0.053
     48   0.98   0.99   1.02   0.82   0.80   0.94   0.83   -0.072
```

Every score moves with the truth. More samples raise the slope, and the cross-validation slope follows the true one;
the mean predicted slope sits lower. Estimates grow smoother, so the variance ratio falls and fewer blocks clear 500
ppm. The true variance ratio sits higher because the blocks of this 260 × 300 m area vary less than the sill implies,
and the discrete Gaussian reference puts about 11 % fewer blocks above 500 ppm than the truth. Past 16 to 24 samples
the slope rises little while the negative weights keep growing; you settle that trade-off.

<details><summary>Python</summary>

```python
fig, axes = plt.subplots(1, 3, figsize=(11, 3.4), layout="constrained")
panels = (
    (
        "Slope of regression",
        [(scores["slope_mean"], "Mean predicted"), (scores["cv_slope"], "Cross-validation")],
        "slope",
    ),
    (
        "Variance of the estimates / block variance",
        [(scores["variance_ratio"], "calibrate_search")],
        "variance",
    ),
    ("Tonnage above 500 ppm / reference", [(scores["tonnage_ratio_500"], "Discrete Gaussian")], "tonnage"),
)
for ax, (title, lines, key) in zip(axes, panels, strict=True):
    for (series, label), color in zip(lines, (ACCENT, GRAY), strict=False):
        ax.plot(counts, series, "o-", color=color, label=label, ms=3)
    ax.plot(counts, true_scores[key], "o-", color="black", label="Truth", ms=3)
    ax.set(title=title, xlabel="max_samples", xscale="log", xticks=counts, xticklabels=counts)
    ax.minorticks_off()
    ax.legend()
save(fig, "calibration")
```

</details>

![calibration](calibration.png)

`suggest` turns the scores into a choice. It varies one search over a grid of `max_samples`, `factors` of its radius
and `min_holes`, and returns the cheapest cell whose mean slope of regression reaches `target_slope` (0.9 by
default), with the table of every cell: the fewest samples first, then the smallest radius, then the fewest holes. A
cell that leaves blocks unestimated does not count, since its scores cover only the blocks it reaches. The metal survey has
no drill holes, so the grid leaves `min_holes` out.

<details><summary>Python</summary>

```python
grid = {"max_samples": [8, 12, 16, 24, 32], "factors": [0.25, 0.5, 1.0]}
for target in (0.9, 0.95):
    best, table = bt.calibrate_search(
        kriging, [search], blocks, cross_validation=False, suggest=grid, target_slope=target
    )
    estimate = kriging.with_search(best).predict(blocks)
    print(
        f"target {target}: max_samples={best.max_samples}, radius {best.radius:.0f} m;"
        f" true slope {bt.compare(estimate, true_blocks)['slope']:.2f}"
    )
print(f"{'samples':>7} {'factor':>6} {'estimated':>9} {'slope':>6}")
for i in range(table.num_rows):
    print(
        f"{table['max_samples'][i]:7.0f} {table['factor'][i]:6.2f} {table['estimated'][i]:9.0%}"
        f" {table['slope_mean'][i]:6.2f}"
    )
```

</details>

```text
target 0.9: max_samples=8, radius 80 m; true slope 0.99
target 0.95: max_samples=12, radius 80 m; true slope 1.01
samples factor estimated  slope
      8   0.25       37%   0.90
      8   0.50       98%   0.94
      8   1.00      100%   0.94
     12   0.25       37%   0.91
     12   0.50       98%   0.96
     12   1.00      100%   0.97
     16   0.25       37%   0.91
     16   0.50       98%   0.97
     16   1.00      100%   0.98
     24   0.25       37%   0.91
     24   0.50       98%   0.97
     24   1.00      100%   0.98
     32   0.25       37%   0.91
     32   0.50       98%   0.97
     32   1.00      100%   0.98
```

A quarter of the radius reaches a third of the blocks and half reaches 98 %, so their slopes do not count. At the
full radius 8 samples reach a mean slope of 0.9 and 12 reach 0.95. The true slopes sit near 1, as in the first table,
where the predicted slope runs low.

`calibrate_search` picks one search for every block. A search with `target_slope` (or `target_efficiency`) calibrates
block by block instead: each block takes the fewest samples, from `min_samples` up, whose slope of regression reaches
the target, and `max_samples` where none does. The diagnostics' `target_met` flags which. Well-informed blocks keep
few samples and stay sharp, and sparse ones gather more.

<details><summary>Python</summary>

```python
print(f"{'target':>7} {'samples':>8} {'met':>6} {'true slope':>11} {'variance ratio':>15}")
local = {}
for target in (0.85, 0.9, 0.95):
    calibrated = bt.Search(
        radius=80,
        max_samples=48,
        min_samples=4,
        rotation=model.rotation,
        ratios=(0.5, 1.0),
        target_slope=target,
    )
    d = kriging.with_search(calibrated).predict(blocks, diagnostics=True)
    local[target] = d["n_samples"]
    estimate = d["value"]
    print(
        f"{target:7.2f} {d['n_samples'].mean():8.1f} {np.mean(d['target_met'] == 1):6.0%}"
        f" {bt.compare(estimate, true_blocks)['slope']:11.2f} {estimate.var() / true_blocks.var():15.2f}"
    )
```

</details>

```text
 target  samples    met  true slope  variance ratio
   0.85      5.0    99%        0.95            0.91
   0.90      7.6    94%        0.98            0.87
   0.95     11.6    85%        1.01            0.82
```

A higher target takes more samples, raises the true slope and smooths more, as a larger fixed search does. At about
the same mean count as a fixed search, the calibrated one smooths a little less for a slightly lower slope. It sends
the samples where the drilling is sparse: the dense clusters keep the minimum, the edges and gaps take the most, and a
few edge blocks fall short even at `max_samples`.

<details><summary>Python</summary>

```python
fig, axes = plt.subplots(1, 3, figsize=(11, 4), layout="constrained")
for ax, (target, n) in zip(axes, local.items(), strict=True):
    image = ax.imshow(
        blocks.grid(n)[0], origin="lower", extent=(0, 260, 0, 300), vmin=4, vmax=48, cmap="viridis"
    )
    ax.plot(xy[:, 0], xy[:, 1], ".", color="white", ms=1)
    ax.set(title=f"target_slope={target}", aspect="equal")
fig.colorbar(image, ax=axes, shrink=0.8, label="Samples per block")
save(fig, "local")
```

</details>

![local](local.png)

Full script: [`example_09_07.py`](example_09_07.py)
