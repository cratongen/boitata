# Gaussian simulation

Run sequential Gaussian simulation (`SGS`) and turning bands (`TurningBands`) on a 5 m grid, upscale realizations to
10 m block support with `blocks=`, and verify histogram and variogram reproduction with `check_realizations`.

<details><summary>Python</summary>

```python
import boitata as bt
import matplotlib.pyplot as plt
import numpy as np
from common import HIGHLIGHT, map_axes, save
from matplotlib.colors import PowerNorm

samples = bt.datasets.clustered_metal_survey()
truth = bt.datasets.clustered_metal_survey_exhaustive()["V"].reshape(300, 260)
xy, v = samples.coords, samples["V"]
azimuth = 170.0

weights = bt.cell_declustering(xy, v, sizes=np.arange(2.5, 102.5, 2.5)).weights
scores = bt.NormalScore(tails=(0.0, v.max())).fit_transform(v, weights=weights)
major = bt.experimental_variogram(xy, scores, 10.0, 120.0, azimuth=azimuth).fit("spherical")
minor = bt.experimental_variogram(xy, scores, 10.0, 120.0, azimuth=azimuth + 90.0).fit("spherical")
ratio = min(minor.structures[0].range / major.structures[0].range, 1.0)
gaussian = major.standardized().with_anisotropy((azimuth, 0.0, 0.0), (ratio, 1.0))
```

</details>

## SGS and turning bands

Both simulators take the same standardized Gaussian variogram, search, and seed. Keeping only 15 realizations while
summarizing 40 keeps memory low.

<details><summary>Python</summary>

```python
grid = bt.BlockModel(origin=(0.5, 0.5), size=(5, 5), count=(52, 60))
search = bt.Search(radius=100, max_samples=24)

sgs = bt.SGS(gaussian, search).fit(samples, "V", weights=weights)
sgs_sum = sgs.simulate(grid, n=40, seed=42, cutoffs=[500.0], keep=range(15))
sgs_repeat = sgs.simulate(grid, n=40, seed=42, cutoffs=[500.0], keep=range(15))
assert np.array_equal(sgs_sum.realizations, sgs_repeat.realizations)

tb = bt.TurningBands(gaussian, search=search).fit(samples, "V", weights=weights)
tb_sum = tb.simulate(grid, n=40, seed=42, cutoffs=[500.0], keep=range(15))

nodes = grid.coords.astype(int)
true_nodes = truth[nodes[:, 1] - 1, nodes[:, 0] - 1]
for name, summary in (("SGS", sgs_sum), ("TurningBands", tb_sum)):
    p10, p90 = np.quantile(summary.realization_above[:, 0], [0.1, 0.9])
    print(f"{name:<13}: mean {summary.mean.mean():.0f} ppm, area > 500 ppm P10 {p10:.1%} to P90 {p90:.1%}")
print(f"exhaustive   : mean {true_nodes.mean():.0f} ppm, area > 500 ppm {np.mean(true_nodes > 500):.1%}")
```

</details>

```text
SGS          : mean 274 ppm, area > 500 ppm P10 17.3% to P90 19.1%
TurningBands : mean 274 ppm, area > 500 ppm P10 17.2% to P90 19.3%
exhaustive   : mean 280 ppm, area > 500 ppm 18.7%
```

## Block-support simulation and realization checks

Passing `blocks=` averages every realization over coarser 10 m mining blocks inside Rust without retaining point
realizations in RAM. `check_realizations` verifies histogram and variogram reproduction against the declustered
samples.

<details><summary>Python</summary>

```python
coarse = bt.BlockModel(origin=(0.5, 0.5), size=(10, 10), count=(26, 30))
block_sum = sgs.simulate(grid, n=40, seed=42, cutoffs=[500.0], blocks=coarse)
print(
    f"10 m block support: mean {block_sum.mean.mean():.0f} ppm, "
    f"mean P(V > 500) {block_sum.probability_above[:, 0].mean():.1%}"
)
assert block_sum.std.mean() < sgs_sum.std.mean()

check = bt.check_realizations(
    grid, sgs_sum, samples, "V", weights=weights, variogram=gaussian, lag=10.0, max_lag=120.0
)
fig, (a, b) = plt.subplots(1, 2, figsize=(10.2, 3.8), layout="constrained")
bt.plot.histogram_reproduction(check, ax=a)
a.set(xlim=(0, 1600), xlabel="V (ppm)", title="SGS histogram reproduction")
bt.plot.variogram_reproduction(check, ax=b)
b.set(xlabel="Lag distance (m)", title="SGS variogram reproduction")
save(fig, "reproduction")

extent = (0.5, 260.5, 0.5, 300.5)
norm = PowerNorm(0.5, vmin=0, vmax=1500)
fig, axes = plt.subplots(1, 3, figsize=(11.4, 4.2), layout="constrained")
for ax, values, title in (
    (axes[0], sgs_sum.realizations[0], "SGS realization 1"),
    (axes[1], tb_sum.realizations[0], "Turning bands realization 1"),
    (axes[2], sgs_sum.probability_above[:, 0], "P(V > 500 ppm)"),
):
    if title.startswith("P("):
        im = ax.imshow(grid.grid(values)[0], origin="lower", extent=extent, vmin=0, vmax=1)
        ax.contour(
            grid.grid((true_nodes > 500).astype(float))[0],
            levels=[0.5],
            origin="lower",
            extent=extent,
            colors=HIGHLIGHT,
            linewidths=0.8,
        )
        fig.colorbar(im, ax=ax, shrink=0.8, label="Probability")
    else:
        im = ax.imshow(grid.grid(values)[0], origin="lower", extent=extent, norm=norm)
        fig.colorbar(im, ax=ax, shrink=0.8, label="V (ppm)")
    map_axes(ax, title)
save(fig, "simulation-maps")
```

</details>

```text
10 m block support: mean 274 ppm, mean P(V > 500) 16.8%
```

![reproduction](reproduction.png)

![simulation-maps](simulation-maps.png)

Full script: [`example_12.py`](example_12.py)
