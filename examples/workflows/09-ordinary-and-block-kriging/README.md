# Ordinary and block kriging

Compare point ordinary kriging against block kriging across block sizes, check exact data honoring and variance
reduction, and calibrate a multi-pass search plan with `diagnostics=True`.

<details><summary>Python</summary>

```python
import boitata as bt
import matplotlib.pyplot as plt
import numpy as np
from common import ACCENT, GRAY, HIGHLIGHT, save

samples = bt.datasets.clustered_metal_survey()
truth = bt.datasets.clustered_metal_survey_exhaustive()["V"].reshape(300, 260)

azimuths = np.arange(0, 180, 22.5)
directional = [bt.experimental_variogram(samples, "V", 10.0, 120.0, azimuth=a) for a in azimuths]
model = bt.Variogram.fit_directional(
    directional, [(a, 0) for a in azimuths], ["spherical", "spherical"], weighting="count/gamma"
)
search = bt.Search(radius=80, max_samples=24, min_samples=4, rotation=model.rotation, ratios=(0.5, 1.0))
```

</details>

## Point kriging versus block kriging

Point kriging honors conditioning data exactly and reports point-support error variance. `BlockKriging` integrates
covariance over discretization points inside each 10 m block, removing within-block variance.

<details><summary>Python</summary>

```python
point = bt.OrdinaryKriging(model, search).fit(samples, "V")
assert np.allclose(point.predict(samples), samples["V"], atol=1e-6)

blocks = bt.BlockModel(origin=(0, 0), size=(10, 10), count=(26, 30))
block = bt.BlockKriging(model, search, size=(10, 10), discretization=(5, 5, 1)).fit(samples, "V")
block_est, block_var = block.predict(blocks, return_variance=True)
point_est, point_var = point.predict(blocks, return_variance=True)
true_blocks = truth.reshape(30, 10, 26, 10).mean(axis=(1, 3)).ravel()

for label, est, var in (("Block kriging", block_est, block_var), ("Point kriging", point_est, point_var)):
    rmse = bt.compare(est, true_blocks)["rmse"]
    print(f"{label:<14}: RMSE {rmse:.1f} ppm, mean kriging variance {np.nanmean(var):.0f}")
assert np.nanmean(block_var) < np.nanmean(point_var)
```

</details>

```text
Block kriging : RMSE 91.1 ppm, mean kriging variance 13876
Point kriging : RMSE 94.2 ppm, mean kriging variance 41038
```

## Support variance and multi-pass search diagnostics

Larger blocks reduce both true block variance and kriging smoothing. Passing a list of `Search` passes fills core
blocks tightly on pass 1 and reaches sparser margins on pass 2.

<details><summary>Python</summary>

```python
sizes = (5, 10, 20)
rows = []
for size in sizes:
    grid = bt.BlockModel(origin=(0, 0), size=(size, size), count=(260 // size, 300 // size))
    diag = bt.BlockKriging(model, search, size=(size, size)).fit(samples, "V").predict(grid, diagnostics=True)
    true = truth.reshape(300 // size, size, 260 // size, size).mean(axis=(1, 3)).ravel()
    rows.append(
        (
            np.nanvar(diag["value"]),
            np.nanmean(diag["estimate_variance"]),
            true.var(),
            np.nanmean(diag["support_variance"]),
        )
    )
rows = np.array(rows)
assert rows[2, 2] < rows[0, 2]

passes = [
    bt.Search(radius=45, max_samples=16, min_samples=6, rotation=model.rotation, ratios=(0.5, 1.0)),
    bt.Search(radius=90, max_samples=24, min_samples=4, rotation=model.rotation, ratios=(0.5, 1.0)),
]
mp = bt.BlockKriging(model, passes, size=(10, 10), discretization=(5, 5, 1)).fit(samples, "V")
diag = mp.predict(blocks, diagnostics=True)
for p in (1, 2):
    print(
        f"pass {p}: {np.mean(diag['pass'] == p):.1%} of blocks, median slope {np.nanmedian(diag['slope'][diag['pass'] == p]):.2f}"
    )

fig, (a, b) = plt.subplots(1, 2, figsize=(10.2, 4.0), layout="constrained")
a.scatter(true_blocks, point_est, s=8, color=GRAY, alpha=0.55, linewidths=0, label="Point kriging")
a.scatter(true_blocks, block_est, s=8, color=ACCENT, alpha=0.8, linewidths=0, label="Block kriging")
a.plot([0, 1200], [0, 1200], color=HIGHLIGHT, lw=1, ls="--")
a.set(
    xlim=(0, 1200),
    ylim=(0, 1200),
    xlabel="True 10 m block mean (ppm)",
    ylabel="Estimate (ppm)",
    title="Estimates vs true blocks",
)
a.set_aspect("equal")
a.legend(loc="upper left")

b.plot(sizes, rows[:, 2], "o-", color=HIGHLIGHT, label="True blocks")
b.plot(sizes, rows[:, 3], "o--", color=HIGHLIGHT, alpha=0.5, label="Model support variance")
b.plot(sizes, rows[:, 0], "o-", color=ACCENT, label="Block kriging")
b.plot(sizes, rows[:, 1], "o--", color=ACCENT, alpha=0.5, label="Model estimate variance")
b.set(xlabel="Block size (m)", ylabel="Variance (ppm²)", ylim=(0, None), title="Variance vs block size")
b.set_xticks(sizes)
b.legend(fontsize=8)
save(fig, "block-kriging")
```

</details>

```text
pass 1: 95.0% of blocks, median slope 0.99
pass 2: 5.0% of blocks, median slope 0.91
```

![block-kriging](block-kriging.png)

Full script: [`example_09.py`](example_09.py)
