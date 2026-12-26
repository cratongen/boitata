# Coregionalization and local anisotropy

Fit both a full linear model of coregionalization (LMC) and an intrinsic coregionalization model to correlated soil
metals, then build a `LocalAnisotropy` field that bends variograms and kriging ellipses along curved mineral bodies.

<details><summary>Python</summary>

```python
import boitata as bt
import matplotlib.pyplot as plt
import numpy as np
from common import ACCENT, GRAY, HIGHLIGHT, INK, map_axes, save
```

</details>

## Full and intrinsic coregionalization

`experimental_variograms` computes all direct and cross variograms for a list of variables. `Coregionalization.fit`
enforces positive semi-definite sill matrices for every nested structure.

<details><summary>Python</summary>

```python
soil = bt.datasets.topsoil_metals()["prediction"]
lag, max_lag = 0.1, 1.5
exp_set = bt.experimental_variograms(soil, ["Cd", "Zn"], lag, max_lag)
lmc = bt.Coregionalization.fit(exp_set, ["spherical", "spherical"])
icm = bt.Coregionalization.fit(exp_set, ["spherical", "spherical"], intrinsic=True)

for name, mat in [("nugget", lmc.nugget), *((f"{m} {r:.2f} km", s) for m, r, s in lmc.structures)]:
    eig = np.linalg.eigvalsh(mat)[0]
    print(f"LMC {name:<18}: min eigenvalue {eig:.3g}")
    assert eig >= -1e-9

h = np.linspace(0, max_lag, 101)[1:]
origin = np.zeros((h.size, 3))
away = np.c_[h, np.zeros((h.size, 2))]
fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.2), layout="constrained")
for ax, (i, j, title) in zip(axes, ((0, 0, "Cd"), (1, 1, "Zn"), (0, 1, "Cd x Zn")), strict=True):
    bt.plot.variogram(exp_set[i, j], ax=ax, color=GRAY)
    for model, color, label in ((icm, ACCENT, "Intrinsic"), (lmc, INK, "Full LMC")):
        gamma = model.cross_covariance(i, j, origin, origin) - model.cross_covariance(i, j, origin, away)
        ax.plot(h, gamma, color=color, lw=1.2, label=label)
    ax.set(title=title, xlabel="Lag (km)", ylabel="γ(h)" if i == j else "γ12(h)")
axes[0].legend()
save(fig, "coregionalization")
```

</details>

```text
LMC nugget            : min eigenvalue 6.94e-18
LMC spherical 0.31 km : min eigenvalue 0.341
LMC spherical 0.99 km : min eigenvalue 0.0226
```

![coregionalization](coregionalization.png)

## Locally varying anisotropy

Derive local continuity orientations from the gradient of a smooth guide estimate, smooth the angle field, and
compare fixed-direction variograms with variograms measured in the local frames.

<details><summary>Python</summary>

```python
samples = bt.datasets.clustered_metal_survey()
truth = bt.datasets.clustered_metal_survey_exhaustive()["V"].reshape(300, 260)
xy, v = samples.coords, samples["V"]
grid = bt.BlockModel(origin=(0.5, 0.5), size=(5, 5), count=(52, 60))
nodes = grid.coords.astype(int)
true_at_nodes = truth[nodes[:, 1] - 1, nodes[:, 0] - 1]

azimuth = 170.0
along = bt.experimental_variogram(xy, v, 10.0, 120.0, azimuth=azimuth).fit(
    "spherical", weighting="count/gamma"
)
across = bt.experimental_variogram(xy, v, 10.0, 120.0, azimuth=azimuth + 90.0).fit(
    "spherical", weighting="count/gamma", nugget=along.nugget, sills=[along.structures[0].sill]
)
global_var = along.with_anisotropy(
    (azimuth, 0, 0), (across.structures[0].range / along.structures[0].range, 1.0)
)

iso = bt.Variogram([("spherical", global_var.sill - global_var.nugget, 30.0)], nugget=global_var.nugget)
guide = bt.OrdinaryKriging(iso, bt.Search(radius=60, max_samples=16)).fit(xy, v).predict(grid)
lva = bt.LocalAnisotropy.from_grid(
    grid.with_column("guide", guide), "guide", window=3, ratios=(0.35, 1.0)
).smooth(25.0)

ok = bt.OrdinaryKriging(global_var, bt.Search(radius=100, max_samples=24, min_samples=1)).fit(xy, v)
est_global = ok.predict(grid)
est_local = ok.predict(grid, anisotropy=lva)
r_global = bt.compare(est_global, true_at_nodes)["rmse"]
local_score = bt.compare(est_local, true_at_nodes)
print(
    f"RMSE against truth: global {r_global:.1f} ppm, local anisotropy {local_score['rmse']:.1f} ppm "
    f"(r = {local_score['correlation']:.2f})"
)
assert local_score["correlation"] > 0.80

fixed_major = bt.experimental_variogram(xy, v, 10.0, 120.0, azimuth=azimuth)
local_major = bt.experimental_variogram(xy, v, 10.0, 120.0, azimuth=0.0, anisotropy=lva)
local_minor = bt.experimental_variogram(xy, v, 10.0, 120.0, azimuth=90.0, anisotropy=lva)
assert local_major.gammas[:5].mean() < local_minor.gammas[:5].mean()

fig, (a, b) = plt.subplots(1, 2, figsize=(10.2, 4.0), layout="constrained")
a.plot(fixed_major.lags, fixed_major.gammas, "o-", color=GRAY, ms=3, label="Fixed N170°")
a.plot(local_major.lags, local_major.gammas, "o-", color=ACCENT, ms=3, label="Local major")
a.plot(local_minor.lags, local_minor.gammas, "o--", color=HIGHLIGHT, ms=3, label="Local semi-major")
a.set(title="Fixed vs local-frame variograms", xlabel="Lag (m)", ylabel="γ(h) (ppm²)")
a.legend(loc="lower right")
im = b.imshow(grid.grid(est_local)[0], origin="lower", extent=(0.5, 260.5, 0.5, 300.5), vmin=0, vmax=1500)
map_axes(b, "Ordinary kriging with local anisotropy")
fig.colorbar(im, ax=b, shrink=0.8, label="V (ppm)")
save(fig, "local-anisotropy")
```

</details>

```text
RMSE against truth: global 144.6 ppm, local anisotropy 145.0 ppm (r = 0.82)
```

![local-anisotropy](local-anisotropy.png)

Full script: [`example_07.py`](example_07.py)
