# Recoverable resources

Fit a Hermite anamorphosis and discrete Gaussian change-of-support coefficient for 10 m selective mining units
(SMUs), compute recoverable grade-tonnage curves inside 50 m panels with `UniformConditioning`, and localize grades
onto individual SMUs.

<details><summary>Python</summary>

```python
import boitata as bt
import matplotlib.pyplot as plt
import numpy as np
from common import GRAY, HIGHLIGHT, INK, save

samples = bt.datasets.clustered_metal_survey()
truth = bt.datasets.clustered_metal_survey_exhaustive()["V"].reshape(300, 260)
xy, v = samples.coords, samples["V"]
weights = bt.cell_declustering(samples, "V", sizes=np.arange(2.5, 102.5, 2.5)).weights
size = 10
true_smu = truth[:, :250].reshape(30, size, 25, size).mean(axis=(1, 3))
```

</details>

## Discrete Gaussian change of support

Fit `HermiteAnamorphosis` to declustered point samples and solve for the SMU change-of-support coefficient `r`
from the Gaussian score variogram and the 10 m block geometry.

<details><summary>Python</summary>

```python
anam = bt.HermiteAnamorphosis(degree=40).fit(v, weights=weights)
azimuths = (170.0, 260.0)
directions = [(a, 0.0) for a in azimuths]
score_curves = [bt.experimental_variogram(xy, anam.transform(v), 10.0, 120.0, azimuth=a) for a in azimuths]
gaussian = bt.Variogram.fit_directional(score_curves, directions, rotation=[170, 0, 0])
r_smu, _ = bt.change_of_support(anam, gaussian, size=(size, size), discretization=(5, 5, 1))

grade_curves = [bt.experimental_variogram(xy, v, 10.0, 120.0, azimuth=a) for a in azimuths]
raw = bt.Variogram.fit_directional(
    grade_curves, directions, ["spherical", "spherical"], rotation=[170, 0, 0]
).standardized(sill=anam.variance_)
print(f"SMU change-of-support coefficient r = {r_smu:.3f}")
assert 0.5 < r_smu < 1.0
```

</details>

```text
SMU change-of-support coefficient r = 0.867
```

## Uniform conditioning and localization

Estimate 50 m panels with `BlockKriging(..., diagnostics=True)`. `UniformConditioning` converts each panel estimate
and estimate variance into recoverable SMU tonnes and grade above cutoff, and `localize` ranks the 25 SMUs inside
each panel by direct kriging.

<details><summary>Python</summary>

```python
search = bt.Search(radius=100, max_samples=24, min_samples=4)
panels = bt.BlockModel(origin=(0.5, 0.5), size=(50, 50), count=(5, 6))
panel_diag = (
    bt.BlockKriging(raw, search, size=(50, 50), discretization=(5, 5, 1))
    .fit(xy, v)
    .predict(panels, diagnostics=True)
)
panels = panels.with_columns({"V": panel_diag["value"], "estimate_variance": panel_diag["estimate_variance"]})

uc = bt.UniformConditioning(anam, r_smu=r_smu)
cutoffs = np.linspace(0, 1000, 41)
curves = uc.grade_tonnage(panels, "V", cutoffs, estimate_variance="estimate_variance")
uc_ton = curves["tonnage"] / panels.volumes.sum()
uc_grade = curves["mean_grade"]

smus = panels.discretize(5)
direct = bt.BlockKriging(raw, search, size=(size, size), discretization=(5, 5, 1)).fit(xy, v).predict(smus)
smus = smus.with_column("kriged", direct)
localized = uc.localize(smus, "kriged", panels, "V", estimate_variance="estimate_variance")["localized"]


def empirical(values):
    ton = np.array([(values >= c).mean() for c in cutoffs])
    grd = np.array([values[values >= c].mean() if (values >= c).any() else np.nan for c in cutoffs])
    return ton, grd


true_curve, direct_curve = empirical(true_smu.ravel()), empirical(direct)
for c in (300, 500, 800):
    k = np.searchsorted(cutoffs, c)
    print(
        f"cutoff {c} ppm: UC {uc_ton[k]:.1%}, direct kriging {direct_curve[0][k]:.1%}, true {true_curve[0][k]:.1%}"
    )

assert localized.var() > direct.var()
assert abs(localized.mean() - panels["V"].mean()) < 1.0

fig, (a, b) = plt.subplots(1, 2, figsize=(10.0, 3.8), layout="constrained")
for (ton, grd), color, style, label in (
    (true_curve, INK, {"lw": 3.0, "alpha": 0.35}, "True 10 m SMUs"),
    ((uc_ton, uc_grade), HIGHLIGHT, {"lw": 1.6}, "Uniform conditioning"),
    (direct_curve, GRAY, {"lw": 1.2, "ls": ":"}, "Direct block kriging"),
):
    a.plot(cutoffs, ton, color=color, label=label, **style)
    b.plot(cutoffs, grd, color=color, label=label, **style)
a.set(title="Recoverable tonnage proportion", xlabel="Cutoff V (ppm)", ylabel="Proportion of SMUs")
a.legend(fontsize=8)
b.set(title="Mean grade above cutoff", xlabel="Cutoff V (ppm)", ylabel="Mean V (ppm)")
save(fig, "recoverable")

fig, axes = plt.subplots(1, 3, figsize=(10.2, 4.3), layout="constrained", sharey=True)
extent = (0.5, 250.5, 0.5, 300.5)
for ax, vals, title in (
    (axes[0], direct, "Direct kriging (10 m)"),
    (axes[1], localized, "Localized UC (10 m)"),
    (axes[2], true_smu, "True 10 m SMUs"),
):
    im = ax.imshow(np.reshape(vals, (30, 25)), origin="lower", extent=extent, vmin=0, vmax=1000)
    ax.vlines(np.arange(50.5, 250, 50), 0.5, 300.5, color="white", lw=0.6, alpha=0.7)
    ax.hlines(np.arange(50.5, 300, 50), 0.5, 250.5, color="white", lw=0.6, alpha=0.7)
    ax.set(title=title, xlabel="Easting (m)", aspect="equal")
axes[0].set_ylabel("Northing (m)")
fig.colorbar(im, ax=axes, shrink=0.75, label="V (ppm)")
save(fig, "localized")
```

</details>

```text
cutoff 300 ppm: UC 42.5%, direct kriging 42.1%, true 38.9%
cutoff 500 ppm: UC 19.1%, direct kriging 14.0%, true 16.9%
cutoff 800 ppm: UC 3.2%, direct kriging 1.6%, true 2.7%
```

![recoverable](recoverable.png)

![localized](localized.png)

Full script: [`example_11.py`](example_11.py)
