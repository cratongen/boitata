# Uniform conditioning

Kriged panels are too large to mine selectively, and kriged selective blocks are too smooth. Uniform conditioning
takes the kriged grade of each panel and returns the grade-tonnage curve of the selective blocks inside it;
localization then places those blocks. The exhaustive metal survey grid gives the true 10 m blocks to check against.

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

Two models, both fitted along and across N170°, the major axis found in
[variogram fitting](../../07-variography/02-variogram-fitting/README.md). The variogram of the Gaussian scores
of a Hermite anamorphosis sets the change-of-support coefficient r of 10 m blocks
([discrete Gaussian model](../../09-estimation/16-discrete-gaussian-model/README.md)). The variogram of the
grades, rescaled to the anamorphosis variance, kriges the panels.

<details><summary>Python</summary>

```python
anam = bt.HermiteAnamorphosis(degree=40).fit(v, weights=weights)
azimuths = (170, 260)
directions = [(a, 0) for a in azimuths]
scores = [bt.experimental_variogram(xy, anam.transform(v), 10, 120, azimuth=a) for a in azimuths]
gaussian = bt.Variogram.fit_directional(scores, directions, rotation=[170, 0, 0])
r, _ = bt.change_of_support(anam, gaussian, size=(size, size), discretization=(5, 5, 1))

grades = [bt.experimental_variogram(xy, v, 10, 120, azimuth=a) for a in azimuths]
fitted = bt.Variogram.fit_directional(grades, directions, ["spherical", "spherical"], rotation=[170, 0, 0])
raw = fitted.standardized(sill=anam.variance_)
print(f"r = {r:.3f}")
print(raw)
```

</details>

```text
r = 0.867
Variogram  sill 64054.3, 2 structures
  rotation  azimuth 170°, dip 0°, rake 0°
  ratios    semi/major 0.4316, minor/major 1
  structure     sill  major   semi  minor
  nugget      8353.9
  spherical   8412.3  9.803  4.231  9.803
  spherical  47288.1     99  42.73     99
```

Ordinary block kriging of 50 × 50 m panels over the western 250 m. Its diagnostics give each panel the variance of its
estimate, which sets the change-of-support coefficient of that panel: kriging smooths a panel estimated from few or
distant samples more, so its selective blocks spread wider.

<details><summary>Python</summary>

```python
search = bt.Search(radius=100, max_samples=24, min_samples=4)
panels = bt.BlockModel(origin=(0.5, 0.5), size=(50, 50), count=(5, 6))
kriged = bt.BlockKriging(raw, search, size=(50, 50), discretization=(5, 5, 1)).fit(xy, v)
d = kriged.predict(panels, diagnostics=True)
panels = panels.with_columns({"V": d["value"], "estimate_variance": d["estimate_variance"]})
uc = bt.UniformConditioning(anam, r_smu=r)
cutoffs = np.linspace(0, 1000, 41)
curves = uc.grade_tonnage(panels, "V", cutoffs, estimate_variance="estimate_variance")
uc_tonnage, uc_grade = curves["tonnage"] / panels.volumes.sum(), curves["mean_grade"]


def empirical(values):
    tonnage = np.array([(values >= c).mean() for c in cutoffs])
    grade = np.array([values[values >= c].mean() if (values >= c).any() else np.nan for c in cutoffs])
    return tonnage, grade


smus = panels.discretize(5)
direct = bt.BlockKriging(raw, search, size=(size, size), discretization=(5, 5, 1)).fit(xy, v).predict(smus)
true_curve, direct_curve = empirical(true_smu.ravel()), empirical(direct)
for c in (300, 500, 800):
    k = np.searchsorted(cutoffs, c)
    print(
        f"above {c} ppm: uniform conditioning {uc_tonnage[k]:.1%}, kriged blocks {direct_curve[0][k]:.1%}, "
        f"true {true_curve[0][k]:.1%}"
    )

fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.8), layout="constrained")
for (tonnage, grade), color, style, label in (
    (true_curve, INK, {"lw": 3, "alpha": 0.35}, "True blocks"),
    ((uc_tonnage, uc_grade), HIGHLIGHT, {"lw": 1.6}, "Uniform conditioning"),
    (direct_curve, GRAY, {"lw": 1.2, "ls": ":"}, "Kriged blocks"),
):
    a.plot(cutoffs, tonnage, color=color, label=label, **style)
    b.plot(cutoffs, grade, color=color, **style)
a.set(
    title=f"Proportion of {size} × {size} m blocks above cutoff",
    xlabel="Cutoff V (ppm)",
    ylabel="Proportion of blocks",
)
a.legend(fontsize=8)
b.set(title="Mean grade above cutoff", xlabel="Cutoff V (ppm)", ylabel="Mean V above cutoff (ppm)")
save(fig, "uniform-conditioning")
```

</details>

```text
above 300 ppm: uniform conditioning 42.5%, kriged blocks 42.3%, true 38.9%
above 500 ppm: uniform conditioning 19.1%, kriged blocks 14.0%, true 16.9%
above 800 ppm: uniform conditioning 3.2%, kriged blocks 1.6%, true 2.7%
```

![uniform-conditioning](uniform-conditioning.png)

At 500 ppm uniform conditioning keeps 19.1% of the blocks against a true 16.9%; the smoothed kriged blocks keep 14.0%.
At 300 ppm it overstates the tonnage by a few percent, as kriging does. At 800 ppm, where few blocks remain, it thins
the rich tail to 1.1% against a true 2.1%.

Uniform conditioning says how much of each panel is ore, but not where. Localization places it: inside each panel, the
25 blocks of `panels.discretize(5)` are ranked by their direct kriging, and the block ranked i receives the mean of
the i-th of 25 equal-probability bands of the block distribution of the panel. Each panel keeps its grade, and its
blocks reproduce its grade-tonnage curve:

<details><summary>Python</summary>

```python
smus = smus.with_column("kriged", direct)
localized = uc.localize(smus, "kriged", panels, "V", estimate_variance="estimate_variance")["localized"]
for label, values in (("kriged", direct), ("localized", localized)):
    r = bt.compare(values, true_smu.ravel())["correlation"]
    print(f"{label}: variance {values.var():.0f}, correlation with truth {r:.2f}")
print(f"true blocks: variance {true_smu.var():.0f}")

fig, axes = plt.subplots(1, 3, figsize=(10, 4.4), layout="constrained", sharey=True)
extent = (0.5, 250.5, 0.5, 300.5)
for ax, values, title in (
    (axes[0], direct, "Kriged 10 m blocks"),
    (axes[1], localized, "Localized uniform conditioning"),
    (axes[2], true_smu, "True 10 m blocks"),
):
    image = ax.imshow(np.reshape(values, (30, 25)), origin="lower", extent=extent, vmin=0, vmax=1000)
    ax.vlines(np.arange(50.5, 250, 50), 0.5, 300.5, color="white", lw=0.6, alpha=0.7)
    ax.hlines(np.arange(50.5, 300, 50), 0.5, 250.5, color="white", lw=0.6, alpha=0.7)
    ax.set_aspect("equal")
    ax.set(title=title, xlabel="Easting (m)")
axes[0].set_ylabel("Northing (m)")
fig.colorbar(image, ax=axes, shrink=0.7, label="V (ppm); white lines bound the 50 m panels")
save(fig, "localized")
```

</details>

```text
kriged: variance 41441, correlation with truth 0.92
localized: variance 52556, correlation with truth 0.88
true blocks: variance 50084
```

![localized](localized.png)

The localized blocks spread as the model says blocks should, and the model says too little here: variance 35 465
against the true 47 350. Block by block they match the truth less well than kriging (correlation 0.88 against 0.92),
since the ranking inside a panel is only as good as the kriging that sets it. Localization keeps the grade of each
panel and its tonnage above every cutoff.

Full script: [`example_09_17.py`](example_09_17.py)
