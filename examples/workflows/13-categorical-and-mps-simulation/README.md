# Categorical and MPS simulation

Simulate geological rock types with two-point sequential indicator simulation (`SIS`) and simulate curvilinear
fluvial channels with multiple-point statistics (`SNESIM`) conditioned to well data and target proportions.

<details><summary>Python</summary>

```python
import boitata as bt
import matplotlib.pyplot as plt
import numpy as np
from common import HIGHLIGHT, INK, save
from matplotlib.colors import ListedColormap
```

</details>

## Sequential indicator simulation (SIS)

Fit one indicator variogram per rock type on the topsoil survey, simulate 20 realizations on the prediction grid,
and check category proportions and entropy.

<details><summary>Python</summary>

```python
data = bt.datasets.topsoil_metals()
train, grid = data["prediction"], data["grid"]
names = ["Argovian", "Kimmeridgian", "Sequanian", "Portlandian", "Quaternary"]
rock_types = bt.Categories(names, colors=["#0072b2", "#6f9fc9", "#c9d9ea", "#d55e00", "#8c8c8c"])
rock = rock_types.encode(train["Rock"]).astype(int)
true_rock = rock_types.encode(grid["Rock"]).astype(int)

variograms = []
for k in range(len(names)):
    ind = (rock == k).astype(float)
    if ind.sum() >= 5:
        variograms.append(bt.experimental_variogram(train.coords, ind, 0.1, 1.5).fit("spherical"))
    else:
        variograms.append(bt.Variogram([("spherical", ind.var(), 0.5)]))

sis = bt.SIS(variograms, bt.Search(radius=1.5, max_samples=16)).fit(train, rock)
sis_sum = sis.simulate(grid, n=20, seed=3, keep=[0, 1])
acc = np.mean(sis_sum.most_likely == true_rock)
print(f"SIS most-likely accuracy {acc:.1%}, mean entropy {sis_sum.entropy.mean():.2f}")
assert acc > 0.50

cmap, norm = bt.plot.category_colors(rock_types)
xy = grid.coords[:, :2].T
fig, axes = plt.subplots(1, 3, figsize=(11.4, 4.2), layout="constrained")
for ax, vals, title in (
    (axes[0], true_rock, "True rock types"),
    (axes[1], sis_sum.realizations[0], "SIS realization 1"),
    (axes[2], sis_sum.entropy, "Entropy (20 realizations)"),
):
    if title.startswith("Entropy"):
        im = ax.scatter(*xy, c=vals, s=7, marker="s", linewidths=0, vmin=0, vmax=1, cmap="Greys")
        fig.colorbar(im, ax=ax, shrink=0.8, label="Entropy")
    else:
        ax.scatter(*xy, c=vals, cmap=cmap, norm=norm, s=7, marker="s", linewidths=0)
    ax.set(title=title, xlabel="X (km)", ylabel="Y (km)", aspect="equal")
bt.plot.category_legend(rock_types, fig, loc="outside lower center", ncol=5)
save(fig, "sis")
```

</details>

```text
SIS most-likely accuracy 57.3%, mean entropy 0.55
```

![sis](sis.png)

## Multiple-point simulation with SNESIM

`SNESIM` extracts multi-point facies templates across a multigrid from a training image. Conditioning wells lock
their cells, and the servosystem steers global sand proportions toward the training image target.

<details><summary>Python</summary>

```python
ti = bt.datasets.channel_training_image()
nx, ny = ti.count[:2]
image = ti.grid("facies")[0]
sim_grid = bt.BlockModel((0, 0), (1, 1), (nx, ny))

rows = np.random.default_rng(0).choice(nx * ny, size=100, replace=False)
wells = sim_grid.coords[rows]
facies = ti["facies"][rows].astype(int)
sand_target = float(image.mean())

snesim = bt.SNESIM(ti, "facies", target_proportions=[1.0 - sand_target, sand_target], servo=0.8).fit(
    wells, facies
)
mps_sum = snesim.simulate(sim_grid, n=25, seed=7, keep=[0, 1])
assert (mps_sum.realizations[:, rows] == facies).all()

mean_sand = mps_sum.proportions[:, 1].mean()
print(f"SNESIM sand proportion: target {sand_target:.1%}, simulated mean {mean_sand:.1%}")
assert abs(mean_sand - sand_target) < 0.03

codes = ListedColormap(["white", "black"])
fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.8), layout="constrained")
for ax, img, title in (
    (axes[0], image, "Training image and wells"),
    (axes[1], sim_grid.grid(mps_sum.realizations[0])[0], "SNESIM realization 1"),
    (axes[2], sim_grid.grid(mps_sum.probabilities[:, 1])[0], "P(sand), 25 realizations"),
):
    if title.startswith("P("):
        im = ax.imshow(img, origin="lower", cmap="gray_r", vmin=0, vmax=1)
        fig.colorbar(im, ax=ax, shrink=0.8, label="Probability")
    else:
        ax.imshow(img, origin="lower", cmap=codes, vmin=0, vmax=1, interpolation="nearest")
        ax.scatter(
            *wells[:, :2].T,
            s=10,
            c=np.where(facies == 1, "black", "white"),
            edgecolors=HIGHLIGHT,
            linewidths=0.8,
        )
    ax.set(title=title, xticks=[], yticks=[])
    for spine in ax.spines.values():
        spine.set(visible=True, color=INK, lw=0.6)
save(fig, "snesim")
```

</details>

```text
SNESIM sand proportion: target 29.4%, simulated mean 28.9%
```

![snesim](snesim.png)

Full script: [`example_13.py`](example_13.py)
