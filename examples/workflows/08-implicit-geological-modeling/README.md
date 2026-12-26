# Implicit geological modeling

Fit 3D scalar fields to drill-hole contacts and grade cutoffs with `ImplicitModel`, compare dual-kriging, RBF,
and Gaussian process engines against a reference solid, and extract a closed isosurface mesh.

<details><summary>Python</summary>

```python
import boitata as bt
import matplotlib.pyplot as plt
import numpy as np
from common import ACCENT, GRAY, HIGHLIGHT, INK, LIGHT, save
```

</details>

## Contact surfaces for a dipping sulfide lens

Extract contacts where drill holes enter or leave lens 1, code interior intervals as +1 and exterior intervals as
-1, and fit three implicit engines aligned with the lens strike (N22.5°E) and dip (55° ESE).

<details><summary>Python</summary>

```python
data = bt.datasets.stacked_sulphide_lenses()
lens = data["lens_1"]
holes = bt.Drillholes.from_tables(data, intervals="lithology")
logged = holes.samples()
xyz = logged.coords
lo, hi = np.array(lens.bounds[0]) - 30.0, np.array(lens.bounds[1]) + 30.0
order = np.lexsort((logged["FROM"], logged["HOLE_ID"]))
order = order[np.all((xyz[order] > lo) & (xyz[order] < hi), axis=1)]
xyz = xyz[order]
hole = logged["HOLE_ID"][order]
lith = logged["LITH"][order]
bottom = logged["TO"][order]

unit = np.isin(lith, ["MS", "SMS"]) & lens.contains(xyz)
change = (hole[1:] == hole[:-1]) & (unit[1:] != unit[:-1])
contacts = holes.at(list(hole[:-1][change]), bottom[:-1][change])
beside = np.r_[change, False] | np.r_[False, change]
sparse = np.random.default_rng(1).random(len(unit)) < 0.15
coded = unit | beside | sparse
points, code = xyz[coded], np.where(unit[coded], 1.0, -1.0)
print(f"{len(contacts)} contacts, {coded.sum()} coded points")

rotation, ratios = (22.5, 0.0, 55.0), (0.5, 0.1)
variogram = bt.Variogram([("spherical", 1.0, 200.0)], rotation=rotation, ratios=ratios)
models = {
    "Kriging": bt.ImplicitModel("kriging", variogram=variogram, degree=0),
    "RBF": bt.ImplicitModel("rbf", degree=0, rotation=rotation, ratios=ratios),
    "GP": bt.ImplicitModel("gp", degree=0, rotation=rotation),
}
cells = bt.BlockModel(origin=lo, size=(5, 5, 5), count=np.ceil((hi - lo) / 5).astype(int))
solid_mask = lens.contains(cells.coords)

for name, model in models.items():
    model.fit(points, code, boundaries=contacts)
    inside = model.predict(cells) > 0
    coverage = (inside & solid_mask).sum() / solid_mask.sum()
    spill = (inside & ~solid_mask).sum() / inside.sum()
    print(f"{name:<8}: volume {inside.sum() * 125 / 1e6:.2f} Mm3, covers {coverage:.0%}, spill {spill:.0%}")
assert (models["RBF"].predict(cells) > 0).sum() > 0
```

</details>

```text
224 contacts, 601 coded points
Kriging : volume 3.18 Mm3, covers 99%, spill 10%
RBF     : volume 3.20 Mm3, covers 100%, spill 11%
GP      : volume 19.21 Mm3, covers 97%, spill 85%
```

## Extract a closed wireframe mesh

`isosurface(..., closed=True)` triangulates the zero level across the block grid and caps boundary faces so the
resulting `Mesh` has a valid enclosed volume.

<details><summary>Python</summary>

```python
shell = models["RBF"].isosurface(cells, closed=True)
print(
    f"RBF isosurface: {len(shell.triangles):,} triangles, closed {shell.is_closed}, {shell.volume / 1e6:.2f} Mm3"
)
assert shell.is_closed
assert shell.volume > 0

center = lens.coords.mean(axis=0)
plane = (center, 112.5, 90.0)
u = np.array([np.sin(np.radians(112.5)), np.cos(np.radians(112.5)), 0.0])
normal = np.cross(u, [0, 0, 1])
along, elevation = np.meshgrid(np.arange(-160, 160.1, 2.5) + center @ u, np.arange(lo[2], hi[2], 2.5))
section = (center @ normal) * normal + along.reshape(-1, 1) * u + elevation.reshape(-1, 1) * [0, 0, 1]

fig, axes = plt.subplots(1, 3, figsize=(11.2, 5.0), sharey=True, layout="constrained")
for ax, (name, model) in zip(axes, models.items(), strict=True):
    field = model.predict(section).reshape(along.shape)
    ax.contourf(along, elevation, field, levels=[0, np.inf], colors=[LIGHT])
    ax.contour(along, elevation, field, levels=[0], colors=[ACCENT], linewidths=1.2)
    style = {"plane": plane, "thickness": 20, "ax": ax}
    bt.plot.slab(points[code < 0], s=4, color=GRAY, label="Host", meshes=lens, **style)
    bt.plot.slab(points[code > 0], s=6, color=HIGHLIGHT, label="Lens 1", **style)
    bt.plot.slab(contacts, s=14, marker="x", color=INK, linewidths=0.8, label="Contact", **style)
    ax.set(title=name, xlabel="Toward 112.5° (m)", xlim=(along.min(), along.max()), ylim=(lo[2], hi[2]))
for ax in axes[1:]:
    ax.set_ylabel("")
axes[0].legend(loc="upper right", markerscale=1.8)
save(fig, "implicit-section")
```

</details>

```text
RBF isosurface: 134,936 triangles, closed True, 3.21 Mm3
```

![implicit-section](implicit-section.png)

Full script: [`example_08.py`](example_08.py)
