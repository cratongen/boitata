# A laterite profile: horizons, then grades

Model a weathered nickel-cobalt laterite profile from 448 vertical drill holes. You test whether a 50 m mesh
resolves bedrock undulations against 25 m infill, build a vertically sub-blocked horizon model from kriged contact
surfaces, krige Ni and Co in flattened coordinates above bedrock, and report tonnes and metal per horizon.

<details><summary>Python</summary>

```python
from itertools import pairwise

import boitata as bt
import matplotlib.pyplot as plt
import numpy as np
from common import ACCENT, GRAY, HIGHLIGHT, INK, map_axes, save
```

</details>

## Horizon contacts and infill test

Compute contact elevations down each vertical hole from collar elevation minus logged `FROM` depth. Split the
holes into the 50 m regional mesh and the 25 m infill, then test how accurately kriging on the 50 m mesh predicts
bedrock depth at infill locations.

<details><summary>Python</summary>

```python
data = bt.datasets.nickel_laterite_profile()
collars, horizons = data["collars"], data["horizons"]
holes = collars["HOLE_ID"]
xy, surface = np.column_stack([collars["X"], collars["Y"]]), collars["Z"]
names = ["FERR", "LIM", "SAP", "BRK"]
logged, logged_hole = horizons["HORIZON"], horizons["HOLE_ID"]
row = {h: i for i, h in enumerate(holes)}
tops = {name: surface.copy() for name in names}
for name in names[1:]:
    keep = logged == name
    rows = [row[h] for h in logged_hole[keep]]
    tops[name][rows] = surface[rows] - horizons["FROM"][keep]
for name, below in pairwise(names):
    thick = tops[name] - tops[below]
    print(f"{name:4}: mean {thick.mean():4.1f} m ({thick.min():.1f} to {thick.max():.1f} m)")
depth = surface - tops["BRK"]

i, j = np.round((xy[:, 0] - 30000) / 25), np.round((xy[:, 1] - 60000) / 25)
infill = (i % 2 == 1) | (j % 2 == 1)
print(f"{(~infill).sum()} regional 50 m holes, {infill.sum()} infill 25 m holes")

mesh_xy, mesh_z = xy[~infill], tops["BRK"][~infill]
experimental = bt.experimental_variogram(mesh_xy, mesh_z, 50.0, 500.0)
bedrock = bt.Variogram.fit(experimental, "spherical")
search = bt.Search(radius=250, max_samples=16, min_samples=4)
kriging = bt.OrdinaryKriging(bedrock, search).fit(mesh_xy, mesh_z)
error = bt.compare(kriging.predict(xy[infill]), tops["BRK"][infill])
naive = bt.compare(surface[infill] - depth[~infill].mean(), tops["BRK"][infill])
print(f"50 m mesh kriging at infill RMSE {error['rmse']:.2f} m vs mean-depth baseline {naive['rmse']:.2f} m")

fig, (a, b) = plt.subplots(1, 2, figsize=(10.2, 3.8), layout="constrained")
pts = a.scatter(*xy[~infill].T, c=depth[~infill], s=14, edgecolors=INK, linewidths=0.3)
a.scatter(*xy[infill].T, s=10, facecolors="none", edgecolors=HIGHLIGHT, linewidths=0.8, label="25 m infill")
fig.colorbar(pts, ax=a, shrink=0.8, label="Depth to bedrock (m)")
a.legend(loc="lower right", fontsize=8)
map_axes(a, "Depth to bedrock")
for keep, lag, color, label in (
    (~infill, 50.0, ACCENT, "50 m mesh"),
    (infill, 12.5, HIGHLIGHT, "25 m infill"),
):
    exp = bt.experimental_variogram(xy[keep], depth[keep], lag, 300.0)
    b.plot(exp.lags, exp.gammas, "o-", color=color, ms=3, label=label)
b.set(
    xlim=(0, 300), ylim=(0, None), xlabel="Lag (m)", ylabel="γ(h) (m²)", title="Depth-to-bedrock variograms"
)
b.legend(loc="lower right")
save(fig, "bedrock")
```

</details>

```text
FERR: mean  2.3 m (0.0 to 4.9 m)
LIM : mean  6.8 m (1.0 to 13.4 m)
SAP : mean 11.2 m (2.9 to 49.4 m)
315 regional 50 m holes, 133 infill 25 m holes
50 m mesh kriging at infill RMSE 5.60 m vs mean-depth baseline 5.86 m
```

![bedrock](bedrock.png)

Because fresh-rock pinnacles vary at scales shorter than 50 m, the 50 m mesh looks nearly pure nugget until the
25 m infill resolves the short-range structure.

## Layered sub-blocked horizon model

Krige topography, ferricrete thickness, limonite thickness, and bedrock elevation using all holes, triangulate each
contact with `grid_surface`, and sub-block 25 x 25 x 5 m parents into 0.5 m vertical sub-cells with
`BlockModel.from_meshes`.

<details><summary>Python</summary>

```python
grid = bt.BlockModel((29987.5, 59987.5, 0), (25, 25, 1), (41, 29, 1))
surfaces = {
    "topography": surface,
    "FERR": tops["FERR"] - tops["LIM"],
    "LIM": tops["LIM"] - tops["SAP"],
    "BRK": tops["BRK"],
}
kriged = {}
for name, values in surfaces.items():
    variogram = bt.Variogram.fit(bt.experimental_variogram(xy, values, 25.0, 400.0), "spherical")
    kriged[name] = bt.OrdinaryKriging(variogram, search).fit(xy, values).predict(grid.coords[:, :2])
lim = kriged["topography"] - kriged["FERR"].clip(0)
sap = lim - kriged["LIM"].clip(0)
assert (sap - kriged["BRK"]).min() > 0.0

grid = grid.with_columns({"topography": kriged["topography"], "LIM": lim, "SAP": sap, "BRK": kriged["BRK"]})
contacts = {name: bt.grid_surface(grid, name) for name in ["BRK", "SAP", "LIM", "topography"]}
bottom = np.floor(kriged["BRK"].min() / 5) * 5
count = (40, 28, int(np.ceil((kriged["topography"].max() - bottom) / 5)))
rules = [
    (mesh, "below", name) for mesh, name in zip(contacts.values(), ["BRK", "SAP", "LIM", "FERR"], strict=True)
]
blocks = bt.BlockModel.from_meshes(
    (30000, 60000, bottom), (25, 25, 5), count, rules, (1, 1, 10), column="HORIZON"
)
blocks = blocks.filter(blocks["HORIZON"] != "BRK")
horizon = blocks["HORIZON"]
for name in names[:3]:
    print(f"{name}: {blocks.volumes[horizon == name].sum() / 1e6:.2f} Mm3")
```

</details>

```text
FERR: 1.57 Mm3
LIM: 5.00 Mm3
SAP: 7.94 Mm3
```

## Flattened-coordinate kriging and reporting

Composite assays to 1 m within each horizon, replace elevation with height above bedrock (`vertical_distance`),
fit directional horizontal and downhole variograms per horizon and element, and krige Ni and Co into the sub-blocks.

<details><summary>Python</summary>

```python
intervals = bt.merge_intervals(data["assays"], horizons)
drillholes = bt.Drillholes(collars, data["surveys"], intervals)
composites = drillholes.composite(1.0, ["NI_PCT", "CO_PCT"], domain="HORIZON", residual="merge")
unit, hole = composites["HORIZON"], composites["HOLE_ID"]
height = composites.z - tops["BRK"][[row[h] for h in hole]]

flat = np.column_stack([composites.coords[:, :2], height])
targets = np.column_stack([blocks.coords[:, :2], contacts["BRK"].vertical_distance(blocks)])
grades = {"NI_PCT": np.full(len(blocks), np.nan), "CO_PCT": np.full(len(blocks), np.nan)}
for name in names[:3]:
    keep, into = unit == name, horizon == name
    for element, values in grades.items():
        v = composites[element][keep]
        across = bt.experimental_variogram(flat[keep], v, 25.0, 300.0, azimuth=90, tolerance=20, bandwidth=5)
        down = bt.experimental_variogram(flat[keep], v, 1.0, 10.0, holes=hole[keep])
        model = bt.Variogram.fit_directional(
            [across, down],
            [(90, 0), (0, 90)],
            rotation=[90, 0, 0],
            ratios=[(1, 1), (0.01, 0.5)],
            ranges=[(25, 300)],
        )
        s = bt.Search(
            radius=300, ratios=model.ratios, rotation=model.rotation, max_samples=24, max_per_hole=6
        )
        values[into] = (
            bt.OrdinaryKriging(model, s).fit(flat[keep], v, holes=hole[keep]).predict(targets[into])
        )
blocks = blocks.with_columns(grades)
assert sum(np.isnan(g).sum() for g in grades.values()) == 0

plane = ((30500, 60351, 340), 90, 90)
near = np.abs(xy[:, 1] - 60351) < 12.5
profile = bt.Categories(names[:3], colors=[HIGHLIGHT, ACCENT, GRAY])
fig, axes = plt.subplots(2, 1, figsize=(10.0, 3.8), layout="constrained", sharex=True)
bt.plot.section(
    blocks, profile.encode(list(horizon)), plane=plane, scheme=profile, colorbar=False, ax=axes[0]
)
bt.plot.section(blocks, "NI_PCT", plane=plane, colorbar=False, vmin=0, vmax=3, ax=axes[1])
fig.colorbar(axes[1].collections[0], ax=axes[1], shrink=0.9, label="Ni (%)")
bt.plot.category_legend(profile, axes[0], loc="lower left", bbox_to_anchor=(1, 0), fontsize=8)
for ax, title in zip(axes, ("Horizons", "Kriged Ni (%)"), strict=True):
    for name in names[1:]:
        ax.scatter(xy[near, 0], tops[name][near], s=30, marker="_", color=INK, lw=1)
    ax.set(title=title, xlim=(30300, 30700), ylim=(315, 375))
axes[0].set_xlabel("")
save(fig, "section")

density = {"FERR": 2.2, "LIM": 1.5, "SAP": 1.6}
tonnes = blocks.volumes * np.array([density[h] for h in horizon])
ni, co = blocks["NI_PCT"], blocks["CO_PCT"]
print(f"{'':16}{'Mt':>6}{'Ni %':>7}{'Co %':>7}{'kt Ni':>8}{'kt Co':>7}")
for name in names[:3]:
    for label, keep in (("all", horizon == name), (">= 1.5% Ni", (horizon == name) & (ni >= 1.5))):
        t = tonnes[keep].sum()
        if t == 0:
            continue
        ni_t, co_t = (tonnes[keep] * ni[keep]).sum() / 100, (tonnes[keep] * co[keep]).sum() / 100
        print(
            f"{name:4} {label:11}{t / 1e6:6.2f}{100 * ni_t / t:7.2f}{100 * co_t / t:7.3f}"
            f"{ni_t / 1e3:8.1f}{co_t / 1e3:7.2f}"
        )
    block_ni = np.average(ni[horizon == name], weights=blocks.volumes[horizon == name])
    comp_ni = composites["NI_PCT"][unit == name].mean()
    assert abs(block_ni - comp_ni) < 0.1
```

</details>

```text
                    Mt   Ni %   Co %   kt Ni  kt Co
FERR all          3.46   0.36  0.027    12.5   0.95
LIM  all          7.50   1.07  0.114    80.3   8.52
LIM  >= 1.5% Ni   0.19   1.58  0.199     3.1   0.38
SAP  all         12.71   1.65  0.040   209.3   5.14
SAP  >= 1.5% Ni   7.38   1.93  0.047   142.6   3.44
```

![section](section.png)

Full script: [`case_04.py`](case_04.py)
