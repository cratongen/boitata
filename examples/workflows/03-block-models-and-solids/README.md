# Block models and solids

Build regular, masked, and sub-blocked models from closed vein wireframes, measure both captured and misplaced
volume with `Mesh.proportion`, and regularize sub-blocks back onto parent blocks.

<details><summary>Python</summary>

```python
import boitata as bt
import matplotlib.pyplot as plt
import numpy as np
from common import ACCENT, GRAY, HIGHLIGHT, save

data = bt.datasets.vein_gold_grade_control()
names = ["V1", "V2", "V3", "V4"]
veins = [data[f"vein_{name}"] for name in names]
parents = bt.BlockModel.from_extents(*veins, size=(10, 10, 10), buffer=10, snap=True)
solid_volume = sum(vein.volume for vein in veins)
print(parents)
print(f"closed solids total: {solid_volume:,.0f} m3")
assert all(vein.is_closed for vein in veins)
```

</details>

```text
BlockModel  regular, 139,128 blocks
  count   31 × 88 × 51
  size    10 × 10 × 10
  origin  7900, 14580, 380
  bounds  x 7900 to 8210, y 14580 to 15460, z 380 to 890
closed solids total: 1,039,265 m3
```

## Sub-blocking along contacts

Thin veins cut through 10 m parent blocks. `subblock` splits every intersected parent into an `n x n x n` sub-grid,
assigns each sub-cell the first containing domain in priority order, and merges neighboring sub-cells that share a
label.

<details><summary>Python</summary>

```python
domains = [(vein, "inside", name) for vein, name in zip(veins, names, strict=True)]
models = {n: parents.subblock(domains, n) for n in (1, 2, 4, 8)}


def measure_volumes(model):
    labels = model["domain"]
    captured = misplaced = 0.0
    for vein, name in zip(veins, names, strict=True):
        part = model.filter(labels == name)
        inside = (vein.proportion(part) * part.volumes).sum()
        captured += part.volumes.sum()
        misplaced += part.volumes.sum() - inside + vein.volume - inside
    return captured, misplaced


print(f"{'n':<5}{'blocks':>9}{'labeled m3':>13}{'vs solids':>10}{'misplaced':>11}")
for n, model in models.items():
    captured, misplaced = measure_volumes(model)
    print(
        f"{n:<5}{len(model):9,}{captured:13,.0f}{captured / solid_volume - 1:+10.1%}"
        f"{misplaced / solid_volume:11.0%}"
    )
```

</details>

```text
n       blocks   labeled m3 vs solids  misplaced
1        1,040    1,040,000     +0.1%       164%
2        5,591    1,034,000     -0.5%       131%
4       26,962    1,038,359     -0.1%        87%
8      121,965    1,037,637     -0.2%        49%
```

Whole parent blocks (`n = 1`) match the total volume within a few percent yet misplace more volume than the veins
hold because over-labeled and under-labeled blocks cancel. Refining to `n = 8` (1.25 m sub-cells) cuts misplaced
volume from 164% to 49%.

<details><summary>Python</summary>

```python
plane = ((0, 15000.3, 0), 90, 90)
scheme = bt.Categories(names, colors=[ACCENT, "#6f9fc9", HIGHLIGHT, GRAY])
fig, axes = plt.subplots(1, 3, figsize=(11.5, 4.8), sharey=True, layout="constrained")
for ax, n in zip(axes, (1, 4, 8), strict=True):
    model = models[n]
    codes = scheme.encode(model["domain"])
    bt.plot.section(
        model, codes, plane=plane, scheme=scheme, colorbar=False, ax=ax, edgecolor="white", lw=0.25
    )
    bt.plot.slab(np.empty((0, 3)), plane=plane, thickness=1, meshes=veins, ax=ax)
    title = "10 m parents (n=1)" if n == 1 else f"n={n} ({10 / n:g} m sub-cells)"
    ax.set(title=title, xlim=(8040, 8090), ylim=(660, 720))
    if ax is not axes[0]:
        ax.set_ylabel("")
bt.plot.category_legend(scheme, ax=axes[2], loc="upper right")
save(fig, "subblocks")
```

</details>

![subblocks](subblocks.png)

## Parent tiling and regularization

Sub-block volumes inside any parent block never exceed the parent volume. `regularize` volume-averages a sub-block
column back onto the parent grid.

<details><summary>Python</summary>

```python
fine = models[8]
per_parent = np.bincount(fine.index.astype(np.int64), weights=fine.volumes)
assert per_parent.max() <= np.prod(parents.size) + 1e-6

is_v1 = (fine["domain"] == "V1").astype(float)
fine = fine.with_column("is_v1", is_v1)
reg = fine.regularize(parents)
v1_parent_vol = np.nansum(reg["is_v1"] * reg["fraction"] * reg.volumes)
v1_sub_vol = fine.volumes[fine["domain"] == "V1"].sum()
print(f"V1 volume: sub-blocks {v1_sub_vol:,.0f} m3, regularized parents {v1_parent_vol:,.0f} m3")
assert abs(v1_parent_vol - v1_sub_vol) < 1e-3
```

</details>

```text
V1 volume: sub-blocks 662,043 m3, regularized parents 662,043 m3
```

Full script: [`example_03.py`](example_03.py)
