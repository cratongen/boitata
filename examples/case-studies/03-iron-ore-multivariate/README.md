# Iron ore: compositional simulation and reconciliation

Simulate six correlated iron-ore assays (Fe, SiO2, Al2O3, P, Mn, and LOI) jointly across three 12 m benches using
isometric log-ratios (`ilr`) and `PPMT`, verify exact 100% oxide closure on every simulated block, and reconcile the
model against 1,953 grade-control blastholes.

<details><summary>Python</summary>

```python
import boitata as bt
import matplotlib.pyplot as plt
import numpy as np
from common import ACCENT, GRAY, HIGHLIGHT, LIGHT, save
```

</details>

## Composites and oxide closure

Merge diamond assays with lithology and composite to 6 m within each rock unit. Convert elemental Fe, P, and Mn to
Fe2O3, P2O5, and MnO and keep the unassayed remainder as a seventh part so every composite sums to 100%.

<details><summary>Python</summary>

```python
data = bt.datasets.iron_formation_plateau()
grades = ["FE_PCT", "SIO2_PCT", "AL2O3_PCT", "P_PCT", "MN_PCT", "LOI_PCT"]
intervals = bt.merge_intervals(data["assays"], data["lithology"])
holes = bt.Drillholes(data["collars"], data["surveys"], intervals)
composites = holes.composite(6.0, grades, domain="LITH", residual="merge")
lith = composites["LITH"]
values = np.column_stack([composites[g] for g in grades])

oxide = np.array([1.4297, 1.0, 1.0, 2.2914, 1.2912, 1.0])
parts = values * oxide
total = parts.sum(axis=1)
parts = np.column_stack([parts, 100.0 - total])
assert (parts > 0).all()

ore = np.isin(lith, ["HF", "HC", "IF", "IC"])
r = bt.correlation(values[ore])
print(f"ore composites: r(Fe, SiO2) = {r[0, 1]:.2f}, r(Al2O3, LOI) = {r[2, 5]:.2f}")

fig, (a, b) = plt.subplots(1, 2, figsize=(10.0, 4.0), layout="constrained")
a.scatter(values[ore, 1], values[ore, 0], s=2, color=ACCENT, alpha=0.3, linewidths=0)
si = np.linspace(0, 100, 2)
a.plot(si, (100 - si) / 1.4297, color=HIGHLIGHT, lw=1)
a.text(52, 36, "Fe2O3 + SiO2 = 100%", color=HIGHLIGHT, rotation=-33)
a.set(xlabel="SiO2 (%)", ylabel="Fe (%)", title="Ore composites against closure line")
bt.plot.correlation(values[ore], labels=[g.removesuffix("_PCT") for g in grades], ax=b)
b.set_title("Ore composite correlations")
save(fig, "closure")
```

</details>

```text
ore composites: r(Fe, SiO2) = -1.00, r(Al2O3, LOI) = 0.54
```

![closure](closure.png)

## Joint ILR, PPMT, and turning bands simulation

Restrict simulation to the three 12 m benches drilled by blastholes. Transform the 7-part compositions to 6 ILR
coordinates, decorrelate with `PPMT`, simulate 30 realizations per factor on 8 discretization nodes per block plus
every blasthole location, invert to oxides at node support, and average nodes onto 25 x 25 x 12 m blocks. See the
[transforms and compositions example](../../workflows/05-transforms-and-compositions/example_05.md) for details on
`ILR` and `PPMT`.

<details><summary>Python</summary>

```python
model = data["block_model"]
blastholes = data["blastholes"]
lo, hi = np.array(blastholes.bounds)
c = model.coords
window = np.all((c > lo - (12.5, 12.5, 6)) & (c < hi + (12.5, 12.5, 6)), axis=1)
blocks = model.filter(window)
domains = {"hematite": ["HF", "HC", "CG"], "friable itabirite": ["IF"], "compact itabirite": ["IC"]}
block_lith = blocks["LITH"]
block_domain = np.full(len(blocks), "", dtype=object)
for name, codes in domains.items():
    block_domain[np.isin(block_lith, codes)] = name

model_lith = model.sample(composites.coords, "LITH")
buffer = (100, 100, 30)
near = np.all((composites.coords > lo - buffer) & (composites.coords < hi + buffer), axis=1)

n = 30
nodes = blocks.discretize(2)
node_block = blocks.row_at(nodes.coords)
bh_block = blocks.row_at(blastholes.coords)
at_blocks = np.full((n, len(blocks), 7), np.nan)
at_blastholes = np.full((n, len(blastholes), 7), np.nan)
search = bt.Search(radius=300, max_samples=16)

for name, codes in domains.items():
    use = near & np.isin(model_lith, codes)
    xyz, coords = composites.coords[use], bt.ilr(bt.closure(parts[use]))
    ppmt = bt.PPMT(seed=7)
    scores = ppmt.fit_transform(coords)
    variograms = [bt.experimental_variogram(xyz, s, 25.0, 300.0).fit("spherical") for s in scores.T]
    sim = bt.MultivariateSimulation(ppmt, [bt.TurningBands(v, search=search) for v in variograms]).fit(
        xyz, coords
    )
    in_domain = block_domain[node_block] == name
    bh_in = block_domain[bh_block] == name
    targets = np.vstack([nodes.coords[in_domain], blastholes.coords[bh_in]])
    factors = sim.simulate(targets, n=n, seed=1, keep=True)
    ilr_vals = np.stack([f.realizations for f in factors], axis=-1)
    oxides = 100.0 * bt.ilr_inverse(ilr_vals.reshape(-1, 6)).reshape(n, len(targets), 7)
    split = in_domain.sum()
    at_blastholes[:, bh_in] = oxides[:, split:]
    for k in range(7):
        sums = np.stack([np.bincount(node_block[in_domain], o, len(blocks)) for o in oxides[:, :split, k]])
        at_blocks[:, block_domain == name, k] = sums[:, block_domain == name] / 8.0
    print(f"{name:<18}: {use.sum()} composites, {split} nodes, {bh_in.sum()} blastholes")

max_closure_err = np.abs(at_blocks.sum(axis=2) - 100.0).max()
min_part = at_blocks.min()
print(f"max departure from 100% closure: {max_closure_err:.1e}, smallest oxide part: {min_part:.3f}%")
assert max_closure_err < 1e-9
assert min_part > 0.0
```

</details>

```text
hematite          : 210 composites, 1848 nodes, 1094 blastholes
friable itabirite : 134 composites, 808 nodes, 501 blastholes
compact itabirite : 66 composites, 512 nodes, 358 blastholes
max departure from 100% closure: 5.7e-14, smallest oxide part: 0.028%
```

## Reconciliation with grade-control blastholes

Compare simulated block means and variances against 10 m blastholes across three physical supports: 6 m point
simulations at blasthole collars, 12 m blasthole assays, and 25 x 25 x 12 m block averages.

<details><summary>Python</summary>

```python
fe = at_blocks[..., 0] / 1.4297
bh_fe = blastholes["FE_PCT"]
count = np.bincount(bh_block, minlength=len(blocks))
drilled = count > 0
bh_mean_fe = np.bincount(bh_block, bh_fe, len(blocks))[drilled] / count[drilled]
point_fe = at_blastholes[..., 0] / 1.4297
e_type = fe[:, drilled].mean(axis=0)
agreement = bt.compare(e_type, bh_mean_fe)

print(
    f"Fe variance: point sim {point_fe.var(axis=1).mean():.0f}, blastholes {bh_fe.var():.0f}, "
    f"blasthole block means {bh_mean_fe.var():.0f}, simulated blocks {fe[:, drilled].var(axis=1).mean():.0f}"
)
print(f"block mean agreement: r = {agreement['correlation']:.2f}, slope = {agreement['slope']:.2f}")
assert agreement["correlation"] > 0.70

fig, (a, b) = plt.subplots(1, 2, figsize=(10.0, 4.0), layout="constrained")
a.scatter(e_type, bh_mean_fe, s=4 * count[drilled], color=ACCENT, alpha=0.5, linewidths=0)
a.plot([20, 70], [20, 70], color=GRAY, lw=0.8)
a.set(
    xlabel="Mean of 30 simulated blocks, Fe (%)",
    ylabel="Mean of blastholes, Fe (%)",
    title="Drilled blocks, sized by blasthole count",
    xlim=(20, 70),
    ylim=(20, 70),
    aspect="equal",
)
bins = np.arange(10, 71, 2.5)
b.hist(bh_fe, bins=bins, density=True, color=LIGHT, label="Blastholes")
b.hist(
    point_fe.ravel(), bins=bins, density=True, histtype="step", color=ACCENT, label="Simulated at blastholes"
)
b.hist(
    fe[:, drilled].ravel(),
    bins=bins,
    density=True,
    histtype="step",
    color=HIGHLIGHT,
    label="Simulated blocks",
)
b.set(xlabel="Fe (%)", ylabel="Density", title="Grade spread across supports")
b.legend(loc="upper left")
save(fig, "reconciliation")

bench = int((678 - model.origin[2]) // model.size[2])
blocks = blocks.with_column("fe", fe.mean(axis=0))
on_bench = np.isclose(blastholes.z, 678)
norm = plt.Normalize(30, 68)
fig, ax = bt.plot.section(blocks, "fe", axis="z", index=bench, norm=norm, colorbar=False)
points = ax.scatter(
    *blastholes.coords[on_bench, :2].T,
    c=bh_fe[on_bench],
    norm=norm,
    s=10,
    edgecolors="white",
    linewidths=0.4,
    cmap="cividis",
)
fig.colorbar(points, ax=ax, shrink=0.8, label="Fe (%)")
ax.set(
    xlim=(lo[0] - 25, hi[0] + 25),
    ylim=(lo[1] - 25, hi[1] + 25),
    aspect="equal",
    xlabel="Easting (m)",
    ylabel="Northing (m)",
    title="Bench 672 to 684 m: simulated block Fe and blastholes",
)
save(fig, "bench")
```

</details>

```text
Fe variance: point sim 142, blastholes 99, blasthole block means 80, simulated blocks 42
block mean agreement: r = 0.75, slope = 1.54
```

![reconciliation](reconciliation.png)

![bench](bench.png)

Full script: [`case_03.py`](case_03.py)
