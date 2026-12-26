"""
# From drill holes to a classified model

Build a complete zinc resource estimate across three stacked sulfide lenses. You desurvey drill holes, flag assays
against closed lens wireframes, build 2 m composites, decluster and evaluate top cuts, sub-block parent cells to
match lens geometry, krige Zn and density in search passes, simulate stope-scale risk, validate with swaths,
classify blocks, and persist the model to Parquet.
"""

# %% [hidden]
import sys
from pathlib import Path

HERE = Path(__file__).parent if "__file__" in globals() else Path.cwd()
sys.path.insert(0, str(HERE.parents[1]))

# %%
import tempfile

import boitata as bt
import matplotlib.pyplot as plt
import numpy as np
from common import ACCENT, GRAY, HIGHLIGHT, LIGHT, save

# %% [markdown]
# ## Desurvey drill holes and composite by lens
#
# Flag every assay midpoint against the three closed lens wireframes so 2 m composites never cross between sulfide
# lenses and host rock.

# %%
data = bt.datasets.stacked_sulphide_lenses()
drillholes = bt.Drillholes.from_tables(data)
samples = drillholes.samples()
lenses = {name: data[name] for name in ("lens_1", "lens_2", "lens_3")}
for name, mesh in lenses.items():
    print(f"{name}: closed {mesh.is_closed}, {mesh.volume / 1e6:.2f} Mm3")
    assert mesh.is_closed

lens = np.full(len(samples), "host", dtype=object)
for name, mesh in lenses.items():
    lens[mesh.contains(samples.coords)] = name
intervals = samples.with_columns({"LENS": list(lens)}).attributes
drillholes = bt.Drillholes(data["collars"], data["surveys"], intervals)
composites = drillholes.composite(2.0, ["ZN_PCT", "DENSITY"], domain="LENS", residual="merge")
composites = composites.filter(composites["LENS"] != "host")
names = composites["LENS"]
for name in lenses:
    inside = names == name
    measured = np.isfinite(composites["DENSITY"][inside]).sum()
    n_holes = len(set(composites["HOLE_ID"][inside]))
    print(f"{name}: {inside.sum()} composites from {n_holes} holes, {measured} density values")

# %% [markdown]
# ## Declustering and capping check
#
# Decluster each lens independently and evaluate metal removed at upper percentiles before deciding whether to cap.

# %%
weights = np.zeros(len(composites))
for name in lenses:
    inside = names == name
    zn = composites["ZN_PCT"][inside]
    declust = bt.cell_declustering(composites.coords[inside], zn, sizes=np.arange(10, 105, 5))
    weights[inside] = declust.weights / declust.weights.mean()
    print(
        f"{name}: naive {zn.mean():.2f}% Zn, declustered {declust.mean:.2f}% ({declust.cell_size:.0f} m cells)"
    )
composites = composites.with_column("weight", weights)

caps = bt.capping("ZN_PCT", weights="weight", data=composites)
for cap, fraction, removed in zip(caps["cap"], caps["fraction"], caps["metal_removed"], strict=True):
    print(f"cap {cap:5.1f}% Zn: {fraction:5.1%} cut, {removed:5.1%} metal removed")

fig, (a, b) = plt.subplots(1, 2, figsize=(9.2, 3.4), layout="constrained")
bt.plot.histogram(
    "ZN_PCT", weights="weight", data=composites, bins=np.arange(0, 38, 2), ax=a, color=LIGHT, edgecolor=GRAY
)
a.set(xlabel="Zn (%)", title="Declustered Zn histogram")
bt.plot.probability("ZN_PCT", weights="weight", data=composites, log=True, ax=b, color=ACCENT, ms=3)
b.set(xlabel="Zn (%)", title="Log-probability plot")
save(fig, "statistics")

# %% [markdown]
# Capping the top 1% of composites removes less than 1% of contained metal and the probability plot shows no erratic
# upper tail break, so grades remain uncapped.
#
# ## Variography and sub-blocked model
#
# Fit grade and standardized normal-score variograms on lens 1 up to 60 m, then build a 10 m parent model split into
# 5 m sub-blocks wherever a lens wireframe cuts a parent.

# %%
one = composites.filter(names == "lens_1")
grades = bt.experimental_variogram(one, "ZN_PCT", 10.0, 150.0)
variogram = bt.experimental_variogram(one, "ZN_PCT", 10.0, 60.0).fit("spherical")
scores = bt.NormalScore().fit(one["ZN_PCT"], weights=one["weight"])
gaussian = (
    bt.experimental_variogram(one.coords, scores.transform(one["ZN_PCT"]), 10.0, 60.0)
    .fit("spherical")
    .standardized()
)

fig, ax = bt.plot.variogram(grades, variogram=variogram, color=ACCENT)
ax.set(xlabel="Lag distance (m)", ylabel="γ(h) (%²)", title="Zn variogram, lens 1")
save(fig, "variogram")

low = np.min([m.bounds[0] for m in lenses.values()], axis=0)
high = np.max([m.bounds[1] for m in lenses.values()], axis=0)
origin = np.floor(low / 10) * 10
count = [int(c) for c in np.ceil((high - origin) / 10)]
blocks = bt.BlockModel.from_meshes(
    origin, (10, 10, 10), count, [(mesh, "inside", name) for name, mesh in lenses.items()], 2, column="LENS"
)
block_lens = blocks["LENS"]
for name, mesh in lenses.items():
    vol = blocks.volumes[block_lens == name].sum()
    print(
        f"{name}: {np.sum(block_lens == name)} blocks, {vol / 1e6:.3f} Mm3 vs mesh {mesh.volume / 1e6:.3f} Mm3"
    )
    assert abs(vol / mesh.volume - 1.0) < 0.03

# %% [markdown]
# ## Multi-pass kriging and block-support simulation
#
# Krige Zn and density inside each lens in three expanding passes capped at two composites per hole. Run 30 SGS
# realizations on 5 m nodes averaged onto 10 m parent blocks with `blocks=` to quantify ore probability at stope
# support.

# %%
reach = variogram.structures[0].range
passes = [
    bt.Search(reach, max_samples=12, min_samples=6, max_per_hole=2),
    bt.Search(2 * reach, max_samples=12, min_samples=4, max_per_hole=2),
    bt.Search(250, max_samples=12, max_per_hole=2),
]
zn_ok = bt.OrdinaryKriging(variogram, passes).fit(composites, "ZN_PCT", holes="HOLE_ID", domain_column="LENS")
kriged = zn_ok.predict(blocks, diagnostics=True, domain_column="LENS")
measured = composites.drop_null("DENSITY")
density_ok = bt.OrdinaryKriging(variogram, passes).fit(
    measured, "DENSITY", holes="HOLE_ID", domain_column="LENS"
)
blocks = blocks.with_columns(
    {
        "zn": kriged["value"],
        "density": density_ok.predict(blocks, domain_column="LENS"),
        "pass": kriged["pass"],
        "slope": kriged["slope"],
    }
)
assert np.isnan(blocks["zn"]).sum() == 0

grid = bt.BlockModel(origin, (10, 10, 10), count)
parents = grid.filter(np.isin(np.arange(len(grid)), blocks.index[block_lens == "lens_1"]))
nodes = parents.discretize(2)
sgs = bt.SGS(gaussian, passes[:2]).fit(one, "ZN_PCT", weights="weight", holes="HOLE_ID")
summary = sgs.simulate(nodes, n=30, seed=1, cutoffs=[5.0], blocks=parents)
low_p, high_p = np.quantile(summary.realization_above[:, 0], [0.1, 0.9])
print(f"lens 1 parent blocks > 5% Zn: P10 {low_p:.0%}, P90 {high_p:.0%}")

# %% [markdown]
# ## Validation, classification, and reporting
#
# Compare volume-weighted kriged block means against declustered composites and a nearest-neighbor model, check
# northing and elevation swaths, classify by search pass and slope of regression, and verify Parquet round-trip.

# %%
nearest = bt.NearestNeighbor(bt.Search(250, max_samples=1)).fit(composites, "ZN_PCT", domain_column="LENS")
blocks = blocks.with_column("nn", nearest.predict(blocks, domain_column="LENS"))
for name in lenses:
    inside = block_lens == name
    bias = bt.global_bias(
        blocks["zn"][inside],
        composites["ZN_PCT"][names == name],
        weights=blocks.volumes[inside],
        data_weights=weights[names == name],
    )
    nn = np.average(blocks["nn"][inside], weights=blocks.volumes[inside])
    print(
        f"{name}: kriged {bias['estimate_mean']:.2f}% Zn, declustered {bias['data_mean']:.2f}% ({bias['relative']:+.1%}), "
        f"NN {nn:.2f}% ({bias['estimate_mean'] / nn - 1:+.1%})"
    )

in_one = blocks.filter(block_lens == "lens_1")
fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.4), layout="constrained")
for ax, (axis, label) in zip(axes, (("y", "Northing (m)"), ("z", "Elevation (m)")), strict=True):
    bt.plot.swath(
        [
            bt.swath(one, "ZN_PCT", 40.0, axis=axis),
            bt.swath(in_one, "nn", 40.0, axis=axis, weights=in_one.volumes),
            bt.swath(in_one, "zn", 40.0, axis=axis, weights=in_one.volumes),
        ],
        labels=["Composites", "Nearest neighbor", "Kriged blocks"],
        ax=ax,
    )
    ax.set(xlabel=label, ylabel="Zn (%)")
    ax.get_legend().remove()
axes[0].set_title("Lens 1 validation swaths")
fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=3)
save(fig, "swath")

rules = [
    ("measured", {"pass": ("<=", 1), "slope": (">=", 0.6)}),
    ("indicated", {"pass": ("<=", 2), "slope": (">=", 0.3)}),
]
classes = bt.classify(kriged, rules, default="inferred")
categories = bt.Categories(["measured", "indicated", "inferred"], colors=[ACCENT, "#9ebad6", LIGHT])
blocks = blocks.with_column("class", categories.encode(classes))

parents = parents.with_column("p_above_5", summary.probability_above[:, 0])
vertices = lenses["lens_1"].coords
pole = np.linalg.eigh(np.cov(vertices.T))[1][:, 0]
pole *= np.sign(pole[2])
strike = (np.degrees(np.arctan2(pole[0], pole[1])) - 90) % 360
dip = np.degrees(np.arccos(pole[2]))
plane = (tuple(vertices.mean(axis=0)), strike, dip)

fig, axes = plt.subplots(3, 1, figsize=(7.0, 9.6), layout="constrained", sharex=True)
bt.plot.section(blocks, "zn", plane=plane, ax=axes[0], colorbar=False, vmin=0, vmax=12)
bt.plot.section(parents, "p_above_5", plane=plane, ax=axes[1], colorbar=False, vmin=0, vmax=1)
bt.plot.section(blocks, "class", plane=plane, ax=axes[2], colorbar=False, scheme=categories)
for ax in axes[:2]:
    fig.colorbar(ax.images[0], cax=ax.inset_axes([0.7, 1.04, 0.28, 0.04]), orientation="horizontal")
bt.plot.category_legend(categories, axes[2], loc="lower right", bbox_to_anchor=(1, 1), ncol=3)
for ax, title in zip(axes, ("Kriged Zn (%)", "P(10 m block Zn > 5%)", "Class"), strict=True):
    bt.plot.slab(one, plane=plane, thickness=60, meshes=[lenses["lens_1"]], s=3, color=HIGHLIGHT, ax=ax)
    ax.set(title=title, aspect="equal")
save(fig, "section")

print(f"{'':20}{'kt':>8}{'Zn %':>7}{'kt Zn':>8}")
for groups in (block_lens, classes):
    table = bt.grade_tonnage(
        "zn", [0.0, 5.0], weights=blocks.volumes, density="density", categories=groups, data=blocks
    )
    for category, cutoff, tonnes, grade, metal in zip(
        *(table[c] for c in ("category", "cutoff", "tonnage", "mean_grade", "metal")), strict=True
    ):
        print(f"{category:10} >= {cutoff:1.0f}% Zn{tonnes / 1e3:8.0f}{grade:7.2f}{metal / 1e5:8.1f}")

with tempfile.TemporaryDirectory() as folder:
    path = Path(folder) / "lenses.parquet"
    bt.write_parquet(path, blocks)
    stored = bt.read_parquet(path)
    assert np.array_equal(stored.extents, blocks.extents)
    assert np.array_equal(stored["zn"], blocks["zn"])
    print(f"verified Parquet round-trip: {len(stored)} sub-blocks")
