"""
# A coal seam in a lease

Estimate total coal tonnage and its uncertainty inside a mining lease from 295 boreholes. You mask a 100 m grid to
the lease polygon, decluster infill drilling, compare ordinary and universal kriging across an eastward trend, run
100 conditional simulations for global tonnage risk, and classify blocks by drill spacing.
"""

# %% [hidden]
import sys
from pathlib import Path

HERE = Path(__file__).parent if "__file__" in globals() else Path.cwd()
sys.path.insert(0, str(HERE.parents[1]))

# %%
import boitata as bt
import matplotlib.pyplot as plt
import numpy as np
from common import ACCENT, GRAY, HIGHLIGHT, INK, LIGHT, map_axes, save

# %% [markdown]
# ## The lease and its grid
#
# The dataset provides boreholes, the lease boundary polygon, and a 100 m grid flagged `INSIDE`. Testing each cell
# center with `point_in_polygon` matches the flag, so you mask the grid to the lease.

# %%
data = bt.datasets.coal_seam_thickness()
holes, grid = data["boreholes"], data["grid"]
lease = data["boundary"].parts[0][:, :2]
xy, thickness = holes.coords[:, :2], holes["THICKNESS_M"]
inside = bt.point_in_polygon(grid.coords[:, :2], lease)
assert np.array_equal(inside, grid["INSIDE"] == 1)
cells = grid.filter(inside)
area = len(cells) * 100 * 100
print(
    f"{len(cells)} cells inside, {area / 1e6:.1f} km2; "
    f"{bt.point_in_polygon(xy, lease).sum()} of {len(xy)} boreholes inside lease"
)

fig, ax = plt.subplots(figsize=(7.0, 4.5), layout="constrained")
ax.fill(*lease.T, color=LIGHT, lw=0)
ax.plot(*np.vstack([lease, lease[:1]]).T, color=GRAY, lw=1)
points = ax.scatter(*xy.T, c=thickness, s=14, edgecolors=INK, linewidths=0.3)
fig.colorbar(points, ax=ax, shrink=0.8, label="Seam thickness (m)")
map_axes(ax, "Boreholes in the lease")
save(fig, "lease")

# %% [markdown]
# ## Declustering
#
# Infill drilling concentrates in thick coal, so the unweighted borehole mean overstates average thickness. Cell
# declustering scans candidate cell sizes across 25 shifted origins and selects the size that minimizes the weighted
# mean.

# %%
declustering = bt.cell_declustering(xy, thickness, sizes=np.arange(100, 3100, 100))
weights = declustering.weights
size = declustering.cell_size
print(f"naive mean {thickness.mean():.2f} m, declustered {declustering.mean:.2f} m ({size:.0f} m cells)")
assert declustering.mean < thickness.mean() - 0.2

fig, ax = plt.subplots(figsize=(6.0, 3.4), layout="constrained")
bt.plot.declustering(declustering, naive=thickness.mean(), ax=ax, color=ACCENT, lw=1.6)
ax.set(xlabel="Cell size (m)", ylabel="Declustered mean (m)", title="Mean thickness against cell size")
save(fig, "declustering")

# %% [markdown]
# The minimum falls at 700 m, matching the regional grid spacing. Infill inflates the plain mean by about 0.3 m.
#
# ## Anisotropic residual variogram
#
# Thickness thins toward the east, causing raw directional variograms to climb past the sill. Detrending with a
# first-degree plane isolates stationary residuals so you can fit one anisotropic model across eight azimuths.

# %%
trend, residuals = bt.detrend(xy, thickness, degree=1)
print(f"trend: {trend.coefficients[1] * 1000:+.2f} m/km east, {trend.coefficients[2] * 1000:+.2f} m/km north")
azimuths = np.arange(0, 180, 22.5)
lag, max_lag = 350.0, 7000.0
directional = [bt.experimental_variogram(xy, residuals, lag, max_lag, azimuth=a) for a in azimuths]
model = bt.Variogram.fit_directional(directional, [(a, 0) for a in azimuths], "spherical")
azimuth, ratio = model.rotation[0], model.ratios[0]
print(model)

fig, ax = plt.subplots(figsize=(6.0, 3.4), layout="constrained")
raw = bt.experimental_variogram(xy, thickness, lag, max_lag, azimuth=90)
ax.plot(raw.lags, raw.gammas, "--", color=GRAY, lw=1.2, label="Raw thickness, N90°")
for a, color in ((azimuth, ACCENT), (azimuth + 90, HIGHLIGHT)):
    experimental = bt.experimental_variogram(xy, residuals, lag, max_lag, azimuth=a)
    bt.plot.variogram(
        experimental,
        variogram=model,
        direction=(a, 0),
        ax=ax,
        color=color,
        label=f"Residuals, N{a % 180:.0f}°",
    )
ax.set(xlabel="Lag distance (m)", ylabel="γ(h) (m²)", title="Raw and residual variograms")
ax.set_ylim(bottom=0)
ax.legend(loc="lower right", fontsize=8)
save(fig, "variogram")

# %% [markdown]
# ## Ordinary versus universal kriging
#
# Ordinary kriging assumes a locally constant mean, while universal kriging fits the linear plane inside every search
# neighborhood. Both share the residual variogram and its aligned search ellipse.

# %%
search = bt.Search(radius=5000, rotation=(azimuth, 0, 0), ratios=(ratio, 1), max_samples=24, min_samples=4)
estimators = {
    "ordinary": bt.OrdinaryKriging(model, search),
    "universal": bt.UniversalKriging(model, search, degree=1),
}
estimates = {}
for name, estimator in estimators.items():
    estimator.fit(xy, thickness)
    estimates[name] = estimator.predict(cells)
    check = estimator.cross_validate()
    print(
        f"{name:>9}: mean {estimates[name].mean():.2f} m, CV RMSE {check.rmse:.3f} m, slope {check.slope:.2f}"
    )

difference = estimates["universal"] - estimates["ordinary"]
cells = cells.with_columns({**estimates, "difference": difference})
fig, axes = plt.subplots(1, 3, figsize=(11.0, 3.4), layout="constrained")
for ax, name in zip(axes[:2], estimates, strict=True):
    bt.plot.section(cells, name, ax=ax, colorbar=False, vmin=0, vmax=4.5)
    map_axes(ax, f"{name.capitalize()} kriging")
fig.colorbar(axes[0].collections[0], ax=axes[:2], shrink=0.8, label="Thickness (m)")
limit = np.abs(difference).max()
bt.plot.section(cells, "difference", ax=axes[2], colorbar=False, cmap="RdBu", vmin=-limit, vmax=limit)
fig.colorbar(axes[2].collections[0], ax=axes[2], shrink=0.8, label="Universal - ordinary (m)")
map_axes(axes[2], "Difference")
save(fig, "kriging")

samples = bt.PointSet(xy, {"thickness": thickness, "weight": weights})
swaths = [
    bt.swath(samples, "thickness", 1000.0, axis="x", weights="weight"),
    bt.swath(cells, "ordinary", 1000.0, axis="x"),
    bt.swath(cells, "universal", 1000.0, axis="x"),
]
labels = ["Declustered holes", "Ordinary kriging", "Universal kriging"]
fig, ax = plt.subplots(figsize=(6.0, 3.4), layout="constrained")
bt.plot.swath(swaths, labels=labels, ax=ax)
ax.set(xlabel="Easting (m)", ylabel="Thickness (m)", title="Swath by easting")
save(fig, "swath")

# %% [markdown]
# Inside the drilled grid, both estimators match closely. Along the eastern edge of the lease, universal kriging
# carries the thinning trend outward and matches the easternmost borehole swath more closely than ordinary kriging.
#
# ## Global tonnage and uncertainty
#
# Assuming an in-situ bituminous coal density of 1.4 t/m³, compute deterministic kriged tonnes and compare them
# against 100 trend-conditioned sequential Gaussian simulations.

# %%
density = 1.4
cell_tonnes = estimates["universal"] * 100 * 100 * density
kriged = cell_tonnes.sum()

plane = trend.predict(xy)
pair = np.column_stack([plane, thickness])
scores = bt.StepwiseConditional().fit(pair, weights=weights).transform(pair)[:, 1]
directional = [bt.experimental_variogram(xy, scores, lag, max_lag, azimuth=a) for a in azimuths]
gaussian = bt.Variogram.fit_directional(directional, [(a, 0) for a in azimuths], "spherical").standardized()

sgs = bt.SGS(gaussian, search).fit(xy, thickness, weights=weights, trend=plane)
summary = sgs.simulate(cells, n=100, seed=7, trend=trend.predict(cells.coords))
tonnes = summary.realization_mean * area * density
p10, p50, p90 = np.quantile(tonnes, [0.1, 0.5, 0.9])
print(f"simulated total: P10 {p10 / 1e6:.1f} Mt, P50 {p50 / 1e6:.1f} Mt, P90 {p90 / 1e6:.1f} Mt")
print(f"kriged total: {kriged / 1e6:.1f} Mt, P10-P90 half-spread {(p90 - p10) / 2 / p50:.1%} of P50")
assert p10 <= kriged <= p90

fig, ax = plt.subplots(figsize=(6.0, 3.4), layout="constrained")
ax.hist(tonnes / 1e6, bins=20, color=LIGHT, edgecolor=GRAY)
for value, label, color in ((p10, "P10", GRAY), (p90, "P90", GRAY), (kriged, "Kriged", HIGHLIGHT)):
    ax.axvline(value / 1e6, color=color, lw=1.2)
    ax.text(value / 1e6, ax.get_ylim()[1], f" {label}", color=color, va="top", fontsize=8)
ax.set(xlabel="Coal in the lease (Mt)", ylabel="Realizations", title="Total tonnes over 100 simulations")
save(fig, "tonnes")

# %% [markdown]
# Simulated lease totals span 174.0 to 179.2 Mt from P10 to P90 (±1.5% around P50), bracketing the kriged 176.8 Mt.
# Because individual block errors average out across 7,202 cells, an uncertainty of 0.1 t/m³ in coal density shifts
# total tonnage more than geometric thickness uncertainty.
#
# ## Classification by drill spacing
#
# Classify cells at 450 m or closer as Measured, 700 m or closer as Indicated, and the remainder as Inferred, then
# remove isolated single-cell artifacts with a 3 x 3 majority filter. See the
# [validation and classification example](../../workflows/14-validation-and-classification/example_14.md) to add
# kriging slope and efficiency criteria.

# %%
spacing = bt.data_spacing(cells, xy, None)
rules = [("measured", {"spacing": ("<=", 450)}), ("indicated", {"spacing": ("<=", 700)})]
classes = bt.classify({"spacing": spacing}, rules, default="inferred")
classes = bt.smooth_classes(cells, classes, window=(3, 3, 1))
names = ["measured", "indicated", "inferred"]
for name in names:
    kept = classes == name
    print(
        f"{name:>9}: {kept.mean():5.1%} of lease, {cell_tonnes[kept].sum() / 1e6:5.1f} Mt, "
        f"mean {estimates['universal'][kept].mean():.2f} m"
    )

scheme = bt.Categories(names, colors=[ACCENT, "#9ebad6", LIGHT])
cells = cells.with_column("class", scheme.encode(classes))
fig, ax = plt.subplots(figsize=(7.0, 4.5), layout="constrained")
bt.plot.section(cells, "class", ax=ax, colorbar=False, scheme=scheme)
ax.scatter(*xy.T, s=3, color=INK)
bt.plot.category_legend(scheme, ax, loc="upper right", fontsize=8)
map_axes(ax, "Resource classes by drill spacing")
save(fig, "classes")
