# Variography and search plans

A variogram quantifies how fast grade similarity decays with distance and direction. Kriging weights, simulation conditioning, and change-of-support factors all depend directly on the fitted variogram model and its aligned search ellipsoid.

## Experimental variograms

For a lag vector $h$, the experimental semivariogram averages half the squared difference across all sample pairs separated by approximately $h$:

$$\hat{\gamma}(h) = \frac{1}{2 N(h)} \sum_{i=1}^{N(h)} \left[ z(x_i) - z(x_i + h) \right]^2$$

Use `bt.experimental_variogram(samples, "V", lag, max_lag, azimuth=..., dip=..., tolerance=..., bandwidth=...)` to compute directional variograms. For drill holes, pass `holes="HOLE_ID"` with small lags (matching the composite length) to estimate the downhole nugget effect from closely spaced intervals along the same hole.

To detect principal continuity directions before choosing directional azimuths, compute a 2D `bt.variogram_map` or a 3D `bt.variogram_volume`. Check pair counts at every lag: noisy tail lags with few pairs or distances past half the domain extent should be excluded from fitting.

## Fitting anisotropic variogram models

Every valid `bt.Variogram` combines a non-negative `nugget` with one or more positive definite nested structures (`spherical`, `exponential`, `gaussian`, `cubic`, `linear`, `power`, `hole_effect`).

<figure class="bt-figure">
--8<-- "svg/l03-models.svg"
<figcaption><b>Figure 1.</b> Standard variogram shapes differ near the origin: spherical and exponential rise linearly, while Gaussian rises parabolically for smooth fields.</figcaption>
</figure>

Geometric anisotropy rotates the coordinate system by `(azimuth, dip, rake)` in degrees and scales the semi-major and minor ranges relative to the major range via `ratios=(semi/major, minor/major)`.

<figure class="bt-figure">
--8<-- "svg/l03-anisotropy.svg"
<figcaption><b>Figure 2.</b> An anisotropy ellipsoid aligns the major axis with strike or plunge, the semi-major axis across strike or down dip, and the minor axis across thickness.</figcaption>
</figure>

Fit directional experimental variograms jointly with `bt.Variogram.fit_directional`:

```python
azimuths = [0.0, 45.0, 90.0, 135.0]
curves = [bt.experimental_variogram(samples, "V", 10.0, 120.0, azimuth=a) for a in azimuths]
model = bt.Variogram.fit_directional(
    curves,
    [(a, 0.0) for a in azimuths],
    ["spherical", "spherical"],
    weighting="count/gamma",
)
```

Use `weighting="count/gamma"` when short lags matter most for kriging weights, and call `model.standardized()` to rescale a Gaussian normal-score variogram to a unit sill before simulation.

## Coregionalization and local anisotropy

When estimating or simulating two or more correlated variables jointly with `bt.Cokriging`, direct and cross variograms must share one positive semi-definite linear model of coregionalization (`bt.Coregionalization`). Compute all direct and cross curves in one call with `bt.experimental_variograms(samples, ["Cd", "Zn"], lag, max_lag)` and fit them with `bt.Coregionalization.fit`. Passing `intrinsic=True` fits a single shared correlation shape scaled by a covariance matrix, which scales cleanly to many variables.

For folded orebodies or curved veins where strike and dip rotate across the deposit, build a `bt.LocalAnisotropy` field from a guide grid, an implicit surface, or structural orientations. Pass `anisotropy=lva` to `experimental_variogram`, `local_variogram_parameters`, kriging estimators, and simulators so distances and search ellipses bend along the geological trend.

## Search plans and calibration

A `bt.Search` defines the neighborhood around each target block: ellipsoid `radius`, `rotation`, `ratios`, sample bounds (`min_samples`, `max_samples`), `max_per_hole`, and optional sector constraints (`octant=True` or `sectors=`).

<figure class="bt-figure">
--8<-- "svg/l04-search.svg"
<figcaption><b>Figure 1.</b> Ellipsoidal search neighborhoods align with the variogram anisotropy and limit samples per hole so one drill hole cannot dominate an estimate.</figcaption>
</figure>

Pass a list of `Search` objects to run multi-pass kriging: tight, well-informed searches fill core blocks on pass 1, while expanded passes estimate sparser fringe blocks. Inspect pass numbers and kriging efficiency with `predict(..., diagnostics=True)`, or compare candidate neighborhoods systematically with `bt.calibrate_search` and `bt.neighborhood_stats`.

See the [experimental variograms example](../examples/workflows/06-experimental-variograms/example_06.md) and the [coregionalization and anisotropy example](../examples/workflows/07-coregionalization-and-anisotropy/example_07.md).
