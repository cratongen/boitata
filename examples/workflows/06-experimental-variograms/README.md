# Experimental variograms and fitting

Find principal continuity directions with a 2D variogram map, compute directional experimental variograms, estimate
a downhole nugget from drill holes, and fit an anisotropic nested variogram model.

<details><summary>Python</summary>

```python
import boitata as bt
import matplotlib.pyplot as plt
import numpy as np
from common import ACCENT, GRAY, HIGHLIGHT, save

samples = bt.datasets.clustered_metal_survey()
```

</details>

## Variogram map and directional fitting

`variogram_map` reveals the orientation of longest continuity before you choose directional azimuths.
`Variogram.fit_directional` fits one nested model jointly across all eight directions.

<details><summary>Python</summary>

```python
vmap = bt.variogram_map(samples, "V", 10.0, 120.0)
azimuths = np.arange(0.0, 180.0, 22.5)
curves = [bt.experimental_variogram(samples, "V", 10.0, 120.0, azimuth=a) for a in azimuths]
model = bt.Variogram.fit_directional(
    curves, [(a, 0.0) for a in azimuths], ["spherical", "spherical"], weighting="count/gamma"
)
print(model)
assert model.ratios[0] < 0.7

major = model.rotation[0]
fig = plt.figure(figsize=(10.2, 4.0), layout="constrained")
a = fig.add_subplot(1, 2, 1, projection="polar")
theta = np.radians(np.r_[vmap.angles, vmap.angles + 180.0, vmap.angles[0]])
radii = np.r_[vmap.ranges, vmap.ranges, vmap.ranges[0]]
a.plot(theta, radii, color=ACCENT, lw=1.6)
a.fill(theta, radii, color=ACCENT, alpha=0.15)
a.set_title("Variogram map range rose (m)")
b = fig.add_subplot(1, 2, 2)
for az, color in ((major, ACCENT), (major + 90.0, HIGHLIGHT)):
    exp = bt.experimental_variogram(samples, "V", 10.0, 120.0, azimuth=az)
    bt.plot.variogram(exp, variogram=model, direction=(az, 0.0), ax=b, color=color, label=f"N{az % 180:.0f}°")
b.set(title="Directional fit", xlabel="Lag distance (m)", ylabel="γ(h) (ppm²)")
b.legend(loc="lower right")
save(fig, "variogram-fit")
```

</details>

```text
Variogram  sill 77883.8, 2 structures
  rotation  azimuth 0.4999°, dip 0°, rake 0°
  ratios    semi/major 0.3379, minor/major 1
  structure     sill  major   semi  minor
  nugget      4478.7
  spherical    22303  14.04  4.743  14.04
  spherical  51102.1  117.6  39.74  117.6
```

![variogram-fit](variogram-fit.png)

## Downhole nugget from drill holes

Close sample pairs along drill holes pin the nugget effect better than widely spaced horizontal pairs. Pass
`holes="HOLE_ID"` to restrict pairs to the same hole.

<details><summary>Python</summary>

```python
laterite = bt.datasets.nickel_laterite_profile()
intervals = bt.merge_intervals(laterite["assays"], laterite["horizons"])
dh = bt.Drillholes(laterite["collars"], laterite["surveys"], intervals)
sap = dh.composite(1.0, ["NI_PCT"], domain="HORIZON").filter(
    dh.composite(1.0, ["NI_PCT"], domain="HORIZON")["HORIZON"] == "SAP"
)

downhole = bt.experimental_variogram(sap, "NI_PCT", lag=1.0, max_lag=12.0, holes="HOLE_ID")
down_model = downhole.fit("spherical")
print(
    f"saprolite Ni downhole: nugget {down_model.nugget:.4f}, "
    f"total sill {down_model.sill:.4f}, nugget ratio {down_model.nugget / down_model.sill:.0%}"
)
assert 0.0 <= down_model.nugget < down_model.sill

fig, ax = bt.plot.variogram(downhole, variogram=down_model, color=ACCENT)
ax.axhline(down_model.nugget, color=GRAY, ls="--", lw=1.0, label=f"Nugget ({down_model.nugget:.3f})")
ax.set(title="Downhole Ni variogram (saprolite)", xlabel="Downhole lag (m)", ylabel="γ(h) (%²)")
ax.legend(loc="lower right")
save(fig, "downhole")
```

</details>

```text
saprolite Ni downhole: nugget 0.0442, total sill 0.7090, nugget ratio 6%
```

![downhole](downhole.png)

Full script: [`example_06.py`](example_06.py)
