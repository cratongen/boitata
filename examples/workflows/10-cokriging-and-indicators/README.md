# Cokriging and indicator kriging

Estimate cadmium with collocated cokriging informed by denser zinc assays, then estimate full local conditional
distributions with multiple indicator kriging (MIK) and score accuracy on held-out validation samples.

<details><summary>Python</summary>

```python
import boitata as bt
import matplotlib.pyplot as plt
import numpy as np
from common import ACCENT, GRAY, HIGHLIGHT, INK, save

soil = bt.datasets.topsoil_metals()
train, test = soil["prediction"], soil["validation"]
xy, cd, zn = train.coords, train["Cd"], train["Zn"]
truth = test["Cd"]
lag, max_lag = 0.1, 1.5
search = bt.Search(radius=1.5, max_samples=24, min_samples=4)
```

</details>

## Collocated cokriging against ordinary kriging

Fit a two-variable coregionalization for Cd and Zn, then predict Cd at validation locations where Zn is known.

<details><summary>Python</summary>

```python
ok_var = bt.experimental_variogram(xy, cd, lag, max_lag).fit("spherical")
ok_est = bt.OrdinaryKriging(ok_var, search).fit(train, "Cd").predict(test)

exp_set = bt.experimental_variograms(train, ["Cd", "Zn"], lag, max_lag)
lmc = bt.Coregionalization.fit(exp_set, ["spherical", "spherical"])
ck = bt.Cokriging(lmc, search, means=[cd.mean(), zn.mean()])
ck.fit(np.vstack([xy, xy]), np.r_[cd, zn], [0] * len(cd) + [1] * len(zn))
ck_est = ck.predict(test, collocated={1: test["Zn"]})

ok_rmse = bt.compare(ok_est, truth)["rmse"]
ck_rmse = bt.compare(ck_est, truth)["rmse"]
print(f"validation RMSE (mg/kg): ordinary kriging {ok_rmse:.3f}, collocated cokriging {ck_rmse:.3f}")
assert ck_rmse < ok_rmse
```

</details>

```text
validation RMSE (mg/kg): ordinary kriging 0.764, collocated cokriging 0.649
```

## Multiple indicator kriging

MIK kriges binary indicators at nine decile thresholds, corrects order-relation violations, and returns the E-type
mean, exceedance probabilities, and conditional quantiles.

<details><summary>Python</summary>

```python
weights = bt.cell_declustering(xy, cd).weights
deciles = np.quantile(cd, np.linspace(0.1, 0.9, 9))
ind_models = [
    bt.experimental_variogram(xy, (cd <= t).astype(float), lag, max_lag).fit("spherical") for t in deciles
]
limit = 0.8
mik = bt.MultipleIndicatorKriging(ind_models, search, deciles, tails=(0.0, cd.max())).fit(
    xy, cd, weights=weights
)
summary = mik.predict(test, cutoffs=[limit], quantiles=[0.1, 0.5, 0.9])
cv = mik.cross_validate()

mik_rmse = bt.compare(summary.mean, truth)["rmse"]
inside = np.mean((truth >= summary.quantile_values[:, 0]) & (truth <= summary.quantile_values[:, 2]))
print(f"MIK validation E-type RMSE {mik_rmse:.3f} mg/kg, 10-90% coverage {inside:.0%}")
print(f"MIK cross-validation goodness {cv.goodness:.3f}, mean Brier {cv.brier.mean():.3f}")
assert 0.65 <= inside <= 0.95
assert cv.goodness > 0.85

order = np.argsort(summary.mean)
fig, (a, b) = plt.subplots(1, 2, figsize=(9.8, 3.8), layout="constrained")
sorted_cd = np.sort(cd)
cumulative = np.cumsum(weights[np.argsort(cd)]) / weights.sum()
a.step(sorted_cd, cumulative, where="post", color=GRAY, lw=1.0, label="Declustered global")
for idx, color, label in ((order[0], ACCENT, "Lowest E-type"), (order[-1], HIGHLIGHT, "Highest E-type")):
    a.plot(
        deciles, summary.cdf[idx], "o-", color=color, ms=3, lw=1.1, label=f"{label} (true {truth[idx]:.2f})"
    )
a.axvline(limit, color=INK, lw=0.7, ls=":")
a.set(xlabel="Cd (mg/kg)", ylabel="P(Cd ≤ z)", title="MIK conditional distributions", xlim=(0, 4))
a.legend(fontsize=8, loc="lower right")

p = np.linspace(0, 1, 51)
b.plot([0, 1], [0, 1], color=GRAY, ls="--", lw=1.0)
b.plot(p, cv.accuracy(p), color=ACCENT, lw=1.5, label=f"MIK (goodness {cv.goodness:.2f})")
b.set(
    xlabel="Probability interval p", ylabel="Fraction inside interval", title="Cross-validation accuracy plot"
)
b.set_aspect("equal")
b.legend(loc="upper left")
save(fig, "mik-and-cokriging")
```

</details>

```text
MIK validation E-type RMSE 0.744 mg/kg, 10-90% coverage 80%
MIK cross-validation goodness 0.948, mean Brier 0.157
```

![mik-and-cokriging](mik-and-cokriging.png)

Full script: [`example_10.py`](example_10.py)
