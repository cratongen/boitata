# Multivariate simulation

`MultivariateSimulation` cosimulates correlated grades through independent factors. It fits a multivariate
transform ([multivariate transforms](../../06-transforms/05-multivariate-transforms/README.md)), simulates each factor with its own variogram and seed, and back-transforms each
realization at the nodes, before any averaging to blocks. The grades here are log chalcocite and log tennantite of
porphyry 1, through PPMT and, for contrast, PCA.

<details><summary>Python</summary>

```python
import boitata as bt
import matplotlib.pyplot as plt
import numpy as np
from common import ACCENT, save

data = bt.datasets.porphyry_geometallurgy(deposit=1)["synthetic_drillholes"]
coords = data.coords
pair = np.log(np.column_stack([data["calcosina"], data["tenantita"]]))
names = ["Log chalcocite (%)", "Log tennantite (%)"]
logs = bt.PointSet(coords, {"chalcocite": pair[:, 0], "tennantite": pair[:, 1]})
weights = bt.cell_declustering(coords, pair[:, 0], cell_size=50.0).weights
print(f"{len(pair)} composites, correlation {np.corrcoef(pair.T)[0, 1]:.2f}")
```

</details>

```text
7213 composites, correlation 0.12
```

Each factor gets the omnidirectional variogram of its scores; turning bands simulate 20 realizations on 25 m nodes.
50 m cells decluster the statistics of the data. `fit` takes the variables as an array or, as here, as column names
of a `PointSet`.

<details><summary>Python</summary>

```python
lo, hi = map(np.array, data.bounds)
count = np.ceil((hi - lo) / (100, 100, 50)).astype(int)
blocks = bt.BlockModel(origin=tuple(lo), size=(100, 100, 50), count=tuple(count))
nodes = bt.BlockModel(origin=tuple(lo), size=(25, 25, 25), count=tuple(count * (4, 4, 2)))
search = bt.Search(radius=250, max_samples=16)

runs = {}
for name, transform in {"PPMT": bt.PPMT(seed=7), "PCA": bt.PCA(standardize=True)}.items():
    f = transform.fit_transform(pair, weights=weights)
    variograms = [bt.experimental_variogram(coords, f[:, j], 25.0, 300.0).fit("spherical") for j in range(2)]
    simulation = bt.MultivariateSimulation(transform, [bt.TurningBands(v, search=search) for v in variograms])
    runs[name] = simulation.fit(logs, ["chalcocite", "tennantite"], weights=weights)
reals = {
    name: [s.realizations for s in sim.simulate(nodes, n=20, seed=1, keep=True)] for name, sim in runs.items()
}
print(f"{len(nodes.coords)} nodes, 20 realizations")
```

</details>

```text
33696 nodes, 20 realizations
```

Both keep the correlation, the only dependence a linear rotation carries. PPMT also keeps the declustered
histograms and honors the composites. PCA factors depart from Gaussian, so simulating them as Gaussian shortens
the upper tail of chalcocite and puts high chalcocite with high tennantite twice as often.

<details><summary>Python</summary>

```python
def weighted_quantiles(values, weights, qs):
    order = np.argsort(values)
    cum = np.cumsum(weights[order]) / weights.sum()
    return values[order][np.searchsorted(cum, qs)]


qs = [0.1, 0.5, 0.9]
high = np.quantile(pair, 0.8, axis=0)
cov = np.cov(pair.T, aweights=weights)
rows = [
    (
        "data",
        cov[0, 1] / np.sqrt(cov[0, 0] * cov[1, 1]),
        *weighted_quantiles(pair[:, 0], weights, qs),
        *weighted_quantiles(pair[:, 1], weights, qs),
        np.average((pair > high).all(axis=1), weights=weights),
    )
]
for name, (a, b) in reals.items():
    r = np.mean([np.corrcoef(x, y)[0, 1] for x, y in zip(a, b)])
    rows.append((name, r, *np.quantile(a, qs), *np.quantile(b, qs), np.mean((a > high[0]) & (b > high[1]))))
print(f"{'':6}{'r':>6}{'chalcocite q10, q50, q90':>27}{'tennantite q10, q50, q90':>27}{'both > q80':>12}")
for name, r, *q, both in rows:
    cc, tn = (", ".join(f"{v:.2f}" for v in part) for part in (q[:3], q[3:]))
    print(f"{name:6}{r:6.2f}{cc:>27}{tn:>27}{both:12.3f}")

at_data = runs["PPMT"].simulate(coords[:500], n=5, seed=2)
error = max(np.abs(s.mean - pair[:500, j]).max() + s.std.max() for j, s in enumerate(at_data))
print(f"PPMT at 500 composites: largest departure from the data {error:.1e}")
```

</details>

```text
           r   chalcocite q10, q50, q90   tennantite q10, q50, q90  both > q80
data    0.11        -7.60, -6.07, -2.44        -7.60, -7.60, -4.12       0.055
PPMT    0.14        -7.60, -6.13, -2.46        -7.60, -7.60, -4.36       0.058
PCA     0.11        -7.74, -5.74, -2.78        -8.40, -6.91, -4.57       0.092
PPMT at 500 composites: largest departure from the data 3.0e-07
```

One realization of each: PPMT rebuilds the L-shaped cloud of the data; PCA spreads a rotated square over it,
reaching below the lowest assays and into the corner the data leave empty.

<details><summary>Python</summary>

```python
pick = np.random.default_rng(0).choice(len(nodes.coords), 3000, replace=False)
fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), layout="constrained", sharex=True, sharey=True)
panels = [(pair[:, 0], pair[:, 1], "Data")] + [
    (a[0][pick], b[0][pick], name) for name, (a, b) in reals.items()
]
for ax, (x, y, title) in zip(axes, panels):
    ax.scatter(x, y, s=2, color=ACCENT, alpha=0.3, linewidths=0)
    ax.set(xlabel=names[0], title=title)
axes[0].set_ylabel(names[1])
save(fig, "simulated")
```

</details>

![simulated](simulated.png)

At block support, `blocks=` averages each realization after the back-transform. The transform is nonlinear, so
averaging the factors would give other values. The blocks here are 100 × 100 × 50 m.

<details><summary>Python</summary>

```python
by_block = runs["PPMT"].simulate(nodes, n=20, seed=1, keep=True, blocks=blocks)
for j, s in enumerate(by_block):
    print(
        f"{names[j]}: variance {reals['PPMT'][j].var(axis=1).mean():.2f} at nodes, "
        f"{s.realizations.var(axis=1).mean():.2f} in {s.realizations.shape[1]} blocks"
    )
```

</details>

```text
Log chalcocite (%): variance 3.95 at nodes, 1.17 in 1053 blocks
Log tennantite (%): variance 2.35 at nodes, 0.58 in 1053 blocks
```

## Missing variables

If a variable is missing in some composites, `fit(..., impute=True)` fills them with a fresh draw of
`GaussianImputer` ([imputation](../../06-transforms/06-imputation/README.md)) in each realization, so the uncertainty of the missing values reaches the
realizations. Here every other hole hides its tennantite; the transform and the factor variograms come from the
complete composites.

<details><summary>Python</summary>

```python
hidden = data["DHID"] % 2 == 0
holed = pair.copy()
holed[hidden, 1] = np.nan
f = bt.PPMT(seed=7).fit_transform(pair[~hidden], weights=weights[~hidden])
variograms = [
    bt.experimental_variogram(coords[~hidden], f[:, j], 25.0, 300.0).fit("spherical") for j in range(2)
]
simulation = bt.MultivariateSimulation(
    bt.PPMT(seed=7), [bt.TurningBands(v, search=search) for v in variograms]
)
simulation.fit(coords, holed, weights=weights, impute=True)
a, b = (s.realizations for s in simulation.simulate(nodes, n=20, seed=1, keep=True))
r = np.mean([np.corrcoef(x, y)[0, 1] for x, y in zip(a, b)])
print(f"{hidden.sum()} of {len(pair)} composites miss tennantite")
print(f"r {r:.2f}, tennantite q10, q50, q90: " + ", ".join(f"{v:.2f}" for v in np.quantile(b, qs)))
```

</details>

```text
3586 of 7213 composites miss tennantite
r 0.13, tennantite q10, q50, q90: -7.60, -7.60, -4.66
```

## A trend

A trend known at every node can steer each variable. `fit(..., trend=)` takes one trend column per variable at the
data, and `None` for a variable that has none. The window here is 2 km, wide enough that every block of this model
has composites in it. Each trended variable is normal-scored within `classes`
equal-probability classes of its own trend, the stepwise conditional transform SGS uses
([simulation with a trend](../../10-simulation/04-simulation-with-trend/README.md)),
and the joint transform runs on those trend-free scores. The factor variograms are the variograms of that
transform. `simulate(..., trend=)` puts each variable's trend back at each node, after the back-transform and
before any averaging to blocks.

<details><summary>Python</summary>

```python
classes = 8
windows = [
    bt.MovingAverage(bt.Search(radius=2_000, max_samples=80)).fit(coords, pair[:, j]) for j in range(2)
]
trends = [window.predict(coords) for window in windows]
free = []
for trend, column in zip(trends, pair.T):
    both = np.column_stack([trend, column])
    free.append(bt.StepwiseConditional(classes=classes).fit(both, weights=weights).transform(both)[:, 1])
free = np.column_stack(free)
f = bt.PPMT(seed=7).fit_transform(free, weights=weights)
variograms = [bt.experimental_variogram(coords, f[:, j], 25.0, 300.0).fit("spherical") for j in range(2)]
with_trend = bt.MultivariateSimulation(
    bt.PPMT(seed=7), [bt.TurningBands(v, search=search) for v in variograms], classes=classes
).fit(logs, ["chalcocite", "tennantite"], weights=weights, trend=trends)
node_trends = [window.predict(nodes) for window in windows]
a, b = (s.realizations for s in with_trend.simulate(nodes, n=8, seed=3, keep=True, trend=node_trends))
r = np.mean([np.corrcoef(x, y)[0, 1] for x, y in zip(a, b)])
print(f"correlation {r:.2f}, data {np.corrcoef(pair.T)[0, 1]:.2f}")
for name, column, trend, at, reals in zip(names, pair.T, trends, node_trends, (a, b)):
    edges = np.quantile(trend, [0.25, 0.5, 0.75])
    at_data, at_nodes = np.digitize(trend, edges), np.digitize(at, edges)
    print(name)
    print(f"{'':<16}{'data':>8}{'simulated':>12}")
    for k in range(4):
        data_mean = np.average(column[at_data == k], weights=weights[at_data == k])
        print(f"{f'quartile {k + 1}':<16}{data_mean:8.2f}{reals[:, at_nodes == k].mean():12.2f}")
at_data = with_trend.simulate(coords[:300], n=3, seed=4, trend=[t[:300] for t in trends])
error = max(np.abs(s.mean - pair[:300, j]).max() for j, s in enumerate(at_data))
print(f"at 300 composites: largest departure from the data {error:.1e}")
```

</details>

```text
correlation 0.09, data 0.12
Log chalcocite (%)
                    data   simulated
quartile 1         -6.84       -6.79
quartile 2         -6.05       -6.08
quartile 3         -5.27       -5.28
quartile 4         -3.70       -3.81
Log tennantite (%)
                    data   simulated
quartile 1         -7.46       -7.47
quartile 2         -7.19       -7.27
quartile 3         -6.70       -6.89
quartile 4         -5.49       -5.78
at 300 composites: largest departure from the data 6.0e-06
```

The simulated correlation, 0.07, is lower than the 0.12 of the composites. Each quartile of the trend keeps the
declustered mean of its assays, and at the composites the back-transform returns the assays.

Full script: [`example_10_05.py`](example_10_05.py)
