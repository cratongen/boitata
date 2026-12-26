# Transforms and compositions

Map skewed single-variable grades to Gaussian scores with `NormalScore`, and map eight-part mineral compositions
through isometric log-ratios (`ILR`) and projection-pursuit Gaussianization (`PPMT`) inside a reversible `Pipeline`.

<details><summary>Python</summary>

```python
import boitata as bt
import matplotlib.pyplot as plt
import numpy as np
from common import save
```

</details>

## Normal-score transform

`NormalScore` maps an arbitrary distribution to standard normal scores while honoring declustering weights.
`inverse_transform` recovers the original values.

<details><summary>Python</summary>

```python
metal = bt.datasets.clustered_metal_survey()
w = bt.cell_declustering(metal, "V", sizes=np.arange(2.5, 102.5, 2.5)).weights
ns = bt.NormalScore(tails=(0.0, metal["V"].max())).fit(metal["V"], weights=w)
scores = ns.transform(metal["V"])
recovered = ns.inverse_transform(scores)
print(
    f"weighted score mean {np.average(scores, weights=w):+.3f}, std {np.sqrt(np.average(scores**2, weights=w)):.3f}"
)
assert np.allclose(recovered, metal["V"], atol=1e-6)
```

</details>

```text
weighted score mean +0.003, std 0.990
```

## Compositional ILR and PPMT pipeline

Mineral assays sum to 100%, so raw correlations mix geology with the constant-sum closure. A sequential binary
partition turns the 8-part composition into 7 unconstrained ILR balances, and `PPMT` turns those balances into
independent standard Gaussian factors.

<details><summary>Python</summary>

```python
data = bt.datasets.porphyry_geometallurgy(deposit=1)["synthetic_drillholes"]
minerals = ["arcilla", "calcosina", "bornita", "calcopirita", "tenantita", "molibdenita", "pirita"]
names = ["clay", "chalcocite", "bornite", "chalcopyrite", "tennantite", "molybdenite", "pyrite", "rest"]
parts = np.column_stack([data[m] for m in minerals])
parts = np.column_stack([parts, 100.0 - parts.sum(axis=1)])
assert (parts > 0).all()
composition = bt.closure(parts, total=100.0)
samples = bt.PointSet(data.coords, dict(zip(names, composition.T, strict=True)))

signs = [
    [-1, 1, 1, 1, 1, -1, -1, -1],
    [0, 1, 1, -1, -1, 0, 0, 0],
    [0, 1, -1, 0, 0, 0, 0, 0],
    [0, 0, 0, 1, -1, 0, 0, 0],
    [1, 0, 0, 0, 0, -1, -1, 1],
    [1, 0, 0, 0, 0, 0, 0, -1],
    [0, 0, 0, 0, 0, 1, -1, 0],
]
balances = [f"ilr_{i + 1}" for i in range(7)]
pipe = bt.Pipeline(
    [
        ("ilr", bt.ILR(parts=names, basis=signs, total=100.0)),
        ("ppmt", bt.PPMT(iterations=40, seed=7), balances),
    ]
)
gaussian = pipe.fit_transform(samples)
back = pipe.inverse_transform(gaussian)
max_err = max(np.abs(back[n] - samples[n]).max() for n in names)
print(f"pipeline round-trip max error: {max_err:.2e} %")
assert max_err < 1e-6
```

</details>

```text
pipeline round-trip max error: 1.30e-10 %
```

## Correlation reduction and simplex plots

Off-diagonal correlations drop close to zero after `PPMT`, allowing independent simulation of each factor.

<details><summary>Python</summary>

```python
ilr = pipe.named_steps["ilr"].transform(samples)
raw_corr = bt.correlation(composition)
gauss_corr = bt.correlation(gaussian, columns=balances)
off_raw = np.abs(raw_corr[~np.eye(len(raw_corr), dtype=bool)]).mean()
off_gauss = np.abs(gauss_corr[~np.eye(len(gauss_corr), dtype=bool)]).mean()
print(f"mean |r| off diagonal: raw {off_raw:.2f} -> PPMT {off_gauss:.2f}")
assert off_gauss < 0.05

fig, axes = plt.subplots(1, 3, figsize=(12.6, 4.2), layout="constrained")
for ax, corr, labels, title in (
    (axes[0], raw_corr, names, "Raw percentages"),
    (axes[1], bt.correlation(ilr, columns=balances), balances, "ILR balances"),
    (axes[2], gauss_corr, [f"g{i + 1}" for i in range(7)], "After PPMT"),
):
    im = ax.imshow(corr, cmap="cividis", vmin=-1, vmax=1)
    ax.set_xticks(range(len(labels)), labels, rotation=90, fontsize=7)
    ax.set_yticks(range(len(labels)), labels, fontsize=7)
    ax.set_title(title)
fig.colorbar(im, ax=axes, shrink=0.8, label="Correlation")
save(fig, "correlations")

fig, (a, b) = plt.subplots(1, 2, figsize=(10.5, 4.4), layout="constrained")
bt.plot.ternary(samples, parts=["chalcocite", "chalcopyrite", "pyrite"], s=3, alpha=0.35, ax=a)
a.set_title("Sulfide subcomposition")
bt.plot.biplot(samples, parts=names, s=2, alpha=0.35, ax=b)
b.set_title("CLR biplot")
save(fig, "simplex")
```

</details>

```text
mean |r| off diagonal: raw 0.15 -> PPMT 0.03
```

![correlations](correlations.png)

![simplex](simplex.png)

Full script: [`example_05.py`](example_05.py)
