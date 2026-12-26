# Drill holes and compositing

Audit collar, survey, and interval tables, desurvey hole trajectories, merge assays with lithology, and build
equal-length composites that balance metal across geological contacts.

<details><summary>Python</summary>

```python
import boitata as bt
import matplotlib.pyplot as plt
import numpy as np
from common import ACCENT, GRAY, LIGHT, save

data = bt.datasets.stacked_sulphide_lenses()
collars, surveys, assays, lithology = data["collars"], data["surveys"], data["assays"], data["lithology"]
grades = ["ZN_PCT", "PB_PCT", "CU_PCT", "AG_GPT", "AU_GPT"]
```

</details>

## Audit and merge intervals

`check_drillholes` inspects collar, survey, and interval integrity before desurveying. `merge_intervals` splits
assays and logged lithology at every boundary so each sub-interval carries both its grades and rock code.

<details><summary>Python</summary>

```python
report = bt.check_drillholes(collars, surveys, assays)
print(report)

intervals = bt.merge_intervals(assays, lithology)
dh = bt.Drillholes(collars, surveys, intervals)
print(f"{assays.num_rows} assays + {lithology.num_rows} lithology rows -> {intervals.num_rows} merged rows")
print(dh)
```

</details>

```text
({'collar': Table(289 rows × 7 columns), 'survey': Table(4496 rows × 9 columns), 'intervals': Table(19247 rows × 9 columns)}, Table(25 rows × 4 columns), Table(0 rows × 7 columns))
19247 assays + 2239 lithology rows -> 20095 merged rows
Drillholes  289 holes, 20,095 intervals
  bounds  x 11748.7 to 12947.7, y 29206.5 to 30522.9, z -275.4 to 394.8
  interval columns
  column   type     unit   nulls    min    mean    max
  HOLE_ID  str                 0  289 unique: DD0001, DD0002, DD0003, …
  FROM     float64             0      0   299.2  867.8
  TO       float64             0   2.25   305.2  869.8
  ZN_PCT   float64           848  0.005  0.6747  39.68
  PB_PCT   float64           848  0.001  0.2712     24
  CU_PCT   float64           848      0  0.1322  8.295
  AG_GPT   float64           848      0    6.86  520.4
  AU_GPT   float64         5,876      0  0.1512  9.995
  DENSITY  float64        18,874   2.82   3.245    4.8
  LITH     str                 0  8 unique: OB, VCL, FWV, …
```

## Domain-constrained compositing

`composite` cuts holes into 2 m supports while restarting at every `LITH` contact. Unsampled rock is never counted
as zero; each grade returns a paired `<grade>_length` column recording the assayed length inside the composite.

<details><summary>Python</summary>

```python
composites = dh.composite(2.0, grades, domain="LITH")
merged_tails = dh.composite(2.0, grades, domain="LITH", residual="merge")
runs = dh.composite(None, grades, domain="LITH")
majority = dh.composite(2.0, grades, categories=["LITH"])

partial = composites["ZN_PCT_length"] < composites["length"] - 1e-9
no_au = np.isnan(composites["AU_GPT"])
print(f"{len(composites)} composites, {partial.sum()} partial Zn, {no_au.sum()} missing Au (RC holes)")

raw_len = assays["TO"] - assays["FROM"]
fig, ax = plt.subplots(figsize=(6.4, 3.4), layout="constrained")
bins = np.arange(0, 3.0, 0.125)
ax.hist(raw_len, bins, color=LIGHT, edgecolor=GRAY, lw=0.5, label="Raw assays")
ax.hist(composites["length"], bins, histtype="step", color=ACCENT, lw=1.6, label="2 m composites")
ax.set(title="Sample support before and after compositing", xlabel="Length (m)", ylabel="Count")
ax.legend(loc="upper left")
save(fig, "lengths")
```

</details>

```text
16864 composites, 222 partial Zn, 2578 missing Au (RC holes)
```

![lengths](lengths.png)

## Metal balance check

Summing `grade * <grade>_length` across composites reproduces the raw assay metal sum to floating-point precision
whenever short tails are kept or merged.

<details><summary>Python</summary>

```python
def metal(grade, length):
    return float(np.nansum(grade * length))


assayed = {g: metal(assays[g], raw_len) for g in grades}
modes = {
    "2 m keep": composites,
    "2 m merge": merged_tails,
    "lithology runs": runs,
    "2 m majority LITH": majority,
}
print(f"{'mode':<20}{'Zn metal':>10}{'rel err':>10}")
for name, comp in modes.items():
    zn_m = metal(comp["ZN_PCT"], comp["ZN_PCT_length"])
    err = zn_m / assayed["ZN_PCT"] - 1.0
    print(f"{name:<20}{zn_m:10.1f}{err:+10.1e}")
    for g in grades:
        assert abs(metal(comp[g], comp[f"{g}_length"]) / assayed[g] - 1.0) < 1e-9, (name, g)
print("all five grades balance within 1e-9")
```

</details>

```text
mode                  Zn metal   rel err
2 m keep               19829.1  +0.0e+00
2 m merge              19829.1  -2.2e-16
lithology runs         19829.1  +0.0e+00
2 m majority LITH      19829.1  +0.0e+00
all five grades balance within 1e-9
```

Full script: [`example_02.py`](example_02.py)
