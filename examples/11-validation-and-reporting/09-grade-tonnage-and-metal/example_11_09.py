"""
# Grade-tonnage curves and the change in contained metal

[Compare two estimates](../../11-validation-and-reporting/08-compare-two-estimates/README.md) chose the ordinary kriging over the inverse distance
model of the metal survey. Management asks the next question: how much metal does that decision remove from the
resource? You build grade-tonnage curves for both models and for the true blocks, report tonnes, grade and metal
at a set of cutoffs, state the change in contained metal at the reporting cutoff, and check that the metal adds
up.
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
from common import ACCENT, HIGHLIGHT, INK, save

# %% [markdown]
# !!! learn "What you'll learn"
#     - What a grade-tonnage curve reports: tonnes, mean grade and metal above each cutoff.
#     - Why a smooth estimate reports more tonnes at a lower grade above a low cutoff.
#     - How to state a change in contained metal in absolute and relative terms, and check that it balances.
#
#     Prerequisites: [compare two estimates](../../11-validation-and-reporting/08-compare-two-estimates/README.md), which builds the two models.
#     [Result plots](../../11-validation-and-reporting/06-result-plots/README.md) documents `bt.plot.grade_tonnage`.
#
# ## The data
#
# The blocks are those of the previous tutorial: 26 × 30 blocks of 10 × 10 m. A grade-tonnage report needs tonnes,
# which the metal survey does not have, so two assumptions give them: a 10 m bench centered on the sample plane, and a
# density of 2.7 t/m³. Each block is then 10 × 10 × 10 m = 1 000 m³ and weighs 2 700 t. The metal survey's `V` is read
# as a grade in ppm (g/t), so tonnes × ppm gives grams of metal; the tables below divide by 10⁶ to report tonnes of
# metal.

# %%
samples = bt.datasets.clustered_metal_survey()
xy, v = samples.coords, samples["V"]
azimuths = np.arange(0, 180, 22.5)
directional = [bt.experimental_variogram(xy, v, 10.0, 120.0, azimuth=a) for a in azimuths]
model = bt.Variogram.fit_directional(
    directional, [(a, 0) for a in azimuths], ["spherical", "spherical"], weighting="count/gamma"
)
search = bt.Search(radius=80, max_samples=24, min_samples=4, rotation=model.rotation, ratios=(0.5, 1.0))
kriging = bt.BlockKriging(model, search, size=(10, 10), discretization=(5, 5, 1)).fit(xy, v)
inverse = bt.InverseDistance(search, power=2).fit(xy, v)

density = 2.7
blocks = bt.BlockModel(origin=(0.5, 0.5, -5.0), size=(10, 10, 10), count=(26, 30, 1))
truth = bt.datasets.clustered_metal_survey_exhaustive()["V"].reshape(300, 260)
blocks = blocks.with_columns(
    {
        "ok": kriging.predict(blocks),
        "id": inverse.predict(blocks),
        "truth": truth.reshape(30, 10, 26, 10).mean(axis=(1, 3)).ravel(),
    }
)
tonnes = 10 * 10 * 10 * density
print(blocks)
print(f"{blocks['ok'].size} blocks × {tonnes:,.0f} t = {blocks['ok'].size * tonnes:,.0f} t")

# %% [markdown]
# The true blocks are the averages of the exhaustive grid over each block. A real deposit has no such column; here
# it shows which model reports the right tonnes.
#
# !!! step "Step 1: One grade-tonnage curve"
#     For a cutoff \(c\), the tonnage is the sum of the tonnes of the blocks with grade ≥ \(c\), the mean grade is
#     their tonne-weighted average, and the metal is tonnage × mean grade. `grade_tonnage` computes this for a list
#     of cutoffs. `data=blocks` lets it read the column by name and use each block's volume as its weight;
#     `density` turns volume into tonnes.

# %%
cutoffs = np.arange(0, 1001, 25.0)
curve = bt.grade_tonnage("ok", cutoffs, density=density, data=blocks)
print(curve.column_names)
for row in zip(*(curve[c] for c in ("cutoff", "tonnage", "mean_grade", "metal"))):
    if row[0] in (0, 200, 400):
        cutoff, t, g, m = row
        print(f"cutoff {cutoff:3.0f} ppm: {t / 1e6:.3f} Mt at {g:.1f} ppm = {m / 1e6:.1f} t of metal")

# %% [markdown]
# ??? math "The math"
#     With block tonnes \(t_i\) and grades \(z_i\), for a cutoff \(c\):
#     \[ T(c) = \sum_{z_i \ge c} t_i, \qquad M(c) = \sum_{z_i \ge c} t_i z_i, \qquad \bar z(c) = M(c) / T(c). \]
#     At \(c = 0\) the metal is the whole model's, \(\sum_i t_i z_i\).
#
# !!! step "Step 2: All three models on one set of cutoffs"
#     `compare_models` repeats `grade_tonnage` for several columns of one block model (a dict names each one) and
#     adds each model's difference from a `reference`. The true blocks are the reference here, to see which model
#     is closer.

# %%
labels = {"truth": "True blocks", "ok": "Kriging", "id": "Inverse distance"}
columns = {label: name for name, label in labels.items()}
table = bt.compare_models(blocks, columns, cutoffs, reference="True blocks", density=density)


def at(table, name, cutoff):
    rows = (table["model"] == labels[name]) & (table["cutoff"] == cutoff)
    return {
        c: float(table[c][rows][0])
        for c in ("tonnage", "mean_grade", "metal", "tonnage_diff", "grade_diff", "metal_diff")
    }


print(
    f"{'cutoff':>6} {'model':>16} {'kt':>7} {'V ppm':>6} {'metal t':>8}   vs truth: {'t':>6} {'grade':>6} {'metal':>6}"
)
for cutoff in (0, 100, 200, 300, 400, 425, 600):
    for name, label in labels.items():
        r = at(table, name, cutoff)
        print(
            f"{cutoff:6.0f} {label:>16} {r['tonnage'] / 1e3:7.1f} {r['mean_grade']:6.1f} {r['metal'] / 1e6:8.1f}"
            f"             {r['tonnage_diff']:+6.1%} {r['grade_diff']:+6.1%} {r['metal_diff']:+6.1%}"
        )

# %% [markdown]
# Read the kriging rows against the truth. At 100 and 200 ppm kriging reports 4.9 % and 8.8 % too many tonnes at a
# grade 2.5 % and 5.2 % too low; the metal is off by 2.3 % and 3.1 %, because the two errors partly cancel.
# From 425 ppm up kriging reports too few tonnes (−2.1 % at 425, −19.2 % at 600). Figure 1 shows why.
#
# <figure class="bt-figure">
# --8<-- "svg/w2-smoothing-cutoff.svg"
# <figcaption><b>Figure 1.</b> Two grade distributions with the same mean; the smoothed one is narrower (standard
# deviation 0.6 of the true one). At a cutoff half a standard deviation below the mean, the smoothed estimate puts
# 80 % of the tonnes above cutoff against 69 % for the truth, and their mean grade drops from 0.51 to 0.21 standard
# deviations above the mean. At cutoffs well above the mean, the narrow distribution loses tonnes as
# well.</figcaption>
# </figure>
#
# !!! key "Key idea"
#     Estimation averages neighboring samples, so estimated blocks vary less than true blocks. Above a low cutoff,
#     a smooth model lifts waste blocks over the cutoff, adding tonnes and diluting the grade. Above a high cutoff, it pulls the rich blocks down under it and loses tonnes. Tonnage and grade move in
#     opposite directions at low cutoffs, so the error in metal is smaller than the error in tonnes.
#
# !!! step "Step 3: Draw the curves"
#     `bt.plot.grade_tonnage` draws the `compare_models` table: tonnage solid on the left axis, mean grade
#     dashed on the right, one color per model. Metal above cutoff is a third curve worth its own panel.

# %%
fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.2), layout="constrained")
with plt.rc_context({"axes.prop_cycle": plt.cycler(color=[INK, ACCENT, HIGHLIGHT])}):
    bt.plot.grade_tonnage(table, ax=a)
a.set(xlabel="Cutoff V (ppm)", ylabel="Tonnage above cutoff (t)", title="Tonnage and grade above cutoff")
for name, color in (("truth", INK), ("ok", ACCENT), ("id", HIGHLIGHT)):
    rows = table["model"] == labels[name]
    b.plot(cutoffs, table["metal"][rows] / 1e6, color=color, label=labels[name])
b.axvline(200, color="gray", lw=0.8, ls="--")
b.set(xlabel="Cutoff V (ppm)", ylabel="Metal above cutoff (t)", title="Contained metal above cutoff")
b.legend()
save(fig, "grade_tonnage")

# %% [markdown]
# !!! step "Step 4: The change in contained metal at the reporting cutoff"
#     The resource is reported above 200 ppm (the dashed line). Replacing the inverse distance model by the
#     kriging changes the reported numbers as follows.

# %%
report = 200
old, new, true = (at(table, name, report) for name in ("id", "ok", "truth"))
for key, unit, scale in (("tonnage", "kt", 1e3), ("mean_grade", "ppm", 1), ("metal", "t", 1e6)):
    change = new[key] - old[key]
    print(
        f"{key:>10}: inverse distance {old[key] / scale:8.1f}, kriging {new[key] / scale:8.1f} {unit:>3}, "
        f"change {change / scale:+8.1f} {unit} ({change / old[key]:+.1%}); truth {true[key] / scale:8.1f}"
    )

# %% [markdown]
# Switching to kriging removes 226.8 kt (−15.1 %), 2.5 ppm of grade (−0.6 %) and 96.6 t of metal (−15.6 %).
# Kriging's 521.7 t is still 3.1 % above the true 505.9 t; inverse distance was 22.2 % above it. At cutoff 0, where
# no block is selected out, inverse distance holds 16.4 % more metal than the truth, against 1.7 % for
# kriging: most of its excess is the clustering bias of the previous tutorial.
#
# !!! pitfall "Pitfall: quoting only the tonnage change"
#     "Kriging loses 15.1 % of the tonnes" is not the metal change, which is 15.6 % here. Tonnage alone can
#     get the sign wrong: at 400 ppm kriging reports 1.5 % more tonnes than the truth but 5.4 % less metal.
#     Report tonnes, grade and metal together, each in absolute and relative terms.
#
# !!! check "Check before you move on"
#     Metal must balance three ways: the reported metal equals tonnage × mean grade at every cutoff; at cutoff 0 it
#     equals block tonnes × grade summed over all blocks; and above the reporting cutoff it equals the same sum over
#     the blocks at or above the cutoff.

# %%
for name, label in labels.items():
    rows = table["model"] == label
    t, g, m = (table[c][rows] for c in ("tonnage", "mean_grade", "metal"))
    above = ~np.isnan(g)
    assert np.allclose(m[above], t[above] * g[above])
    grade = blocks[name]
    total = (tonnes * grade).sum()
    selected = (tonnes * grade[grade >= report]).sum()
    assert np.isclose(m[0], total) and np.isclose(at(table, name, report)["metal"], selected)
    print(
        f"{label:>16}: metal at cutoff 0 {m[0] / 1e6:5.1f} t = sum over blocks {total / 1e6:5.1f} t; "
        f"above {report} ppm {selected / 1e6:5.1f} t in {(grade >= report).sum()} blocks"
    )

# %% [markdown]
# All three models balance: for kriging, 598.9 t in the whole model, 521.7 t of it in the 472 blocks above
# 200 ppm. A metal figure that does not balance usually means blocks without a grade (null) were counted in the
# tonnes, or the density was applied twice.
#
# ## The decision
#
# Report the kriging: 1 274.4 kt at 409.4 ppm, 521.7 t of metal above 200 ppm. The change from the scoping
# model is −96.6 t of metal (−15.6 %), which the clustering bias found in [compare two estimates](../../11-validation-and-reporting/08-compare-two-estimates/README.md)
# explains. The remaining smoothing (too many tonnes at too low a grade at this cutoff) is a change-of-support
# problem: the [discrete Gaussian model](../../09-estimation/16-discrete-gaussian-model/README.md) and
# [uniform conditioning](../../09-estimation/17-uniform-conditioning/README.md) estimate the tonnage a
# selective mining unit would recover.
