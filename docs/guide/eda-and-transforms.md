# Exploratory analysis and transforms

Exploratory data analysis checks stationarity, sampling bias, extreme values, and multivariate relationships before you fit a spatial model. Transforms then map skewed, closed, or correlated variables onto scales required by kriging and simulation.

## Declustering preferential drilling

Exploration and grade-control programs drill denser grids in high-grade zones. Taking the unweighted mean of clustered samples overstates the deposit grade. Declustering assigns each sample a weight inversely proportional to local sample density so sparse areas count fairly.

<figure class="bt-figure">
--8<-- "svg/l02-cell-declustering.svg"
<figcaption><b>Figure 1.</b> Cell declustering divides the weight of each occupied cell equally among its samples and scans cell sizes across shifted origins.</figcaption>
</figure>

`boitatá` provides three declustering methods:

- `bt.cell_declustering`: scans candidate cell sizes averaged over multiple grid origins and selects the size minimizing (or maximizing) the weighted mean.
- `bt.polygon_declustering`: weights each sample by its Voronoi polygon area inside the data bounding box.
- `bt.weight_declustering`: sums the estimation weights each sample receives when estimating a target block model.

Use declustering weights in `bt.describe`, `bt.plot.histogram`, `bt.capping`, `bt.swath`, and `bt.NormalScore.fit`.

## Top cuts and contact analysis

Skewed distributions often contain a small fraction of extreme assays that can smear high grades across neighboring blocks. Use `bt.capping` or `bt.capping_report` to measure how much metal and variance each candidate cap removes, then inspect a log-probability plot with `bt.plot.probability` for breaks in the upper tail. Apply the chosen cap reproducibly with `bt.Capping(quantile=0.99)` or an explicit threshold.

Before deciding whether two adjacent geological units need hard or soft boundaries during estimation, run `bt.contact` to plot mean grade against distance from the contact. Sharp grade steps justify hard boundaries, while gradual transitions justify `bt.soft_boundary` estimation.

## Transform lifecycle

Every transform shares the same three-stage lifecycle as estimators and simulators: configure options in the constructor, call `fit` on samples, and apply `transform` and `inverse_transform`.

<figure class="bt-figure">
--8<-- "svg/g-lifecycle.svg"
<figcaption><b>Figure 2.</b> Transforms and estimators configure without data, learn parameters in <code>fit</code>, and apply them repeatedly without refitting.</figcaption>
</figure>

### Gaussian transforms

Simulation and multigaussian kriging require standard normal scores with mean 0 and variance 1. `bt.NormalScore` builds a rank-based lookup table honoring optional declustering weights and tail bounds (`tails=(min_val, max_val)`). Calling `fit_transform` breaks tied values (such as detection-limit spikes) randomly from `seed`, while `transform` maps equal values to one score. `bt.HermiteAnamorphosis` fits a continuous Hermite polynomial expansion used by the discrete Gaussian model and uniform conditioning.

<figure class="bt-figure">
--8<-- "svg/l02-normal-score.svg"
<figcaption><b>Figure 3.</b> The normal-score transform maps an arbitrary skewed distribution monotonically to a standard Gaussian distribution and back.</figcaption>
</figure>

### Compositional data

Multi-element oxide or mineral assays sum to a constant total (usually 100%). Raising one oxide forces others down, creating spurious negative correlations and allowing independent estimates to sum above 100%.

Close the parts with `bt.closure` (adding a remainder column when unassayed elements exist) and transform them to unconstrained Euclidean coordinates with `bt.ILR` (isometric log-ratio), `bt.CLR` (centered log-ratio), or `bt.ALR` (additive log-ratio). Back-transforming any estimated or simulated ILR vector guarantees strictly positive parts that sum exactly to the target total.

### Multivariate decorrelation and pipelines

When simulating correlated variables without fitting a full linear model of coregionalization, decorrelate them into independent Gaussian factors before simulating each factor separately:

- `bt.PPMT`: projection-pursuit multivariate transform for non-linear multivariate Gaussianization.
- `bt.MAF`: minimum/maximum autocorrelation factors that decorrelate variables at both lag zero and a chosen spatial lag.
- `bt.PCA`: linear principal components.
- `bt.StepwiseConditional`: sequential conditional Gaussianization for bivariate or trend-conditioned variables.

Chain cleaning steps (`DropNull`, `Replace`, `replace_below_detection`, `Clip`) and transforms inside `bt.Pipeline` so forward and inverse transformations stay in one reversible object.

See the [declustering and top cuts example](../examples/workflows/04-declustering-and-top-cuts/example_04.md) and the [transforms and compositions example](../examples/workflows/05-transforms-and-compositions/example_05.md).
