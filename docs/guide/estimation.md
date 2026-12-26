# Estimation and recoverable resources

Kriging computes the minimum-variance unbiased linear estimate at each point or block using the spatial covariance from the variogram. Recoverable-resource methods then account for the support difference between large estimated panels and smaller selective mining units (SMUs).

## How kriging assigns weights

Unlike inverse-distance weighting, kriging accounts for both sample-to-target distance and sample-to-sample redundancy. Clustered samples share weight (declustering), and a close sample screens a more distant sample sitting directly behind it.

<figure class="bt-figure">
--8<-- "svg/l04-smoothing.svg"
<figcaption><b>Figure 1.</b> Kriging honors data values at sample locations and smooths between them, reducing variance relative to true point grades.</figcaption>
</figure>

Because kriging minimizes squared error locally, a map of kriged blocks has lower variance than true blocks. That smoothing is expected for local accuracy, yet applying a cutoff directly to smoothed block estimates can distort tonnage and grade.

## Choosing an estimator

All estimators share `fit(samples, column)`, `predict(targets, return_variance=..., diagnostics=...)`, `cross_validate()`, and `with_search(search)`.

| Estimator | When to use it |
| --- | --- |
| `OrdinaryKriging` | Stationary domains with an unknown local mean (default workhorse) |
| `SimpleKriging` | Stationary domains with a known global mean (`mean=...`) |
| `BlockKriging` | Estimating block averages directly via internal discretization points |
| `UniversalKriging` | Domains with a polynomial spatial drift (`degree=1` or `2`) |
| `ExternalDriftKriging` | Grades steered by an exhaustive secondary variable such as seismic impedance |
| `Cokriging` | Jointly estimating correlated variables with a fitted `Coregionalization` |
| `IndicatorKriging` | Estimating probability above one grade threshold or inside one rock type |
| `MultipleIndicatorKriging` | Estimating full conditional distributions across multiple grade cutoffs |
| `MultigaussianKriging` | Parametric conditional distributions under a Gaussian anamorphosis |
| `InverseDistance`, `NearestNeighbor` | Fast baseline checks and polygon-style global mean comparisons |

To estimate multiple hard domains in one parallel Rust call, pass `domain_column="ZONE"` to both `fit` and `predict`. To control extreme grades without hard global capping, pass `high_grade=bt.HighGrade(threshold=..., distance=...)` inside `Search` to restrict high-grade samples beyond a chosen radius.

## Point kriging versus block kriging

Point kriging (`OrdinaryKriging`) predicts the grade at each block centroid, so its kriging variance includes the full point-support nugget. `BlockKriging` averages the covariance between each sample and a 3D grid of discretization points inside the block (`discretization=(nx, ny, nz)`). This removes within-block variance and produces accurate block-support kriging variance, slope of regression, and kriging efficiency.

## Recoverable resources and change of support

When drilling spacing is much wider than the selective mining unit (SMU), direct kriging of small blocks produces heavy conditional bias and severe smoothing. Instead, estimate larger panels reliably with `BlockKriging` and predict the recoverable SMU distribution inside each panel:

1. **Discrete Gaussian model (`bt.change_of_support`)**: fits a `bt.HermiteAnamorphosis` to declustered point samples and computes the change-of-support coefficient $r_{\text{SMU}}$ from the Gaussian variogram and SMU geometry.
2. **Uniform conditioning (`bt.UniformConditioning`)**: takes kriged panel grades and panel estimate variances from `BlockKriging(..., diagnostics=True)` and returns the SMU tonnage and mean grade above every cutoff inside each panel.
3. **Localized uniform conditioning (`uc.localize`)**: ranks the SMUs inside each panel using a direct kriging pass and assigns each SMU the mean grade of its corresponding panel quantile band, producing a single grade per SMU that preserves panel grade-tonnage curves.
4. **Disjunctive kriging (`bt.DisjunctiveKriging`)**: kriges the Hermite polynomial factors directly to estimate non-linear recoverable resources without assuming a panel-mean conditioning step.

See the [ordinary and block kriging example](../examples/workflows/09-ordinary-and-block-kriging/example_09.md), the [cokriging and indicators example](../examples/workflows/10-cokriging-and-indicators/example_10.md), and the [recoverable resources example](../examples/workflows/11-recoverable-resources/example_11.md).
