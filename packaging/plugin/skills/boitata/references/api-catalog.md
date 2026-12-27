# boitata public API catalog

Complete reference of all 219 `bt.__all__` exports plus `bt.datasets` (14), `bt.plot` (38), and `bt.plot3d` (2). Submodules `boitata.checks`, `boitata.steps`, `boitata.compositions`, `boitata.pipeline`, `boitata.spatial`, and `boitata.spacing` are re-exported at top level (`bt.<name>`).

## Contents

- [Containers, geometry, and domains](#containers-geometry-and-domains)
- [File I/O and out-of-core streaming](#file-io-and-out-of-core-streaming)
- [Units and errors](#units-and-errors)
- [Cleaning steps and pipelines](#cleaning-steps-and-pipelines)
- [EDA, declustering, and model checks](#eda-declustering-and-model-checks)
- [Variography and transiograms](#variography-and-transiograms)
- [Transforms and compositional data](#transforms-and-compositional-data)
- [Estimators and recoverable resources](#estimators-and-recoverable-resources)
- [Simulators and multiple-point statistics](#simulators-and-multiple-point-statistics)
- [Implicit modeling, unfolding, and drill-hole utilities](#implicit-modeling-unfolding-and-drill-hole-utilities)
- [GPU and device control](#gpu-and-device-control)
- [Datasets (`bt.datasets`)](#datasets-btdatasets)
- [2D plotting (`bt.plot`)](#2d-plotting-btplot)
- [3D plotting (`bt.plot3d`)](#3d-plotting-btplot3d)

## Containers, geometry, and domains

| Symbol | Role |
| --- | --- |
| `bt.Table` | Columnar attribute table with Arrow, Polars, pandas, and `__minetypes__` exchange |
| `bt.PointSet` | 3D scattered coordinates plus an attribute `Table`, CRS, and length unit |
| `bt.Polylines` | Open lines and closed polygons with per-feature attributes |
| `bt.BlockModel` | Regular, masked, or sub-blocked 2D/3D grid (`origin` is minimum corner of cell `(0, 0, 0)`, x-fastest) |
| `bt.Drillholes` | Desurveyed drill holes (`minimum_curvature`, `tangential`, `balanced_tangential`) with compositing |
| `bt.Mesh` | Triangulated surface or closed solid with vertex and face columns |
| `bt.MeshReport` | Diagnostic report returned by `bt.Mesh.validate` |
| `bt.Categories` | Ordered category names, colors, aliases, and fallback label |
| `bt.Keep` | Keeps an Arrow record batch alive for zero-copy buffer views |
| `bt.LocalGrid` | Similarity transform between a local mine grid and projected coordinates |
| `bt.PolygonSelector` | Selects points inside plan-view rings with optional `z_min` and `z_max` bounds |
| `bt.Topography` | Result dataclass of `bt.topography` (`grid`, `mesh`, `outline`, `residuals`, `flagged`, `max_residual`) |
| `bt.Domains` | Result of `bt.domains` ensemble spatial clustering |
| `bt.spatial` | Submodule holding `Topography`, `outline`, and `topography` |
| `bt.outline` | Builds convex or concave closed `Polylines` around points per category |
| `bt.topography` | Builds elevation surface and grid from collars or survey points, flagging elevation spikes |
| `bt.point_in_polygon` | Boolean mask of `(x, y)` points inside a polygon ring or `Polylines` |
| `bt.polygon_distance` | Plan distance from points to the boundary of a polygon |
| `bt.assign_domain` | Assigns target domain labels from labeled samples or inside/outside a closed `Mesh` |
| `bt.block_shell` | Extracts the visible skin of a `BlockModel` as a `Mesh` |
| `bt.convex_hull` | Convex hull of `(n, 3)` points as a closed `Mesh` |
| `bt.grid_surface` | Triangulated surface `Mesh` from a gridded elevation column |
| `bt.domains` | Ensemble spatial clustering to partition samples into geological domains |
| `bt.smooth_classes` | Majority filter over parent cells to smooth categorical block classes |
| `bt.remove_small_units` | Reclassifies connected block-class units smaller than `min_volume` |
| `bt.contact_distance` | Distance from each block to the nearest block of another class |
| `bt.buffer_domains` | Relabels blocks within `distance` of a domain contact |

## File I/O and out-of-core streaming

| Symbol | Role |
| --- | --- |
| `bt.BlockModelFile` | Chunked reader (`chunks(columns=..., rows=...)`) for Parquet block models larger than memory |
| `bt.map_blocks` | Streams a Parquet block model chunk by chunk through a Python function to a new Parquet file |
| `bt.read_parquet`, `bt.write_parquet` | Lossless I/O for `Table`, `PointSet`, `BlockModel`, and `Polylines` (preserves geometry, CRS, units) |
| `bt.read_csv`, `bt.write_csv` | Headed CSV I/O (turns sentinel strings/numbers into nulls on read) |
| `bt.read_gslib`, `bt.write_gslib` | GSLIB formatted tabular I/O with title metadata |
| `bt.read_mesh`, `bt.write_mesh` | Mesh I/O for `.obj`, `.stl`, `.dxf`, `.ply`, `.off`, and `.msh` |
| `bt.read_geotiff`, `bt.write_geotiff` | 2D georeferenced GeoTIFF raster I/O as `BlockModel` |
| `bt.read_jpeg`, `bt.write_jpeg` | Georeferenced JPEG plus `.jgw` world file I/O as 2D `BlockModel` |
| `bt.read_segy`, `bt.write_segy` | Post-stack SEG-Y revision 1 cube I/O as 3D `BlockModel` |
| `bt.read_shapefile`, `bt.write_shapefile` | 3D ESRI shapefile I/O as `PointSet` or `Polylines` |
| `bt.read_geojson`, `bt.write_geojson` | GeoJSON feature collection I/O as `PointSet` or `Polylines` |
| `bt.read_geopackage`, `bt.write_geopackage` | GeoPackage `.gpkg` vector layer I/O as `PointSet` or `Polylines` |
| `bt.read_vtk`, `bt.write_vtk` | VTK XML (`.vtp`, `.vtu`, `.vti`, `.vtr`, `.vts`) I/O |

## Units and errors

| Symbol | Role |
| --- | --- |
| `bt.UnitArray` | `np.ndarray` subclass carrying `.unit`; arithmetic strips `.unit` to prevent stale unit propagation |
| `bt.set_units` | Sets process-wide default column and length units for readers and constructors |
| `bt.units` | Context manager setting project units for a `with` block and restoring on exit |
| `bt.BoitataError` | Base class of all boitata errors |
| `bt.InvalidInput` | Subclass of `BoitataError` and `ValueError` for invalid arguments, NaNs, or unknown units |
| `bt.MissingColumn` | Subclass of `BoitataError` and `KeyError`; message lists available column names |
| `bt.FileError` | Subclass of `BoitataError` and `OSError` for missing or unreadable files |

## Cleaning steps and pipelines

| Symbol | Role |
| --- | --- |
| `bt.Pipeline` | Chains container cleaning steps and array transforms with `fit`, `transform`, `inverse_transform`, and JSON serialization |
| `bt.RenameColumns` | Renames columns via mapping, whitespace stripping, and `lower`/`upper`/`snake` case |
| `bt.Clip` | Clips numeric columns to `[lower, upper]` while keeping nulls |
| `bt.FillNull` | Replaces nulls with a constant value |
| `bt.Replace` | Replaces exact matches using a dictionary |
| `bt.ToNull` | Converts sentinel values (such as `-99` or `"N/A"`) to nulls |
| `bt.ToNumber` | Parses numeric strings to float64 |
| `bt.NormalizeText` | Strips whitespace and normalizes text case for clean category labels |
| `bt.DropNull` | Drops rows with nulls in selected columns |
| `bt.DropDuplicates` | Keeps the first sample of each spatial duplicate group within `tolerance` |
| `bt.Scale` | Multiplies numeric columns by a nonzero factor (invertible) |
| `bt.Log`, `bt.Log10` | Natural and base-10 logarithm transforms on positive numeric columns (invertible) |

## EDA, declustering, and model checks

| Symbol | Role |
| --- | --- |
| `bt.Declustering` | Result container holding normalized `.weights`, declustered `.mean`, and `.cell_size` |
| `bt.cell_declustering` | 2D/3D cell declustering with automatic cell-size scan |
| `bt.polygon_declustering` | Polygonal (nearest-neighbor area) declustering on a grid |
| `bt.weight_declustering` | Declustering weights derived from kriging or estimator weights over target blocks |
| `bt.describe`, `bt.describe_by` | Weighted summary statistics globally or grouped by category |
| `bt.correlation` | Weighted Pearson/rank correlation matrix skipping NaN pairs |
| `bt.capping`, `bt.capping_report` | Sensitivity curve and per-domain metal-removed report for top-cuts |
| `bt.grade_tonnage` | Tonnage, mean grade, and metal above cutoffs directly from samples or blocks |
| `bt.global_bias` | Weighted mean comparison and relative bias between estimate and data |
| `bt.swath` | Directional swath means, tonnages, or metal along an axis or azimuth |
| `bt.validate_model` | Per-domain block model validation statistics against conditioning data |
| `bt.compare_models` | Side-by-side grade-tonnage comparison across multiple model columns |
| `bt.domain_change` | Tonnage and metal transfer matrix between two categorical domain models |
| `bt.contact`, `bt.soft_boundary` | Contact profile and hard-vs-soft boundary statistics across domain interfaces |
| `bt.h_scatter` | Head-tail sample pairs at `lag +/- tolerance` and lag correlation |
| `bt.duplicates` | Finds and optionally merges spatially coincident samples within `tolerance` |
| `bt.pairs`, `bt.paired_bias` | Nearest sample pairs across two datasets (such as twin holes) and binned relative bias |
| `bt.compare` | Mean distance from targets to their `n` nearest distinct drill holes |
| `bt.neighborhood_stats` | Distances and local statistics of the `k` nearest samples around targets |
| `bt.hole_distance` | Distance from each target to the nearest drill hole |
| `bt.data_spacing` | Equivalent data spacing metric around targets |
| `bt.spatial_bootstrap` | Spatially correlated bootstrap uncertainty for global statistics |
| `bt.RealizationCheck`, `bt.check_realizations` | Quantitative reproduction check of realization histograms, variograms, and correlations (`boitata.checks`) |
| `bt.classify` | Rule-based resource classification (`Measured`, `Indicated`, `Inferred`) per block |
| `bt.calibrate_search` | Scores candidate `Search` scenarios on kriging slope, efficiency, bias, and CV |
| `bt.spacing_study` | Virtual drilling study on simulated truths across candidate drill spacings or plans (`boitata.spacing`) |
| `bt.uncertainty_curve`, `bt.required_spacing` | Uncertainty quantiles vs spacing and maximum spacing meeting a precision threshold |

## Variography and transiograms

| Symbol | Role |
| --- | --- |
| `bt.Structure` | Single nested variogram structure (`spherical`, `exponential`, `gaussian`, `cubic`, `linear`, `power`, `hole_effect`, `matern`) |
| `bt.Variogram` | Nugget plus nested `Structure` items sharing one `(azimuth, dip, rake)` anisotropy |
| `bt.ExperimentalVariogram` | Lag centers, semivariances, covariances, and pair counts with `.fit(...)` |
| `bt.VariogramSet` | Direct and cross experimental variograms for multivariate LMC fitting |
| `bt.VariogramMap`, `bt.variogram_map` | Planar angle-by-lag variogram map and fitted directional ranges |
| `bt.VariogramVolume`, `bt.variogram_volume` | 3D lag-vector variogram cube and principal continuity axes |
| `bt.Coregionalization` | Linear model of coregionalization (nugget matrix plus positive-semidefinite sill matrices) |
| `bt.experimental_variogram`, `bt.experimental_variograms` | Computes single-variable or multivariate direct and cross experimental variograms |
| `bt.dissemination` | Degree of dissemination per lag |
| `bt.Transiogram`, `bt.experimental_transiogram` | Markov transiogram model and empirical transition probabilities |
| `bt.transition_matrix` | Along-hole category transition matrix |
| `bt.vertical_proportions`, `bt.combine_proportions` | Vertical proportion curves and 3D combined category proportion fields |

## Transforms and compositional data

| Symbol | Role |
| --- | --- |
| `bt.NormalScore` | Weighted empirical CDF normal-score transform with tail extrapolation |
| `bt.Capping` | Per-domain top-cut transform by cap, quantile, metal removed, or CV |
| `bt.HermiteAnamorphosis` | Gaussian anamorphosis expanded in Hermite polynomials |
| `bt.BoxCox` | Power transform with automatic minimum-skewness lambda selection |
| `bt.PPMT` | Projection-pursuit multivariate transform to independent standard normals |
| `bt.PCA` | Principal component analysis (covariance or standardized correlation) |
| `bt.MAF` | Min/max autocorrelation factors decorrelated at lag 0 and `lag` |
| `bt.StepwiseConditional` | Stepwise conditional Gaussian transform for nonlinear multivariate relations |
| `bt.GaussianImputer` | Multivariate imputation of missing assay variables from present variables |
| `bt.GaussianMixture` | Weighted Gaussian mixture model fitted by EM |
| `bt.KernelDensity` | Weighted Gaussian kernel density estimator for smooth reference CDFs |
| `bt.Trend`, `bt.detrend` | Polynomial or smooth coordinate trend fitting and residual extraction |
| `bt.despike` | Tie-breaking before normal-score transformation |
| `bt.normal_cdf`, `bt.normal_ppf` | Standard normal CDF and quantile functions |
| `bt.ALR`, `bt.CLR`, `bt.ILR` | Container-aware additive, centered, and isometric log-ratio transforms (`boitata.compositions`) |
| `bt.alr`, `bt.alr_inverse`, `bt.clr`, `bt.clr_inverse`, `bt.ilr`, `bt.ilr_inverse` | Array-level compositional log-ratio transforms and inverses |
| `bt.closure`, `bt.partition_basis`, `bt.replace_below_detection` | Simplex closure, sequential binary partition basis, and multiplicative BDL replacement |
| `bt.perturbation`, `bt.powering`, `bt.aitchison_inner_product`, `bt.aitchison_norm`, `bt.aitchison_distance` | Aitchison simplex geometry operations and distances |
| `bt.composition_center`, `bt.variation_matrix`, `bt.total_variance` | Weighted compositional center, log-ratio variation matrix, and total variance |

## Estimators and recoverable resources

| Symbol | Role |
| --- | --- |
| `bt.Search`, `bt.HighGrade` | Anisotropic search neighborhood (octants, sectors, `min_holes`, `max_per_hole`, `soft`, `HighGrade` restriction) |
| `bt.CrossValidation`, `bt.IndicatorCrossValidation`, `bt.CategoricalCrossValidation` | Cross-validation result dataclasses with `mean_error`, `rmse`, `slope`, `correlation`, `brier`, `goodness` |
| `bt.OrdinaryKriging`, `bt.SimpleKriging`, `bt.BlockKriging` | Core point and block kriging estimators |
| `bt.UniversalKriging`, `bt.ExternalDriftKriging` | Kriging with polynomial drift or external drift columns |
| `bt.Cokriging` | Multivariate ordinary or simple cokriging under a `Coregionalization` |
| `bt.IndicatorKriging`, `bt.MultipleIndicatorKriging`, `bt.IndicatorSummary` | Single and multiple threshold indicator kriging with order-relation correction |
| `bt.CategoricalIndicatorKriging`, `bt.CategoricalIndicatorSummary` | Categorical probability kriging across mutually exclusive rock classes |
| `bt.DisjunctiveKriging`, `bt.MultigaussianKriging` | Nonlinear kriging of local conditional distributions |
| `bt.BayesianKriging`, `bt.FactorialKriging`, `bt.DualKriging` | Bayesian drift prior kriging, structural-component filtering, and global dual kriging |
| `bt.InverseDistance`, `bt.NearestNeighbor`, `bt.MovingAverage`, `bt.MovingMedian`, `bt.LocalLeastSquares` | Deterministic neighborhood baselines |
| `bt.UniformConditioning` | Recoverable panel-to-SMU grade-tonnage (`grade_tonnage`, `panel_recovery`, `localize`, `localized_grades`) |
| `bt.change_of_support`, `bt.block_correlation` | Discrete Gaussian change-of-support coefficient `r` and block-scale correlation |
| `bt.affine_correction`, `bt.indirect_lognormal_correction` | Classical global point-to-block support variance corrections |
| `bt.upscale`, `bt.downscale` | Support upscaling of samples into blocks and block refinement into sub-cells |
| `bt.localize`, `bt.correct_distribution` | Post-processing of realizations to localized SMU grades or target distributions |

## Simulators and multiple-point statistics

| Symbol | Role |
| --- | --- |
| `bt.SimulationSummary`, `bt.CategoricalSummary` | Streaming summary containers (`mean`, `std`, `cv`, `realization_mean`, `realizations`, `kept`, `validate`, `relative_error`) |
| `bt.SGS` | Sequential Gaussian simulation with shared multigrid path and optional GPU execution |
| `bt.DSS` | Direct sequential simulation directly in data units |
| `bt.TurningBands` | Turning-bands Gaussian simulation conditioned by kriging (includes `simulate_to_parquet`) |
| `bt.MultivariateSimulation` | Correlated multivariate simulation through `PPMT`, `PCA`, `MAF`, or `StepwiseConditional` factors |
| `bt.SIS` | Sequential indicator simulation of categorical domains `0..k` |
| `bt.Plurigaussian` | Plurigaussian facies simulation from thresholded latent Gaussian fields |
| `bt.SNESIM` | Multiple-point statistics simulation (Strebelle) from a training image |
| `bt.ImageQuilting` | Patch-based multiple-point simulation with overlap cuts and conditioning |
| `bt.gibbs` | Gibbs sampler for Gaussian draws honoring inequality bounds |
| `bt.object_training_image`, `bt.training_image_consistency` | Synthetic channel/ellipsoid training image builder and TI-vs-data pattern check |
| `bt.select_realizations` | K-medoids selection of representative realizations from a `SimulationSummary` |

## Implicit modeling, unfolding, and drill-hole utilities

| Symbol | Role |
| --- | --- |
| `bt.ImplicitModel` | RBF or dual-kriging implicit scalar field fitted to contacts, inequalities, and structural tangents |
| `bt.Unfold` | Stratigraphic coordinate unfolding between footwall and hangingwall surfaces |
| `bt.LocalAnisotropy`, `bt.local_variogram_parameters` | Spatially varying anisotropy orientations/ratios and moving-window variogram fits |
| `bt.check_drillholes`, `bt.fix_drillholes` | Drill-hole QA/QC validation flags (overlaps, gaps, collar/survey errors) and rule-based repair |
| `bt.merge_intervals` | Splits two interval tables (such as assays and lithology) onto their combined interval breakpoints |
| `bt.snap_to_surface` | Projects drill-hole collars onto a topography `Mesh` |
| `bt.planned_drillholes` | Generates regular collar-grid virtual drill holes over target blocks for spacing studies |

## GPU and device control

| Symbol | Role |
| --- | --- |
| `bt.gpu_available` | Returns `True` when a usable wgpu compute adapter is available |
| `bt.gpu_info` | Returns metadata dict for the active GPU adapter, or `None` |
| `bt.default_device`, `bt.set_default_device` | Reads or sets the process-wide default execution device (`"cpu"`, `"gpu"`, or `"auto"`) |

## Datasets (`bt.datasets`)

All 14 datasets are generated offline from a deterministic seed:

- `bt.datasets.channel_training_image`: 250 x 250 sinuous sand channels in shale for MPS
- `bt.datasets.clustered_metal_survey`: 470 preferentially clustered 2D metal samples (`V`)
- `bt.datasets.clustered_metal_survey_exhaustive`: Exhaustive 1 m truth grid (78,000 cells) for `clustered_metal_survey`
- `bt.datasets.coal_seam_thickness`: Coal seam thickness samples with infill in thick zones
- `bt.datasets.iron_formation_plateau`: Iron formation exploration holes, blastholes, and block model
- `bt.datasets.nickel_laterite_profile`: 448 vertical holes in a weathered nickel laterite profile
- `bt.datasets.phosphate_weathering_profile`: Phosphate weathering horizons under rolling topography
- `bt.datasets.porphyry_geometallurgy`: Mineralogy, grindability, and recovery across three porphyry deposits
- `bt.datasets.seismic_cube`: Post-stack 3D seismic cube with dipping reflectors and two normal faults (`EPSG:23031`)
- `bt.datasets.soil_geochemistry_survey`: Soil survey lines with below-detection values and covariates
- `bt.datasets.stacked_sulphide_lenses`: Three dipping polymetallic sulphide lenses with 244 DDH, 45 RC holes, and meshes
- `bt.datasets.tailings_reprocessing`: 107 sonic holes across a tailings storage facility
- `bt.datasets.topsoil_metals`: Seven topsoil metals with rock and land-use covariates (coordinates in km)
- `bt.datasets.vein_gold_grade_control`: Four steep gold veins with diamond holes and grade-control channels

## 2D plotting (`bt.plot`)

Requires matplotlib (`pip install "boitata[plot]"`). All 38 functions:

- Distributions and EDA: `bt.plot.histogram`, `bt.plot.cdf`, `bt.plot.probability`, `bt.plot.boxplot`, `bt.plot.qq`, `bt.plot.scatter`, `bt.plot.scatter_matrix`, `bt.plot.conditional`, `bt.plot.correlation`, `bt.plot.completeness`, `bt.plot.proportions`, `bt.plot.declustering`
- Compositional and categorical diagnostics: `bt.plot.biplot`, `bt.plot.ternary`, `bt.plot.category_colors`, `bt.plot.category_legend`, `bt.plot.category_swath`, `bt.plot.domain_change`, `bt.plot.transition_mds`, `bt.plot.contact`
- Variography and anisotropy: `bt.plot.variogram`, `bt.plot.variograms`, `bt.plot.variogram_volume`, `bt.plot.directions`
- Drill holes, sections, and uncertainty: `bt.plot.holes`, `bt.plot.strip_log`, `bt.plot.section`, `bt.plot.slab`, `bt.plot.fence`, `bt.plot.uncertain`
- Validation and resources: `bt.plot.cross_validation`, `bt.plot.swath`, `bt.plot.grade_tonnage`, `bt.plot.paired_bias`, `bt.plot.uncertainty_curve`, `bt.plot.histogram_reproduction`, `bt.plot.variogram_reproduction`, `bt.plot.correlation_reproduction`

## 3D plotting (`bt.plot3d`)

Requires `anywidget` (`pip install "boitata[3d]"`):

- `bt.plot3d.Scene`: Interactive three.js viewer combining drill holes, points, meshes, and block models (`.add`, `.view`, `.section`, `.save`, `.show`, `.screenshot`)
- `bt.plot3d.plot`: Shorthand creating a `bt.plot3d.Scene` with one container added
