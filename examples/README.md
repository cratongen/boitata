# Examples

Curated workflow examples and end-to-end case studies built on deterministic `bt.datasets` generators.

## Workflow examples

| # | Example | Dataset | Covers |
| --- | --- | --- | --- |
| 1 | [Quick tour and I/O](workflows/01-quick-tour-and-io/example_01.py) | Clustered metal survey | `cell_declustering`, `describe`, `Capping`, `experimental_variogram`, `Variogram`, `BlockModel`, `Search`, `OrdinaryKriging`, `compare`, `write_parquet`, `read_parquet`, `swath`, `plot.swath` |
| 2 | [Drill holes and compositing](workflows/02-drillholes-and-compositing/example_02.py) | Stacked sulphide lenses | `check_drillholes`, `merge_intervals`, `Drillholes` |
| 3 | [Block models and solids](workflows/03-block-models-and-solids/example_03.py) | Vein gold grade control | `BlockModel`, `Categories`, `plot.section`, `plot.slab`, `plot.category_legend` |
| 4 | [Declustering and top cuts](workflows/04-declustering-and-top-cuts/example_04.py) | Coal seam thickness, Clustered metal survey | `cell_declustering`, `polygon_declustering`, `experimental_variogram`, `OrdinaryKriging`, `Search`, `weight_declustering`, `plot.declustering`, `capping`, `Capping`, `plot.histogram`, `plot.probability` |
| 5 | [Transforms and compositions](workflows/05-transforms-and-compositions/example_05.py) | Clustered metal survey, Porphyry geometallurgy | `cell_declustering`, `NormalScore`, `closure`, `PointSet`, `Pipeline`, `ILR`, `PPMT`, `correlation`, `plot.ternary`, `plot.biplot` |
| 6 | [Experimental variograms and fitting](workflows/06-experimental-variograms/example_06.py) | Clustered metal survey, Nickel laterite profile | `variogram_map`, `experimental_variogram`, `Variogram`, `plot.variogram`, `merge_intervals`, `Drillholes` |
| 7 | [Coregionalization and local anisotropy](workflows/07-coregionalization-and-anisotropy/example_07.py) | Topsoil metals, Clustered metal survey | `experimental_variograms`, `Coregionalization`, `plot.variogram`, `BlockModel`, `experimental_variogram`, `Variogram`, `OrdinaryKriging`, `Search`, `LocalAnisotropy`, `compare` |
| 8 | [Implicit geological modeling](workflows/08-implicit-geological-modeling/example_08.py) | Stacked sulphide lenses | `Drillholes`, `Variogram`, `ImplicitModel`, `BlockModel`, `plot.slab` |
| 9 | [Ordinary and block kriging](workflows/09-ordinary-and-block-kriging/example_09.py) | Clustered metal survey | `experimental_variogram`, `Variogram`, `Search`, `OrdinaryKriging`, `BlockModel`, `BlockKriging`, `compare` |
| 10 | [Cokriging and indicator kriging](workflows/10-cokriging-and-indicators/example_10.py) | Topsoil metals | `Search`, `experimental_variogram`, `OrdinaryKriging`, `experimental_variograms`, `Coregionalization`, `Cokriging`, `compare`, `cell_declustering`, `MultipleIndicatorKriging` |
| 11 | [Recoverable resources](workflows/11-recoverable-resources/example_11.py) | Clustered metal survey | `cell_declustering`, `HermiteAnamorphosis`, `experimental_variogram`, `Variogram`, `change_of_support`, `Search`, `BlockModel`, `BlockKriging`, `UniformConditioning` |
| 12 | [Gaussian simulation](workflows/12-gaussian-simulation/example_12.py) | Clustered metal survey | `cell_declustering`, `NormalScore`, `experimental_variogram`, `BlockModel`, `Search`, `SGS`, `TurningBands`, `check_realizations`, `plot.histogram_reproduction`, `plot.variogram_reproduction` |
| 13 | [Categorical and MPS simulation](workflows/13-categorical-and-mps-simulation/example_13.py) | Topsoil metals, Channel training image | `Categories`, `experimental_variogram`, `Variogram`, `SIS`, `Search`, `plot.category_colors`, `plot.category_legend`, `BlockModel`, `SNESIM` |
| 14 | [Validation, swaths and classification](workflows/14-validation-and-classification/example_14.py) | Coal seam thickness | `cell_declustering`, `experimental_variogram`, `Variogram`, `Search`, `BlockKriging`, `global_bias`, `data_spacing`, `classify`, `smooth_classes`, `grade_tonnage`, `PointSet`, `swath`, `Categories`, `plot.category_colors`, `plot.swath`, `plot.category_legend` |

## Case studies

| # | Example | Dataset | Steps |
| --- | --- | --- | --- |
| 1 | [A coal seam in a lease](case-studies/01-coal-seam-in-a-lease/case_01.py) | Coal seam thickness | The lease and its grid; Declustering; Anisotropic residual variogram; Ordinary versus universal kriging; Global tonnage and uncertainty; Classification by drill spacing |
| 2 | [From drill holes to a classified model](case-studies/02-drillholes-to-classified-model/case_02.py) | Stacked sulphide lenses | Desurvey drill holes and composite by lens; Declustering and capping check; Variography and sub-blocked model; Multi-pass kriging and block-support simulation; Validation, classification, and reporting |
| 3 | [Iron ore: compositional simulation and reconciliation](case-studies/03-iron-ore-multivariate/case_03.py) | Iron formation plateau | Composites and oxide closure; Joint ILR, PPMT, and turning bands simulation; Reconciliation with grade-control blastholes |
| 4 | [A laterite profile: horizons, then grades](case-studies/04-laterite-profile/case_04.py) | Nickel laterite profile | Horizon contacts and infill test; Layered sub-blocked horizon model; Flattened-coordinate kriging and reporting |

Run `mise run examples` to execute every script and refresh figures, or `mise run docs-build` to build the full MkDocs gallery.
