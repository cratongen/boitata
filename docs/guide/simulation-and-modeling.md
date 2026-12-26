# Simulation and geological modeling

Kriging returns one smooth estimate. Stochastic simulation draws an ensemble of equally probable realizations that honor the conditioning data, the declustered histogram, and the spatial continuity model, quantifying joint uncertainty across blocks, stopes, and production periods.

## Continuous simulation

Sequential Gaussian simulation (`bt.SGS`) transforms grades to normal scores, visits grid nodes along a path, solves simple kriging from conditioning data and previously simulated nodes, draws from the conditional Gaussian distribution, and back-transforms to grade units.

<figure class="bt-figure">
--8<-- "svg/l05-sgs-path.svg"
<figcaption><b>Figure 1.</b> At each node along the simulation path, conditional simulation draws from the local conditional distribution rather than taking its mean.</figcaption>
</figure>

Choose the continuous simulator that matches your problem:

| Simulator | Method | Best fit |
| --- | --- | --- |
| `SGS` | Sequential Gaussian simulation | General 3D grade simulation on regular, masked, or point targets |
| `TurningBands` | Spectral / 1D line projection plus kriging conditioning | Fast large grids with smooth Gaussian variograms |
| `DSS` | Direct sequential simulation without normal-score back-transform | Preserving linear averages directly in original grade units |
| `MultivariateSimulation` | Decorrelation (`PPMT`, `MAF`, `PCA`) plus independent simulators | Multi-element deposits and closed compositions |

Every simulator takes an explicit `seed`. Realization `k` draws from a stream derived from `(seed, k)`, so results are identical regardless of CPU thread count or batch size.

### Memory efficiency and the shared path

Do not pass `keep=True` unless you need every raw realization array in memory. By default, `simulate` accumulates block summaries on the fly and frees each realization immediately:

- `summary.mean`, `summary.std`, `summary.cv` compute automatically with zero retained realizations.
- `cutoffs=[...]` computes per-block probabilities and mean grades above cutoff.
- `blocks=coarser_model` or `groups="PERIOD"` upscales each realization to SMU, panel, or schedule-period support during simulation.
- `keep=[0, 1, 2]` retains only a handful of realizations for plotting or visual checks.

On regular or masked `BlockModel` targets, `SGS`, `DSS`, and `SIS` default to a shared multigrid path that computes neighbor searches and kriging weights once per batch of realizations instead of repeating them for every realization. Pass the `BlockModel` object directly (not `grid.coords`) to keep the shared path active. For large grids on supported hardware, `bt.set_default_device("gpu")` enables WebGPU acceleration where available (check `bt.gpu_available()`).

## Categorical and multiple-point simulation

When rock-type boundaries themselves carry uncertainty, simulate categories first and simulate grades inside each simulated domain:

- `bt.SIS` (sequential indicator simulation): uses one indicator variogram per category. Optional `clean=` applies maximum a-posteriori post-processing to reduce short-range salt-and-pepper noise.
- `bt.Plurigaussian`: truncates one or two correlated Gaussian fields with a lithotype rule to enforce geological ordering and forbidden contacts (such as oxide never touching fresh sulfide directly).
- `bt.SNESIM` and `bt.ImageQuilting`: multiple-point statistics (MPS) simulators that copy curvilinear patterns such as channels or folds directly from a training image without reducing geometry to two-point variograms.

## Implicit geological modeling

`bt.ImplicitModel` fits a continuous 3D scalar field to logged contacts, grade cutoffs, and structural orientation readings, then extracts closed wireframe meshes at the zero isosurface (`model.isosurface(grid, closed=True)`).

Three interpolation engines are supported:

- `"rbf"`: radial basis function interpolation that honors contacts exactly and blends local subdomains automatically on large datasets.
- `"kriging"`: dual-kriging potential field using a user-supplied `Variogram` covariance and anisotropy.
- `"gp"`: sparse Gaussian process that learns directional lengthscales and smooths noisy contact picks.

Combine contacts (`boundaries=`), interior/exterior interval codes, and strike/dip measurements, then feed the resulting closed `Mesh` straight into `BlockModel.from_meshes` or `BlockModel.subblock`.

See the [implicit geological modeling example](../examples/workflows/08-implicit-geological-modeling/example_08.md), the [Gaussian simulation example](../examples/workflows/12-gaussian-simulation/example_12.md), and the [categorical and MPS simulation example](../examples/workflows/13-categorical-and-mps-simulation/example_13.md).
