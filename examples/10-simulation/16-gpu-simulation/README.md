# GPU simulation

Large ensembles of Turning Bands, shared-path SGS/SIS/DSS, SNESIM, Plurigaussian, Image Quilting, and linear
Multivariate simulations (`PCA`/`MAF`) can run on the GPU via `wgpu` (Vulkan, DX12, or Metal) by passing
`device="gpu"` (or `device="auto"` to use a GPU when available). Realizations are generated in VRAM-sized batches
and summarized directly on the GPU, avoiding host transfers unless realizations are requested with `keep`.

<details><summary>Python</summary>

```python
import boitata as bt
import matplotlib.pyplot as plt
import numpy as np
from common import save
from matplotlib.colors import ListedColormap

info = bt.gpu_info()
if info is not None:
    print(f"GPU: {info['name']} ({info['backend']}, {info['device_type']})")
else:
    print("No GPU adapter detected; falling back to CPU via device='auto'.")

device = "auto"
```

</details>

```text
GPU: NVIDIA GeForce RTX 5090 Laptop GPU (Vulkan, DiscreteGpu)
```

## Turning bands on GPU

Turning bands evaluates independent line processes over the grid and conditions residuals with a single sparse
matrix pass, then accumulates mean, variance, and cutoff probabilities directly in VRAM.

<details><summary>Python</summary>

```python
samples = bt.datasets.clustered_metal_survey()
xy, v = samples.coords, samples["V"]
grid = bt.BlockModel(origin=(0.5, 0.5), size=(5, 5), count=(52, 60))
weights = bt.cell_declustering(xy, v, sizes=np.arange(2.5, 102.5, 2.5)).weights
y = bt.NormalScore(tails=(0.0, v.max())).fit_transform(v, weights=weights)
vg = bt.experimental_variogram(xy, y, 10.0, 120.0, azimuth=170).fit("spherical").standardized()

tb = bt.TurningBands(vg, bands=300).fit(samples, "V", weights=weights)
_ = tb.simulate(grid, n=16, seed=1, device=device)

t0 = time.perf_counter()
tb_gpu = tb.simulate(grid, n=500, seed=42, cutoffs=[300.0, 600.0], keep=[0, 1], device=device)
dt = time.perf_counter() - t0
print(f"TurningBands ({device}): 500 realizations in {dt:.3f} s ({500 / dt:.0f} real/s)")
```

</details>

```text
TurningBands (auto): 500 realizations in 0.020 s (25546 real/s)
```

## Wave-parallel SNESIM on GPU

SNESIM on GPU groups conflict-free nodes of a shared multigrid path into waves (`mode="wave"`), using compact
flat search trees on dense fine-grid waves and bit-parallel training-image bitsets on sparse or hard-data coarse
waves. Passing `n_paths` splits the ensemble across multiple independent paths.

<details><summary>Python</summary>

```python
ti = bt.datasets.channel_training_image()
nx, ny = ti.count[:2]
snesim_grid = bt.BlockModel((0, 0), (1, 1), (nx, ny))
snesim = bt.SNESIM(ti, "facies", template_size=24, n_levels=2)
_ = snesim.simulate(snesim_grid, n=16, seed=1, device=device)

t0 = time.perf_counter()
sn_gpu = snesim.simulate(snesim_grid, n=200, seed=7, keep=[0, 1], device=device, mode="wave", n_paths=4)
dt = time.perf_counter() - t0
print(
    f"SNESIM ({device}, wave): 200 realizations in {dt:.3f} s ({200 / dt:.0f} real/s), "
    f"sand {sn_gpu.proportions[:, 1].mean():.1%}"
)
```

</details>

```text
SNESIM (auto, wave): 200 realizations in 2.980 s (67 real/s), sand 26.1%
```

## Plurigaussian and DSS on GPU

`Plurigaussian` batches the Gibbs sampler, turning-bands latent fields, and truncation-rule classification on the
GPU. `DSS` executes the shared-path lookup table in VRAM, while `ImageQuilting` accelerates patch cost maps with a
GPU 3D radix-2 FFT and `MultivariateSimulation` keeps `PCA`/`MAF` factors resident in VRAM.

<details><summary>Python</summary>

```python
pgs_idx = np.linspace(0, len(snesim_grid) - 1, 100, dtype=int)
pgs = bt.Plurigaussian(vg, proportions=[0.73, 0.27]).fit(
    snesim_grid.coords[pgs_idx], ti["facies"][pgs_idx].astype(int)
)
pgs_gpu = pgs.simulate(snesim_grid, n=100, seed=5, keep=[0], device=device)
print(f"Plurigaussian ({device}): 100 realizations, sand {pgs_gpu.proportions[:, 1].mean():.1%}")
```

</details>

```text
Plurigaussian (auto): 100 realizations, sand 26.6%
```

<details><summary>Python</summary>

```python
codes = ListedColormap(["white", "black"])
fig, axes = plt.subplots(1, 3, figsize=(11, 3.4), layout="constrained")
axes[0].imshow(grid.grid(tb_gpu.mean)[0], origin="lower")
axes[0].set_title("TurningBands GPU mean (500 reals)")
axes[1].imshow(sn_gpu.realizations[0].reshape(ny, nx), origin="lower", cmap=codes, interpolation="nearest")
axes[1].set_title("SNESIM GPU realization 1")
axes[2].imshow(sn_gpu.probabilities[:, 1].reshape(ny, nx), origin="lower", vmin=0, vmax=1)
axes[2].set_title("SNESIM GPU P(sand) (200 reals)")
for ax in axes:
    ax.set(xticks=[], yticks=[])
save(fig, "gpu_summary")
```

</details>

![gpu_summary](gpu_summary.png)

Full script: [`example_10_16.py`](example_10_16.py)
