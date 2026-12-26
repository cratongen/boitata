<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/cratongen/boitata/main/docs/assets/logo-animated-dark.svg">
    <img src="https://raw.githubusercontent.com/cratongen/boitata/main/docs/assets/logo-animated.svg" alt="boitatá" width="120">
  </picture>
</p>

<h1 align="center">boitatá</h1>

<p align="center">
  Rust-backed Python geostatistics for drill holes, block models, variography, kriging, and simulation.<br>
  <a href="https://cratongen.github.io/boitata/">Docs</a> ·
  <a href="https://cratongen.github.io/boitata/examples/workflows/">Examples</a> ·
  <a href="https://cratongen.github.io/boitata/examples/case-studies/">Case studies</a> ·
  <a href="https://cratongen.github.io/boitata/api/containers/">API</a>
</p>

<p align="center">
  <a href="https://github.com/cratongen/boitata/actions/workflows/release.yml"><img src="https://github.com/cratongen/boitata/actions/workflows/release.yml/badge.svg" alt="Release"></a>
  <a href="https://github.com/cratongen/boitata/actions/workflows/test.yml"><img src="https://github.com/cratongen/boitata/actions/workflows/test.yml/badge.svg" alt="Tests"></a>
</p>

> boitatá is a guardian spirit of underground resources in Brazilian folklore.

`boitatá` runs geostatistical resource workflows in Python on top of a parallel Rust core. You get drill hole validation and compositing, regular and sub-blocked models, declustering, compositional and Gaussian transforms, variogram modeling, kriging, recoverable resources, stochastic simulation, implicit geological modeling, and model validation.

## Install

```sh
pip install "boitata[all]"
```

Wheels cover Linux, macOS, and Windows for Python 3.11 and newer. NumPy is the only required dependency. Optional extras add `plot` (Matplotlib), `3d` (`anywidget` notebook scenes), `export` (headless Playwright screenshots), and `all` (`plot`, `3d`, Polars, pandas, and PyArrow).

See the [install guide](https://cratongen.github.io/boitata/install/) for `uv`, Poetry, conda, `pixi`, and offline installs.

## Quick start

```python
import boitata as bt

samples = bt.datasets.clustered_metal_survey()
declustering = bt.cell_declustering(samples, "V")
variogram = bt.experimental_variogram(samples, "V", 10.0, 120.0).fit("spherical")
search = bt.Search(radius=60, max_samples=24, min_samples=4)
grid = bt.BlockModel(origin=(2.5, 2.5), size=(5, 5), count=(52, 60))

kriging = bt.OrdinaryKriging(variogram, search).fit(samples, "V")
estimate, variance = kriging.predict(grid, return_variance=True)
grid = grid.with_columns({"V": estimate, "V_variance": variance})

cv = kriging.cross_validate()
print(f"declustered mean {declustering.mean:.1f}, estimate mean {grid['V'].mean():.1f}, CV RMSE {cv.rmse:.1f}")
```

## Documentation

- [Guide](https://cratongen.github.io/boitata/guide/containers/) covers containers, drill holes, exploratory analysis, transforms, variography, estimation, simulation, implicit modeling, validation, and the `minetypes` protocol.
- [Examples](https://cratongen.github.io/boitata/examples/workflows/) holds 14 runnable scripts covering the core workflow from raw tables to resource classification.
- [Case studies](https://cratongen.github.io/boitata/examples/case-studies/) works through four complete deposits from raw data to reported tonnes, grades, and uncertainty.
- [API reference](https://cratongen.github.io/boitata/api/containers/) documents every public class, function, and module.

## Agent plugin

Install the agent plugin so coding agents read exact signatures from your installed `boitata` package instead of guessing. One plugin works across Claude Code, Codex, ChatGPT, and Antigravity.

In Claude Code:

```text
/plugin marketplace add cratongen/boitata
/plugin install boitata@boitata
```

In Codex and ChatGPT desktop:

```sh
codex plugin marketplace add cratongen/boitata
codex plugin add boitata@boitata
```

In Antigravity:

```sh
agy plugin install https://github.com/cratongen/boitata/tree/main/packaging/plugin
```

Read the [agent plugin instructions](https://cratongen.github.io/boitata/install/#agent-plugin) for Claude apps, ChatGPT workspaces, and manual skill installation.

## License

MIT
