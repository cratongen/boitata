---
hide: [navigation, toc]
---

<div class="boitata-hero" markdown>
<img class="logo-light" src="assets/logo-animated.svg" alt="">
<img class="logo-dark" src="assets/logo-animated-dark.svg" alt="">
<div markdown>
<h1>boitatá</h1>

Rust-backed Python geostatistics for resource estimation and simulation.

Validate drill holes, build block models, fit anisotropic variograms, run kriging and stochastic simulation, and check your models in one reproducible Python API.

[Install](install.md){ .md-button .md-button--primary }
[Examples](examples/workflows/index.md){ .md-button }
[Case studies](examples/case-studies/index.md){ .md-button }
[API reference](https://cratongen.github.io/boitata/api/containers/){ .md-button }
</div>
</div>

## Start here

<ol class="bt-path" markdown>
<li markdown="block">**[Install](install.md)**

Install prebuilt wheels with `pip install "boitata[all]"`.
</li>
<li markdown="block">**[Guide](guide/containers.md)**

Learn how containers, estimators, simulators, and Arrow storage work together.
</li>
<li markdown="block">**[Quick tour](examples/workflows/01-quick-tour-and-io/example_01.md)**

Move from raw samples to a validated kriging estimate in one script.
</li>
<li markdown="block">**[Case studies](examples/case-studies/index.md)**

Work through four full deposits from collar tables to reported tonnes and risk.
</li>
</ol>

## With a coding agent

Install the [boitatá plugin](install.md#agent-plugin) in Claude Code, Codex, ChatGPT, or Antigravity. The plugin instructs the agent to inspect `_boitata.pyi` and docstrings in your installed version before writing code.

```text
/plugin marketplace add cratongen/boitata
/plugin install boitata@boitata
```

## What boitatá covers

<div class="grid cards" markdown>

-   :material-database-outline: **[Containers, Arrow and I/O](guide/containers.md)**

    ---

    Store tables, point sets, drill holes, block models, meshes, and polylines in Arrow memory and Parquet files.

-   :material-compass-outline: **[Drill holes and domains](guide/drillholes.md)**

    ---

    Audit collars and surveys, desurvey trajectories, merge interval tables, composite by domain, and flag solids.

-   :material-chart-bell-curve: **[Exploratory analysis and transforms](guide/eda-and-transforms.md)**

    ---

    Decluster preferential drilling, evaluate top cuts, transform compositions with log-ratios, and build Gaussian factors.

-   :material-vector-curve: **[Variography and search plans](guide/variography.md)**

    ---

    Compute directional variograms and variogram maps, fit nested models and coregionalizations, and calibrate search passes.

-   :material-grid: **[Estimation and recoverable resources](guide/estimation.md)**

    ---

    Run ordinary, universal, block, indicator, and cokriging, plus discrete Gaussian change of support and uniform conditioning.

-   :material-dice-multiple-outline: **[Simulation and geological modeling](guide/simulation-and-modeling.md)**

    ---

    Draw deterministic realizations with SGS, turning bands, SIS, plurigaussian, and SNESIM, and build implicit surfaces.

-   :material-check-decagram-outline: **[Validation, classification and protocol](guide/validation-and-protocol.md)**

    ---

    Check global bias, cross-validation, swaths, realization reproduction, resource classification, and `minetypes` exchange.

-   :material-book-open-page-variant-outline: **[Case studies](examples/case-studies/index.md)**

    ---

    Follow coal seam, massive sulfide, iron ore, and nickel laterite workflows from raw tables to final reports.

</div>
