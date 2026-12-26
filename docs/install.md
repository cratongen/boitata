# Install

`boitatá` ships on PyPI as `boitata`. Each platform gets one `abi3` wheel covering Linux (`x86_64` and `aarch64`), macOS (Intel and Apple Silicon), and Windows (`x64`) for Python 3.11 and newer. You do not need a Rust or C compiler.

```sh
pip install "boitata[all]"
```

```python
import boitata as bt
```

## Environment managers

### venv and pip

```sh
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install "boitata[all]"
```

### uv

```sh
uv add "boitata[all]"            # inside a uv project
uv pip install "boitata[all]"    # inside any virtual environment
```

### Poetry

```sh
poetry add "boitata[all]"
```

### conda or mamba

Install Python dependencies from `conda-forge`, then install `boitata` with `--no-deps` so `pip` does not overwrite conda packages.

```sh
conda create -n geo -c conda-forge python numpy matplotlib anywidget polars pandas pyarrow pip
conda activate geo
pip install --no-deps boitata
```

### pixi

```sh
pixi add python numpy matplotlib anywidget polars pandas pyarrow
pixi add --pypi "boitata[all]"
```

## Extras

NumPy is the only required dependency. `boitatá` imports optional dependencies on first use and names the missing package in the error message.

| pip extra | Adds | conda-forge packages |
| --- | --- | --- |
| (none) | `numpy` | `numpy` |
| `plot` | `boitata.plot` Matplotlib charts | `matplotlib` (or `matplotlib-base`) |
| `3d` | Two-way notebook widget for `boitata.plot3d` | `anywidget` |
| `export` | Headless `Scene.screenshot` rendering | `playwright` |
| `all` | `plot`, `3d`, and `to_polars`, `to_pandas`, `to_pyarrow` | `matplotlib anywidget polars pandas pyarrow` |

## Minimum versions

| Package | Minimum |
| --- | --- |
| Python | 3.11 |
| NumPy | 1.26 (1.x and 2.x) |
| Matplotlib | 3.8 |
| anywidget | 0.9 |
| Playwright | 1.45 |
| Polars | 1.4 |
| pandas | 2.2 |
| PyArrow | 16 |

## 3D scenes and screenshots

`boitata.plot3d` renders in the browser with WebGL, so the Python host needs no local OpenGL driver or display. `Scene.screenshot` renders scenes through headless Chromium via Playwright (`export` extra). On a minimal Linux image, install Chromium and its system libraries once:

```sh
playwright install --with-deps chromium
```

If Jupyter runs in a separate environment from your kernel, install `anywidget` in both environments. Without `anywidget`, scenes render as standalone HTML pages without two-way Python sync.

## Built-in datasets

`boitata.datasets` generates every dataset deterministically from a seed on call. Nothing downloads at runtime, so examples and tests work offline and behind corporate proxies.

## Air-gapped installs

Download the wheels on a connected machine that matches the target OS, architecture, and Python version. Transfer the directory and install without an index:

```sh
pip download "boitata[all]" -d wheels
pip install --no-index --find-links wheels "boitata[all]"
```

## Agent plugin

The agent plugin gives coding agents a concise reference covering `boitata` container types, keyword-only conventions, `(azimuth, dip, rake)` rotations, missing-value handling, and Parquet or JSON persistence. It instructs the agent to inspect `_boitata.pyi` and docstrings from your installed version before writing code.

One plugin works across Claude Code, Codex, ChatGPT, and Antigravity. Start a new session after installing.

### Claude Code

Add this repository as a marketplace and install the plugin:

```text
/plugin marketplace add cratongen/boitata
/plugin install boitata@boitata
```

From a shell, run `claude plugin marketplace add cratongen/boitata` followed by `claude plugin install boitata@boitata`. Pass `--scope project` to record the plugin in `.claude/settings.json` for your team. Run `/plugin marketplace update boitata` after a release to refresh the skill.

### Claude apps

In Claude on the web or desktop, open **Customize > Plugins**, select **Add > Add marketplace**, and paste `https://github.com/cratongen/boitata`. Install `boitata` from the list. Because Claude runs code in its own sandbox, ask it to run `pip install "boitata[all]"` before executing scripts.

### Codex

```sh
codex plugin marketplace add cratongen/boitata
codex plugin add boitata@boitata
```

Inside a session, `/plugins` lists the marketplace and installs the plugin. Run `codex plugin marketplace upgrade boitata` to update it.

### ChatGPT

ChatGPT reads the same plugin format as Codex. In the desktop app, register the marketplace with the first Codex command above and restart the app. Select `boitatá` under **Plugins** to install it. In a workspace, an administrator imports `cratongen/boitata` as a GitHub marketplace for the team.

### Antigravity

```sh
agy plugin install https://github.com/cratongen/boitata/tree/main/packaging/plugin
```

Run `agy plugin list` to confirm installation, and rerun the install command to pull updates.

### Other agents

The skill follows the [Agent Skills](https://agentskills.io) specification. Copy [`packaging/plugin/skills/boitata`](https://github.com/cratongen/boitata/tree/main/packaging/plugin/skills/boitata) into your agent's skills directory (usually `.agents/skills/`).

The plugin adds no runtime tools and sends no network requests. You can inspect its full contents in [`SKILL.md`](https://github.com/cratongen/boitata/blob/main/packaging/plugin/skills/boitata/SKILL.md).

## Building from source

Building `boitatá` from source requires Rust 1.97 or newer (pinned in `rust-toolchain.toml`) and a C compiler.

```sh
mise run build
mise run test
```

Run `mise run compat` to build wheels into `dist/` and test them across isolated `venv`, `uv`, `pixi`, and `conda` environments. Pass one mode name (`dist`, `venv`, `uv`, `pixi`, or `conda`) to run a single environment.
