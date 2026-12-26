"""Run each example script (`example_NN.py`) cell by cell and write its README.md.

The module docstring is the opening text. Cells start with `# %%` (code), `# %% [markdown]` (prose), or
`# %% [hidden]` (executed, not shown).

`render.py workflows/01-quick-tour-and-io` renders one page, no argument renders every page, and `--index`
rewrites `examples/README.md` from the scripts without running them.
"""

import ast
import contextlib
import io
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

ROOT = Path(__file__).resolve().parent
DATASETS = {
    "clustered_metal_survey": "Clustered metal survey",
    "clustered_metal_survey_exhaustive": "Clustered metal survey",
    "topsoil_metals": "Topsoil metals",
}
STOPLIST = {"datasets", "plot", "plot3d", "read_csv"}
LINK = re.compile(r"\]\((?!https?:|#)([^)\s]+)\)")
sys.path.insert(0, str(ROOT))
import common


def cells(source: str):
    kind, lines = None, []
    for line in source.splitlines():
        if line.startswith("# %%"):
            if kind is not None:
                yield kind, "\n".join(lines).strip("\n")
            kind = "markdown" if "[markdown]" in line else "hidden" if "[hidden]" in line else "code"
            lines = []
        elif kind is not None:
            lines.append(line)
    if kind is not None:
        yield kind, "\n".join(lines).strip("\n")


def render(script: Path) -> str:
    namespace = {"__file__": str(script), "__name__": "__main__"}
    parts = [ast.get_docstring(ast.parse(script.read_text(encoding="utf-8")))]
    for kind, body in cells(script.read_text(encoding="utf-8")):
        if kind == "markdown":
            parts.append(
                "\n".join(
                    line[2:] if line.startswith("# ") else line.lstrip("#") for line in body.splitlines()
                )
            )
            continue
        common.SAVED.clear()
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            exec(compile(body, str(script), "exec"), namespace)  # noqa: S102
        if kind == "hidden":
            continue
        block = f"<details><summary>Python</summary>\n\n```python\n{body}\n```\n\n</details>"
        printed = out.getvalue().rstrip()
        if printed:
            block += f"\n\n```text\n{printed}\n```"
        for figure in common.SAVED:
            block += f"\n\n![{figure.stem}]({figure.name})"
        parts.append(block)
    parts.append(f"Full script: [`{script.name}`]({script.name})")
    return "\n\n".join(parts) + "\n"


def categories() -> list[Path]:
    return [ROOT / name for name in ("workflows", "case-studies") if (ROOT / name / "README.txt").is_file()]


def scripts(category: Path) -> list[Path]:
    return sorted([*category.glob("*/example_*.py"), *category.glob("*/case_*.py")])


def dataset(name: str) -> str:
    name = name.replace("-", "_")
    return DATASETS.get(name, name.replace("_", " ").capitalize())


def summary(script: Path) -> tuple[str, str, str, str]:
    source = script.read_text(encoding="utf-8")
    tree = ast.parse(source)
    title = ast.get_docstring(tree).splitlines()[0].removeprefix("# ")
    datasets, covers = {}, {}
    for node in sorted(
        (n for n in ast.walk(tree) if isinstance(n, (ast.Attribute, ast.Call))),
        key=lambda n: (n.lineno, n.col_offset),
    ):
        if isinstance(node, ast.Call):
            continue
        base = node.value
        if isinstance(base, ast.Name) and base.id == "bt":
            covers[node.attr] = None
        elif isinstance(base, ast.Attribute) and isinstance(base.value, ast.Name) and base.value.id == "bt":
            if base.attr == "datasets":
                datasets[dataset(node.attr)] = None
            elif base.attr in ("plot", "plot3d"):
                covers[f"{base.attr}.{node.attr}"] = None
    covers = ", ".join(f"`{name}`" for name in covers if name not in STOPLIST)
    steps = "; ".join(line[5:].strip() for line in source.splitlines() if line.startswith("# ## "))
    return title, ", ".join(datasets) or "Synthetic", covers, steps


def index() -> str:
    lines = [
        "# Examples",
        "",
        "Curated workflow examples and end-to-end case studies built on deterministic `bt.datasets` generators.",
    ]
    for category in categories():
        heading = (category / "README.txt").read_text(encoding="utf-8").splitlines()[0].removeprefix("# ")
        last = "Steps" if category.name == "case-studies" else "Covers"
        lines += ["", f"## {heading}", "", f"| # | Example | Dataset | {last} |", "| --- | --- | --- | --- |"]
        for script in scripts(category):
            title, datasets, covers, steps = summary(script)
            link = script.parent.relative_to(ROOT).as_posix()
            number = int(script.parent.name[:2])
            lines.append(
                f"| {number} | [{title}]({link}/{script.name}) | {datasets} | {steps if last == 'Steps' else covers} |"
            )
    lines += [
        "",
        "Run `mise run examples` to execute every script and refresh figures, or `mise run docs-build` to build the full MkDocs gallery.",
    ]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    if "--index" in sys.argv[1:]:
        (ROOT / "README.md").write_text(index(), encoding="utf-8", newline="\n")
        print("wrote README.md")
        sys.exit()
    pages = sys.argv[1:] or [p.parent.relative_to(ROOT).as_posix() for c in categories() for p in scripts(c)]
    for page in pages:
        (script,) = [*((ROOT / page).glob("example_*.py")), *((ROOT / page).glob("case_*.py"))]
        (script.parent / "README.md").write_text(render(script), encoding="utf-8", newline="\n")
        print(f"rendered {page}")
