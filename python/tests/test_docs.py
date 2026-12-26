import importlib.util
from pathlib import Path
from types import SimpleNamespace

import boitata as bt
import pytest
import yaml

ROOT = Path(__file__).parents[2]
HOOKS = ROOT / "docs" / "hooks.py"
MKDOCS = ROOT / "mkdocs.yml"


@pytest.fixture(scope="module")
def hooks():
    if not HOOKS.is_file():
        pytest.skip("docs/hooks.py not present")
    spec = importlib.util.spec_from_file_location("hooks", HOOKS)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_every_public_name_has_an_api_entry(hooks):
    documented = {name for _, _, names in hooks.sections() for name in names}
    assert set(bt.__all__) - documented == set()


def test_mkdocs_nav_has_six_standard_tabs():
    class _Loader(yaml.SafeLoader):
        pass

    _Loader.add_multi_constructor("", lambda loader, suffix, node: None)
    cfg = yaml.load(MKDOCS.read_text(encoding="utf-8"), Loader=_Loader)
    tabs = [next(iter(item)) for item in cfg["nav"]]
    assert tabs == ["Home", "Install", "Guide", "Examples", "Case studies", "API"]


def test_search_ranking_and_common_links(hooks):
    guide = SimpleNamespace(file=SimpleNamespace(src_uri="guide/containers.md"), meta={})
    out = hooks.on_page_markdown("See [common](../../common.py).", guide)
    assert guide.meta["search"] == {"boost": 2}
    assert "https://github.com/cratongen/boitata/blob/main/examples/common.py" in out

    times = SimpleNamespace(
        file=SimpleNamespace(src_uri="examples/workflows/01-a/mg_execution_times.md"), meta={}
    )
    hooks.on_page_markdown("# Times", times)
    assert times.meta["search"] == {"exclude": True}


def test_used_in_finds_calls_and_chips_prefer_case_studies(hooks):
    pages = [
        ("examples/case-studies/01-a/case_01.md", "Case One", "ok = bt.OrdinaryKriging(v)"),
        ("examples/workflows/01-b/example_01.md", "Workflow Two", "ok.OrdinaryKriging(\nbt.describe(v)"),
        ("examples/workflows/02-c/example_02.md", "Workflow Three", "df.describe()"),
    ]
    uses = hooks.used_in(["OrdinaryKriging", "describe"], pages)
    assert [t for _, t in uses["OrdinaryKriging"]] == ["Case One", "Workflow Two"]
    assert [t for _, t in uses["describe"]] == ["Workflow Two"]

    chips = hooks.used_in_chips(uses["OrdinaryKriging"], cap=1)
    assert "[Case One](../../examples/case-studies/01-a/case_01.md)" in chips
    assert "Workflow Two" not in chips
    assert hooks.used_in_chips([]) == ""

    scripts = [uri for uri, _, _ in hooks.script_pages(ROOT)]
    n_cases = sum(u.startswith("examples/case-studies/") for u in scripts)
    n_workflows = sum(u.startswith("examples/workflows/") for u in scripts)
    assert n_cases == 4
    assert n_workflows == 14
    assert all(u.startswith("examples/case-studies/") for u in scripts[:n_cases])
