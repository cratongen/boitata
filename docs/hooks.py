import html
import inspect
import re
from pathlib import Path

ROOT = Path(__file__).parents[1]
DOC_TITLE = re.compile(r'^\s*(?:"""|\'\'\')\s*#\s*(.+)')
SOURCE = re.compile(r"\]\((?:\.\./)+common\.py\)")
SENTENCE = re.compile(r"(?<=\.)\s+(?=[A-Z`])")

API = """
containers: Containers and I/O
    Table PointSet BlockModel BlockModelFile Mesh MeshReport Polylines LocalGrid UnitArray
    Topography topography outline spatial convex_hull grid_surface
    read_csv write_csv read_gslib write_gslib read_parquet write_parquet read_mesh write_mesh
    read_segy write_segy read_shapefile write_shapefile read_geojson write_geojson read_geopackage write_geopackage
    read_geotiff write_geotiff read_jpeg write_jpeg read_vtk write_vtk set_units units
datasets: Datasets and plots
    datasets plot plot3d
drillholes: Drill holes and domains
    Drillholes merge_intervals check_drillholes fix_drillholes duplicates hole_distance
    PolygonSelector point_in_polygon polygon_distance assign_domain block_shell contact_distance
    buffer_domains remove_small_units smooth_classes map_blocks domain_change transition_matrix
    domains Domains
    vertical_proportions combine_proportions planned_drillholes snap_to_surface
eda: Exploratory analysis
    Categories describe describe_by correlation swath contact soft_boundary capping capping_report
    despike data_spacing spatial_bootstrap paired_bias
transforms: Transforms and pipelines
    Pipeline NormalScore Capping HermiteAnamorphosis BoxCox PPMT PCA MAF StepwiseConditional GaussianImputer
    Declustering cell_declustering polygon_declustering weight_declustering Trend detrend Unfold
    correct_distribution affine_correction indirect_lognormal_correction normal_cdf normal_ppf
    GaussianMixture KernelDensity
    Clip Log Log10 Scale DropDuplicates DropNull FillNull Keep NormalizeText RenameColumns Replace
    ToNull ToNumber replace_below_detection
compositional: Compositional data
    closure alr alr_inverse clr clr_inverse ilr ilr_inverse ALR CLR ILR
    aitchison_distance aitchison_inner_product aitchison_norm
    composition_center partition_basis perturbation powering total_variance variation_matrix
variography: Variography
    Structure Variogram ExperimentalVariogram experimental_variogram dissemination
    VariogramSet experimental_variograms VariogramMap variogram_map h_scatter pairs
    Coregionalization Transiogram experimental_transiogram VariogramVolume variogram_volume
    local_variogram_parameters LocalAnisotropy
estimation: Estimation
    Search calibrate_search neighborhood_stats HighGrade OrdinaryKriging SimpleKriging BlockKriging
    UniversalKriging ExternalDriftKriging FactorialKriging DualKriging BayesianKriging Cokriging
    IndicatorKriging MultipleIndicatorKriging CategoricalIndicatorKriging MultigaussianKriging
    InverseDistance NearestNeighbor MovingAverage MovingMedian LocalLeastSquares
recoverable: Recoverable resources
    UniformConditioning DisjunctiveKriging change_of_support upscale downscale
simulation: Simulation and GPU
    SGS DSS TurningBands MultivariateSimulation SIS Plurigaussian SimulationSummary CategoricalSummary
    IndicatorSummary CategoricalIndicatorSummary check_realizations RealizationCheck
    gibbs localize object_training_image training_image_consistency SNESIM ImageQuilting
    select_realizations default_device set_default_device gpu_available gpu_info
modeling: Modeling
    ImplicitModel
validation: Checking models
    CrossValidation IndicatorCrossValidation CategoricalCrossValidation validate_model global_bias
    block_correlation compare compare_models grade_tonnage classify uncertainty_curve required_spacing
    spacing_study
errors: Errors
    BoitataError InvalidInput MissingColumn FileError
"""


def sections():
    """Return (slug, title, names) per API section, in `API` order."""
    for block in re.split(r"\n(?=\S)", API.strip()):
        head, _, names = block.partition("\n")
        slug, _, title = head.partition(": ")
        yield slug, title, names.split()


def on_config(config, **kwargs):
    """Build the API nav with an overview page and one page per public symbol."""
    nav = [
        {title: [{"Overview": f"api/{slug}/index.md"}] + [{name: f"api/{slug}/{name}.md"} for name in names]}
        for slug, title, names in sections()
    ]
    config["nav"] = [
        {"API": nav} if isinstance(item, dict) and "API" in item else item for item in config["nav"]
    ]
    return config


def on_files(files, config, **kwargs):
    """Generate the API pages with docstring summaries and cross-links to gallery scripts."""
    import boitata
    from mkdocs.structure.files import File

    uses = used_in([name for _, _, names in sections() for name in names], script_pages(ROOT))
    for slug, title, names in sections():
        rows = ["| Name | Summary | Used in |", "| --- | --- | --- |"]
        for name in names:
            doc = inspect.getdoc(getattr(boitata, name)) or ""
            summary = SENTENCE.split(" ".join(doc.split()), 1)[0].replace("|", "\\|")
            rows.append(f"| [`{name}`]({name}.md) | {summary} | {len(uses[name]) or ''} |")
            page = f"::: boitata.{name}\n    options:\n      heading_level: 1\n" + used_in_chips(uses[name])
            files.append(File.generated(config, f"api/{slug}/{name}.md", content=page))
        index = f"# {title}\n\n" + "\n".join(rows) + "\n"
        files.append(File.generated(config, f"api/{slug}/index.md", content=index))
    return files


def on_page_markdown(markdown, page, **kwargs):
    """Tune search ranking and resolve common.py links."""
    uri = page.file.src_uri
    if uri.endswith("mg_execution_times.md"):
        page.meta["search"] = {"exclude": True}
    elif uri.startswith("guide/"):
        page.meta["search"] = {"boost": 2}
    return SOURCE.sub("](https://github.com/cratongen/boitata/blob/main/examples/common.py)", markdown)


def script_pages(root):
    """Yield (page path under docs/, title, source) for case studies first, then workflow examples."""
    cases = sorted(root.glob("examples/case-studies/*/case_*.py"))
    workflows = sorted(root.glob("examples/workflows/*/example_*.py"))
    for path in [*cases, *workflows]:
        text = path.read_text("utf-8")
        title = DOC_TITLE.match(text)
        yield (
            path.relative_to(root).with_suffix(".md").as_posix(),
            title[1].strip() if title else path.stem,
            text,
        )


def used_in(names, pages):
    """Find gallery pages referencing each symbol as `bt.Name` or `.Name(` for classes."""
    pages = list(pages)
    uses = {}
    for name in names:
        pattern = rf"\b(?:bt|boitata)\.{name}\b" + (rf"|\.{name}\(" if name[0].isupper() else "")
        uses[name] = [(uri, title) for uri, title, text in pages if re.search(pattern, text)]
    return uses


def used_in_chips(links, cap=8):
    """Format "Used in" chips linking an API page (two levels deep) to gallery pages."""
    if not links:
        return ""
    chips = "\n".join(
        f'<li markdown="span">[{html.escape(title)}](../../{uri})</li>' for uri, title in links[:cap]
    )
    return f'\n**Used in**\n\n<ul class="bt-used-in" markdown="1">\n{chips}\n</ul>\n'
