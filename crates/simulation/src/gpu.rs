//! GPU dispatch and high-throughput Turning Bands execution.

use crate::error::{Result, SimError};
use crate::post::{CategoricalSummary, ContinuousOptions, ContinuousSummary, Keep};
use crate::sgs::Domains;
use crate::shared::{Collocated, SharedSgs};
use crate::turning_bands::TurningBandsParams;
use estimation::lva::LocalAnisotropy;
use variogram::Variogram;

#[cfg(feature = "gpu")]
pub use boitata_gpu::{
    Device, GpuInfo, default_device, gpu_available, gpu_info, set_default_device,
    snesim::SnesimGpuMode,
};

#[cfg(not(feature = "gpu"))]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SnesimGpuMode {
    #[default]
    Wave,
    Sequential,
}

#[cfg(not(feature = "gpu"))]
impl SnesimGpuMode {
    pub fn parse(name: &str) -> Result<Self> {
        match name {
            "wave" | "WAVE" => Ok(Self::Wave),
            "sequential" | "SEQUENTIAL" => Ok(Self::Sequential),
            other => Err(SimError::InvalidParameters(format!(
                "unknown SNESIM GPU mode {other:?}; expected 'wave' or 'sequential'"
            ))),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Wave => "wave",
            Self::Sequential => "sequential",
        }
    }
}

#[cfg(not(feature = "gpu"))]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Device {
    #[default]
    Cpu,
    Gpu,
    Auto,
}

#[cfg(not(feature = "gpu"))]
impl Device {
    pub fn parse(name: &str) -> Result<Self> {
        match name {
            "cpu" | "CPU" => Ok(Self::Cpu),
            "gpu" | "GPU" => Ok(Self::Gpu),
            "auto" | "AUTO" => Ok(Self::Auto),
            other => Err(SimError::InvalidParameters(format!(
                "unknown device {other:?}; expected 'cpu', 'gpu', or 'auto'"
            ))),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Cpu => "cpu",
            Self::Gpu => "gpu",
            Self::Auto => "auto",
        }
    }
}

#[cfg(not(feature = "gpu"))]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GpuInfo {
    pub name: String,
    pub backend: String,
    pub device_type: String,
    pub driver: String,
    pub max_buffer_size: u64,
    pub max_storage_buffer_binding_size: u64,
    pub max_compute_invocations_per_workgroup: u32,
}

#[cfg(not(feature = "gpu"))]
pub fn default_device() -> Device {
    Device::Cpu
}

#[cfg(not(feature = "gpu"))]
pub fn set_default_device(_device: Device) {}

#[cfg(not(feature = "gpu"))]
pub fn gpu_available() -> bool {
    false
}

#[cfg(not(feature = "gpu"))]
pub fn gpu_info() -> Option<GpuInfo> {
    None
}

/// Checks why a Turning Bands summary call cannot run on GPU, if it cannot.
pub fn turning_bands_gpu_unsupported(
    vg_nscore: &Variogram,
    params: &TurningBandsParams,
    options: &ContinuousOptions,
    has_trend: bool,
    varying_domains: bool,
    has_upscale: bool,
) -> Option<&'static str> {
    if vg_nscore.structures.iter().all(|s| s.sill <= 0.0) {
        return Some("pure-nugget variograms");
    }
    if has_trend {
        return Some("trend conditioning");
    }
    if varying_domains {
        return Some("per-realization domains");
    }
    if has_upscale {
        return Some("block/panel upscaling");
    }
    if params.search.high_grade.is_some() {
        return Some("high-grade restrictions");
    }
    if params.search.soft.is_some() {
        return Some("soft domain boundaries");
    }
    if options.stores() {
        return Some("quantiles or tolerances");
    }
    if options.tonnage.is_some() {
        return Some("grade-tonnage curves");
    }
    None
}

/// Checks why a Shared-Path SGS call cannot run on GPU, if it cannot.
pub fn sgs_gpu_unsupported(
    search: &[estimation::Search],
    options: &ContinuousOptions,
    has_trend: bool,
    varying_domains: bool,
    has_upscale: bool,
) -> Option<&'static str> {
    if let Some(why) = crate::shared::shared_unsupported(search, varying_domains) {
        return Some(why);
    }
    if has_trend {
        return Some("trend conditioning");
    }
    if has_upscale {
        return Some("block/panel upscaling");
    }
    if options.stores() {
        return Some("quantiles or tolerances");
    }
    if options.tonnage.is_some() {
        return Some("grade-tonnage curves");
    }
    None
}

/// Checks why a Shared-Path SIS call cannot run on GPU, if it cannot.
pub fn sis_gpu_unsupported(
    search: &[estimation::Search],
    n_categories: usize,
    has_anisotropy: bool,
    has_blocks: bool,
    has_clean: bool,
) -> Option<&'static str> {
    if let Some(why) = crate::shared::shared_unsupported(search, false) {
        return Some(why);
    }
    if has_anisotropy {
        return Some("local anisotropy");
    }
    if has_blocks {
        return Some("block support upscaling");
    }
    if has_clean {
        return Some("post-simulation cleaning");
    }
    if n_categories > 32 {
        return Some("more than 32 categories");
    }
    None
}

#[cfg(feature = "gpu")]
pub(crate) fn categorical_summary_from_gpu(
    n: usize,
    n_nodes: usize,
    n_categories: usize,
    counts: &[u32],
    proportions: Vec<Vec<f64>>,
    kept: Vec<usize>,
    realizations: Vec<Vec<usize>>,
) -> CategoricalSummary {
    let nf = n.max(1) as f64;
    let inv_log_k = if n_categories > 1 {
        1.0 / (n_categories as f64).ln()
    } else {
        0.0
    };
    let mut probabilities = vec![vec![0.0; n_nodes]; n_categories];
    let mut most_likely = vec![0usize; n_nodes];
    let mut entropy = vec![0.0; n_nodes];

    for i in 0..n_nodes {
        let base = i * n_categories;
        let mut best_c = 0usize;
        let mut best_cnt = 0u32;
        let mut h = 0.0;
        for c in 0..n_categories {
            let cnt = counts[base + c];
            let p = f64::from(cnt) / nf;
            probabilities[c][i] = p;
            if cnt > best_cnt {
                best_cnt = cnt;
                best_c = c;
            }
            if p > 0.0 {
                h -= p * p.ln();
            }
        }
        most_likely[i] = best_c;
        entropy[i] = (h * inv_log_k).clamp(0.0, 1.0);
    }

    CategoricalSummary {
        n,
        probabilities,
        most_likely,
        entropy,
        proportions,
        kept,
        realizations,
    }
}

/// Runs Shared-Path SGS on GPU with wave-scheduled coalesced draws and on-GPU
/// summary accumulation.
#[cfg(feature = "gpu")]
#[allow(clippy::too_many_arguments)]
pub fn sgs_shared_gpu_summary(
    data_locs: &[(f64, f64, f64)],
    data_vals: &[f64],
    data_weights: Option<&[f64]>,
    data_holes: Option<&[u32]>,
    domains: Option<Domains<'_>>,
    vg_nscore: &Variogram,
    shared: &SharedSgs<'_>,
    n: usize,
    collocated: Option<&Collocated<'_>>,
    local: Option<&LocalAnisotropy>,
    options: &ContinuousOptions,
    memory: u64,
) -> Result<ContinuousSummary> {
    use boitata_gpu::GpuDevice;
    use boitata_gpu::accumulators::DomainTable;
    use boitata_gpu::shared::{GpuCollocated, GpuSgsSharedInput, GpuSgsWave, run_sgs_shared_gpu};
    use estimation::search::SearchTree;
    use rayon::prelude::*;
    use transforms::normal::phi;

    use crate::lattice::{Template, default_levels, multigrid_path};
    use crate::sgs::{Transforms, check, data, tree};
    use crate::shared::{Context, Plan, datum_nodes, fallback, plan, waves};

    if n == 0 {
        return Err(SimError::InvalidParameters(
            "need at least one realization".into(),
        ));
    }
    if let Some(why) = sgs_gpu_unsupported(shared.search, options, false, false, false) {
        return Err(SimError::InvalidParameters(format!(
            "GPU SGS does not yet support {why}"
        )));
    }
    options.keep.validate(n)?;
    let lattice = shared.lattice;
    let n_nodes = lattice.len();
    if data_locs.len() != data_vals.len() {
        return Err(SimError::InvalidParameters("data length mismatch".into()));
    }
    if data_locs.is_empty() {
        return Err(SimError::InsufficientData("no conditioning data".into()));
    }
    if shared.search.is_empty() {
        return Err(SimError::InvalidParameters(
            "need at least one search".into(),
        ));
    }
    check(domains, data_locs.len(), n_nodes)?;
    if local.is_some_and(|l| l.len() != n_nodes) {
        return Err(SimError::InvalidParameters(
            "one local anisotropy per grid node".into(),
        ));
    }
    if collocated
        .is_some_and(|c| c.scores.is_empty() || c.scores.iter().any(|r| r.len() != n_nodes))
    {
        return Err(SimError::InvalidParameters(
            "one secondary value per node".into(),
        ));
    }

    let dev = GpuDevice::global().map_err(|e| SimError::Gpu(e.to_string()))?;
    let vg_nscore = &crate::sgs::unit_sill(vg_nscore);
    let holes = crate::holes(data_holes, data_locs.len())?;
    let transforms = Transforms::fit(data_vals, data_weights, domains.map(|d| d.0), None)?;
    let samples = data(data_locs, data_vals, holes, domains.map(|d| d.0));
    let trees: Vec<SearchTree> = shared
        .search
        .iter()
        .map(|s| tree(&samples, s, vg_nscore, local))
        .collect();
    let templates = match local {
        None => trees
            .iter()
            .zip(shared.search)
            .map(|(t, s)| Template::new(lattice, t.frame(), s.radius))
            .collect::<Result<Vec<_>>>()?,
        Some(local) => {
            let scale = local.scales.iter().copied().reduce(f64::max).unwrap_or(1.0);
            let frame = trees[0].frame();
            shared
                .search
                .iter()
                .map(|s| Template::new(lattice, frame, s.radius * scale))
                .collect::<Result<Vec<_>>>()?
        }
    };
    let top = shared
        .levels
        .unwrap_or_else(|| default_levels(lattice, &templates[0]));
    let on_datum = datum_nodes(lattice, data_locs, domains);
    let mut skip = vec![false; n_nodes];
    for &(m, _) in &on_datum {
        skip[m] = true;
    }
    let (path, rank) = multigrid_path(lattice, top, shared.seed, &skip)?;
    drop(skip);

    let sill = vg_nscore.total_sill();
    let ctx = Context {
        fallback: fallback(&samples, shared.search, vg_nscore, local),
        lattice,
        samples,
        scores: transforms.scores.clone(),
        trees,
        templates,
        search: shared.search,
        vg: vg_nscore,
        node_domains: domains.map(|d| d.1),
        rank,
        marginal: if collocated.is_some() { sill } else { 1.0 },
        local,
    };

    let plans: Vec<Plan> = path
        .par_iter()
        .map(|&m| plan(&ctx, m as usize))
        .collect::<Result<_>>()?;
    let wave_groups = if path.is_empty() {
        Vec::new()
    } else {
        waves(&path, &ctx.rank, |t| plans[t].nodes.iter().map(|&(m, _)| m))
    };
    let gpu_waves: Vec<GpuSgsWave> = wave_groups
        .into_iter()
        .map(|group| {
            let mut nodes = Vec::with_capacity(group.len());
            let mut offsets = Vec::with_capacity(group.len() + 1);
            let mut nbrs = Vec::new();
            let mut weights = Vec::new();
            let mut constants = Vec::with_capacity(group.len());
            let mut variances = Vec::with_capacity(group.len());
            offsets.push(0u32);
            for t in group {
                nodes.push(path[t]);
                let p = &plans[t];
                for &(nbr, w) in &p.nodes {
                    nbrs.push(nbr);
                    weights.push(w as f32);
                }
                offsets.push(nbrs.len() as u32);
                constants.push(p.constant as f32);
                variances.push(p.variance as f32);
            }
            GpuSgsWave {
                nodes,
                offsets,
                nbrs,
                weights,
                constants,
                variances,
            }
        })
        .collect();

    let tables: Vec<DomainTable> = transforms
        .domains
        .iter()
        .map(|opt| match opt {
            Some(t) => {
                let tbl = t.table();
                let first = tbl.scores.first().copied().unwrap_or(0.0);
                let last = tbl.scores.last().copied().unwrap_or(0.0);
                DomainTable {
                    scores: tbl.scores.iter().map(|&x| x as f32).collect(),
                    values: tbl.values.iter().map(|&x| x as f32).collect(),
                    tail_lo: tbl.tails.0 as f32,
                    tail_hi: tbl.tails.1 as f32,
                    phi_first: phi(first) as f32,
                    one_minus_phi_last: (1.0 - phi(last)) as f32,
                }
            }
            None => DomainTable {
                scores: vec![],
                values: vec![],
                tail_lo: 0.0,
                tail_hi: 0.0,
                phi_first: 0.5,
                one_minus_phi_last: 0.5,
            },
        })
        .collect();

    let on_datum_gpu: Vec<(u32, f32)> = on_datum
        .iter()
        .map(|&(m, k)| (m as u32, data_vals[k] as f32))
        .collect();
    let coll_flat: Vec<f32> = collocated
        .map(|c| {
            c.scores
                .iter()
                .flat_map(|row| row.iter().map(|&v| v as f32))
                .collect()
        })
        .unwrap_or_default();
    let gpu_collocated = collocated.map(|c| GpuCollocated {
        scores: &coll_flat,
        rows: c.scores.len(),
        correlation: c.correlation as f32,
        sill: sill as f32,
    });

    let kept_indices = options.keep.kept(n);
    let input = GpuSgsSharedInput {
        n_nodes,
        waves: &gpu_waves,
        target_domains: domains.map(|d| d.1),
        tables: &tables,
        on_datum: &on_datum_gpu,
        collocated: gpu_collocated,
        n_realizations: n,
        seed: shared.seed,
        cutoffs: &options.cutoffs,
        keep_indices: &kept_indices,
        max_batch: 0,
        memory_budget: memory,
    };

    let out = run_sgs_shared_gpu(dev, &input).map_err(|e| SimError::Gpu(e.to_string()))?;
    Ok(ContinuousSummary {
        n,
        mean: out.summary.mean,
        variance: out.summary.variance,
        cutoffs: options.cutoffs.clone(),
        probability_above: out.summary.probability_above,
        mean_above: out.summary.mean_above,
        quantiles: vec![],
        quantile_values: vec![],
        tolerances: vec![],
        precision: vec![],
        realization_mean: out.summary.realization_mean,
        realization_above: out.summary.realization_above,
        kept: kept_indices,
        realizations: out.kept,
        grade_tonnage: None,
    })
}

#[cfg(not(feature = "gpu"))]
#[allow(clippy::too_many_arguments)]
pub fn sgs_shared_gpu_summary(
    _data_locs: &[(f64, f64, f64)],
    _data_vals: &[f64],
    _data_weights: Option<&[f64]>,
    _data_holes: Option<&[u32]>,
    _domains: Option<Domains<'_>>,
    _vg_nscore: &Variogram,
    _shared: &SharedSgs<'_>,
    _n: usize,
    _collocated: Option<&Collocated<'_>>,
    _local: Option<&LocalAnisotropy>,
    _options: &ContinuousOptions,
    _memory: u64,
) -> Result<ContinuousSummary> {
    Err(SimError::Gpu(
        "GPU support is not compiled in (enable the `gpu` feature)".into(),
    ))
}

/// Runs Shared-Path SIS on GPU with wave-scheduled packed-u32 indicator draws
/// and on-GPU categorical summary accumulation.
#[cfg(feature = "gpu")]
#[allow(clippy::too_many_arguments)]
pub fn sis_shared_gpu_summary(
    data_locs: &[(f64, f64, f64)],
    data_cats: &[usize],
    data_holes: Option<&[u32]>,
    n_categories: usize,
    variograms: &[Variogram],
    proportions: Option<(&[Vec<f64>], &[Vec<f64>])>,
    shared: &SharedSgs<'_>,
    n: usize,
    keep: &Keep,
    memory: u64,
) -> Result<CategoricalSummary> {
    use boitata_gpu::GpuDevice;
    use boitata_gpu::shared::{GpuSisSharedInput, GpuSisWave, run_sis_shared_gpu};
    use estimation::krige::{Kind, krige};
    use rayon::prelude::*;

    use crate::shared::{Context, datum_nodes, fallback, located, neighbors, waves};
    use crate::sis::{Inputs, inputs, variogram_groups};

    if n == 0 {
        return Err(SimError::InvalidParameters(
            "need at least one realization".into(),
        ));
    }
    if let Some(why) = sis_gpu_unsupported(shared.search, n_categories, false, false, false) {
        return Err(SimError::InvalidParameters(format!(
            "GPU SIS does not yet support {why}"
        )));
    }
    keep.validate(n)?;
    let [search] = shared.search else {
        return Err(SimError::InvalidParameters("SIS takes one search".into()));
    };

    let dev = GpuDevice::global().map_err(|e| SimError::Gpu(e.to_string()))?;
    let lattice = shared.lattice;
    let n_nodes = lattice.len();
    let Inputs {
        samples,
        means,
        local,
        marg,
    } = inputs(
        data_locs,
        data_cats,
        data_holes,
        n_nodes,
        n_categories,
        variograms,
        search,
        proportions,
    )?;

    let vg = &variograms[0];
    let trees = vec![crate::sgs::tree(&samples, search, vg, None)];
    let templates = vec![crate::lattice::Template::new(
        lattice,
        trees[0].frame(),
        search.radius,
    )?];
    let top = shared
        .levels
        .unwrap_or_else(|| crate::lattice::default_levels(lattice, &templates[0]));
    let on_datum = datum_nodes(lattice, data_locs, None);
    let mut skip = vec![false; n_nodes];
    for &(m, _) in &on_datum {
        skip[m] = true;
    }
    let (path, rank) = crate::lattice::multigrid_path(lattice, top, shared.seed, &skip)?;
    drop(skip);

    let ctx = Context {
        fallback: fallback(&samples, shared.search, vg, None),
        lattice,
        samples,
        scores: vec![],
        trees,
        templates,
        search: shared.search,
        vg,
        node_domains: None,
        rank,
        local: None,
        marginal: 0.0,
    };
    let kind = match local {
        Some(_) => Kind::Simple { mean: 0.0 },
        None => Kind::Ordinary,
    };
    let (reps, groups) = variogram_groups(variograms, false);
    let n_groups = reps.len();
    let mut cat_to_group = vec![0u32; n_categories];
    for (g, members) in groups.iter().enumerate() {
        for &c in members {
            cat_to_group[c] = g as u32;
        }
    }
    let prior = |m: usize| -> &[f64] { local.as_ref().map_or(&marg, |rows| &rows[m]) };

    struct NodeSisPlan {
        constant: Vec<f32>,
        prior: Vec<f32>,
        nodes: Vec<u32>,
        valid: Vec<u32>,
        weights: Vec<f32>,
    }

    let plans: Vec<NodeSisPlan> = path
        .par_iter()
        .map(|&m_u32| {
            let m = m_u32 as usize;
            let target = lattice.location(m);
            let near = neighbors(&ctx, m);
            let p = prior(m);
            let prior_f32: Vec<f32> = p.iter().map(|&v| v as f32).collect();
            if near.is_empty() {
                return NodeSisPlan {
                    constant: prior_f32.clone(),
                    prior: prior_f32,
                    nodes: vec![],
                    valid: vec![0u32; n_groups],
                    weights: vec![],
                };
            }
            let selected = located(&ctx, &near);
            let grp_w: Vec<Option<Vec<f64>>> = reps
                .iter()
                .map(|&r| {
                    krige(kind, &target, &selected, &variograms[r])
                        .ok()
                        .map(|e| e.weights)
                })
                .collect();
            let mut constant = vec![0.0f32; n_categories];
            for (c, value) in constant.iter_mut().enumerate() {
                let g = cat_to_group[c] as usize;
                let Some(w) = &grp_w[g] else {
                    *value = p[c] as f32;
                    continue;
                };
                let mut acc = 0.0;
                for (&(_, is_node, i), &wj) in near.iter().zip(w) {
                    let i = i as usize;
                    let mean = match is_node {
                        true => local.as_ref().map_or(0.0, |rows| rows[i][c]),
                        false => means.get(i).map_or(0.0, |row| row[c]),
                    };
                    let on = !is_node && data_cats[i] == c;
                    acc += wj * (f64::from(u8::from(on)) - mean);
                }
                if local.is_some() {
                    acc += p[c];
                }
                *value = acc as f32;
            }
            let mut nodes = vec![];
            let mut kept_j = vec![];
            for (j, &(_, is_node, i)) in near.iter().enumerate() {
                if is_node {
                    nodes.push(i);
                    kept_j.push(j);
                }
            }
            let valid: Vec<u32> = grp_w.iter().map(|w| u32::from(w.is_some())).collect();
            let mut flat_w = vec![0.0f32; kept_j.len() * n_groups];
            for (pos, &j) in kept_j.iter().enumerate() {
                for (g, w) in grp_w.iter().enumerate() {
                    if let Some(w) = w {
                        flat_w[pos * n_groups + g] = w[j] as f32;
                    }
                }
            }
            NodeSisPlan {
                constant,
                prior: prior_f32,
                nodes,
                valid,
                weights: flat_w,
            }
        })
        .collect();

    let wave_groups = if path.is_empty() {
        Vec::new()
    } else {
        waves(&path, &ctx.rank, |t| plans[t].nodes.iter().copied())
    };
    let gpu_waves: Vec<GpuSisWave> = wave_groups
        .into_iter()
        .map(|group| {
            let mut nodes = Vec::with_capacity(group.len());
            let mut offsets = Vec::with_capacity(group.len() + 1);
            let mut nbrs = Vec::new();
            let mut constants = Vec::with_capacity(group.len() * n_categories);
            let mut priors = Vec::with_capacity(group.len() * n_categories);
            let mut group_valid = Vec::with_capacity(group.len() * n_groups);
            let mut weights = Vec::new();
            offsets.push(0u32);
            for t in group {
                nodes.push(path[t]);
                let p = &plans[t];
                nbrs.extend_from_slice(&p.nodes);
                offsets.push(nbrs.len() as u32);
                constants.extend_from_slice(&p.constant);
                priors.extend_from_slice(&p.prior);
                group_valid.extend_from_slice(&p.valid);
                weights.extend_from_slice(&p.weights);
            }
            GpuSisWave {
                nodes,
                offsets,
                nbrs,
                constants,
                priors,
                group_valid,
                weights,
            }
        })
        .collect();

    let on_datum_gpu: Vec<(u32, u8)> = on_datum
        .iter()
        .map(|&(m, k)| (m as u32, data_cats[k] as u8))
        .collect();
    let kept_indices = keep.kept(n);
    let input = GpuSisSharedInput {
        n_nodes,
        n_categories,
        n_groups,
        cat_to_group: &cat_to_group,
        waves: &gpu_waves,
        on_datum: &on_datum_gpu,
        n_realizations: n,
        seed: shared.seed,
        keep_indices: &kept_indices,
        max_batch: 0,
        memory_budget: memory,
    };

    let out = run_sis_shared_gpu(dev, &input).map_err(|e| SimError::Gpu(e.to_string()))?;
    Ok(categorical_summary_from_gpu(
        n,
        n_nodes,
        n_categories,
        &out.counts,
        out.proportions,
        kept_indices,
        out.kept,
    ))
}

#[cfg(not(feature = "gpu"))]
#[allow(clippy::too_many_arguments)]
pub fn sis_shared_gpu_summary(
    _data_locs: &[(f64, f64, f64)],
    _data_cats: &[usize],
    _data_holes: Option<&[u32]>,
    _n_categories: usize,
    _variograms: &[Variogram],
    _proportions: Option<(&[Vec<f64>], &[Vec<f64>])>,
    _shared: &SharedSgs<'_>,
    _n: usize,
    _keep: &Keep,
    _memory: u64,
) -> Result<CategoricalSummary> {
    Err(SimError::Gpu(
        "GPU support is not compiled in (enable the `gpu` feature)".into(),
    ))
}

/// Runs Turning Bands on GPU with on-GPU summary accumulation and returns a
/// [`ContinuousSummary`] matching CPU statistics.
#[cfg(feature = "gpu")]
#[allow(clippy::too_many_arguments)]
pub fn turning_bands_gpu_summary(
    data_locs: &[(f64, f64, f64)],
    data_vals: &[f64],
    data_weights: Option<&[f64]>,
    data_holes: Option<&[u32]>,
    data_domains: Option<&[u32]>,
    target_locs: &[(f64, f64, f64)],
    target_domains: Option<&[u32]>,
    vg_nscore: &Variogram,
    params: &TurningBandsParams,
    n: usize,
    options: &ContinuousOptions,
) -> Result<ContinuousSummary> {
    use boitata_gpu::GpuDevice;
    use boitata_gpu::accumulators::DomainTable;
    use boitata_gpu::turning_bands::{
        GpuBandStructure, GpuConditioningCsr, GpuTurningBandsInput, run_turning_bands_gpu,
    };
    use estimation::search::SearchTree;
    use nalgebra::{Matrix3, Vector3};
    use rayon::prelude::*;
    use transforms::normal::phi;

    use crate::conditioning::Conditioning;
    use crate::sgs::{Transforms, data};
    use crate::turning_bands::{band_factor, band_width, bounds};

    if n == 0 {
        return Err(SimError::InvalidParameters(
            "need at least one realization".into(),
        ));
    }
    if data_locs.len() != data_vals.len() {
        return Err(SimError::InvalidParameters("data length mismatch".into()));
    }
    if data_locs.is_empty() {
        return Err(SimError::InsufficientData("no conditioning data".into()));
    }
    if target_locs.is_empty() {
        return Err(SimError::InvalidParameters("no targets".into()));
    }
    if let Some(why) =
        turning_bands_gpu_unsupported(vg_nscore, params, options, false, false, false)
    {
        return Err(SimError::InvalidParameters(format!(
            "GPU turning bands does not yet support {why}"
        )));
    }
    options.keep.validate(n)?;

    match (data_domains.is_some(), target_domains) {
        (true, None) => {
            return Err(SimError::InvalidParameters(
                "the data have domains; give the targets' domains".into(),
            ));
        }
        (false, Some(_)) => {
            return Err(SimError::InvalidParameters(
                "target domains need data domains".into(),
            ));
        }
        (_, Some(d)) if d.len() != target_locs.len() => {
            return Err(SimError::InvalidParameters("one domain per node".into()));
        }
        _ => {}
    }

    let dev = GpuDevice::global().map_err(|e| SimError::Gpu(e.to_string()))?;
    let holes = crate::holes(data_holes, data_locs.len())?;
    let transforms = Transforms::fit(data_vals, data_weights, data_domains, None)?;

    if let Some(doms) = target_domains {
        for &code in doms {
            if transforms
                .domains
                .get(code as usize)
                .and_then(Option::as_ref)
                .is_none()
            {
                return Err(SimError::InvalidParameters(format!(
                    "domain {code} has no samples"
                )));
            }
        }
    }

    let tables: Vec<DomainTable> = transforms
        .domains
        .iter()
        .map(|opt| match opt {
            Some(t) => {
                let tbl = t.table();
                let first = tbl.scores.first().copied().unwrap_or(0.0);
                let last = tbl.scores.last().copied().unwrap_or(0.0);
                DomainTable {
                    scores: tbl.scores.iter().map(|&x| x as f32).collect(),
                    values: tbl.values.iter().map(|&x| x as f32).collect(),
                    tail_lo: tbl.tails.0 as f32,
                    tail_hi: tbl.tails.1 as f32,
                    phi_first: phi(first) as f32,
                    one_minus_phi_last: (1.0 - phi(last)) as f32,
                }
            }
            None => DomainTable {
                scores: vec![],
                values: vec![],
                tail_lo: 0.0,
                tail_hi: 0.0,
                phi_first: 0.5,
                one_minus_phi_last: 0.5,
            },
        })
        .collect();

    // Shift all coordinates relative to box midpoint in f64 before casting to f32 (UTM safety).
    let (dlo, dhi) = bounds(data_locs);
    let (tlo, thi) = bounds(target_locs);
    let lo = std::array::from_fn::<_, 3, _>(|i| dlo[i].min(tlo[i]));
    let hi = std::array::from_fn::<_, 3, _>(|i| dhi[i].max(thi[i]));
    let origin = std::array::from_fn::<_, 3, _>(|i| 0.5 * (lo[i] + hi[i]));

    let to_isotropic = vg_nscore
        .anisotropy
        .as_ref()
        .map_or_else(Matrix3::identity, |a| a.matrix());

    let to_iso_vec4 = |p: [f64; 3]| -> [f32; 4] {
        let v = to_isotropic * Vector3::new(p[0] - origin[0], p[1] - origin[1], p[2] - origin[2]);
        [v[0] as f32, v[1] as f32, v[2] as f32, 0.0]
    };

    let mut corners = [[0.0f32; 4]; 8];
    let mut clo = Vector3::repeat(f64::INFINITY);
    let mut chi = Vector3::repeat(f64::NEG_INFINITY);
    for (idx, corner) in corners.iter_mut().enumerate() {
        let p: [f64; 3] = std::array::from_fn(|axis| {
            if (idx >> axis) & 1 == 0 {
                lo[axis]
            } else {
                hi[axis]
            }
        });
        let v = to_isotropic * Vector3::new(p[0] - origin[0], p[1] - origin[1], p[2] - origin[2]);
        clo = clo.inf(&v);
        chi = chi.sup(&v);
        *corner = [v[0] as f32, v[1] as f32, v[2] as f32, 0.0];
    }
    let diameter = (chi - clo).norm();

    let total_struct_sill: f64 = vg_nscore.structures.iter().map(|s| s.sill).sum();
    let active_structs: Vec<_> = vg_nscore
        .structures
        .iter()
        .filter(|s| s.sill > 0.0)
        .collect();
    if active_structs.is_empty() {
        return Err(SimError::InvalidParameters(
            "GPU turning bands needs at least one structure with positive sill".into(),
        ));
    }

    let structures: Vec<GpuBandStructure> = active_structs
        .par_iter()
        .map(|s| {
            let step = params.step.unwrap_or(s.range / 50.0);
            if !(step.is_finite() && step > 0.0) {
                return Err(SimError::InvalidParameters(format!(
                    "the band step is {step}; give a positive step or structures of positive range"
                )));
            }
            let n_nodes = ((diameter / step).ceil() as usize + 2).max(2);
            let unit = Variogram::single(s.model, 1.0, s.range);
            let width = band_width(&unit, n_nodes, step);
            let rows = band_factor(&unit, n_nodes, step, width)?;
            let mut flat = vec![0.0f32; n_nodes * width];
            for (i, row) in rows.iter().enumerate() {
                let pad = width - row.len();
                for (k, &val) in row.iter().enumerate() {
                    flat[i * width + pad + k] = val as f32;
                }
            }
            Ok(GpuBandStructure {
                step: step as f32,
                weight: (s.sill / total_struct_sill).sqrt() as f32,
                n_nodes,
                width,
                factor: flat,
            })
        })
        .collect::<Result<_>>()?;

    let data_pts: Vec<[f32; 4]> = data_locs
        .iter()
        .map(|&(x, y, z)| to_iso_vec4([x, y, z]))
        .collect();
    let target_pts: Vec<[f32; 4]> = target_locs
        .par_iter()
        .map(|&(x, y, z)| to_iso_vec4([x, y, z]))
        .collect();
    let data_scores: Vec<f32> = transforms.scores.iter().map(|&s| s as f32).collect();

    let samples = data(data_locs, data_vals, holes, data_domains);
    let tree = SearchTree::new(&samples, &params.search, Some(vg_nscore));
    let cond = Conditioning::new(target_locs, target_domains, &tree, &samples, vg_nscore)?;
    let (offsets, datums, weights) = cond.to_csr_f32();
    let conditioning = GpuConditioningCsr {
        offsets,
        datums,
        weights,
    };

    let kept_indices = options.keep.kept(n);
    let nugget = (vg_nscore.nugget / vg_nscore.total_sill()).clamp(0.0, 1.0) as f32;
    let input = GpuTurningBandsInput {
        corners,
        data_pts: &data_pts,
        data_scores: &data_scores,
        target_pts: &target_pts,
        target_domains,
        conditioning: &conditioning,
        tables: &tables,
        structures: &structures,
        n_bands: params.n_bands,
        nugget,
        n_realizations: n,
        seed: params.seed,
        cutoffs: &options.cutoffs,
        keep_indices: &kept_indices,
        max_batch: 0,
        memory_budget: params.memory,
    };

    let out = run_turning_bands_gpu(dev, &input).map_err(|e| SimError::Gpu(e.to_string()))?;
    Ok(ContinuousSummary {
        n,
        mean: out.summary.mean,
        variance: out.summary.variance,
        cutoffs: options.cutoffs.clone(),
        probability_above: out.summary.probability_above,
        mean_above: out.summary.mean_above,
        quantiles: vec![],
        quantile_values: vec![],
        tolerances: vec![],
        precision: vec![],
        realization_mean: out.summary.realization_mean,
        realization_above: out.summary.realization_above,
        kept: kept_indices,
        realizations: out.kept,
        grade_tonnage: None,
    })
}

#[cfg(not(feature = "gpu"))]
#[allow(clippy::too_many_arguments)]
pub fn turning_bands_gpu_summary(
    _data_locs: &[(f64, f64, f64)],
    _data_vals: &[f64],
    _data_weights: Option<&[f64]>,
    _data_holes: Option<&[u32]>,
    _data_domains: Option<&[u32]>,
    _target_locs: &[(f64, f64, f64)],
    _target_domains: Option<&[u32]>,
    _vg_nscore: &Variogram,
    _params: &TurningBandsParams,
    _n: usize,
    _options: &ContinuousOptions,
) -> Result<ContinuousSummary> {
    Err(SimError::Gpu(
        "GPU support is not compiled in (enable the `gpu` feature)".into(),
    ))
}

#[cfg(all(test, feature = "gpu"))]
mod tests {
    use super::*;
    use crate::post::Keep;
    use crate::turning_bands::{TurningBandsEnsemble, bounds};
    use estimation::Search;
    use variogram::{Model, Variogram};

    fn synthetic_problem(
        offset: [f64; 3],
    ) -> (Vec<(f64, f64, f64)>, Vec<f64>, Vec<(f64, f64, f64)>) {
        let data: Vec<_> = (0..120)
            .map(|i| {
                (
                    offset[0] + ((i * 37) % 100) as f64 * 1.0,
                    offset[1] + ((i * 53) % 100) as f64 * 1.0,
                    offset[2],
                )
            })
            .collect();
        let vals: Vec<f64> = data
            .iter()
            .map(|p| {
                2.0 + ((p.0 - offset[0]) / 20.0).sin() + 0.5 * ((p.1 - offset[1]) / 30.0).cos()
            })
            .collect();
        let mut grid: Vec<_> = (0..900)
            .map(|i| {
                (
                    offset[0] + (i % 30) as f64 * 3.3,
                    offset[1] + (i / 30) as f64 * 3.3,
                    offset[2],
                )
            })
            .collect();
        // Put the first 5 data locations directly in the grid to verify exact conditioning.
        grid[..5].copy_from_slice(&data[..5]);
        (data, vals, grid)
    }

    #[test]
    fn gpu_turning_bands_honors_data_and_matches_cpu_statistics() {
        let (data, vals, grid) = synthetic_problem([0.0; 3]);
        let vg = Variogram {
            nugget: 0.1,
            ..Variogram::single(Model::Spherical, 0.9, 30.0)
        };
        let params = TurningBandsParams {
            n_bands: 300,
            seed: 42,
            search: Search {
                min_samples: 1,
                max_samples: 24,
                radius: 60.0,
                ..Default::default()
            },
            ..Default::default()
        };
        let opts = ContinuousOptions {
            cutoffs: vec![1.5, 2.5],
            keep: Keep::Indices(vec![0, 17, 63]),
            ..Default::default()
        };

        let gpu = turning_bands_gpu_summary(
            &data, &vals, None, None, None, &grid, None, &vg, &params, 128, &opts,
        )
        .unwrap();

        assert_eq!(gpu.n, 128);
        assert_eq!(gpu.kept, vec![0, 17, 63]);
        assert_eq!(gpu.realizations.len(), 3);

        // Exact hard-data honoring at collocated points (even with nugget > 0).
        for r in &gpu.realizations {
            for i in 0..5 {
                assert!(
                    (r[i] - vals[i]).abs() < 1e-3,
                    "datum {i} not honored: got {}, want {}",
                    r[i],
                    vals[i]
                );
            }
        }

        // Compare ensemble mean & variance against CPU Turning Bands.
        let (lo, hi) = bounds(&grid);
        let cpu = TurningBandsEnsemble::new(
            &data, &vals, None, None, None, None, lo, hi, &vg, &params, 128,
        )
        .unwrap()
        .summary(&grid, None, None, &opts)
        .unwrap();

        let mean_diff = gpu
            .mean
            .iter()
            .zip(&cpu.mean)
            .map(|(a, b)| (a - b).abs())
            .sum::<f64>()
            / grid.len() as f64;
        assert!(mean_diff < 0.08, "mean diff {mean_diff}");

        let avg_var_gpu = gpu.variance.iter().sum::<f64>() / grid.len() as f64;
        let avg_var_cpu = cpu.variance.iter().sum::<f64>() / grid.len() as f64;
        assert!(
            (avg_var_gpu - avg_var_cpu).abs() / avg_var_cpu.max(1e-6) < 0.15,
            "avg variance gpu={avg_var_gpu} cpu={avg_var_cpu}"
        );
    }

    #[test]
    fn gpu_turning_bands_is_deterministic_and_utm_safe() {
        let (data, vals, grid) = synthetic_problem([500_000.0, 8_000_000.0, 1_200.0]);
        let vg = Variogram::single(Model::Spherical, 1.0, 30.0);
        let params = TurningBandsParams {
            n_bands: 200,
            seed: 9,
            search: Search {
                min_samples: 1,
                max_samples: 16,
                radius: 50.0,
                ..Default::default()
            },
            ..Default::default()
        };
        let opts = ContinuousOptions {
            cutoffs: vec![2.0],
            keep: Keep::Indices(vec![0, 5]),
            ..Default::default()
        };

        let a = turning_bands_gpu_summary(
            &data, &vals, None, None, None, &grid, None, &vg, &params, 32, &opts,
        )
        .unwrap();
        let b = turning_bands_gpu_summary(
            &data, &vals, None, None, None, &grid, None, &vg, &params, 32, &opts,
        )
        .unwrap();

        assert_eq!(a.mean, b.mean);
        assert_eq!(a.variance, b.variance);
        assert_eq!(a.realizations, b.realizations);
        for i in 0..5 {
            assert!((a.realizations[0][i] - vals[i]).abs() < 1e-3);
        }
    }

    #[test]
    fn gpu_sgs_shared_honors_data_and_matches_cpu() {
        let geom = boitata_core::Geometry {
            origin: [0.0; 3],
            size: [3.0, 3.0, 1.0],
            count: [24, 24, 1],
            rotation: [0.0; 3],
        };
        let lattice = crate::Lattice::regular(geom);
        let data: Vec<_> = (0..40)
            .map(|i| {
                let m = (i * 13) % lattice.len();
                lattice.location(m)
            })
            .collect();
        let vals: Vec<f64> = data
            .iter()
            .map(|p| 3.0 + (p.0 / 15.0).sin() + 0.5 * (p.1 / 20.0).cos())
            .collect();
        let vg = Variogram {
            nugget: 0.05,
            ..Variogram::single(Model::Spherical, 0.95, 25.0)
        };
        let search = [Search {
            min_samples: 1,
            max_samples: 16,
            radius: 40.0,
            ..Default::default()
        }];
        let shared = SharedSgs {
            lattice: &lattice,
            search: &search,
            levels: None,
            seed: 17,
        };
        let opts = ContinuousOptions {
            cutoffs: vec![2.5, 3.5],
            keep: Keep::Indices(vec![0, 10]),
            ..Default::default()
        };

        let gpu = sgs_shared_gpu_summary(
            &data, &vals, None, None, None, &vg, &shared, 64, None, None, &opts, 0,
        )
        .unwrap();
        let gpu2 = sgs_shared_gpu_summary(
            &data, &vals, None, None, None, &vg, &shared, 64, None, None, &opts, 0,
        )
        .unwrap();
        assert_eq!(gpu.mean, gpu2.mean);
        assert_eq!(gpu.realizations, gpu2.realizations);

        // Hard data on centroids honored exactly.
        for (idx, &loc) in data.iter().enumerate() {
            let cell = geom.locate([loc.0, loc.1, loc.2]).unwrap().0;
            let node = lattice.node_at(cell).unwrap();
            for r in &gpu.realizations {
                assert!(
                    (r[node] - vals[idx]).abs() < 1e-4,
                    "SGS datum {idx} mismatch: got {}, want {}",
                    r[node],
                    vals[idx]
                );
            }
        }

        // Compare ensemble mean against CPU sgs_shared.
        let cpu_batch = crate::sgs_shared(
            &data,
            &vals,
            None,
            None,
            None,
            None,
            &vg,
            &shared,
            0..64,
            None,
            None,
        )
        .unwrap();
        let mut cpu_mean = vec![0.0; lattice.len()];
        for k in 0..64 {
            let r = cpu_batch.realization(k);
            for (m, v) in cpu_mean.iter_mut().zip(r) {
                *m += v / 64.0;
            }
        }
        let diff = gpu
            .mean
            .iter()
            .zip(&cpu_mean)
            .map(|(a, b)| (a - b).abs())
            .sum::<f64>()
            / lattice.len() as f64;
        assert!(diff < 0.12, "SGS GPU vs CPU mean diff {diff}");
    }

    #[test]
    fn gpu_sis_shared_honors_data_and_reproduces_proportions() {
        let geom = boitata_core::Geometry {
            origin: [0.0; 3],
            size: [2.0, 2.0, 1.0],
            count: [20, 20, 1],
            rotation: [0.0; 3],
        };
        let lattice = crate::Lattice::regular(geom);
        let data: Vec<_> = (0..60)
            .map(|i| lattice.location((i * 7) % lattice.len()))
            .collect();
        let cats: Vec<usize> = (0..60).map(|i| i % 3).collect();
        let vgs = vec![
            Variogram::single(Model::Spherical, 1.0, 15.0),
            Variogram::single(Model::Spherical, 1.0, 15.0),
            Variogram::single(Model::Spherical, 1.0, 15.0),
        ];
        let search = [Search {
            min_samples: 1,
            max_samples: 12,
            radius: 25.0,
            ..Default::default()
        }];
        let shared = SharedSgs {
            lattice: &lattice,
            search: &search,
            levels: None,
            seed: 23,
        };
        let keep = Keep::Indices(vec![0, 5, 31]);

        let gpu = sis_shared_gpu_summary(&data, &cats, None, 3, &vgs, None, &shared, 64, &keep, 0)
            .unwrap();
        let gpu2 = sis_shared_gpu_summary(&data, &cats, None, 3, &vgs, None, &shared, 64, &keep, 0)
            .unwrap();
        assert_eq!(gpu.probabilities, gpu2.probabilities);
        assert_eq!(gpu.realizations, gpu2.realizations);
        assert_eq!(gpu.proportions.len(), 64);

        // Probabilities sum to 1 at every node.
        for i in 0..lattice.len() {
            let s: f64 = (0..3).map(|c| gpu.probabilities[c][i]).sum();
            assert!((s - 1.0).abs() < 1e-6);
        }
        // Hard data on centroids honored exactly.
        for (idx, &loc) in data.iter().enumerate() {
            let cell = geom.locate([loc.0, loc.1, loc.2]).unwrap().0;
            let node = lattice.node_at(cell).unwrap();
            for r in &gpu.realizations {
                assert_eq!(r[node], cats[idx]);
            }
        }
        // Proportions across realizations roughly balanced (~1/3 each).
        for c in 0..3 {
            let mean_p = gpu.proportions.iter().map(|row| row[c]).sum::<f64>() / 64.0;
            assert!(
                (mean_p - 1.0 / 3.0).abs() < 0.12,
                "cat {c} mean prop {mean_p}"
            );
        }
    }
}
