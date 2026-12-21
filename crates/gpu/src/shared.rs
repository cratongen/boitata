//! GPU Shared-Path SGS and Shared-Path SIS execution engines.
//!
//! Both engines execute CPU-planned topological waves across batched realizations
//! in node-major memory layout so consecutive GPU threads coalesce cleanly, then
//! accumulate ensemble summaries directly in VRAM.

use std::sync::Arc;

use bytemuck::{Pod, Zeroable};

use crate::accumulators::{
    ContinuousAccOutput, DomainTable, GpuCatProportions, GpuCategoricalAccumulator,
    GpuContinuousAccumulator, GpuNormalScoreLut, batch_keeps, fold_workgroups,
};
use crate::device::GpuDevice;
use crate::error::{GpuError, Result};

const PHILOX_WGSL: &str = include_str!("shaders/philox.wgsl");
const NORMAL_SCORE_WGSL: &str = include_str!("shaders/normal_score.wgsl");
const SGS_WAVE_WGSL: &str = include_str!("shaders/sgs_wave.wgsl");
const SGS_BACKTRANSFORM_WGSL: &str = include_str!("shaders/sgs_backtransform.wgsl");
const SIS_WAVE_WGSL: &str = include_str!("shaders/sis_wave.wgsl");

const INIT_DATUM_WGSL: &str = r#"
struct InitDatumParams {
    n_datums: u32,
    stride: u32,
    _p0: u32,
    _p1: u32,
};

@group(0) @binding(0) var<uniform> params: InitDatumParams;
@group(0) @binding(1) var<storage, read> datum_nodes: array<u32>;
@group(0) @binding(2) var<storage, read> datum_words: array<u32>;
@group(0) @binding(3) var<storage, read_write> dst: array<u32>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let col = gid.x;
    let d_idx = gid.y + gid.z * 65535u;
    if col >= params.stride || d_idx >= params.n_datums {
        return;
    }
    let node = datum_nodes[d_idx];
    dst[node * params.stride + col] = datum_words[d_idx];
}
"#;

/// Maximum number of categories supported by the GPU Shared-Path SIS shader.
pub const MAX_GPU_SIS_CATEGORIES: usize = 32;

const MAX_WORKGROUPS_PER_DIM: usize = 65_535;

/// One topological wave of SGS nodes prepared for GPU execution.
#[derive(Debug, Clone)]
pub struct GpuSgsWave {
    /// Global lattice node index for each slot in the wave (`len = wave_len`).
    pub nodes: Vec<u32>,
    /// CSR offsets into `nbrs` and `weights` (`len = wave_len + 1`).
    pub offsets: Vec<u32>,
    /// Earlier lattice node indices (`len = nnz`).
    pub nbrs: Vec<u32>,
    /// Simple kriging weights aligned with `nbrs` (`len = nnz`).
    pub weights: Vec<f32>,
    /// Weighted conditioning-data score contribution per slot (`len = wave_len`).
    pub constants: Vec<f32>,
    /// Simple kriging variance (`>= 0`) per slot (`len = wave_len`).
    pub variances: Vec<f32>,
}

/// Optional collocated secondary normal scores for Markov cosimulation on GPU.
#[derive(Debug, Clone, Copy)]
pub struct GpuCollocated<'a> {
    /// Row-major `rows * n_nodes` secondary normal scores (`real_k` reads row `real_k % rows`).
    pub scores: &'a [f32],
    pub rows: usize,
    pub correlation: f32,
    pub sill: f32,
}

/// All host-prepared inputs for a GPU Shared-Path SGS ensemble run.
pub struct GpuSgsSharedInput<'a> {
    pub n_nodes: usize,
    /// Topological waves covering all non-datum nodes in execution order.
    pub waves: &'a [GpuSgsWave],
    /// Optional domain code per lattice node (indexed into `tables`).
    pub target_domains: Option<&'a [u32]>,
    /// Normal-score back-transform tables (one per domain).
    pub tables: &'a [DomainTable],
    /// `(node_index, datum_grade)` pairs for nodes sitting on a datum centroid.
    pub on_datum: &'a [(u32, f32)],
    /// Optional collocated secondary variable for Markov cosimulation.
    pub collocated: Option<GpuCollocated<'a>>,
    pub n_realizations: usize,
    pub seed: u64,
    pub cutoffs: &'a [f64],
    /// 0-based realization indices to read back to host.
    pub keep_indices: &'a [usize],
    /// Optional explicit batch-size cap (0 = auto from VRAM budget).
    pub max_batch: usize,
    /// VRAM budget in bytes (0 = auto from device limits).
    pub memory_budget: u64,
}

/// Result of a GPU Shared-Path SGS ensemble run.
#[derive(Debug, Clone)]
pub struct GpuSgsSharedOutput {
    pub summary: ContinuousAccOutput,
    /// Kept realizations in grades, aligned with `keep_indices`.
    pub kept: Vec<Vec<f64>>,
}

/// One topological wave of SIS nodes prepared for GPU execution.
#[derive(Debug, Clone)]
pub struct GpuSisWave {
    /// Global lattice node index for each slot in the wave (`len = wave_len`).
    pub nodes: Vec<u32>,
    /// CSR offsets into `nbrs` and `weights` (`len = wave_len + 1`).
    pub offsets: Vec<u32>,
    /// Earlier lattice node indices (`len = nnz`).
    pub nbrs: Vec<u32>,
    /// Row-major `wave_len * n_categories` constant probability terms.
    pub constants: Vec<f32>,
    /// Row-major `wave_len * n_categories` prior fallback probabilities.
    pub priors: Vec<f32>,
    /// Row-major `wave_len * n_groups` validity flags (`0` or `1`).
    pub group_valid: Vec<u32>,
    /// Row-major `nnz * n_groups` indicator kriging weights (`[j * n_groups + g]`).
    pub weights: Vec<f32>,
}

/// All host-prepared inputs for a GPU Shared-Path SIS ensemble run.
pub struct GpuSisSharedInput<'a> {
    pub n_nodes: usize,
    pub n_categories: usize,
    pub n_groups: usize,
    /// Maps each category `0..n_categories` to its variogram group `0..n_groups`.
    pub cat_to_group: &'a [u32],
    /// Topological waves covering all non-datum nodes in execution order.
    pub waves: &'a [GpuSisWave],
    /// `(node_index, datum_category)` pairs for nodes sitting on a datum centroid.
    pub on_datum: &'a [(u32, u8)],
    pub n_realizations: usize,
    pub seed: u64,
    /// 0-based realization indices to read back to host.
    pub keep_indices: &'a [usize],
    /// Optional explicit batch-size cap (0 = auto from VRAM budget).
    pub max_batch: usize,
    /// VRAM budget in bytes (0 = auto from device limits).
    pub memory_budget: u64,
}

/// Result of a GPU Shared-Path SIS ensemble run.
#[derive(Debug, Clone)]
pub struct GpuSisSharedOutput {
    /// Row-major `n_nodes * n_categories` occurrence counts across all realizations.
    pub counts: Vec<u32>,
    /// Per-realization category proportions `[realization][category]`.
    pub proportions: Vec<Vec<f64>>,
    /// Kept realizations as category indices `0..n_categories`, aligned with `keep_indices`.
    pub kept: Vec<Vec<usize>>,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct SgsWaveParams {
    wave_len: u32,
    batch: u32,
    real_start: u32,
    has_collocated: u32,
    collocated_rows: u32,
    n_nodes: u32,
    corr: f32,
    sill: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct SgsBackParams {
    total: u32,
    batch: u32,
    has_domains: u32,
    has_on_datum: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct SisWaveParams {
    wave_len: u32,
    batch: u32,
    words_per_node: u32,
    n_categories: u32,
    n_groups: u32,
    _pad: [u32; 3],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct InitDatumParams {
    n_datums: u32,
    stride: u32,
    _pad: [u32; 2],
}

pub(crate) fn init_datum_pipeline(dev: &GpuDevice) -> wgpu::ComputePipeline {
    dev.cached_pipeline("shared-init-datum", || INIT_DATUM_WGSL.to_owned(), "main")
}

pub(crate) fn encode_init_datums(
    dev: &GpuDevice,
    encoder: &mut wgpu::CommandEncoder,
    pipe: &wgpu::ComputePipeline,
    datums: &(usize, wgpu::Buffer, wgpu::Buffer),
    stride: usize,
    dst: &wgpu::Buffer,
) {
    let (n_datums, d_nodes, d_words) = datums;
    let params = dev.uniform(
        "init-datum-params",
        &InitDatumParams {
            n_datums: *n_datums as u32,
            stride: stride as u32,
            _pad: [0; 2],
        },
    );
    let (wg_y, wg_z) = fold_workgroups(*n_datums);
    dev.dispatch(
        encoder,
        pipe,
        &[&params, d_nodes, d_words, dst],
        (stride.div_ceil(64) as u32, wg_y, wg_z),
    );
}

pub(crate) fn sgs_wave_bytes(w: &GpuSgsWave) -> u64 {
    ((w.nodes.len()
        + w.offsets.len()
        + w.nbrs.len()
        + w.weights.len()
        + w.constants.len()
        + w.variances.len())
        * 4) as u64
}

pub(crate) fn validate_sgs_waves(waves: &[GpuSgsWave], label: &str) -> Result<()> {
    for w in waves {
        let wlen = w.nodes.len();
        if wlen == 0 {
            continue;
        }
        if w.offsets.len() != wlen + 1
            || w.constants.len() != wlen
            || w.variances.len() != wlen
            || w.nbrs.len() != w.weights.len()
        {
            return Err(GpuError::InvalidInput(format!(
                "{label} wave array lengths are inconsistent"
            )));
        }
        if (w.offsets[wlen] as usize) > w.nbrs.len() {
            return Err(GpuError::InvalidInput(format!(
                "{label} wave CSR offset exceeds neighbor array length"
            )));
        }
    }
    Ok(())
}

fn validate_sgs_input(input: &GpuSgsSharedInput<'_>) -> Result<()> {
    let (n_nodes, n_reals) = (input.n_nodes, input.n_realizations);
    if n_nodes == 0 || n_reals == 0 {
        return Err(GpuError::InvalidInput(
            "GPU shared-path SGS requires at least 1 node and 1 realization".into(),
        ));
    }
    if input.tables.is_empty() {
        return Err(GpuError::InvalidInput(
            "GPU shared-path SGS requires at least one normal-score table".into(),
        ));
    }
    if let Some(doms) = input.target_domains
        && (doms.len() != n_nodes || doms.iter().any(|&d| (d as usize) >= input.tables.len()))
    {
        return Err(GpuError::InvalidInput(
            "target_domains length or index out of range".into(),
        ));
    }
    if input.on_datum.iter().any(|&(m, _)| (m as usize) >= n_nodes) {
        return Err(GpuError::InvalidInput(
            "on_datum node index out of range".into(),
        ));
    }
    if let Some(c) = input.collocated
        && (c.rows == 0 || c.scores.len() != c.rows * n_nodes)
    {
        return Err(GpuError::InvalidInput(
            "collocated scores length must equal rows * n_nodes with rows > 0".into(),
        ));
    }
    if input.keep_indices.iter().any(|&k| k >= n_reals) {
        return Err(GpuError::InvalidInput(
            "keep_indices contains out-of-range realization index".into(),
        ));
    }
    validate_sgs_waves(input.waves, "SGS")
}

fn validate_sis_input(input: &GpuSisSharedInput<'_>) -> Result<()> {
    let (n_nodes, n_reals, k, ng) = (
        input.n_nodes,
        input.n_realizations,
        input.n_categories,
        input.n_groups,
    );
    if n_nodes == 0 || n_reals == 0 {
        return Err(GpuError::InvalidInput(
            "GPU shared-path SIS requires at least 1 node and 1 realization".into(),
        ));
    }
    if k == 0 || k > MAX_GPU_SIS_CATEGORIES {
        return Err(GpuError::InvalidInput(format!(
            "GPU shared-path SIS supports 1..={MAX_GPU_SIS_CATEGORIES} categories, got {k}"
        )));
    }
    if ng == 0
        || input.cat_to_group.len() != k
        || input.cat_to_group.iter().any(|&g| (g as usize) >= ng)
    {
        return Err(GpuError::InvalidInput(
            "cat_to_group must map each category to a valid group index".into(),
        ));
    }
    if input
        .on_datum
        .iter()
        .any(|&(m, c)| (m as usize) >= n_nodes || (c as usize) >= k)
    {
        return Err(GpuError::InvalidInput(
            "on_datum entry out of range for grid or categories".into(),
        ));
    }
    if input.keep_indices.iter().any(|&idx| idx >= n_reals) {
        return Err(GpuError::InvalidInput(
            "keep_indices contains out-of-range realization index".into(),
        ));
    }
    for w in input.waves {
        let wlen = w.nodes.len();
        if wlen == 0 {
            continue;
        }
        let nnz = w.nbrs.len();
        if w.offsets.len() != wlen + 1
            || w.constants.len() != wlen * k
            || w.priors.len() != wlen * k
            || w.group_valid.len() != wlen * ng
            || w.weights.len() != nnz * ng
            || (w.offsets[wlen] as usize) > nnz
        {
            return Err(GpuError::InvalidInput(
                "SIS wave array lengths or offsets are inconsistent".into(),
            ));
        }
    }
    Ok(())
}

/// Runs Shared-Path SGS on GPU and returns the accumulated summary and kept realizations.
pub fn run_sgs_shared_gpu(
    dev: Arc<GpuDevice>,
    input: &GpuSgsSharedInput<'_>,
) -> Result<GpuSgsSharedOutput> {
    validate_sgs_input(input)?;
    let (n_nodes, n_reals) = (input.n_nodes, input.n_realizations);

    let wave_pipe = dev.cached_pipeline(
        "sgs-wave",
        || format!("{PHILOX_WGSL}\n{SGS_WAVE_WGSL}"),
        "main",
    );
    let back_pipe = dev.cached_pipeline(
        "sgs-backtransform",
        || format!("{NORMAL_SCORE_WGSL}\n{SGS_BACKTRANSFORM_WGSL}"),
        "main",
    );

    let ns_lut = GpuNormalScoreLut::new(&dev, input.tables)?;
    let mut acc = GpuContinuousAccumulator::new(Arc::clone(&dev), n_nodes, n_reals, input.cutoffs)?;

    let target_doms_buf = dev.storage(
        "sgs-target-doms",
        input.target_domains.unwrap_or(&[0u32; 1]),
    );
    let has_on_datum = !input.on_datum.is_empty();
    let (on_datum_flag_buf, on_datum_grade_buf, on_datum_bytes) = if has_on_datum {
        let mut flags = vec![0u32; n_nodes];
        let mut grades = vec![0.0f32; n_nodes];
        for &(m, g) in input.on_datum {
            flags[m as usize] = 1;
            grades[m as usize] = g;
        }
        (
            dev.storage("sgs-on-datum-flag", &flags),
            dev.storage("sgs-on-datum-grade", &grades),
            (n_nodes * 8) as u64,
        )
    } else {
        (
            dev.storage("sgs-on-datum-flag", &[0u32; 1]),
            dev.storage("sgs-on-datum-grade", &[0.0f32; 1]),
            8u64,
        )
    };

    let (collocated_buf, collocated_bytes, collocated_rows, collocated_corr, collocated_sill) =
        match input.collocated {
            Some(c) => (
                dev.storage("sgs-collocated", c.scores),
                (c.scores.len() * 4) as u64,
                c.rows as u32,
                c.correlation,
                c.sill,
            ),
            None => (
                dev.storage("sgs-collocated", &[0.0f32; 1]),
                4u64,
                1,
                0.0,
                1.0,
            ),
        };

    let wave_bufs: Vec<_> = input
        .waves
        .iter()
        .filter(|w| !w.nodes.is_empty())
        .map(|w| {
            (
                w.nodes.len(),
                dev.storage("sgs-w-nodes", &w.nodes),
                dev.storage("sgs-w-offsets", &w.offsets),
                dev.storage("sgs-w-nbrs", &w.nbrs),
                dev.storage("sgs-w-weights", &w.weights),
                dev.storage("sgs-w-constants", &w.constants),
                dev.storage("sgs-w-variances", &w.variances),
            )
        })
        .collect();

    let wave_bytes: u64 = input.waves.iter().map(sgs_wave_bytes).sum();
    let dom_bytes = input.target_domains.map_or(4, |d| d.len() * 4) as u64;
    let static_bytes =
        ns_lut.bytes() + acc.bytes() + dom_bytes + on_datum_bytes + collocated_bytes + wave_bytes;

    let per_real_scores = (n_nodes * 4) as u64;
    let mut batch_cap = dev.budget(input.memory_budget).batch_size(
        static_bytes,
        per_real_scores + 8,
        per_real_scores,
        n_reals,
        64,
    )?;
    if input.max_batch > 0 {
        batch_cap = batch_cap.min(input.max_batch).max(1);
    }
    batch_cap = batch_cap.min(MAX_WORKGROUPS_PER_DIM);

    let scores_buf = dev.storage_empty::<f32>(
        "sgs-scores",
        batch_cap * n_nodes,
        wgpu::BufferUsages::COPY_SRC,
    );
    let mut kept_slots: Vec<Option<Vec<f64>>> = vec![None; input.keep_indices.len()];
    let mut start = 0;

    while start < n_reals {
        let batch = (n_reals - start).min(batch_cap);
        let keys_buf = dev.keys_buf(input.seed, start, batch, None);
        let mut encoder = dev.encoder("sgs-batch-encoder");
        let wg_x = batch.div_ceil(64) as u32;

        for (wlen, nodes, offsets, nbrs, weights, constants, variances) in &wave_bufs {
            let params = dev.uniform(
                "sgs-wave-params",
                &SgsWaveParams {
                    wave_len: *wlen as u32,
                    batch: batch as u32,
                    real_start: start as u32,
                    has_collocated: u32::from(input.collocated.is_some()),
                    collocated_rows,
                    n_nodes: n_nodes as u32,
                    corr: collocated_corr,
                    sill: collocated_sill,
                },
            );
            let (wg_y, wg_z) = fold_workgroups(*wlen);
            dev.dispatch(
                &mut encoder,
                &wave_pipe,
                &[
                    &params,
                    nodes,
                    offsets,
                    nbrs,
                    weights,
                    constants,
                    variances,
                    &keys_buf,
                    &collocated_buf,
                    &scores_buf,
                ],
                (wg_x, wg_y, wg_z),
            );
        }

        let total = u32::try_from(n_nodes * batch)
            .map_err(|_| GpuError::InvalidInput("batch * n_nodes overflows u32".into()))?;
        let back_params = dev.uniform(
            "sgs-back-params",
            &SgsBackParams {
                total,
                batch: batch as u32,
                has_domains: u32::from(input.target_domains.is_some()),
                has_on_datum: u32::from(has_on_datum),
            },
        );
        let (bwg_x, bwg_y) = fold_workgroups((n_nodes * batch).div_ceil(64));
        dev.dispatch(
            &mut encoder,
            &back_pipe,
            &[
                &back_params,
                &target_doms_buf,
                &ns_lut.domains,
                &ns_lut.scores,
                &ns_lut.values,
                &on_datum_flag_buf,
                &on_datum_grade_buf,
                &scores_buf,
            ],
            (bwg_x, bwg_y, 1),
        );

        acc.encode_batch(&mut encoder, &scores_buf, batch, true)?;
        let keeps = batch_keeps(input.keep_indices, start, batch);
        dev.queue().submit(Some(encoder.finish()));
        dev.read_kept_node_major_f32(&scores_buf, n_nodes, batch, &keeps, &mut kept_slots)?;
        start += batch;
    }

    Ok(GpuSgsSharedOutput {
        summary: acc.finish()?,
        kept: kept_slots
            .into_iter()
            .map(Option::unwrap_or_default)
            .collect(),
    })
}

/// Runs Shared-Path SIS on GPU and returns category counts and kept realizations.
pub fn run_sis_shared_gpu(
    dev: Arc<GpuDevice>,
    input: &GpuSisSharedInput<'_>,
) -> Result<GpuSisSharedOutput> {
    validate_sis_input(input)?;
    let (n_nodes, n_reals, n_categories, n_groups) = (
        input.n_nodes,
        input.n_realizations,
        input.n_categories,
        input.n_groups,
    );

    let wave_pipe = dev.cached_pipeline(
        "sis-wave",
        || format!("{PHILOX_WGSL}\n{SIS_WAVE_WGSL}"),
        "main",
    );
    let init_pipe = (!input.on_datum.is_empty()).then(|| init_datum_pipeline(&dev));

    let mut acc = GpuCategoricalAccumulator::new(Arc::clone(&dev), n_nodes, n_categories)?;
    let mut props_acc = GpuCatProportions::new(Arc::clone(&dev), n_nodes, n_reals, n_categories)?;
    let cat_to_group_buf = dev.storage("sis-cat-to-group", input.cat_to_group);

    let datum_bufs = (!input.on_datum.is_empty()).then(|| {
        let nodes: Vec<u32> = input.on_datum.iter().map(|&(m, _)| m).collect();
        let words: Vec<u32> = input
            .on_datum
            .iter()
            .map(|&(_, c)| u32::from(c) * 0x0101_0101u32)
            .collect();
        (
            nodes.len(),
            dev.storage("sis-datum-nodes", &nodes),
            dev.storage("sis-datum-words", &words),
        )
    });

    let wave_bufs: Vec<_> = input
        .waves
        .iter()
        .filter(|w| !w.nodes.is_empty())
        .map(|w| {
            (
                w.nodes.len(),
                dev.storage("sis-w-nodes", &w.nodes),
                dev.storage("sis-w-offsets", &w.offsets),
                dev.storage("sis-w-nbrs", &w.nbrs),
                dev.storage("sis-w-constants", &w.constants),
                dev.storage("sis-w-priors", &w.priors),
                dev.storage("sis-w-valid", &w.group_valid),
                dev.storage("sis-w-weights", &w.weights),
            )
        })
        .collect();

    let wave_bytes: u64 = input
        .waves
        .iter()
        .map(|w| {
            ((w.nodes.len()
                + w.offsets.len()
                + w.nbrs.len()
                + w.constants.len()
                + w.priors.len()
                + w.group_valid.len()
                + w.weights.len())
                * 4) as u64
        })
        .sum();
    let static_bytes =
        (n_nodes * n_categories * 4 + n_categories * 4 + input.on_datum.len() * 8 + n_nodes * 3)
            as u64
            + wave_bytes;

    let budget = dev.budget(input.memory_budget);
    let max_words_by_binding = budget.binding_limit() / ((n_nodes * 4) as u64).max(1);
    if max_words_by_binding == 0 {
        return Err(GpuError::OutOfMemory(format!(
            "single-word SIS buffer ({:.1} MB) exceeds GPU max binding size ({:.1} MB)",
            (n_nodes * 4) as f64 / 1e6,
            budget.binding_limit() as f64 / 1e6,
        )));
    }
    let max_reals_by_binding = max_words_by_binding
        .saturating_mul(4)
        .min(usize::MAX as u64) as usize;

    let mut batch_cap = budget
        .batch_size(static_bytes, n_nodes as u64 + 8, n_nodes as u64, n_reals, 4)?
        .min(max_reals_by_binding);
    if input.max_batch > 0 {
        batch_cap = batch_cap.min(input.max_batch).max(1);
    }
    batch_cap = batch_cap.min(65_532);
    if batch_cap > 4 && batch_cap < n_reals {
        batch_cap = (batch_cap / 4) * 4;
    }

    let cats_buf = dev.storage_empty::<u32>(
        "sis-cats",
        n_nodes * batch_cap.div_ceil(4),
        wgpu::BufferUsages::COPY_SRC,
    );
    let mut kept_slots: Vec<Option<Vec<usize>>> = vec![None; input.keep_indices.len()];
    let mut start = 0;

    while start < n_reals {
        let batch = (n_reals - start).min(batch_cap);
        let words_per_node = batch.div_ceil(4);
        let keys_buf = dev.keys_buf(input.seed, start, batch, None);
        let mut encoder = dev.encoder("sis-batch-encoder");
        let wg_x = words_per_node.div_ceil(64) as u32;

        if let (Some(pipe), Some(datums)) = (&init_pipe, &datum_bufs) {
            encode_init_datums(&dev, &mut encoder, pipe, datums, words_per_node, &cats_buf);
        }

        for (wlen, nodes, offsets, nbrs, constants, priors, group_valid, weights) in &wave_bufs {
            let params = dev.uniform(
                "sis-wave-params",
                &SisWaveParams {
                    wave_len: *wlen as u32,
                    batch: batch as u32,
                    words_per_node: words_per_node as u32,
                    n_categories: n_categories as u32,
                    n_groups: n_groups as u32,
                    _pad: [0; 3],
                },
            );
            let (wg_y, wg_z) = fold_workgroups(*wlen);
            dev.dispatch(
                &mut encoder,
                &wave_pipe,
                &[
                    &params,
                    nodes,
                    offsets,
                    nbrs,
                    constants,
                    priors,
                    group_valid,
                    weights,
                    &cat_to_group_buf,
                    &keys_buf,
                    &cats_buf,
                ],
                (wg_x, wg_y, wg_z),
            );
        }

        acc.encode_batch(&mut encoder, &cats_buf, batch, words_per_node);
        props_acc.encode_batch(&mut encoder, &cats_buf, batch, words_per_node);

        let keeps = batch_keeps(input.keep_indices, start, batch);
        dev.queue().submit(Some(encoder.finish()));
        dev.read_kept_packed_cats(&cats_buf, n_nodes, words_per_node, &keeps, &mut kept_slots)?;
        start += batch;
    }

    Ok(GpuSisSharedOutput {
        counts: acc.finish()?,
        proportions: props_acc.finish()?,
        kept: kept_slots
            .into_iter()
            .map(Option::unwrap_or_default)
            .collect(),
    })
}
