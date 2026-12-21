//! GPU Shared-Path Direct Sequential Simulation (DSS) execution engine.
//!
//! Executes CPU-planned topological waves across batched realizations in
//! node-major `values[node * batch + b]` layout using the `(m, s)` moment
//! lookup table and normal-score back-transform directly in VRAM, then
//! accumulates ensemble summaries on GPU.

use std::sync::Arc;

use bytemuck::{Pod, Zeroable};

use crate::accumulators::{
    ContinuousAccOutput, DomainTable, GpuContinuousAccumulator, GpuNormalScoreLut, batch_keeps,
    fold_workgroups,
};
use crate::device::GpuDevice;
use crate::error::{GpuError, Result};
use crate::shared::{
    GpuSgsWave, encode_init_datums, init_datum_pipeline, sgs_wave_bytes, validate_sgs_waves,
};

const PHILOX_WGSL: &str = include_str!("shaders/philox.wgsl");
const NORMAL_SCORE_WGSL: &str = include_str!("shaders/normal_score.wgsl");
const DSS_WAVE_WGSL: &str = include_str!("shaders/dss_wave.wgsl");

/// Number of Gaussian mean grid points `m` in `[-4.0, 4.0]` in the DSS lookup.
pub const DSS_MEANS: usize = 161;
/// Number of Gaussian spread grid points `s` in `[0.0, 2.0]` in the DSS lookup.
pub const DSS_SPREADS: usize = 41;

const MAX_WORKGROUPS_PER_DIM: usize = 65_535;

/// Row-major `DSS_SPREADS * DSS_MEANS` lookup of back-transformed means and variances.
#[derive(Debug, Clone)]
pub struct GpuDssLookup {
    pub means: Vec<f32>,
    pub variances: Vec<f32>,
}

/// All host-prepared inputs for a GPU Shared-Path DSS ensemble run.
pub struct GpuDssSharedInput<'a> {
    pub n_nodes: usize,
    pub domain_mean: f32,
    /// Topological waves covering all non-datum nodes in execution order.
    pub waves: &'a [GpuSgsWave],
    pub lookup: &'a GpuDssLookup,
    /// Normal-score back-transform table for domain 0.
    pub table: &'a DomainTable,
    /// `(node_index, datum_value)` pairs for nodes sitting on a datum centroid.
    pub on_datum: &'a [(u32, f32)],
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

/// Result of a GPU Shared-Path DSS ensemble run.
#[derive(Debug, Clone)]
pub struct GpuDssSharedOutput {
    pub summary: ContinuousAccOutput,
    /// Kept realizations in data units, aligned with `keep_indices`.
    pub kept: Vec<Vec<f64>>,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct DssWaveParams {
    wave_len: u32,
    batch: u32,
    n_nodes: u32,
    _p0: u32,
    domain_mean: f32,
    _pad: [f32; 3],
}

fn validate_dss_input(input: &GpuDssSharedInput<'_>) -> Result<()> {
    let (n_nodes, n_reals) = (input.n_nodes, input.n_realizations);
    if n_nodes == 0 || n_reals == 0 {
        return Err(GpuError::InvalidInput(
            "GPU shared-path DSS requires at least 1 node and 1 realization".into(),
        ));
    }
    if u32::try_from(n_nodes).is_err() {
        return Err(GpuError::InvalidInput("n_nodes overflows u32".into()));
    }
    let expected = DSS_MEANS * DSS_SPREADS;
    if input.lookup.means.len() != expected || input.lookup.variances.len() != expected {
        return Err(GpuError::InvalidInput(format!(
            "DSS lookup must have {expected} means and variances"
        )));
    }
    if input.on_datum.iter().any(|&(m, _)| (m as usize) >= n_nodes) {
        return Err(GpuError::InvalidInput(
            "on_datum node index out of range".into(),
        ));
    }
    if input.keep_indices.iter().any(|&k| k >= n_reals) {
        return Err(GpuError::InvalidInput(
            "keep_indices contains out-of-range realization index".into(),
        ));
    }
    validate_sgs_waves(input.waves, "DSS")
}

/// Runs Shared-Path DSS on GPU and returns the accumulated summary and kept realizations.
pub fn run_dss_shared_gpu(
    dev: Arc<GpuDevice>,
    input: &GpuDssSharedInput<'_>,
) -> Result<GpuDssSharedOutput> {
    validate_dss_input(input)?;
    let (n_nodes, n_reals) = (input.n_nodes, input.n_realizations);

    let wave_pipe = dev.cached_pipeline(
        "dss-wave",
        || format!("{PHILOX_WGSL}\n{NORMAL_SCORE_WGSL}\n{DSS_WAVE_WGSL}"),
        "main",
    );
    let init_pipe = (!input.on_datum.is_empty()).then(|| init_datum_pipeline(&dev));

    let ns_lut = GpuNormalScoreLut::new(&dev, std::slice::from_ref(input.table))?;
    let mut acc = GpuContinuousAccumulator::new(Arc::clone(&dev), n_nodes, n_reals, input.cutoffs)?;

    let lookup_packed: Vec<[f32; 2]> = input
        .lookup
        .means
        .iter()
        .zip(&input.lookup.variances)
        .map(|(&m, &v)| [m, v])
        .collect();
    let lookup_buf = dev.storage("dss-lookup", &lookup_packed);

    let datum_bufs = (!input.on_datum.is_empty()).then(|| {
        let nodes: Vec<u32> = input.on_datum.iter().map(|&(m, _)| m).collect();
        let words: Vec<u32> = input.on_datum.iter().map(|&(_, v)| v.to_bits()).collect();
        (
            nodes.len(),
            dev.storage("dss-datum-nodes", &nodes),
            dev.storage("dss-datum-values", &words),
        )
    });

    let wave_bufs: Vec<_> = input
        .waves
        .iter()
        .filter(|w| !w.nodes.is_empty())
        .map(|w| {
            let meta: Vec<[f32; 2]> = w
                .constants
                .iter()
                .zip(&w.variances)
                .map(|(&c, &v)| [c, v])
                .collect();
            (
                w.nodes.len(),
                dev.storage("dss-w-nodes", &w.nodes),
                dev.storage("dss-w-offsets", &w.offsets),
                dev.storage("dss-w-nbrs", &w.nbrs),
                dev.storage("dss-w-weights", &w.weights),
                dev.storage("dss-w-meta", &meta),
            )
        })
        .collect();

    let static_bytes = ns_lut.bytes()
        + acc.bytes()
        + (lookup_packed.len() * 8 + input.on_datum.len() * 8) as u64
        + input.waves.iter().map(sgs_wave_bytes).sum::<u64>();
    let per_real_values = (n_nodes * 4) as u64;
    let mut batch_cap = dev.budget(input.memory_budget).batch_size(
        static_bytes,
        per_real_values + 8,
        per_real_values,
        n_reals,
        64,
    )?;
    if input.max_batch > 0 {
        batch_cap = batch_cap.min(input.max_batch).max(1);
    }
    batch_cap = batch_cap
        .min(MAX_WORKGROUPS_PER_DIM)
        .min((u32::MAX as usize) / n_nodes)
        .max(1);

    let values_buf = dev.storage_empty::<f32>(
        "dss-values",
        batch_cap * n_nodes,
        wgpu::BufferUsages::COPY_SRC,
    );
    let mut kept_slots: Vec<Option<Vec<f64>>> = vec![None; input.keep_indices.len()];
    let mut start = 0;

    while start < n_reals {
        let batch = (n_reals - start).min(batch_cap);
        let keys_buf = dev.keys_buf(input.seed, start, batch, None);
        let mut encoder = dev.encoder("dss-batch-encoder");
        let wg_x = batch.div_ceil(64) as u32;

        if let (Some(pipe), Some(datums)) = (&init_pipe, &datum_bufs) {
            encode_init_datums(&dev, &mut encoder, pipe, datums, batch, &values_buf);
        }

        for (wlen, nodes, offsets, nbrs, weights, meta) in &wave_bufs {
            let params = dev.uniform(
                "dss-wave-params",
                &DssWaveParams {
                    wave_len: *wlen as u32,
                    batch: batch as u32,
                    n_nodes: n_nodes as u32,
                    _p0: 0,
                    domain_mean: input.domain_mean,
                    _pad: [0.0; 3],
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
                    meta,
                    &lookup_buf,
                    &ns_lut.domains,
                    &ns_lut.scores,
                    &ns_lut.values,
                    &keys_buf,
                    &values_buf,
                ],
                (wg_x, wg_y, wg_z),
            );
        }

        acc.encode_batch(&mut encoder, &values_buf, batch, true)?;
        let keeps = batch_keeps(input.keep_indices, start, batch);
        dev.queue().submit(Some(encoder.finish()));
        dev.read_kept_node_major_f32(&values_buf, n_nodes, batch, &keeps, &mut kept_slots)?;
        start += batch;
    }

    Ok(GpuDssSharedOutput {
        summary: acc.finish()?,
        kept: kept_slots
            .into_iter()
            .map(Option::unwrap_or_default)
            .collect(),
    })
}
