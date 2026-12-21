//! GPU Plurigaussian Simulation (PGS) engine: batched GPU Gibbs sampler, turning-bands
//! unconditional latent fields, per-realization conditioning SpMM, truncation-rule
//! classification, and on-GPU categorical summary accumulation.

use std::sync::Arc;

use bytemuck::{Pod, Zeroable};

use crate::accumulators::{
    GpuCatProportions, GpuCategoricalAccumulator, batch_keeps, fold_workgroups,
};
use crate::device::GpuDevice;
use crate::error::{GpuError, Result};
use crate::turning_bands::{
    GpuBandStructure, GpuConditioningCsr, TbPipelines, TbScratch, TbUploadedField,
    encode_tb_unconditional, validate_tb_field,
};

const PHILOX_WGSL: &str = include_str!("shaders/philox.wgsl");
const GIBBS_BATCHED_WGSL: &str = include_str!("shaders/gibbs_batched.wgsl");
const TB_COND_LATENT_WGSL: &str = include_str!("shaders/tb_cond_latent.wgsl");
const PGS_TRUNCATE_WGSL: &str = include_str!("shaders/pgs_truncate.wgsl");

/// Maximum number of latent Gaussian fields supported by the GPU PGS truncation kernel.
pub const MAX_PGS_FIELDS: usize = 4;

const MAX_PGS_CATEGORIES: usize = 32;

/// One axis-aligned box of the latent Gaussian truncation rule mapped to `facies`.
#[derive(Debug, Clone, Copy)]
pub struct GpuPgsRegion {
    pub facies: u32,
    pub n_bounds: u32,
    pub lo: [f32; 4],
    pub hi: [f32; 4],
}

/// Host-prepared inputs for one latent Gaussian field of a GPU PGS run.
pub struct GpuPgsField<'a> {
    /// Eight bounding-box corners in centered isotropic space.
    pub corners: [[f32; 4]; 8],
    /// Centered isotropic coordinates of conditioning data.
    pub data_pts: &'a [[f32; 4]],
    /// Centered isotropic coordinates of simulation targets.
    pub target_pts: &'a [[f32; 4]],
    /// Conditioning CSR weights per target.
    pub conditioning: &'a GpuConditioningCsr,
    /// Band structures (from variogram nested structures).
    pub structures: &'a [GpuBandStructure],
    pub n_bands: usize,
    /// Fraction of total sill in nugget, `[0, 1]`.
    pub nugget: f32,
    /// Row-major `n_data * n_data` Gibbs precision matrix `P = Σ⁻¹`.
    pub precision: &'a [f32],
    /// Per-datum `[lo, hi]` truncated Gaussian interval (`+-1e20` for unbounded).
    pub bounds: &'a [[f32; 2]],
}

/// All host-prepared inputs for a GPU Plurigaussian Simulation ensemble run.
pub struct GpuPgsInput<'a> {
    pub n_targets: usize,
    pub n_data: usize,
    pub n_categories: usize,
    pub fields: &'a [GpuPgsField<'a>],
    pub regions: &'a [GpuPgsRegion],
    pub gibbs_iterations: usize,
    pub gibbs_burn_in: usize,
    pub n_realizations: usize,
    pub seed: u64,
    /// 0-based realization indices to read back to host.
    pub keep_indices: &'a [usize],
    /// Optional explicit batch-size cap (0 = auto from VRAM budget).
    pub max_batch: usize,
    /// VRAM budget in bytes (0 = auto from device limits).
    pub memory_budget: u64,
}

/// Result of a GPU Plurigaussian Simulation ensemble run.
#[derive(Debug, Clone)]
pub struct GpuPgsOutput {
    /// Row-major `n_targets * n_categories` occurrence counts across all realizations.
    pub counts: Vec<u32>,
    /// Per-realization category proportions `[realization][category]`.
    pub proportions: Vec<Vec<f64>>,
    /// Kept realizations as category indices `0..n_categories`, aligned with `keep_indices`.
    pub kept: Vec<Vec<usize>>,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuPgsRegionRaw {
    facies: u32,
    n_bounds: u32,
    _pad: [u32; 2],
    lo: [f32; 4],
    hi: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GibbsParams {
    n_data: u32,
    batch: u32,
    iter_start: u32,
    iter_count: u32,
    field_idx: u32,
    do_init: u32,
    _pad: [u32; 2],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct TbCondLatentParams {
    n_targets: u32,
    n_data: u32,
    batch: u32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct PgsTruncParams {
    n_targets: u32,
    batch: u32,
    words_per_node: u32,
    n_fields: u32,
    n_regions: u32,
    _pad: [u32; 3],
}

fn validate_input(input: &GpuPgsInput<'_>) -> Result<()> {
    let (n_targets, n_data, n_reals, n_categories) = (
        input.n_targets,
        input.n_data,
        input.n_realizations,
        input.n_categories,
    );
    if n_targets == 0 || n_data == 0 || n_reals == 0 {
        return Err(GpuError::InvalidInput(
            "GPU PGS requires non-empty data, targets, and realizations".into(),
        ));
    }
    if n_categories == 0 || n_categories > MAX_PGS_CATEGORIES {
        return Err(GpuError::InvalidInput(format!(
            "GPU PGS supports 1..={MAX_PGS_CATEGORIES} categories, got {n_categories}"
        )));
    }
    if input.fields.is_empty() || input.fields.len() > MAX_PGS_FIELDS {
        return Err(GpuError::InvalidInput(format!(
            "GPU PGS supports 1..={MAX_PGS_FIELDS} latent fields, got {}",
            input.fields.len()
        )));
    }
    if input.regions.is_empty() {
        return Err(GpuError::InvalidInput(
            "GPU PGS requires at least one truncation region".into(),
        ));
    }
    for (r_idx, r) in input.regions.iter().enumerate() {
        if (r.facies as usize) >= n_categories || (r.n_bounds as usize) > input.fields.len() {
            return Err(GpuError::InvalidInput(format!(
                "truncation region {r_idx} facies or n_bounds out of range"
            )));
        }
    }
    if input.keep_indices.iter().any(|&k| k >= n_reals) {
        return Err(GpuError::InvalidInput(
            "keep_indices contains out-of-range realization index".into(),
        ));
    }
    let expected_prec = n_data
        .checked_mul(n_data)
        .ok_or_else(|| GpuError::InvalidInput("n_data * n_data overflow".into()))?;
    for (f_idx, f) in input.fields.iter().enumerate() {
        if f.precision.len() != expected_prec || f.bounds.len() != n_data {
            return Err(GpuError::InvalidInput(format!(
                "field {f_idx} precision or bounds length mismatch"
            )));
        }
        if f.bounds.iter().any(|&[lo, hi]| hi < lo) {
            return Err(GpuError::InvalidInput(format!(
                "field {f_idx} has a Gibbs bound with hi < lo"
            )));
        }
        validate_tb_field(
            &format!("field {f_idx}"),
            n_data,
            n_targets,
            f.data_pts,
            f.target_pts,
            f.conditioning,
            f.n_bands,
            f.structures,
        )?;
    }
    Ok(())
}

/// Runs Plurigaussian Simulation on GPU and returns counts, proportions, and kept realizations.
pub fn run_pgs_gpu(dev: Arc<GpuDevice>, input: &GpuPgsInput<'_>) -> Result<GpuPgsOutput> {
    validate_input(input)?;
    let (n_targets, n_data, n_reals, n_categories, n_fields) = (
        input.n_targets,
        input.n_data,
        input.n_realizations,
        input.n_categories,
        input.fields.len(),
    );

    let gibbs_pipe = dev.cached_pipeline(
        "gibbs-batched",
        || format!("{PHILOX_WGSL}\n{GIBBS_BATCHED_WGSL}"),
        "main",
    );
    let pipes = TbPipelines::new(&dev);
    let cond_pipe =
        dev.cached_pipeline("tb-cond-latent", || TB_COND_LATENT_WGSL.to_owned(), "main");
    let trunc_pipe = dev.cached_pipeline("pgs-truncate", || PGS_TRUNCATE_WGSL.to_owned(), "main");

    let mut acc = GpuCategoricalAccumulator::new(Arc::clone(&dev), n_targets, n_categories)?;
    let mut props_acc = GpuCatProportions::new(Arc::clone(&dev), n_targets, n_reals, n_categories)?;

    let raw_regions: Vec<_> = input
        .regions
        .iter()
        .map(|r| GpuPgsRegionRaw {
            facies: r.facies,
            n_bounds: r.n_bounds,
            _pad: [0; 2],
            lo: r.lo,
            hi: r.hi,
        })
        .collect();
    let regions_buf = dev.storage("pgs-regions", &raw_regions);

    let uploaded: Vec<_> = input
        .fields
        .iter()
        .map(|f| {
            let up = TbUploadedField::upload(
                &dev,
                f.data_pts,
                f.target_pts,
                f.conditioning,
                f.structures,
            );
            let bytes = up.bytes + ((f.precision.len() * 4) + n_data * 8) as u64;
            (
                up,
                dev.storage("pgs-precision", f.precision),
                dev.storage("pgs-bounds", f.bounds),
                bytes,
            )
        })
        .collect();

    let max_bands = input
        .fields
        .iter()
        .map(|f| f.n_bands.max(1))
        .max()
        .unwrap_or(1);
    let max_band_elems = input
        .fields
        .iter()
        .map(|f| f.n_bands.max(1) * f.structures.iter().map(|s| s.n_nodes).max().unwrap_or(2))
        .max()
        .unwrap_or(2);

    let static_bytes = uploaded.iter().map(|u| u.3).sum::<u64>()
        + ((n_targets * n_categories + n_reals * n_categories) * 4) as u64
        + (raw_regions.len() * std::mem::size_of::<GpuPgsRegionRaw>()) as u64
        + (n_targets * 3) as u64;

    let per_real_band = (max_band_elems * 4) as u64;
    let per_real_dir = (max_bands * 16) as u64;
    let per_real_latent = (n_fields * n_targets * 4) as u64;
    let per_real_data = (n_data * 4) as u64;
    let per_real_total = per_real_latent
        + if n_fields > 1 {
            (n_targets * 4) as u64
        } else {
            0
        }
        + 2 * per_real_data
        + 2 * per_real_band
        + per_real_dir
        + n_targets as u64
        + 16;
    let largest_binding = per_real_latent
        .max(per_real_band)
        .max(per_real_dir)
        .max(per_real_data);

    let mut batch_cap = dev.budget(input.memory_budget).batch_size(
        static_bytes,
        per_real_total,
        largest_binding,
        n_reals,
        4,
    )?;
    if input.max_batch > 0 {
        batch_cap = batch_cap.min(input.max_batch).max(1);
    }
    batch_cap = batch_cap
        .min(1024)
        .min(((u32::MAX as usize) / (n_fields * n_targets).max(1)).max(1));
    if batch_cap > 4 && batch_cap < n_reals {
        batch_cap = (batch_cap / 4) * 4;
    }

    let scratch = TbScratch::new(&dev, batch_cap, max_bands, max_band_elems, n_data);
    let gibbs_data_buf = dev.storage_empty::<f32>(
        "pgs-gibbs-data",
        batch_cap * n_data,
        wgpu::BufferUsages::empty(),
    );
    let latent_buf = dev.storage_empty::<f32>(
        "pgs-latent",
        n_fields * batch_cap * n_targets,
        wgpu::BufferUsages::COPY_DST,
    );
    let scratch_field_buf = (n_fields > 1).then(|| {
        dev.storage_empty::<f32>(
            "pgs-field-scratch",
            batch_cap * n_targets,
            wgpu::BufferUsages::COPY_SRC,
        )
    });
    let packed_cats_buf = dev.storage_empty::<u32>(
        "pgs-packed-cats",
        n_targets * batch_cap.div_ceil(4),
        wgpu::BufferUsages::COPY_SRC,
    );

    let total_iters = input.gibbs_burn_in as u32 + input.gibbs_iterations.max(1) as u32;
    let iters_per_chunk =
        (4_000_000usize / (n_data * n_data).max(1)).clamp(1, total_iters as usize) as u32;
    let mut kept_slots: Vec<Option<Vec<usize>>> = vec![None; input.keep_indices.len()];

    let mut start = 0;
    while start < n_reals {
        let batch = (n_reals - start).min(batch_cap);
        let words_per_node = batch.div_ceil(4);
        let gibbs_keys_buf = dev.keys_buf(input.seed, start, batch, None);
        let mut encoder = dev.encoder("pgs-batch-encoder");
        let (g_wx, g_wy) = fold_workgroups(batch.div_ceil(32));
        let (t_wx, t_wz) = fold_workgroups(n_targets.div_ceil(64));

        for (f_idx, (field, (up, precision, bounds, _))) in
            input.fields.iter().zip(&uploaded).enumerate()
        {
            // Chunk Gibbs sweeps across separate submits when `n_data` is large to stay under WDDM TDR.
            let mut iter_start = 0u32;
            while iter_start < total_iters {
                let iter_count = (total_iters - iter_start).min(iters_per_chunk);
                let gp = dev.uniform(
                    "pgs-gibbs-params",
                    &GibbsParams {
                        n_data: n_data as u32,
                        batch: batch as u32,
                        iter_start,
                        iter_count,
                        field_idx: f_idx as u32,
                        do_init: u32::from(iter_start == 0),
                        _pad: [0; 2],
                    },
                );
                let bufs = [&gp, precision, bounds, &gibbs_keys_buf, &gibbs_data_buf];
                if iter_start == 0 && iter_count >= total_iters {
                    dev.dispatch(&mut encoder, &gibbs_pipe, &bufs, (g_wx, g_wy, 1));
                } else {
                    if iter_start == 0 && f_idx > 0 {
                        dev.queue().submit(Some(encoder.finish()));
                        encoder = dev.encoder("pgs-batch-encoder");
                    }
                    let mut g_enc = dev.encoder("pgs-gibbs-chunk");
                    dev.dispatch(&mut g_enc, &gibbs_pipe, &bufs, (g_wx, g_wy, 1));
                    dev.queue().submit(Some(g_enc.finish()));
                }
                iter_start += iter_count;
            }

            let field_keys_buf = dev.keys_buf(input.seed, start, batch, Some(f_idx as u64));
            let active_field_buf = scratch_field_buf.as_ref().unwrap_or(&latent_buf);
            encode_tb_unconditional(
                &dev,
                &pipes,
                &mut encoder,
                &scratch,
                up,
                field.corners,
                field.structures,
                field.n_bands.max(1),
                field.nugget,
                n_data,
                n_targets,
                batch,
                &field_keys_buf,
                active_field_buf,
            );

            let cp = dev.uniform(
                "pgs-cond-params",
                &TbCondLatentParams {
                    n_targets: n_targets as u32,
                    n_data: n_data as u32,
                    batch: batch as u32,
                    _pad: 0,
                },
            );
            dev.dispatch(
                &mut encoder,
                &cond_pipe,
                &[
                    &cp,
                    &gibbs_data_buf,
                    &scratch.at_data,
                    &up.csr_offsets,
                    &up.csr_datums,
                    &up.csr_weights,
                    active_field_buf,
                ],
                (t_wx, batch as u32, t_wz),
            );

            if let Some(scratch_buf) = &scratch_field_buf {
                let field_bytes = (batch * n_targets * 4) as u64;
                encoder.copy_buffer_to_buffer(
                    scratch_buf,
                    0,
                    &latent_buf,
                    (f_idx as u64) * field_bytes,
                    field_bytes,
                );
            }
        }

        let tp = dev.uniform(
            "pgs-trunc-params",
            &PgsTruncParams {
                n_targets: n_targets as u32,
                batch: batch as u32,
                words_per_node: words_per_node as u32,
                n_fields: n_fields as u32,
                n_regions: input.regions.len() as u32,
                _pad: [0; 3],
            },
        );
        dev.dispatch(
            &mut encoder,
            &trunc_pipe,
            &[&tp, &latent_buf, &regions_buf, &packed_cats_buf],
            (t_wx, words_per_node as u32, t_wz),
        );

        acc.encode_batch(&mut encoder, &packed_cats_buf, batch, words_per_node);
        props_acc.encode_batch(&mut encoder, &packed_cats_buf, batch, words_per_node);

        let keeps = batch_keeps(input.keep_indices, start, batch);
        dev.queue().submit(Some(encoder.finish()));
        dev.read_kept_packed_cats(
            &packed_cats_buf,
            n_targets,
            words_per_node,
            &keeps,
            &mut kept_slots,
        )?;
        start += batch;
    }

    Ok(GpuPgsOutput {
        counts: acc.finish()?,
        proportions: props_acc.finish()?,
        kept: kept_slots
            .into_iter()
            .map(Option::unwrap_or_default)
            .collect(),
    })
}
