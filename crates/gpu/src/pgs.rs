//! GPU Plurigaussian Simulation (PGS) engine: batched GPU Gibbs sampler, turning-bands
//! unconditional latent fields, per-realization conditioning SpMM, truncation-rule
//! classification, and on-GPU categorical summary accumulation.

use std::sync::Arc;

use boitata_core::rng::{philox_key, realization_seed};
use bytemuck::{Pod, Zeroable};

use crate::accumulators::{GpuCatProportions, GpuCategoricalAccumulator, fold_workgroups};
use crate::device::GpuDevice;
use crate::error::{GpuError, Result};
use crate::turning_bands::{GpuBandStructure, GpuConditioningCsr};

const PHILOX_WGSL: &str = include_str!("shaders/philox.wgsl");
const TB_DIRS_WGSL: &str = include_str!("shaders/tb_dirs.wgsl");
const TB_NOISE_WGSL: &str = include_str!("shaders/tb_noise.wgsl");
const TB_CONVOLVE_WGSL: &str = include_str!("shaders/tb_convolve.wgsl");
const TB_EVAL_WGSL: &str = include_str!("shaders/tb_eval.wgsl");
const GIBBS_BATCHED_WGSL: &str = include_str!("shaders/gibbs_batched.wgsl");
const TB_COND_LATENT_WGSL: &str = include_str!("shaders/tb_cond_latent.wgsl");
const PGS_TRUNCATE_WGSL: &str = include_str!("shaders/pgs_truncate.wgsl");

/// Maximum number of latent Gaussian fields supported by the GPU PGS truncation kernel.
pub const MAX_PGS_FIELDS: usize = 4;

const MAX_PGS_CATEGORIES: usize = 32;
const MAX_WG_DIM: usize = 65_535;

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
    _p0: u32,
    _p1: u32,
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
    _p1: u32,
    _p2: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct TbDirParams {
    n_bands: u32,
    batch: u32,
    _pad0: u32,
    _pad1: u32,
    corners: [[f32; 4]; 8],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct TbBandParams {
    n_nodes: u32,
    width: u32,
    n_bands: u32,
    batch: u32,
    struct_idx: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct TbEvalParams {
    n_pts: u32,
    n_bands: u32,
    n_band_nodes: u32,
    batch: u32,
    inv_step: f32,
    weight: f32,
    nugget_scale: f32,
    struct_scale: f32,
    first_struct: u32,
    last_struct: u32,
    point_offset: u32,
    stream_tag: u32,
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
    _p0: u32,
    _p1: u32,
    _p2: u32,
}

struct UploadedPgsField {
    data_pts: wgpu::Buffer,
    target_pts: wgpu::Buffer,
    csr_offsets: wgpu::Buffer,
    csr_datums: wgpu::Buffer,
    csr_weights: wgpu::Buffer,
    factors: Vec<wgpu::Buffer>,
    precision: wgpu::Buffer,
    bounds: wgpu::Buffer,
    bytes: u64,
}

fn validate_input(input: &GpuPgsInput<'_>) -> Result<()> {
    let n_targets = input.n_targets;
    let n_data = input.n_data;
    let n_reals = input.n_realizations;
    let n_categories = input.n_categories;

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
        if (r.facies as usize) >= n_categories {
            return Err(GpuError::InvalidInput(format!(
                "truncation region {r_idx} facies {} out of range for {n_categories} categories",
                r.facies
            )));
        }
        if (r.n_bounds as usize) > input.fields.len() {
            return Err(GpuError::InvalidInput(format!(
                "truncation region {r_idx} n_bounds {} exceeds {} latent fields",
                r.n_bounds,
                input.fields.len()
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
    for (f_idx, field) in input.fields.iter().enumerate() {
        if field.data_pts.len() != n_data {
            return Err(GpuError::InvalidInput(format!(
                "field {f_idx} data_pts length {} does not match n_data ({n_data})",
                field.data_pts.len()
            )));
        }
        if field.target_pts.len() != n_targets {
            return Err(GpuError::InvalidInput(format!(
                "field {f_idx} target_pts length {} does not match n_targets ({n_targets})",
                field.target_pts.len()
            )));
        }
        if field.precision.len() != expected_prec {
            return Err(GpuError::InvalidInput(format!(
                "field {f_idx} precision length {} does not match n_data * n_data ({expected_prec})",
                field.precision.len()
            )));
        }
        if field.bounds.len() != n_data {
            return Err(GpuError::InvalidInput(format!(
                "field {f_idx} bounds length {} does not match n_data ({n_data})",
                field.bounds.len()
            )));
        }
        if field.bounds.iter().any(|&[lo, hi]| hi < lo) {
            return Err(GpuError::InvalidInput(format!(
                "field {f_idx} has a Gibbs bound with hi < lo"
            )));
        }
        if field.conditioning.offsets.len() != n_targets + 1 {
            return Err(GpuError::InvalidInput(format!(
                "field {f_idx} CSR offsets length {} does not match n_targets + 1",
                field.conditioning.offsets.len()
            )));
        }
        if field.conditioning.datums.len() != field.conditioning.weights.len() {
            return Err(GpuError::InvalidInput(format!(
                "field {f_idx} CSR datums and weights length mismatch"
            )));
        }
        if (field.conditioning.offsets[n_targets] as usize) > field.conditioning.datums.len() {
            return Err(GpuError::InvalidInput(format!(
                "field {f_idx} CSR end offset exceeds datums length"
            )));
        }
        if field.n_bands > MAX_WG_DIM {
            return Err(GpuError::InvalidInput(format!(
                "field {f_idx} n_bands {} exceeds GPU workgroup limit ({MAX_WG_DIM})",
                field.n_bands
            )));
        }
        if field.structures.is_empty() {
            return Err(GpuError::InvalidInput(format!(
                "field {f_idx} requires at least one variogram structure"
            )));
        }
        for (s_idx, st) in field.structures.iter().enumerate() {
            if st.n_nodes < 2 {
                return Err(GpuError::InvalidInput(format!(
                    "field {f_idx} structure {s_idx} requires at least 2 band nodes"
                )));
            }
            if st.n_nodes.div_ceil(64) > MAX_WG_DIM {
                return Err(GpuError::InvalidInput(format!(
                    "field {f_idx} structure {s_idx} band nodes {} exceed GPU workgroup limit",
                    st.n_nodes
                )));
            }
            if st.factor.len() != st.n_nodes * st.width {
                return Err(GpuError::InvalidInput(format!(
                    "field {f_idx} structure {s_idx} factor length mismatch"
                )));
            }
        }
    }
    Ok(())
}

/// Runs Plurigaussian Simulation on GPU and returns counts, proportions, and kept realizations.
pub fn run_pgs_gpu(dev: Arc<GpuDevice>, input: &GpuPgsInput<'_>) -> Result<GpuPgsOutput> {
    validate_input(input)?;

    let n_targets = input.n_targets;
    let n_data = input.n_data;
    let n_reals = input.n_realizations;
    let n_categories = input.n_categories;
    let n_fields = input.fields.len();

    let gibbs_pipe = dev.cached_pipeline(
        "gibbs-batched",
        || format!("{PHILOX_WGSL}\n{GIBBS_BATCHED_WGSL}"),
        "main",
    );
    let dirs_pipe = dev.cached_pipeline(
        "tb-dirs",
        || format!("{PHILOX_WGSL}\n{TB_DIRS_WGSL}"),
        "main",
    );
    let noise_pipe = dev.cached_pipeline(
        "tb-noise",
        || format!("{PHILOX_WGSL}\n{TB_NOISE_WGSL}"),
        "main",
    );
    let conv_pipe = dev.cached_pipeline("tb-convolve", || TB_CONVOLVE_WGSL.to_owned(), "main");
    let eval_pipe = dev.cached_pipeline(
        "tb-eval",
        || format!("{PHILOX_WGSL}\n{TB_EVAL_WGSL}"),
        "main",
    );
    let cond_pipe =
        dev.cached_pipeline("tb-cond-latent", || TB_COND_LATENT_WGSL.to_owned(), "main");
    let trunc_pipe = dev.cached_pipeline("pgs-truncate", || PGS_TRUNCATE_WGSL.to_owned(), "main");

    let mut acc = GpuCategoricalAccumulator::new(Arc::clone(&dev), n_targets, n_categories)?;
    let mut props_acc = GpuCatProportions::new(Arc::clone(&dev), n_targets, n_reals, n_categories)?;

    let raw_regions: Vec<GpuPgsRegionRaw> = input
        .regions
        .iter()
        .map(|r| GpuPgsRegionRaw {
            facies: r.facies,
            n_bounds: r.n_bounds,
            _p0: 0,
            _p1: 0,
            lo: r.lo,
            hi: r.hi,
        })
        .collect();
    let regions_buf = dev.storage_init("pgs-regions", &raw_regions, wgpu::BufferUsages::empty());

    let uploaded_fields: Vec<UploadedPgsField> = input
        .fields
        .iter()
        .enumerate()
        .map(|(f_idx, field)| {
            let data_pts = dev.storage_init(
                &format!("pgs-f{f_idx}-data-pts"),
                field.data_pts,
                wgpu::BufferUsages::empty(),
            );
            let target_pts = dev.storage_init(
                &format!("pgs-f{f_idx}-target-pts"),
                field.target_pts,
                wgpu::BufferUsages::empty(),
            );
            let csr_offsets = dev.storage_init(
                &format!("pgs-f{f_idx}-csr-off"),
                &field.conditioning.offsets,
                wgpu::BufferUsages::empty(),
            );
            let csr_datums = dev.storage_init(
                &format!("pgs-f{f_idx}-csr-dat"),
                &field.conditioning.datums,
                wgpu::BufferUsages::empty(),
            );
            let csr_weights = dev.storage_init(
                &format!("pgs-f{f_idx}-csr-w"),
                &field.conditioning.weights,
                wgpu::BufferUsages::empty(),
            );
            let factors: Vec<wgpu::Buffer> = field
                .structures
                .iter()
                .enumerate()
                .map(|(s, st)| {
                    dev.storage_init(
                        &format!("pgs-f{f_idx}-factor-{s}"),
                        &st.factor,
                        wgpu::BufferUsages::empty(),
                    )
                })
                .collect();
            let precision = dev.storage_init(
                &format!("pgs-f{f_idx}-precision"),
                field.precision,
                wgpu::BufferUsages::empty(),
            );
            let bounds = dev.storage_init(
                &format!("pgs-f{f_idx}-bounds"),
                field.bounds,
                wgpu::BufferUsages::empty(),
            );
            let factor_bytes: u64 = field
                .structures
                .iter()
                .map(|s| (s.factor.len() * 4) as u64)
                .sum();
            let bytes = factor_bytes
                + ((n_targets + n_data) * 16
                    + field.conditioning.offsets.len() * 4
                    + field.conditioning.datums.len() * 8
                    + field.precision.len() * 4
                    + n_data * 8) as u64;
            UploadedPgsField {
                data_pts,
                target_pts,
                csr_offsets,
                csr_datums,
                csr_weights,
                factors,
                precision,
                bounds,
                bytes,
            }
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
        .map(|f| {
            let nb = f.n_bands.max(1);
            let max_nodes = f.structures.iter().map(|s| s.n_nodes).max().unwrap_or(2);
            nb * max_nodes
        })
        .max()
        .unwrap_or(2);

    let field_static_bytes: u64 = uploaded_fields.iter().map(|f| f.bytes).sum();
    let acc_bytes = ((n_targets * n_categories + n_reals * n_categories) * 4) as u64;
    let regions_bytes = (raw_regions.len() * std::mem::size_of::<GpuPgsRegionRaw>()) as u64;
    // Reserve up to 3 padding bytes per node for non-multiple-of-4 packed category tails.
    let static_bytes = field_static_bytes + acc_bytes + regions_bytes + (n_targets * 3) as u64;

    let per_real_band_bytes = (max_band_elems * 4) as u64;
    let per_real_dir_bytes = (max_bands * 16) as u64;
    let per_real_latent_bytes = (n_fields * n_targets * 4) as u64;
    let per_real_scratch_field = if n_fields > 1 {
        (n_targets * 4) as u64
    } else {
        0
    };
    let per_real_data_bytes = (n_data * 4) as u64;
    let per_real_cats_bytes = n_targets as u64;
    let per_real_total = per_real_latent_bytes
        + per_real_scratch_field
        + 2 * per_real_data_bytes
        + 2 * per_real_band_bytes
        + per_real_dir_bytes
        + per_real_cats_bytes
        + 16;
    let largest_binding = per_real_latent_bytes
        .max(per_real_band_bytes)
        .max(per_real_dir_bytes)
        .max(per_real_data_bytes);

    let budget = dev.budget(input.memory_budget);
    let mut batch_cap =
        budget.batch_size(static_bytes, per_real_total, largest_binding, n_reals, 4)?;
    if input.max_batch > 0 {
        batch_cap = batch_cap.min(input.max_batch).max(1);
    }
    // Keep Y/Z dispatch dimensions well inside WebGPU 65535 limit.
    batch_cap = batch_cap.min(1024);
    let max_by_u32 = (u32::MAX as usize) / (n_fields * n_targets).max(1);
    batch_cap = batch_cap.min(max_by_u32.max(1));
    if batch_cap > 4 && batch_cap < n_reals {
        batch_cap = (batch_cap / 4) * 4;
    }

    let dirs_buf = dev.storage_empty::<[f32; 4]>(
        "pgs-dirs",
        batch_cap * max_bands,
        wgpu::BufferUsages::empty(),
    );
    let noise_buf = dev.storage_empty::<f32>(
        "pgs-noise",
        batch_cap * max_band_elems,
        wgpu::BufferUsages::empty(),
    );
    let bands_buf = dev.storage_empty::<f32>(
        "pgs-bands",
        batch_cap * max_band_elems,
        wgpu::BufferUsages::empty(),
    );
    let at_data_buf = dev.storage_empty::<f32>(
        "pgs-at-data",
        batch_cap * n_data,
        wgpu::BufferUsages::empty(),
    );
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
    let max_words_per_node = batch_cap.div_ceil(4);
    let packed_cats_buf = dev.storage_empty::<u32>(
        "pgs-packed-cats",
        n_targets * max_words_per_node,
        wgpu::BufferUsages::COPY_SRC,
    );

    let gibbs_iters = input.gibbs_iterations.max(1) as u32;
    let gibbs_burn_in = input.gibbs_burn_in as u32;
    let mut kept_slots: Vec<Option<Vec<usize>>> = vec![None; input.keep_indices.len()];

    let mut start = 0;
    while start < n_reals {
        let batch = (n_reals - start).min(batch_cap);
        let words_per_node = batch.div_ceil(4);

        let gibbs_keys: Vec<[u32; 2]> = (start..start + batch)
            .map(|k| philox_key(realization_seed(input.seed, k as u64)))
            .collect();
        let gibbs_keys_buf =
            dev.storage_init("pgs-gibbs-keys", &gibbs_keys, wgpu::BufferUsages::empty());

        let mut encoder = dev
            .device()
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("pgs-batch-encoder"),
            });

        for (f_idx, (field, up)) in input.fields.iter().zip(&uploaded_fields).enumerate() {
            let n_bands = field.n_bands.max(1);
            let inv_sqrt_bands = 1.0 / (n_bands as f32).sqrt();
            let nugget = field.nugget.clamp(0.0, 1.0);
            let struct_scale = inv_sqrt_bands * (1.0 - nugget).sqrt();
            let nugget_scale = nugget.sqrt();
            let n_structs = field.structures.len();

            // 1. Batched GPU Gibbs sampler for field `f_idx`.
            // Chunk sweeps across separate submits when `n_data` is large so no single
            // shader dispatch exceeds OS GPU TDR watchdogs (e.g. 2 s WDDM timeout).
            let total_iters = gibbs_burn_in + gibbs_iters;
            let iters_per_chunk =
                (4_000_000usize / (n_data * n_data).max(1)).clamp(1, total_iters as usize) as u32;
            let (g_wx, g_wy) = fold_workgroups(batch.div_ceil(64));
            let mut iter_start = 0u32;
            while iter_start < total_iters {
                let iter_count = (total_iters - iter_start).min(iters_per_chunk);
                let gibbs_params = GibbsParams {
                    n_data: n_data as u32,
                    batch: batch as u32,
                    iter_start,
                    iter_count,
                    field_idx: f_idx as u32,
                    do_init: u32::from(iter_start == 0),
                    _p1: 0,
                    _p2: 0,
                };
                let gibbs_params_buf = dev.uniform("pgs-gibbs-params", &gibbs_params);
                let gibbs_bg = dev.device().create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("pgs-gibbs-bg"),
                    layout: &gibbs_pipe.get_bind_group_layout(0),
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: gibbs_params_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: up.precision.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: up.bounds.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: gibbs_keys_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 4,
                            resource: gibbs_data_buf.as_entire_binding(),
                        },
                    ],
                });
                let is_last_chunk = iter_start + iter_count >= total_iters;
                if is_last_chunk && iter_start == 0 {
                    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("pgs-gibbs-pass"),
                        timestamp_writes: None,
                    });
                    pass.set_pipeline(&gibbs_pipe);
                    pass.set_bind_group(0, &gibbs_bg, &[]);
                    pass.dispatch_workgroups(g_wx, g_wy, 1);
                } else {
                    if iter_start == 0 && f_idx > 0 {
                        dev.queue().submit(Some(encoder.finish()));
                        encoder =
                            dev.device()
                                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                                    label: Some("pgs-batch-encoder"),
                                });
                    }
                    let mut g_enc =
                        dev.device()
                            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                                label: Some("pgs-gibbs-chunk"),
                            });
                    {
                        let mut pass = g_enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                            label: Some("pgs-gibbs-pass"),
                            timestamp_writes: None,
                        });
                        pass.set_pipeline(&gibbs_pipe);
                        pass.set_bind_group(0, &gibbs_bg, &[]);
                        pass.dispatch_workgroups(g_wx, g_wy, 1);
                    }
                    dev.queue().submit(Some(g_enc.finish()));
                }
                iter_start += iter_count;
            }

            // Independent per-field RNG keys so latent fields do not share TB bands/nugget.
            let field_keys: Vec<[u32; 2]> = (start..start + batch)
                .map(|k| {
                    philox_key(realization_seed(
                        realization_seed(input.seed, k as u64),
                        f_idx as u64,
                    ))
                })
                .collect();
            let field_keys_buf =
                dev.storage_init("pgs-tb-keys", &field_keys, wgpu::BufferUsages::empty());

            // 2. Generate turning-bands unit directions + projected tmin.
            let dir_params = TbDirParams {
                n_bands: n_bands as u32,
                batch: batch as u32,
                _pad0: 0,
                _pad1: 0,
                corners: field.corners,
            };
            let dir_params_buf = dev.uniform("pgs-dir-params", &dir_params);
            let dir_bg = dev.device().create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("pgs-dir-bg"),
                layout: &dirs_pipe.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: dir_params_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: field_keys_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: dirs_buf.as_entire_binding(),
                    },
                ],
            });
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("pgs-dirs-pass"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&dirs_pipe);
                pass.set_bind_group(0, &dir_bg, &[]);
                let (wx, wy) = fold_workgroups((batch * n_bands).div_ceil(64));
                pass.dispatch_workgroups(wx, wy, 1);
            }

            let active_field_buf = scratch_field_buf.as_ref().unwrap_or(&latent_buf);

            // 3. Simulate bands and evaluate unconditional field at data and targets.
            for (s_idx, st) in field.structures.iter().enumerate() {
                let band_params = TbBandParams {
                    n_nodes: st.n_nodes as u32,
                    width: st.width as u32,
                    n_bands: n_bands as u32,
                    batch: batch as u32,
                    struct_idx: s_idx as u32,
                    _pad0: 0,
                    _pad1: 0,
                    _pad2: 0,
                };
                let band_params_buf = dev.uniform("pgs-band-params", &band_params);

                let noise_bg = dev.device().create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("pgs-noise-bg"),
                    layout: &noise_pipe.get_bind_group_layout(0),
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: band_params_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: field_keys_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: noise_buf.as_entire_binding(),
                        },
                    ],
                });
                {
                    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("pgs-noise-pass"),
                        timestamp_writes: None,
                    });
                    pass.set_pipeline(&noise_pipe);
                    pass.set_bind_group(0, &noise_bg, &[]);
                    let n_quads = st.n_nodes.div_ceil(4);
                    pass.dispatch_workgroups(
                        n_quads.div_ceil(64) as u32,
                        n_bands as u32,
                        batch as u32,
                    );
                }

                let conv_bg = dev.device().create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("pgs-conv-bg"),
                    layout: &conv_pipe.get_bind_group_layout(0),
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: band_params_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: up.factors[s_idx].as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: noise_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: bands_buf.as_entire_binding(),
                        },
                    ],
                });
                {
                    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("pgs-conv-pass"),
                        timestamp_writes: None,
                    });
                    pass.set_pipeline(&conv_pipe);
                    pass.set_bind_group(0, &conv_bg, &[]);
                    pass.dispatch_workgroups(
                        st.n_nodes.div_ceil(64) as u32,
                        n_bands as u32,
                        batch as u32,
                    );
                }

                let first = u32::from(s_idx == 0);
                let last = u32::from(s_idx + 1 == n_structs);
                let inv_step = 1.0 / st.step;

                let eval_data_params = TbEvalParams {
                    n_pts: n_data as u32,
                    n_bands: n_bands as u32,
                    n_band_nodes: st.n_nodes as u32,
                    batch: batch as u32,
                    inv_step,
                    weight: st.weight,
                    nugget_scale,
                    struct_scale,
                    first_struct: first,
                    last_struct: last,
                    point_offset: 0,
                    stream_tag: 1,
                };
                let eval_data_params_buf = dev.uniform("pgs-eval-data-params", &eval_data_params);
                let eval_data_bg = dev.device().create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("pgs-eval-data-bg"),
                    layout: &eval_pipe.get_bind_group_layout(0),
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: eval_data_params_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: up.data_pts.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: dirs_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: bands_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 4,
                            resource: field_keys_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 5,
                            resource: at_data_buf.as_entire_binding(),
                        },
                    ],
                });
                {
                    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("pgs-eval-data-pass"),
                        timestamp_writes: None,
                    });
                    pass.set_pipeline(&eval_pipe);
                    pass.set_bind_group(0, &eval_data_bg, &[]);
                    let (wx, wz) = fold_workgroups(n_data.div_ceil(64));
                    pass.dispatch_workgroups(wx, batch as u32, wz);
                }

                let eval_tgt_params = TbEvalParams {
                    n_pts: n_targets as u32,
                    n_bands: n_bands as u32,
                    n_band_nodes: st.n_nodes as u32,
                    batch: batch as u32,
                    inv_step,
                    weight: st.weight,
                    nugget_scale,
                    struct_scale,
                    first_struct: first,
                    last_struct: last,
                    point_offset: 0,
                    stream_tag: 2,
                };
                let eval_tgt_params_buf = dev.uniform("pgs-eval-tgt-params", &eval_tgt_params);
                let eval_tgt_bg = dev.device().create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("pgs-eval-tgt-bg"),
                    layout: &eval_pipe.get_bind_group_layout(0),
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: eval_tgt_params_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: up.target_pts.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: dirs_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: bands_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 4,
                            resource: field_keys_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 5,
                            resource: active_field_buf.as_entire_binding(),
                        },
                    ],
                });
                {
                    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("pgs-eval-tgt-pass"),
                        timestamp_writes: None,
                    });
                    pass.set_pipeline(&eval_pipe);
                    pass.set_bind_group(0, &eval_tgt_bg, &[]);
                    let (wx, wz) = fold_workgroups(n_targets.div_ceil(64));
                    pass.dispatch_workgroups(wx, batch as u32, wz);
                }
            }

            // 4. Condition latent field in-place with per-realization Gibbs data.
            let cond_params = TbCondLatentParams {
                n_targets: n_targets as u32,
                n_data: n_data as u32,
                batch: batch as u32,
                _pad: 0,
            };
            let cond_params_buf = dev.uniform("pgs-cond-params", &cond_params);
            let cond_bg = dev.device().create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("pgs-cond-bg"),
                layout: &cond_pipe.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: cond_params_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: gibbs_data_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: at_data_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: up.csr_offsets.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: up.csr_datums.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: up.csr_weights.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: active_field_buf.as_entire_binding(),
                    },
                ],
            });
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("pgs-cond-pass"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&cond_pipe);
                pass.set_bind_group(0, &cond_bg, &[]);
                let (wx, wz) = fold_workgroups(n_targets.div_ceil(64));
                pass.dispatch_workgroups(wx, batch as u32, wz);
            }

            if let Some(scratch) = &scratch_field_buf {
                let field_bytes = (batch * n_targets * 4) as u64;
                encoder.copy_buffer_to_buffer(
                    scratch,
                    0,
                    &latent_buf,
                    (f_idx as u64) * field_bytes,
                    field_bytes,
                );
            }
        }

        // 5. Truncate latent fields into packed facies codes.
        let trunc_params = PgsTruncParams {
            n_targets: n_targets as u32,
            batch: batch as u32,
            words_per_node: words_per_node as u32,
            n_fields: n_fields as u32,
            n_regions: input.regions.len() as u32,
            _p0: 0,
            _p1: 0,
            _p2: 0,
        };
        let trunc_params_buf = dev.uniform("pgs-trunc-params", &trunc_params);
        let trunc_bg = dev.device().create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("pgs-trunc-bg"),
            layout: &trunc_pipe.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: trunc_params_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: latent_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: regions_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: packed_cats_buf.as_entire_binding(),
                },
            ],
        });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("pgs-trunc-pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&trunc_pipe);
            pass.set_bind_group(0, &trunc_bg, &[]);
            let (wx, wz) = fold_workgroups(n_targets.div_ceil(64));
            pass.dispatch_workgroups(wx, words_per_node as u32, wz);
        }

        // 6. Accumulate categorical counts and per-realization proportions in VRAM.
        acc.encode_batch(&mut encoder, &packed_cats_buf, batch, words_per_node);
        props_acc.encode_batch(&mut encoder, &packed_cats_buf, batch, words_per_node);

        let batch_keeps: Vec<(usize, usize)> = input
            .keep_indices
            .iter()
            .enumerate()
            .filter_map(|(out_idx, &k)| {
                (k >= start && k < start + batch).then_some((out_idx, k - start))
            })
            .collect();

        dev.queue().submit(Some(encoder.finish()));

        if !batch_keeps.is_empty() {
            let host: Vec<u32> = dev.read_buffer(&packed_cats_buf, n_targets * words_per_node)?;
            for (out_idx, local_b) in batch_keeps {
                let word_idx = local_b >> 2;
                let shift = (local_b & 3) * 8;
                let mut real = Vec::with_capacity(n_targets);
                for node in 0..n_targets {
                    let c = ((host[node * words_per_node + word_idx] >> shift) & 0xFF) as usize;
                    real.push(c);
                }
                kept_slots[out_idx] = Some(real);
            }
        }

        start += batch;
    }

    let counts = acc.finish()?;
    let proportions = props_acc.finish()?;
    let kept = kept_slots
        .into_iter()
        .map(|slot| slot.unwrap_or_default())
        .collect();
    Ok(GpuPgsOutput {
        counts,
        proportions,
        kept,
    })
}
