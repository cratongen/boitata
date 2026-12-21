//! GPU Turning Bands simulation engine (batched band simulation, field evaluation,
//! fused conditioning SpMM + back-transform, and on-GPU summary accumulation).

use std::sync::Arc;

use bytemuck::{Pod, Zeroable};

use crate::accumulators::{
    ContinuousAccOutput, DomainTable, GpuContinuousAccumulator, GpuNormalScoreLut, batch_keeps,
    fold_workgroups,
};
use crate::device::GpuDevice;
use crate::error::{GpuError, Result};

const PHILOX_WGSL: &str = include_str!("shaders/philox.wgsl");
const NORMAL_SCORE_WGSL: &str = include_str!("shaders/normal_score.wgsl");
const TB_DIRS_WGSL: &str = include_str!("shaders/tb_dirs.wgsl");
const TB_NOISE_WGSL: &str = include_str!("shaders/tb_noise.wgsl");
const TB_CONVOLVE_WGSL: &str = include_str!("shaders/tb_convolve.wgsl");
const TB_EVAL_WGSL: &str = include_str!("shaders/tb_eval.wgsl");
const TB_COND_BACK_WGSL: &str = include_str!("shaders/tb_cond_back.wgsl");

pub(crate) const MAX_WG_DIM: usize = 65_535;

/// One variogram structure prepared for GPU turning bands.
#[derive(Debug, Clone)]
pub struct GpuBandStructure {
    pub step: f32,
    pub weight: f32,
    pub n_nodes: usize,
    pub width: usize,
    /// Row-major `n_nodes * width` lower banded Cholesky factor (row `i` left-padded with 0s).
    pub factor: Vec<f32>,
}

/// Conditioning CSR weights (computed once on CPU and reused for every realization).
#[derive(Debug, Clone)]
pub struct GpuConditioningCsr {
    pub offsets: Vec<u32>,
    pub datums: Vec<u32>,
    pub weights: Vec<f32>,
}

/// All host-prepared inputs for a GPU Turning Bands ensemble run.
pub struct GpuTurningBandsInput<'a> {
    /// Eight bounding-box corners in centered isotropic space.
    pub corners: [[f32; 4]; 8],
    /// Centered isotropic coordinates of conditioning data.
    pub data_pts: &'a [[f32; 4]],
    /// Normal scores of conditioning data.
    pub data_scores: &'a [f32],
    /// Centered isotropic coordinates of simulation targets.
    pub target_pts: &'a [[f32; 4]],
    /// Optional domain code per target (indexed into `tables`).
    pub target_domains: Option<&'a [u32]>,
    /// Conditioning CSR weights per target.
    pub conditioning: &'a GpuConditioningCsr,
    /// Back-transform tables (one per domain).
    pub tables: &'a [DomainTable],
    /// Band structures (from variogram nested structures).
    pub structures: &'a [GpuBandStructure],
    pub n_bands: usize,
    /// Fraction of total sill in nugget, `[0, 1]`.
    pub nugget: f32,
    pub n_realizations: usize,
    pub seed: u64,
    pub cutoffs: &'a [f64],
    /// 0-based realization indices to read back to host (sorted ascending).
    pub keep_indices: &'a [usize],
    /// Optional explicit batch-size cap (0 = auto from VRAM budget).
    pub max_batch: usize,
    /// VRAM budget in bytes (0 = auto from device limits).
    pub memory_budget: u64,
}

/// Result of a GPU Turning Bands summary run.
#[derive(Debug, Clone)]
pub struct GpuTurningBandsOutput {
    pub summary: ContinuousAccOutput,
    /// Kept realizations in grades, aligned with `keep_indices`.
    pub kept: Vec<Vec<f64>>,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct TbDirParams {
    n_bands: u32,
    batch: u32,
    _pad: [u32; 2],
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
    _pad: [u32; 3],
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
struct TbCondParams {
    n_targets: u32,
    n_data: u32,
    batch: u32,
    has_domains: u32,
}

pub(crate) struct TbPipelines {
    pub dirs: wgpu::ComputePipeline,
    pub noise: wgpu::ComputePipeline,
    pub conv: wgpu::ComputePipeline,
    pub eval: wgpu::ComputePipeline,
}

impl TbPipelines {
    pub fn new(dev: &GpuDevice) -> Self {
        Self {
            dirs: dev.cached_pipeline(
                "tb-dirs",
                || format!("{PHILOX_WGSL}\n{TB_DIRS_WGSL}"),
                "main",
            ),
            noise: dev.cached_pipeline(
                "tb-noise",
                || format!("{PHILOX_WGSL}\n{TB_NOISE_WGSL}"),
                "main",
            ),
            conv: dev.cached_pipeline("tb-convolve", || TB_CONVOLVE_WGSL.to_owned(), "main"),
            eval: dev.cached_pipeline(
                "tb-eval",
                || format!("{PHILOX_WGSL}\n{TB_EVAL_WGSL}"),
                "main",
            ),
        }
    }

    pub fn cond_back(dev: &GpuDevice) -> wgpu::ComputePipeline {
        dev.cached_pipeline(
            "tb-cond-back",
            || format!("{NORMAL_SCORE_WGSL}\n{TB_COND_BACK_WGSL}"),
            "main",
        )
    }
}

pub(crate) struct TbUploadedField {
    pub data_pts: wgpu::Buffer,
    pub target_pts: wgpu::Buffer,
    pub csr_offsets: wgpu::Buffer,
    pub csr_datums: wgpu::Buffer,
    pub csr_weights: wgpu::Buffer,
    pub factors: Vec<wgpu::Buffer>,
    pub bytes: u64,
}

impl TbUploadedField {
    pub fn upload(
        dev: &GpuDevice,
        data_pts: &[[f32; 4]],
        target_pts: &[[f32; 4]],
        conditioning: &GpuConditioningCsr,
        structures: &[GpuBandStructure],
    ) -> Self {
        let factors: Vec<_> = structures
            .iter()
            .map(|st| dev.storage("tb-factor", &st.factor))
            .collect();
        let factor_bytes: u64 = structures.iter().map(|s| (s.factor.len() * 4) as u64).sum();
        let bytes = factor_bytes
            + ((target_pts.len() + data_pts.len()) * 16
                + conditioning.offsets.len() * 4
                + conditioning.datums.len() * 8) as u64;
        Self {
            data_pts: dev.storage("tb-data-pts", data_pts),
            target_pts: dev.storage("tb-target-pts", target_pts),
            csr_offsets: dev.storage("tb-csr-off", &conditioning.offsets),
            csr_datums: dev.storage("tb-csr-dat", &conditioning.datums),
            csr_weights: dev.storage("tb-csr-w", &conditioning.weights),
            factors,
            bytes,
        }
    }
}

pub(crate) struct TbScratch {
    pub dirs: wgpu::Buffer,
    pub noise: wgpu::Buffer,
    pub bands: wgpu::Buffer,
    pub at_data: wgpu::Buffer,
}

impl TbScratch {
    pub fn new(
        dev: &GpuDevice,
        batch_cap: usize,
        max_bands: usize,
        max_band_elems: usize,
        n_data: usize,
    ) -> Self {
        let none = wgpu::BufferUsages::empty();
        Self {
            dirs: dev.storage_empty::<[f32; 4]>("tb-dirs", batch_cap * max_bands, none),
            noise: dev.storage_empty::<f32>("tb-noise", batch_cap * max_band_elems, none),
            bands: dev.storage_empty::<f32>("tb-bands", batch_cap * max_band_elems, none),
            at_data: dev.storage_empty::<f32>("tb-at-data", batch_cap * n_data, none),
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn validate_tb_field(
    label: &str,
    n_data: usize,
    n_targets: usize,
    data_pts: &[[f32; 4]],
    target_pts: &[[f32; 4]],
    conditioning: &GpuConditioningCsr,
    n_bands: usize,
    structures: &[GpuBandStructure],
) -> Result<()> {
    if data_pts.len() != n_data {
        return Err(GpuError::InvalidInput(format!(
            "{label} data_pts length {} != n_data ({n_data})",
            data_pts.len()
        )));
    }
    if target_pts.len() != n_targets {
        return Err(GpuError::InvalidInput(format!(
            "{label} target_pts length {} != n_targets ({n_targets})",
            target_pts.len()
        )));
    }
    if conditioning.offsets.len() != n_targets + 1
        || conditioning.datums.len() != conditioning.weights.len()
        || (conditioning.offsets[n_targets] as usize) > conditioning.datums.len()
    {
        return Err(GpuError::InvalidInput(format!(
            "{label} CSR conditioning lengths are inconsistent"
        )));
    }
    if n_bands > MAX_WG_DIM {
        return Err(GpuError::InvalidInput(format!(
            "{label} n_bands {n_bands} exceeds GPU workgroup limit ({MAX_WG_DIM})"
        )));
    }
    if structures.is_empty() {
        return Err(GpuError::InvalidInput(format!(
            "{label} requires at least one variogram structure"
        )));
    }
    for (s_idx, st) in structures.iter().enumerate() {
        if st.n_nodes < 2 || st.factor.len() != st.n_nodes * st.width {
            return Err(GpuError::InvalidInput(format!(
                "{label} structure {s_idx} invalid band nodes or factor length"
            )));
        }
        if st.n_nodes.div_ceil(64) > MAX_WG_DIM {
            return Err(GpuError::InvalidInput(format!(
                "{label} structure {s_idx} band nodes {} exceed GPU workgroup limit",
                st.n_nodes
            )));
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_tb_unconditional(
    dev: &GpuDevice,
    pipes: &TbPipelines,
    encoder: &mut wgpu::CommandEncoder,
    scratch: &TbScratch,
    up: &TbUploadedField,
    corners: [[f32; 4]; 8],
    structures: &[GpuBandStructure],
    n_bands: usize,
    nugget: f32,
    n_data: usize,
    n_targets: usize,
    batch: usize,
    keys_buf: &wgpu::Buffer,
    field_buf: &wgpu::Buffer,
) {
    let dir_params = dev.uniform(
        "tb-dir-params",
        &TbDirParams {
            n_bands: n_bands as u32,
            batch: batch as u32,
            _pad: [0; 2],
            corners,
        },
    );
    let (dwx, dwy) = fold_workgroups((batch * n_bands).div_ceil(64));
    dev.dispatch(
        encoder,
        &pipes.dirs,
        &[&dir_params, keys_buf, &scratch.dirs],
        (dwx, dwy, 1),
    );

    let inv_sqrt_bands = 1.0 / (n_bands as f32).sqrt();
    let nugget = nugget.clamp(0.0, 1.0);
    let struct_scale = inv_sqrt_bands * (1.0 - nugget).sqrt();
    let nugget_scale = nugget.sqrt();
    let n_structs = structures.len();

    for (s_idx, st) in structures.iter().enumerate() {
        let band_params = dev.uniform(
            "tb-band-params",
            &TbBandParams {
                n_nodes: st.n_nodes as u32,
                width: st.width as u32,
                n_bands: n_bands as u32,
                batch: batch as u32,
                struct_idx: s_idx as u32,
                _pad: [0; 3],
            },
        );
        dev.dispatch(
            encoder,
            &pipes.noise,
            &[&band_params, keys_buf, &scratch.noise],
            (
                st.n_nodes.div_ceil(4).div_ceil(64) as u32,
                n_bands as u32,
                batch as u32,
            ),
        );
        dev.dispatch(
            encoder,
            &pipes.conv,
            &[
                &band_params,
                &up.factors[s_idx],
                &scratch.noise,
                &scratch.bands,
            ],
            (st.n_nodes.div_ceil(64) as u32, n_bands as u32, batch as u32),
        );

        let base = TbEvalParams {
            n_pts: n_data as u32,
            n_bands: n_bands as u32,
            n_band_nodes: st.n_nodes as u32,
            batch: batch as u32,
            inv_step: 1.0 / st.step,
            weight: st.weight,
            nugget_scale,
            struct_scale,
            first_struct: u32::from(s_idx == 0),
            last_struct: u32::from(s_idx + 1 == n_structs),
            point_offset: 0,
            stream_tag: 1,
        };
        for (params, pts, out, count) in [
            (base, &up.data_pts, &scratch.at_data, n_data),
            (
                TbEvalParams {
                    n_pts: n_targets as u32,
                    stream_tag: 2,
                    ..base
                },
                &up.target_pts,
                field_buf,
                n_targets,
            ),
        ] {
            let ep = dev.uniform("tb-eval-params", &params);
            let (wx, wz) = fold_workgroups(count.div_ceil(64));
            dev.dispatch(
                encoder,
                &pipes.eval,
                &[&ep, pts, &scratch.dirs, &scratch.bands, keys_buf, out],
                (wx, batch as u32, wz),
            );
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_tb_cond_back(
    dev: &GpuDevice,
    cond_pipe: &wgpu::ComputePipeline,
    encoder: &mut wgpu::CommandEncoder,
    n_targets: usize,
    n_data: usize,
    batch: usize,
    has_domains: bool,
    data_scores: &wgpu::Buffer,
    at_data: &wgpu::Buffer,
    up: &TbUploadedField,
    target_doms: &wgpu::Buffer,
    ns_lut: &GpuNormalScoreLut,
    field_buf: &wgpu::Buffer,
) {
    let params = dev.uniform(
        "tb-cond-params",
        &TbCondParams {
            n_targets: n_targets as u32,
            n_data: n_data as u32,
            batch: batch as u32,
            has_domains: u32::from(has_domains),
        },
    );
    let (wx, wz) = fold_workgroups(n_targets.div_ceil(64));
    dev.dispatch(
        encoder,
        cond_pipe,
        &[
            &params,
            data_scores,
            at_data,
            &up.csr_offsets,
            &up.csr_datums,
            &up.csr_weights,
            target_doms,
            &ns_lut.domains,
            &ns_lut.scores,
            &ns_lut.values,
            field_buf,
        ],
        (wx, batch as u32, wz),
    );
}

/// Runs Turning Bands on GPU and returns the accumulated summary and kept realizations.
pub fn run_turning_bands_gpu(
    dev: Arc<GpuDevice>,
    input: &GpuTurningBandsInput<'_>,
) -> Result<GpuTurningBandsOutput> {
    let n_targets = input.target_pts.len();
    let n_data = input.data_pts.len();
    let n_reals = input.n_realizations;
    let n_bands = input.n_bands.max(1);

    if n_targets == 0 || n_data == 0 || n_reals == 0 {
        return Err(GpuError::InvalidInput(
            "GPU turning bands requires non-empty data, targets, and realizations".into(),
        ));
    }
    if input.structures.is_empty() {
        return Err(GpuError::InvalidInput(
            "GPU turning bands requires at least one variogram structure".into(),
        ));
    }
    if input.structures.iter().any(|s| s.n_nodes < 2) {
        return Err(GpuError::InvalidInput(
            "each turning bands structure requires at least 2 band nodes".into(),
        ));
    }

    let pipes = TbPipelines::new(&dev);
    let cond_pipe = TbPipelines::cond_back(&dev);
    let ns_lut = GpuNormalScoreLut::new(&dev, input.tables)?;
    let mut acc =
        GpuContinuousAccumulator::new(Arc::clone(&dev), n_targets, n_reals, input.cutoffs)?;

    let up = TbUploadedField::upload(
        &dev,
        input.data_pts,
        input.target_pts,
        input.conditioning,
        input.structures,
    );
    let data_scores_buf = dev.storage("tb-data-scores", input.data_scores);
    let target_doms_buf = dev.storage("tb-target-doms", input.target_domains.unwrap_or(&[0u32; 1]));

    let max_band_nodes = input
        .structures
        .iter()
        .map(|s| s.n_nodes)
        .max()
        .unwrap_or(2);
    let static_bytes = ns_lut.bytes() + acc.bytes() + up.bytes + (n_data * 4) as u64;
    let per_real_band = (n_bands * max_band_nodes * 4) as u64;
    let per_real_field = (n_targets * 4) as u64;
    let per_real_total =
        per_real_field + (n_data * 4) as u64 + 2 * per_real_band + (n_bands * 16) as u64;

    let mut batch_cap = dev.budget(input.memory_budget).batch_size(
        static_bytes,
        per_real_total,
        per_real_field.max(per_real_band),
        n_reals,
        8,
    )?;
    if input.max_batch > 0 {
        batch_cap = batch_cap.min(input.max_batch).max(1);
    }
    batch_cap = batch_cap.min(1024);

    let scratch = TbScratch::new(&dev, batch_cap, n_bands, n_bands * max_band_nodes, n_data);
    let field_buf = dev.storage_empty::<f32>(
        "tb-field",
        batch_cap * n_targets,
        wgpu::BufferUsages::COPY_SRC,
    );

    let mut kept_slots: Vec<Option<Vec<f64>>> = vec![None; input.keep_indices.len()];
    let mut start = 0;
    while start < n_reals {
        let batch = (n_reals - start).min(batch_cap);
        let keys_buf = dev.keys_buf(input.seed, start, batch, None);
        let mut encoder = dev.encoder("tb-batch-encoder");

        encode_tb_unconditional(
            &dev,
            &pipes,
            &mut encoder,
            &scratch,
            &up,
            input.corners,
            input.structures,
            n_bands,
            input.nugget,
            n_data,
            n_targets,
            batch,
            &keys_buf,
            &field_buf,
        );
        encode_tb_cond_back(
            &dev,
            &cond_pipe,
            &mut encoder,
            n_targets,
            n_data,
            batch,
            input.target_domains.is_some(),
            &data_scores_buf,
            &scratch.at_data,
            &up,
            &target_doms_buf,
            &ns_lut,
            &field_buf,
        );
        acc.encode_batch(&mut encoder, &field_buf, batch, false)?;

        let keeps = batch_keeps(input.keep_indices, start, batch);
        dev.queue().submit(Some(encoder.finish()));

        if !keeps.is_empty() {
            if keeps.len() * 2 >= batch {
                let host: Vec<f32> = dev.read_buffer(&field_buf, batch * n_targets)?;
                for (pos, local_b) in keeps {
                    let s = &host[local_b * n_targets..(local_b + 1) * n_targets];
                    kept_slots[pos] = Some(s.iter().map(|&v| f64::from(v)).collect());
                }
            } else {
                for (pos, local_b) in keeps {
                    let s: Vec<f32> =
                        dev.read_buffer_range(&field_buf, local_b * n_targets, n_targets)?;
                    kept_slots[pos] = Some(s.into_iter().map(f64::from).collect());
                }
            }
        }
        start += batch;
    }

    Ok(GpuTurningBandsOutput {
        summary: acc.finish()?,
        kept: kept_slots
            .into_iter()
            .map(Option::unwrap_or_default)
            .collect(),
    })
}
