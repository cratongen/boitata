//! GPU Multivariate simulation: VRAM-resident Turning Bands factor simulation
//! followed by on-GPU linear back-transform (`PCA` / `MAF`) and per-variable
//! summary accumulation.

use std::sync::Arc;

use bytemuck::{Pod, Zeroable};

use crate::accumulators::{
    ContinuousAccOutput, DomainTable, GpuContinuousAccumulator, GpuNormalScoreLut, batch_keeps,
    fold_workgroups,
};
use crate::device::GpuDevice;
use crate::error::{GpuError, Result};
use crate::turning_bands::{
    GpuBandStructure, GpuConditioningCsr, TbPipelines, TbScratch, TbUploadedField,
    encode_tb_cond_back, encode_tb_unconditional, validate_tb_field,
};

const MV_LINEAR_BACK_WGSL: &str = include_str!("shaders/mv_linear_back.wgsl");

/// One independent factor simulated on GPU via Turning Bands.
pub struct GpuMvFactor<'a> {
    pub corners: [[f32; 4]; 8],
    pub data_pts: &'a [[f32; 4]],
    pub data_scores: &'a [f32],
    pub target_pts: &'a [[f32; 4]],
    pub conditioning: &'a GpuConditioningCsr,
    pub table: &'a DomainTable,
    pub structures: &'a [GpuBandStructure],
    pub n_bands: usize,
    pub nugget: f32,
}

/// Inputs for a GPU multivariate linear-back-transform simulation run.
pub struct GpuMultivariateInput<'a> {
    pub n_targets: usize,
    pub n_data: usize,
    pub factors: &'a [GpuMvFactor<'a>],
    /// Row-major `p × p` inverse matrix mapping factor vector to variable vector.
    pub inv_matrix: &'a [f32],
    /// Variable means (`p`) added after `inv_matrix * factors`.
    pub means: &'a [f32],
    pub n_realizations: usize,
    pub seed: u64,
    pub cutoffs: &'a [f64],
    pub keep_indices: &'a [usize],
    pub max_batch: usize,
    pub memory_budget: u64,
}

/// Per-variable outputs of a GPU multivariate simulation run.
#[derive(Debug, Clone)]
pub struct GpuMultivariateOutput {
    pub summaries: Vec<ContinuousAccOutput>,
    /// `[variable][kept_index]` realizations in original units.
    pub kept: Vec<Vec<Vec<f64>>>,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct MvBackParams {
    n_targets: u32,
    batch: u32,
    n_factors: u32,
    var_idx: u32,
    mean_v: f32,
    _pad: [u32; 3],
}

/// Runs multivariate simulation on GPU with VRAM-resident factor buffers, linear
/// back-transform (`PCA`/`MAF`), and on-GPU per-variable summary accumulation.
pub fn run_multivariate_gpu(
    dev: Arc<GpuDevice>,
    input: &GpuMultivariateInput<'_>,
) -> Result<GpuMultivariateOutput> {
    let (p, n_targets, n_data, n_reals) = (
        input.factors.len(),
        input.n_targets,
        input.n_data,
        input.n_realizations,
    );
    if p == 0 || n_targets == 0 || n_data == 0 || n_reals == 0 {
        return Err(GpuError::InvalidInput(
            "GPU multivariate requires non-empty factors, data, targets, and realizations".into(),
        ));
    }
    if input.inv_matrix.len() != p * p || input.means.len() != p {
        return Err(GpuError::InvalidInput(
            "inv_matrix must be p*p and means must have length p".into(),
        ));
    }
    if input.keep_indices.iter().any(|&k| k >= n_reals) {
        return Err(GpuError::InvalidInput(
            "keep_indices contains out-of-range realization index".into(),
        ));
    }
    for (j, f) in input.factors.iter().enumerate() {
        if f.data_scores.len() != n_data {
            return Err(GpuError::InvalidInput(format!(
                "factor {j} data_scores length mismatch with n_data ({n_data})"
            )));
        }
        validate_tb_field(
            &format!("factor {j}"),
            n_data,
            n_targets,
            f.data_pts,
            f.target_pts,
            f.conditioning,
            f.n_bands,
            f.structures,
        )?;
    }

    let pipes = TbPipelines::new(&dev);
    let cond_pipe = TbPipelines::cond_back(&dev);
    let mv_pipe = dev.cached_pipeline("mv-linear-back", || MV_LINEAR_BACK_WGSL.to_owned(), "main");

    let mut accs: Vec<GpuContinuousAccumulator> = (0..p)
        .map(|_| GpuContinuousAccumulator::new(Arc::clone(&dev), n_targets, n_reals, input.cutoffs))
        .collect::<Result<_>>()?;

    let dummy_doms = dev.storage("mv-dummy-doms", &[0u32; 1]);
    let mut static_bytes: u64 = accs.iter().map(GpuContinuousAccumulator::bytes).sum();
    let mut max_bands = 1usize;
    let mut max_band_nodes = 2usize;
    let mut uploaded = Vec::with_capacity(p);

    for f in input.factors {
        let ns_lut = GpuNormalScoreLut::new(&dev, std::slice::from_ref(f.table))?;
        let up =
            TbUploadedField::upload(&dev, f.data_pts, f.target_pts, f.conditioning, f.structures);
        max_bands = max_bands.max(f.n_bands.max(1));
        for st in f.structures {
            max_band_nodes = max_band_nodes.max(st.n_nodes);
        }
        static_bytes += ns_lut.bytes() + up.bytes + (n_data * 4) as u64;
        uploaded.push((up, dev.storage("mv-data-scores", f.data_scores), ns_lut));
    }

    let inv_row_bufs: Vec<_> = (0..p)
        .map(|v| dev.storage("mv-inv-row", &input.inv_matrix[v * p..(v + 1) * p]))
        .collect();

    let per_real_field = (n_targets * 4) as u64;
    let per_real_band = (max_bands * max_band_nodes * 4) as u64;
    let per_real_dir = (max_bands * 16) as u64;
    let per_real_data = (n_data * 4) as u64;
    let per_real_all_factors = per_real_field * p as u64;
    let per_real_total =
        per_real_all_factors + per_real_field + per_real_data + 2 * per_real_band + per_real_dir;
    let largest_binding = per_real_all_factors
        .max(per_real_band)
        .max(per_real_dir)
        .max(per_real_data);

    let mut batch_cap = dev.budget(input.memory_budget).batch_size(
        static_bytes,
        per_real_total,
        largest_binding,
        n_reals,
        8,
    )?;
    if input.max_batch > 0 {
        batch_cap = batch_cap.min(input.max_batch).max(1);
    }
    batch_cap = batch_cap
        .min(1024)
        .min(((u32::MAX as usize) / (p * n_targets).max(1)).max(1));

    let scratch = TbScratch::new(
        &dev,
        batch_cap,
        max_bands,
        max_bands * max_band_nodes,
        n_data,
    );
    let field_buf = dev.storage_empty::<f32>(
        "mv-field",
        batch_cap * n_targets,
        wgpu::BufferUsages::COPY_SRC,
    );
    let all_factors_buf = dev.storage_empty::<f32>(
        "mv-all-factors",
        p * batch_cap * n_targets,
        wgpu::BufferUsages::COPY_DST,
    );

    let mut kept_slots: Vec<Vec<Option<Vec<f64>>>> = vec![vec![None; input.keep_indices.len()]; p];
    let mut start = 0;
    while start < n_reals {
        let batch = (n_reals - start).min(batch_cap);
        let batch_bytes = (batch * n_targets * 4) as u64;
        let mut encoder = dev.encoder("mv-batch-encoder");

        for (j, (f, (up, data_scores, ns_lut))) in input.factors.iter().zip(&uploaded).enumerate() {
            let keys_buf = dev.keys_buf(input.seed, start, batch, Some(j as u64));
            encode_tb_unconditional(
                &dev,
                &pipes,
                &mut encoder,
                &scratch,
                up,
                f.corners,
                f.structures,
                f.n_bands.max(1),
                f.nugget,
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
                false,
                data_scores,
                &scratch.at_data,
                up,
                &dummy_doms,
                ns_lut,
                &field_buf,
            );
            encoder.copy_buffer_to_buffer(
                &field_buf,
                0,
                &all_factors_buf,
                j as u64 * batch_bytes,
                batch_bytes,
            );
        }

        let keeps = batch_keeps(input.keep_indices, start, batch);
        let keep_stage = (!keeps.is_empty()).then(|| {
            dev.device().create_buffer(&wgpu::BufferDescriptor {
                label: Some("mv-keep-stage"),
                size: ((p * keeps.len() * n_targets * 4) as u64).max(4),
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        });
        let real_bytes = (n_targets * 4) as u64;
        let (wx, wz) = fold_workgroups(n_targets.div_ceil(64));

        for v in 0..p {
            let mp_buf = dev.uniform(
                "mv-back-params",
                &MvBackParams {
                    n_targets: n_targets as u32,
                    batch: batch as u32,
                    n_factors: p as u32,
                    var_idx: v as u32,
                    mean_v: input.means[v],
                    _pad: [0; 3],
                },
            );
            dev.dispatch(
                &mut encoder,
                &mv_pipe,
                &[&mp_buf, &inv_row_bufs[v], &all_factors_buf, &field_buf],
                (wx, batch as u32, wz),
            );
            accs[v].encode_batch(&mut encoder, &field_buf, batch, false)?;
            if let Some(stage) = &keep_stage {
                for (k_i, &(_, local_b)) in keeps.iter().enumerate() {
                    encoder.copy_buffer_to_buffer(
                        &field_buf,
                        local_b as u64 * real_bytes,
                        stage,
                        ((v * keeps.len() + k_i) as u64) * real_bytes,
                        real_bytes,
                    );
                }
            }
        }
        dev.queue().submit(Some(encoder.finish()));

        if let Some(stage) = keep_stage {
            let floats: Vec<f32> = dev.map_read(&stage)?;
            for v in 0..p {
                for (k_i, &(pos, _)) in keeps.iter().enumerate() {
                    let off = (v * keeps.len() + k_i) * n_targets;
                    kept_slots[v][pos] = Some(
                        floats[off..off + n_targets]
                            .iter()
                            .map(|&x| f64::from(x))
                            .collect(),
                    );
                }
            }
        }
        start += batch;
    }

    Ok(GpuMultivariateOutput {
        summaries: accs
            .into_iter()
            .map(GpuContinuousAccumulator::finish)
            .collect::<Result<_>>()?,
        kept: kept_slots
            .into_iter()
            .map(|row| row.into_iter().map(Option::unwrap_or_default).collect())
            .collect(),
    })
}
