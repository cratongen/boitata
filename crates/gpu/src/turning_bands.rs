//! GPU Turning Bands simulation engine (batched band simulation, field evaluation,
//! fused conditioning SpMM + back-transform, and on-GPU summary accumulation).

use std::sync::Arc;

use boitata_core::rng::{philox_key, realization_seed};
use bytemuck::{Pod, Zeroable};

use crate::accumulators::{
    ContinuousAccOutput, DomainTable, GpuContinuousAccumulator, GpuNormalScoreLut, fold_workgroups,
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
struct TbCondParams {
    n_targets: u32,
    n_data: u32,
    batch: u32,
    has_domains: u32,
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
    let cond_pipe = dev.cached_pipeline(
        "tb-cond-back",
        || format!("{NORMAL_SCORE_WGSL}\n{TB_COND_BACK_WGSL}"),
        "main",
    );

    let ns_lut = GpuNormalScoreLut::new(&dev, input.tables)?;
    let mut acc =
        GpuContinuousAccumulator::new(Arc::clone(&dev), n_targets, n_reals, input.cutoffs)?;

    let data_pts_buf = dev.storage_init("tb-data-pts", input.data_pts, wgpu::BufferUsages::empty());
    let data_scores_buf = dev.storage_init(
        "tb-data-scores",
        input.data_scores,
        wgpu::BufferUsages::empty(),
    );
    let target_pts_buf = dev.storage_init(
        "tb-target-pts",
        input.target_pts,
        wgpu::BufferUsages::empty(),
    );
    let csr_offsets_buf = dev.storage_init(
        "tb-csr-off",
        &input.conditioning.offsets,
        wgpu::BufferUsages::empty(),
    );
    let csr_datums_buf = dev.storage_init(
        "tb-csr-dat",
        &input.conditioning.datums,
        wgpu::BufferUsages::empty(),
    );
    let csr_weights_buf = dev.storage_init(
        "tb-csr-w",
        &input.conditioning.weights,
        wgpu::BufferUsages::empty(),
    );
    let empty_doms = [0u32; 1];
    let target_doms_buf = dev.storage_init(
        "tb-target-doms",
        input.target_domains.unwrap_or(&empty_doms),
        wgpu::BufferUsages::empty(),
    );

    let factor_bufs: Vec<wgpu::Buffer> = input
        .structures
        .iter()
        .enumerate()
        .map(|(s, st)| {
            dev.storage_init(
                &format!("tb-factor-{s}"),
                &st.factor,
                wgpu::BufferUsages::empty(),
            )
        })
        .collect();

    let max_band_nodes = input
        .structures
        .iter()
        .map(|s| s.n_nodes)
        .max()
        .unwrap_or(2);
    let factor_bytes: u64 = input
        .structures
        .iter()
        .map(|s| (s.factor.len() * 4) as u64)
        .sum();
    let static_bytes = ns_lut.bytes()
        + acc.bytes()
        + factor_bytes
        + ((n_targets + n_data) * 16
            + n_data * 4
            + input.conditioning.offsets.len() * 4
            + input.conditioning.datums.len() * 8) as u64;

    // Noise and band buffers are reused across structures so only the largest structure is allocated.
    let per_real_band_bytes = (n_bands * max_band_nodes * 4) as u64;
    let per_real_field_bytes = (n_targets * 4) as u64;
    let per_real_total = per_real_field_bytes
        + (n_data * 4) as u64
        + 2 * per_real_band_bytes
        + (n_bands * 16) as u64;
    let largest_binding = per_real_field_bytes.max(per_real_band_bytes);

    let budget = dev.budget(input.memory_budget);
    let mut batch_cap =
        budget.batch_size(static_bytes, per_real_total, largest_binding, n_reals, 8)?;
    if input.max_batch > 0 {
        batch_cap = batch_cap.min(input.max_batch).max(1);
    }
    // Keep Y dispatch well inside WebGPU 65535 limit.
    batch_cap = batch_cap.min(1024);

    let dirs_buf =
        dev.storage_empty::<[f32; 4]>("tb-dirs", batch_cap * n_bands, wgpu::BufferUsages::empty());
    let noise_buf = dev.storage_empty::<f32>(
        "tb-noise",
        batch_cap * n_bands * max_band_nodes,
        wgpu::BufferUsages::empty(),
    );
    let bands_buf = dev.storage_empty::<f32>(
        "tb-bands",
        batch_cap * n_bands * max_band_nodes,
        wgpu::BufferUsages::empty(),
    );
    let at_data_buf = dev.storage_empty::<f32>(
        "tb-at-data",
        batch_cap * n_data,
        wgpu::BufferUsages::empty(),
    );
    let field_buf = dev.storage_empty::<f32>(
        "tb-field",
        batch_cap * n_targets,
        wgpu::BufferUsages::COPY_SRC,
    );

    let inv_sqrt_bands = 1.0 / (n_bands as f32).sqrt();
    let nugget = input.nugget.clamp(0.0, 1.0);
    let struct_scale = inv_sqrt_bands * (1.0 - nugget).sqrt();
    let nugget_scale = nugget.sqrt();
    let n_structs = input.structures.len();

    let mut kept_slots: Vec<Option<Vec<f64>>> = vec![None; input.keep_indices.len()];

    let mut start = 0;
    while start < n_reals {
        let batch = (n_reals - start).min(batch_cap);
        let keys: Vec<[u32; 2]> = (start..start + batch)
            .map(|k| philox_key(realization_seed(input.seed, k as u64)))
            .collect();
        let keys_buf = dev.storage_init("tb-keys", &keys, wgpu::BufferUsages::empty());

        let mut encoder = dev
            .device()
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("tb-batch-encoder"),
            });

        // 1. Generate unit directions + projected tmin.
        let dir_params = TbDirParams {
            n_bands: n_bands as u32,
            batch: batch as u32,
            _pad0: 0,
            _pad1: 0,
            corners: input.corners,
        };
        let dir_params_buf = dev.uniform("tb-dir-params", &dir_params);
        let dir_bg = dev.device().create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("tb-dir-bg"),
            layout: &dirs_pipe.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: dir_params_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: keys_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: dirs_buf.as_entire_binding(),
                },
            ],
        });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("tb-dirs-pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&dirs_pipe);
            pass.set_bind_group(0, &dir_bg, &[]);
            let (wx, wy) = fold_workgroups((batch * n_bands).div_ceil(64));
            pass.dispatch_workgroups(wx, wy, 1);
        }

        // 2. For each variogram structure: simulate bands -> evaluate at data & targets.
        for (s_idx, st) in input.structures.iter().enumerate() {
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
            let band_params_buf = dev.uniform("tb-band-params", &band_params);

            let noise_bg = dev.device().create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("tb-noise-bg"),
                layout: &noise_pipe.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: band_params_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: keys_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: noise_buf.as_entire_binding(),
                    },
                ],
            });
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("tb-noise-pass"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&noise_pipe);
                pass.set_bind_group(0, &noise_bg, &[]);
                let n_quads = st.n_nodes.div_ceil(4);
                pass.dispatch_workgroups(n_quads.div_ceil(64) as u32, n_bands as u32, batch as u32);
            }

            let conv_bg = dev.device().create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("tb-conv-bg"),
                layout: &conv_pipe.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: band_params_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: factor_bufs[s_idx].as_entire_binding(),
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
                    label: Some("tb-conv-pass"),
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

            // Evaluate at conditioning data (stream_tag = 1).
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
            let eval_data_params_buf = dev.uniform("tb-eval-data-params", &eval_data_params);
            let eval_data_bg = dev.device().create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("tb-eval-data-bg"),
                layout: &eval_pipe.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: eval_data_params_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: data_pts_buf.as_entire_binding(),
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
                        resource: keys_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: at_data_buf.as_entire_binding(),
                    },
                ],
            });
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("tb-eval-data-pass"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&eval_pipe);
                pass.set_bind_group(0, &eval_data_bg, &[]);
                let (wx, wz) = fold_workgroups(n_data.div_ceil(64));
                pass.dispatch_workgroups(wx, batch as u32, wz);
            }

            // Evaluate at targets (stream_tag = 2).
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
            let eval_tgt_params_buf = dev.uniform("tb-eval-tgt-params", &eval_tgt_params);
            let eval_tgt_bg = dev.device().create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("tb-eval-tgt-bg"),
                layout: &eval_pipe.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: eval_tgt_params_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: target_pts_buf.as_entire_binding(),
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
                        resource: keys_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: field_buf.as_entire_binding(),
                    },
                ],
            });
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("tb-eval-tgt-pass"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&eval_pipe);
                pass.set_bind_group(0, &eval_tgt_bg, &[]);
                let (wx, wz) = fold_workgroups(n_targets.div_ceil(64));
                pass.dispatch_workgroups(wx, batch as u32, wz);
            }
        }

        // 3. Fused conditioning SpMM + normal-score back-transform (in-place on `field_buf`).
        let cond_params = TbCondParams {
            n_targets: n_targets as u32,
            n_data: n_data as u32,
            batch: batch as u32,
            has_domains: u32::from(input.target_domains.is_some()),
        };
        let cond_params_buf = dev.uniform("tb-cond-params", &cond_params);
        let cond_bg = dev.device().create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("tb-cond-bg"),
            layout: &cond_pipe.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: cond_params_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: data_scores_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: at_data_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: csr_offsets_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: csr_datums_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: csr_weights_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: target_doms_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: ns_lut.domains.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 8,
                    resource: ns_lut.scores.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 9,
                    resource: ns_lut.values.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 10,
                    resource: field_buf.as_entire_binding(),
                },
            ],
        });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("tb-cond-pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&cond_pipe);
            pass.set_bind_group(0, &cond_bg, &[]);
            let (wx, wz) = fold_workgroups(n_targets.div_ceil(64));
            pass.dispatch_workgroups(wx, batch as u32, wz);
        }

        // 4. Accumulate continuous summary directly in VRAM.
        acc.encode_batch(&mut encoder, &field_buf, batch, false)?;

        let batch_keeps: Vec<(usize, usize)> = input
            .keep_indices
            .iter()
            .enumerate()
            .filter_map(|(pos, &k)| (k >= start && k < start + batch).then_some((pos, k - start)))
            .collect();

        dev.queue().submit(Some(encoder.finish()));

        // Partial PCIe readback: read only the requested realizations when sparse.
        if !batch_keeps.is_empty() {
            if batch_keeps.len() * 2 >= batch {
                let host: Vec<f32> = dev.read_buffer(&field_buf, batch * n_targets)?;
                for (pos, local_b) in batch_keeps {
                    let slice = &host[local_b * n_targets..(local_b + 1) * n_targets];
                    kept_slots[pos] = Some(slice.iter().map(|&v| f64::from(v)).collect());
                }
            } else {
                for (pos, local_b) in batch_keeps {
                    let slice: Vec<f32> =
                        dev.read_buffer_range(&field_buf, local_b * n_targets, n_targets)?;
                    kept_slots[pos] = Some(slice.into_iter().map(f64::from).collect());
                }
            }
        }

        start += batch;
    }

    let summary = acc.finish()?;
    let kept = kept_slots
        .into_iter()
        .map(|s| s.unwrap_or_default())
        .collect();
    Ok(GpuTurningBandsOutput { summary, kept })
}
