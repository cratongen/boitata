//! GPU Multivariate simulation: VRAM-resident Turning Bands factor simulation
//! followed by on-GPU linear back-transform (`PCA` / `MAF`) and per-variable
//! summary accumulation.

use std::sync::Arc;

use boitata_core::rng::{philox_key, realization_seed};
use bytemuck::{Pod, Zeroable};

use crate::accumulators::{
    ContinuousAccOutput, DomainTable, GpuContinuousAccumulator, GpuNormalScoreLut, fold_workgroups,
};
use crate::device::GpuDevice;
use crate::error::{GpuError, Result};
use crate::turning_bands::{GpuBandStructure, GpuConditioningCsr};

const PHILOX_WGSL: &str = include_str!("shaders/philox.wgsl");
const NORMAL_SCORE_WGSL: &str = include_str!("shaders/normal_score.wgsl");
const TB_DIRS_WGSL: &str = include_str!("shaders/tb_dirs.wgsl");
const TB_NOISE_WGSL: &str = include_str!("shaders/tb_noise.wgsl");
const TB_CONVOLVE_WGSL: &str = include_str!("shaders/tb_convolve.wgsl");
const TB_EVAL_WGSL: &str = include_str!("shaders/tb_eval.wgsl");
const TB_COND_BACK_WGSL: &str = include_str!("shaders/tb_cond_back.wgsl");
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

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct MvBackParams {
    n_targets: u32,
    batch: u32,
    n_factors: u32,
    var_idx: u32,
    mean_v: f32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
}

/// Runs multivariate simulation on GPU with VRAM-resident factor buffers, linear
/// back-transform (`PCA`/`MAF`), and on-GPU per-variable summary accumulation.
pub fn run_multivariate_gpu(
    dev: Arc<GpuDevice>,
    input: &GpuMultivariateInput<'_>,
) -> Result<GpuMultivariateOutput> {
    let p = input.factors.len();
    let n_targets = input.n_targets;
    let n_data = input.n_data;
    let n_reals = input.n_realizations;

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
    const MAX_WG_DIM: usize = 65_535;
    for (j, f) in input.factors.iter().enumerate() {
        if f.data_pts.len() != n_data || f.data_scores.len() != n_data {
            return Err(GpuError::InvalidInput(format!(
                "factor {j} data length mismatch with n_data ({n_data})"
            )));
        }
        if f.target_pts.len() != n_targets {
            return Err(GpuError::InvalidInput(format!(
                "factor {j} target_pts length mismatch with n_targets ({n_targets})"
            )));
        }
        if f.conditioning.offsets.len() != n_targets + 1
            || f.conditioning.datums.len() != f.conditioning.weights.len()
            || (f.conditioning.offsets[n_targets] as usize) > f.conditioning.datums.len()
        {
            return Err(GpuError::InvalidInput(format!(
                "factor {j} CSR conditioning lengths are inconsistent"
            )));
        }
        if f.n_bands > MAX_WG_DIM {
            return Err(GpuError::InvalidInput(format!(
                "factor {j} n_bands {} exceeds GPU workgroup limit ({MAX_WG_DIM})",
                f.n_bands
            )));
        }
        if f.structures.is_empty() {
            return Err(GpuError::InvalidInput(format!(
                "factor {j} requires at least one variogram structure"
            )));
        }
        for (s_idx, st) in f.structures.iter().enumerate() {
            if st.n_nodes < 2 || st.factor.len() != st.n_nodes * st.width {
                return Err(GpuError::InvalidInput(format!(
                    "factor {j} structure {s_idx} invalid band nodes or factor length"
                )));
            }
            if st.n_nodes.div_ceil(64) > MAX_WG_DIM {
                return Err(GpuError::InvalidInput(format!(
                    "factor {j} structure {s_idx} band nodes {} exceed GPU workgroup limit",
                    st.n_nodes
                )));
            }
        }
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
    let mv_pipe = dev.cached_pipeline("mv-linear-back", || MV_LINEAR_BACK_WGSL.to_owned(), "main");

    let mut accs: Vec<GpuContinuousAccumulator> = (0..p)
        .map(|_| GpuContinuousAccumulator::new(Arc::clone(&dev), n_targets, n_reals, input.cutoffs))
        .collect::<Result<_>>()?;

    struct UploadedFactor {
        data_pts: wgpu::Buffer,
        data_scores: wgpu::Buffer,
        target_pts: wgpu::Buffer,
        csr_offsets: wgpu::Buffer,
        csr_datums: wgpu::Buffer,
        csr_weights: wgpu::Buffer,
        ns_lut: GpuNormalScoreLut,
        factors: Vec<wgpu::Buffer>,
    }

    let dummy_doms = dev.storage_init("mv-dummy-doms", &[0u32; 1], wgpu::BufferUsages::empty());
    let mut uploaded = Vec::with_capacity(p);
    let mut static_bytes: u64 = accs.iter().map(GpuContinuousAccumulator::bytes).sum();
    let mut max_bands = 1usize;
    let mut max_band_nodes = 2usize;

    for (j, f) in input.factors.iter().enumerate() {
        let ns_lut = GpuNormalScoreLut::new(&dev, std::slice::from_ref(f.table))?;
        let f_bufs: Vec<wgpu::Buffer> = f
            .structures
            .iter()
            .enumerate()
            .map(|(s, st)| {
                max_band_nodes = max_band_nodes.max(st.n_nodes);
                dev.storage_init(
                    &format!("mv-f{j}-s{s}"),
                    &st.factor,
                    wgpu::BufferUsages::empty(),
                )
            })
            .collect();
        max_bands = max_bands.max(f.n_bands.max(1));
        static_bytes += ns_lut.bytes()
            + f.structures
                .iter()
                .map(|s| (s.factor.len() * 4) as u64)
                .sum::<u64>()
            + ((n_targets + n_data) * 16
                + n_data * 4
                + f.conditioning.offsets.len() * 4
                + f.conditioning.datums.len() * 8) as u64;
        uploaded.push(UploadedFactor {
            data_pts: dev.storage_init("mv-data-pts", f.data_pts, wgpu::BufferUsages::empty()),
            data_scores: dev.storage_init(
                "mv-data-scores",
                f.data_scores,
                wgpu::BufferUsages::empty(),
            ),
            target_pts: dev.storage_init(
                "mv-target-pts",
                f.target_pts,
                wgpu::BufferUsages::empty(),
            ),
            csr_offsets: dev.storage_init(
                "mv-csr-off",
                &f.conditioning.offsets,
                wgpu::BufferUsages::empty(),
            ),
            csr_datums: dev.storage_init(
                "mv-csr-dat",
                &f.conditioning.datums,
                wgpu::BufferUsages::empty(),
            ),
            csr_weights: dev.storage_init(
                "mv-csr-w",
                &f.conditioning.weights,
                wgpu::BufferUsages::empty(),
            ),
            ns_lut,
            factors: f_bufs,
        });
    }

    let inv_row_bufs: Vec<wgpu::Buffer> = (0..p)
        .map(|v| {
            dev.storage_init(
                &format!("mv-inv-row-{v}"),
                &input.inv_matrix[v * p..(v + 1) * p],
                wgpu::BufferUsages::empty(),
            )
        })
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

    let budget = dev.budget(input.memory_budget);
    let mut batch_cap =
        budget.batch_size(static_bytes, per_real_total, largest_binding, n_reals, 8)?;
    if input.max_batch > 0 {
        batch_cap = batch_cap.min(input.max_batch).max(1);
    }
    let max_by_u32 = (u32::MAX as usize) / (p * n_targets).max(1);
    batch_cap = batch_cap.min(1024).min(max_by_u32.max(1));

    let dirs_buf = dev.storage_empty::<[f32; 4]>(
        "mv-dirs",
        batch_cap * max_bands,
        wgpu::BufferUsages::empty(),
    );
    let noise_buf = dev.storage_empty::<f32>(
        "mv-noise",
        batch_cap * max_bands * max_band_nodes,
        wgpu::BufferUsages::empty(),
    );
    let bands_buf = dev.storage_empty::<f32>(
        "mv-bands",
        batch_cap * max_bands * max_band_nodes,
        wgpu::BufferUsages::empty(),
    );
    let at_data_buf = dev.storage_empty::<f32>(
        "mv-at-data",
        batch_cap * n_data,
        wgpu::BufferUsages::empty(),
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

        let mut encoder = dev
            .device()
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("mv-batch-encoder"),
            });

        // 1. Simulate each independent factor into `all_factors_buf[j]`.
        for (j, (f, up)) in input.factors.iter().zip(&uploaded).enumerate() {
            let n_bands = f.n_bands.max(1);
            let keys: Vec<[u32; 2]> = (start..start + batch)
                .map(|k| {
                    let s = realization_seed(realization_seed(input.seed, k as u64), j as u64);
                    philox_key(s)
                })
                .collect();
            let keys_buf = dev.storage_init("mv-keys", &keys, wgpu::BufferUsages::empty());

            let dir_params = TbDirParams {
                n_bands: n_bands as u32,
                batch: batch as u32,
                _pad0: 0,
                _pad1: 0,
                corners: f.corners,
            };
            let dir_params_buf = dev.uniform("mv-dir-params", &dir_params);
            let dir_bg = dev.device().create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("mv-dir-bg"),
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
                let (wx, wy) = fold_workgroups((batch * n_bands).div_ceil(64));
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
                pass.set_pipeline(&dirs_pipe);
                pass.set_bind_group(0, &dir_bg, &[]);
                pass.dispatch_workgroups(wx, wy, 1);
            }

            let inv_sqrt_bands = 1.0 / (n_bands as f32).sqrt();
            let nugget = f.nugget.clamp(0.0, 1.0);
            let struct_scale = inv_sqrt_bands * (1.0 - nugget).sqrt();
            let nugget_scale = nugget.sqrt();
            let n_structs = f.structures.len();

            for (s_idx, st) in f.structures.iter().enumerate() {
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
                let band_params_buf = dev.uniform("mv-band-params", &band_params);
                let noise_bg = dev.device().create_bind_group(&wgpu::BindGroupDescriptor {
                    label: None,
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
                    let mut pass =
                        encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
                    pass.set_pipeline(&noise_pipe);
                    pass.set_bind_group(0, &noise_bg, &[]);
                    pass.dispatch_workgroups(
                        st.n_nodes.div_ceil(4).div_ceil(64) as u32,
                        n_bands as u32,
                        batch as u32,
                    );
                }

                let conv_bg = dev.device().create_bind_group(&wgpu::BindGroupDescriptor {
                    label: None,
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
                    let mut pass =
                        encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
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
                let ed_buf = dev.uniform("mv-ed-params", &eval_data_params);
                let ed_bg = dev.device().create_bind_group(&wgpu::BindGroupDescriptor {
                    label: None,
                    layout: &eval_pipe.get_bind_group_layout(0),
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: ed_buf.as_entire_binding(),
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
                            resource: keys_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 5,
                            resource: at_data_buf.as_entire_binding(),
                        },
                    ],
                });
                {
                    let (wx, wz) = fold_workgroups(n_data.div_ceil(64));
                    let mut pass =
                        encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
                    pass.set_pipeline(&eval_pipe);
                    pass.set_bind_group(0, &ed_bg, &[]);
                    pass.dispatch_workgroups(wx, batch as u32, wz);
                }

                let eval_tgt_params = TbEvalParams {
                    n_pts: n_targets as u32,
                    stream_tag: 2,
                    ..eval_data_params
                };
                let et_buf = dev.uniform("mv-et-params", &eval_tgt_params);
                let et_bg = dev.device().create_bind_group(&wgpu::BindGroupDescriptor {
                    label: None,
                    layout: &eval_pipe.get_bind_group_layout(0),
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: et_buf.as_entire_binding(),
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
                            resource: keys_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 5,
                            resource: field_buf.as_entire_binding(),
                        },
                    ],
                });
                {
                    let (wx, wz) = fold_workgroups(n_targets.div_ceil(64));
                    let mut pass =
                        encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
                    pass.set_pipeline(&eval_pipe);
                    pass.set_bind_group(0, &et_bg, &[]);
                    pass.dispatch_workgroups(wx, batch as u32, wz);
                }
            }

            let cond_params = TbCondParams {
                n_targets: n_targets as u32,
                n_data: n_data as u32,
                batch: batch as u32,
                has_domains: 0,
            };
            let cp_buf = dev.uniform("mv-cond-params", &cond_params);
            let cond_bg = dev.device().create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &cond_pipe.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: cp_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: up.data_scores.as_entire_binding(),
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
                        resource: dummy_doms.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 7,
                        resource: up.ns_lut.domains.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 8,
                        resource: up.ns_lut.scores.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 9,
                        resource: up.ns_lut.values.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 10,
                        resource: field_buf.as_entire_binding(),
                    },
                ],
            });
            {
                let (wx, wz) = fold_workgroups(n_targets.div_ceil(64));
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
                pass.set_pipeline(&cond_pipe);
                pass.set_bind_group(0, &cond_bg, &[]);
                pass.dispatch_workgroups(wx, batch as u32, wz);
            }

            encoder.copy_buffer_to_buffer(
                &field_buf,
                0,
                &all_factors_buf,
                j as u64 * batch_bytes,
                batch_bytes,
            );
        }

        let batch_keeps: Vec<(usize, usize)> = input
            .keep_indices
            .iter()
            .enumerate()
            .filter_map(|(pos, &k)| (k >= start && k < start + batch).then_some((pos, k - start)))
            .collect();

        // 2. For each variable `v`, back-transform from `all_factors_buf` into `field_buf`
        //    and accumulate straight into `accs[v]`. When realizations in this batch are
        //    kept, copy all kept slices into one staging buffer in the same submission so
        //    there is only a single GPU-to-CPU sync per batch.
        let keep_stage = (!batch_keeps.is_empty()).then(|| {
            let total_elems = p * batch_keeps.len() * n_targets;
            dev.device().create_buffer(&wgpu::BufferDescriptor {
                label: Some("mv-keep-stage"),
                size: ((total_elems * 4) as u64).max(4),
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        });
        let real_bytes = (n_targets * 4) as u64;
        for v in 0..p {
            let mv_params = MvBackParams {
                n_targets: n_targets as u32,
                batch: batch as u32,
                n_factors: p as u32,
                var_idx: v as u32,
                mean_v: input.means[v],
                _p0: 0,
                _p1: 0,
                _p2: 0,
            };
            let mp_buf = dev.uniform("mv-back-params", &mv_params);
            let mv_bg = dev.device().create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &mv_pipe.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: mp_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: inv_row_bufs[v].as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: all_factors_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: field_buf.as_entire_binding(),
                    },
                ],
            });
            {
                let (wx, wz) = fold_workgroups(n_targets.div_ceil(64));
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
                pass.set_pipeline(&mv_pipe);
                pass.set_bind_group(0, &mv_bg, &[]);
                pass.dispatch_workgroups(wx, batch as u32, wz);
            }
            accs[v].encode_batch(&mut encoder, &field_buf, batch, false)?;
            if let Some(stage) = &keep_stage {
                for (k_i, &(_, local_b)) in batch_keeps.iter().enumerate() {
                    let dst_off = ((v * batch_keeps.len() + k_i) as u64) * real_bytes;
                    encoder.copy_buffer_to_buffer(
                        &field_buf,
                        local_b as u64 * real_bytes,
                        stage,
                        dst_off,
                        real_bytes,
                    );
                }
            }
        }
        dev.queue().submit(Some(encoder.finish()));

        if let Some(stage) = keep_stage {
            let slice = stage.slice(..);
            let (tx, rx) = std::sync::mpsc::channel();
            slice.map_async(wgpu::MapMode::Read, move |res| {
                let _ = tx.send(res);
            });
            let _ = dev.device().poll(wgpu::PollType::wait_indefinitely());
            rx.recv()
                .map_err(|_| GpuError::Readback("staging buffer map channel closed".into()))?
                .map_err(|e| GpuError::Readback(format!("staging buffer map failed: {e}")))?;
            let view = slice
                .get_mapped_range()
                .map_err(|e| GpuError::Readback(format!("staging buffer view failed: {e}")))?;
            let floats: &[f32] = bytemuck::cast_slice(&view);
            for v in 0..p {
                for (k_i, &(pos, _)) in batch_keeps.iter().enumerate() {
                    let off = (v * batch_keeps.len() + k_i) * n_targets;
                    kept_slots[v][pos] = Some(
                        floats[off..off + n_targets]
                            .iter()
                            .map(|&x| f64::from(x))
                            .collect(),
                    );
                }
            }
            drop(view);
            stage.unmap();
        }

        start += batch;
    }

    let summaries = accs
        .into_iter()
        .map(GpuContinuousAccumulator::finish)
        .collect::<Result<Vec<_>>>()?;
    let kept = kept_slots
        .into_iter()
        .map(|row| row.into_iter().map(|s| s.unwrap_or_default()).collect())
        .collect();
    Ok(GpuMultivariateOutput { summaries, kept })
}
