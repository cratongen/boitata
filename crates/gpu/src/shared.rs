//! GPU Shared-Path SGS and Shared-Path SIS execution engines.
//!
//! Both engines execute CPU-planned topological waves across batched realizations
//! in node-major memory layout so consecutive GPU threads coalesce cleanly, then
//! accumulate ensemble summaries directly in VRAM.

use std::sync::Arc;

use boitata_core::rng::{philox_key, realization_seed};
use bytemuck::{Pod, Zeroable};

use crate::accumulators::{
    ContinuousAccOutput, DomainTable, GpuCatProportions, GpuCategoricalAccumulator,
    GpuContinuousAccumulator, GpuNormalScoreLut,
};
use crate::device::GpuDevice;
use crate::error::{GpuError, Result};

const PHILOX_WGSL: &str = include_str!("shaders/philox.wgsl");
const NORMAL_SCORE_WGSL: &str = include_str!("shaders/normal_score.wgsl");
const SGS_WAVE_WGSL: &str = include_str!("shaders/sgs_wave.wgsl");
const SGS_BACKTRANSFORM_WGSL: &str = include_str!("shaders/sgs_backtransform.wgsl");
const SIS_WAVE_WGSL: &str = include_str!("shaders/sis_wave.wgsl");

const SIS_INIT_DATUM_WGSL: &str = r#"
struct SisInitParams {
    n_datums: u32,
    words_per_node: u32,
    _p0: u32,
    _p1: u32,
};

@group(0) @binding(0) var<uniform> params: SisInitParams;
@group(0) @binding(1) var<storage, read> datum_nodes: array<u32>;
@group(0) @binding(2) var<storage, read> datum_words: array<u32>;
@group(0) @binding(3) var<storage, read_write> cats: array<u32>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let word = gid.x;
    let d_idx = gid.y + gid.z * 65535u;
    if word >= params.words_per_node || d_idx >= params.n_datums {
        return;
    }
    let node = datum_nodes[d_idx];
    cats[node * params.words_per_node + word] = datum_words[d_idx];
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
    _p0: u32,
    _p1: u32,
    _p2: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct SisInitParams {
    n_datums: u32,
    words_per_node: u32,
    _p0: u32,
    _p1: u32,
}

struct SgsWaveBufs {
    wave_len: usize,
    nodes: wgpu::Buffer,
    offsets: wgpu::Buffer,
    nbrs: wgpu::Buffer,
    weights: wgpu::Buffer,
    constants: wgpu::Buffer,
    variances: wgpu::Buffer,
}

struct SisWaveBufs {
    wave_len: usize,
    nodes: wgpu::Buffer,
    offsets: wgpu::Buffer,
    nbrs: wgpu::Buffer,
    constants: wgpu::Buffer,
    priors: wgpu::Buffer,
    group_valid: wgpu::Buffer,
    weights: wgpu::Buffer,
}

fn dispatch_yz(len: usize) -> (u32, u32) {
    if len <= MAX_WORKGROUPS_PER_DIM {
        (len as u32, 1)
    } else {
        (
            MAX_WORKGROUPS_PER_DIM as u32,
            len.div_ceil(MAX_WORKGROUPS_PER_DIM) as u32,
        )
    }
}

fn sgs_wave_bytes(w: &GpuSgsWave) -> u64 {
    ((w.nodes.len()
        + w.offsets.len()
        + w.nbrs.len()
        + w.weights.len()
        + w.constants.len()
        + w.variances.len())
        * 4) as u64
}

fn sis_wave_bytes(w: &GpuSisWave) -> u64 {
    ((w.nodes.len()
        + w.offsets.len()
        + w.nbrs.len()
        + w.constants.len()
        + w.priors.len()
        + w.group_valid.len()
        + w.weights.len())
        * 4) as u64
}

fn validate_sgs_input(input: &GpuSgsSharedInput<'_>) -> Result<()> {
    let n_nodes = input.n_nodes;
    let n_reals = input.n_realizations;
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
    if let Some(doms) = input.target_domains {
        if doms.len() != n_nodes {
            return Err(GpuError::InvalidInput(
                "target_domains length must match n_nodes".into(),
            ));
        }
        if doms.iter().any(|&d| (d as usize) >= input.tables.len()) {
            return Err(GpuError::InvalidInput(
                "target_domains index out of range for tables".into(),
            ));
        }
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
    for w in input.waves {
        let wlen = w.nodes.len();
        if wlen == 0 {
            continue;
        }
        if w.offsets.len() != wlen + 1
            || w.constants.len() != wlen
            || w.variances.len() != wlen
            || w.nbrs.len() != w.weights.len()
        {
            return Err(GpuError::InvalidInput(
                "SGS wave array lengths are inconsistent".into(),
            ));
        }
        if (w.offsets[wlen] as usize) > w.nbrs.len() {
            return Err(GpuError::InvalidInput(
                "SGS wave CSR offset exceeds neighbor array length".into(),
            ));
        }
    }
    Ok(())
}

fn validate_sis_input(input: &GpuSisSharedInput<'_>) -> Result<()> {
    let n_nodes = input.n_nodes;
    let n_reals = input.n_realizations;
    let k = input.n_categories;
    let ng = input.n_groups;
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
    if ng == 0 {
        return Err(GpuError::InvalidInput(
            "GPU shared-path SIS requires at least 1 variogram group".into(),
        ));
    }
    if input.cat_to_group.len() != k || input.cat_to_group.iter().any(|&g| (g as usize) >= ng) {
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
        {
            return Err(GpuError::InvalidInput(
                "SIS wave array lengths are inconsistent".into(),
            ));
        }
        if (w.offsets[wlen] as usize) > nnz {
            return Err(GpuError::InvalidInput(
                "SIS wave CSR offset exceeds neighbor array length".into(),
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

    let n_nodes = input.n_nodes;
    let n_reals = input.n_realizations;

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

    let empty_u32 = [0u32; 1];
    let empty_f32 = [0.0f32; 1];

    let target_doms_buf = dev.storage_init(
        "sgs-target-doms",
        input.target_domains.unwrap_or(&empty_u32),
        wgpu::BufferUsages::empty(),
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
            dev.storage_init("sgs-on-datum-flag", &flags, wgpu::BufferUsages::empty()),
            dev.storage_init("sgs-on-datum-grade", &grades, wgpu::BufferUsages::empty()),
            (n_nodes * 8) as u64,
        )
    } else {
        (
            dev.storage_init("sgs-on-datum-flag", &empty_u32, wgpu::BufferUsages::empty()),
            dev.storage_init(
                "sgs-on-datum-grade",
                &empty_f32,
                wgpu::BufferUsages::empty(),
            ),
            8u64,
        )
    };

    let (collocated_buf, collocated_bytes, collocated_rows, collocated_corr, collocated_sill) =
        match input.collocated {
            Some(c) => (
                dev.storage_init("sgs-collocated", c.scores, wgpu::BufferUsages::empty()),
                (c.scores.len() * 4) as u64,
                c.rows as u32,
                c.correlation,
                c.sill,
            ),
            None => (
                dev.storage_init("sgs-collocated", &empty_f32, wgpu::BufferUsages::empty()),
                4u64,
                1u32,
                0.0f32,
                1.0f32,
            ),
        };

    let wave_bufs: Vec<SgsWaveBufs> = input
        .waves
        .iter()
        .enumerate()
        .filter(|(_, w)| !w.nodes.is_empty())
        .map(|(idx, w)| SgsWaveBufs {
            wave_len: w.nodes.len(),
            nodes: dev.storage_init(
                &format!("sgs-w{idx}-nodes"),
                &w.nodes,
                wgpu::BufferUsages::empty(),
            ),
            offsets: dev.storage_init(
                &format!("sgs-w{idx}-offsets"),
                &w.offsets,
                wgpu::BufferUsages::empty(),
            ),
            nbrs: dev.storage_init(
                &format!("sgs-w{idx}-nbrs"),
                &w.nbrs,
                wgpu::BufferUsages::empty(),
            ),
            weights: dev.storage_init(
                &format!("sgs-w{idx}-weights"),
                &w.weights,
                wgpu::BufferUsages::empty(),
            ),
            constants: dev.storage_init(
                &format!("sgs-w{idx}-constants"),
                &w.constants,
                wgpu::BufferUsages::empty(),
            ),
            variances: dev.storage_init(
                &format!("sgs-w{idx}-variances"),
                &w.variances,
                wgpu::BufferUsages::empty(),
            ),
        })
        .collect();

    let wave_bytes: u64 = input.waves.iter().map(sgs_wave_bytes).sum();
    let dom_bytes = input.target_domains.map_or(4, |d| d.len() * 4) as u64;
    let static_bytes =
        ns_lut.bytes() + acc.bytes() + dom_bytes + on_datum_bytes + collocated_bytes + wave_bytes;

    let per_real_scores = (n_nodes * 4) as u64;
    let per_real_total = per_real_scores + 8;

    let budget = dev.budget(input.memory_budget);
    let mut batch_cap =
        budget.batch_size(static_bytes, per_real_total, per_real_scores, n_reals, 64)?;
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
    let has_collocated = u32::from(input.collocated.is_some());
    let has_domains = u32::from(input.target_domains.is_some());
    let has_on_datum_u32 = u32::from(has_on_datum);

    let mut start = 0;
    while start < n_reals {
        let batch = (n_reals - start).min(batch_cap);
        let keys: Vec<[u32; 2]> = (start..start + batch)
            .map(|k| philox_key(realization_seed(input.seed, k as u64)))
            .collect();
        let keys_buf = dev.storage_init("sgs-keys", &keys, wgpu::BufferUsages::empty());

        let mut encoder = dev
            .device()
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("sgs-batch-encoder"),
            });

        let wg_x = batch.div_ceil(64) as u32;
        for w in &wave_bufs {
            let params = SgsWaveParams {
                wave_len: w.wave_len as u32,
                batch: batch as u32,
                real_start: start as u32,
                has_collocated,
                collocated_rows,
                n_nodes: n_nodes as u32,
                corr: collocated_corr,
                sill: collocated_sill,
            };
            let params_buf = dev.uniform("sgs-wave-params", &params);
            let bg = dev.device().create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("sgs-wave-bg"),
                layout: &wave_pipe.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: params_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: w.nodes.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: w.offsets.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: w.nbrs.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: w.weights.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: w.constants.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: w.variances.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 7,
                        resource: keys_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 8,
                        resource: collocated_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 9,
                        resource: scores_buf.as_entire_binding(),
                    },
                ],
            });
            // Separate compute passes guarantee storage-buffer write visibility between waves.
            let (wg_y, wg_z) = dispatch_yz(w.wave_len);
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("sgs-wave-pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&wave_pipe);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(wg_x, wg_y, wg_z);
        }

        let total = u32::try_from(n_nodes * batch)
            .map_err(|_| GpuError::InvalidInput("batch * n_nodes overflows u32".into()))?;
        let back_params = SgsBackParams {
            total,
            batch: batch as u32,
            has_domains,
            has_on_datum: has_on_datum_u32,
        };
        let back_params_buf = dev.uniform("sgs-back-params", &back_params);
        let back_bg = dev.device().create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("sgs-back-bg"),
            layout: &back_pipe.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: back_params_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: target_doms_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: ns_lut.domains.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: ns_lut.scores.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: ns_lut.values.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: on_datum_flag_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: on_datum_grade_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: scores_buf.as_entire_binding(),
                },
            ],
        });
        {
            let n_wg = (n_nodes * batch).div_ceil(64);
            let (bwg_x, bwg_y) = dispatch_yz(n_wg);
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("sgs-back-pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&back_pipe);
            pass.set_bind_group(0, &back_bg, &[]);
            pass.dispatch_workgroups(bwg_x, bwg_y, 1);
        }

        acc.encode_batch(&mut encoder, &scores_buf, batch, true)?;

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
            let host: Vec<f32> = dev.read_buffer(&scores_buf, n_nodes * batch)?;
            for (out_idx, local_b) in batch_keeps {
                let mut real = Vec::with_capacity(n_nodes);
                for node in 0..n_nodes {
                    real.push(f64::from(host[node * batch + local_b]));
                }
                kept_slots[out_idx] = Some(real);
            }
        }

        start += batch;
    }

    let summary = acc.finish()?;
    let kept = kept_slots
        .into_iter()
        .map(|slot| slot.unwrap_or_default())
        .collect();
    Ok(GpuSgsSharedOutput { summary, kept })
}

/// Runs Shared-Path SIS on GPU and returns category counts and kept realizations.
pub fn run_sis_shared_gpu(
    dev: Arc<GpuDevice>,
    input: &GpuSisSharedInput<'_>,
) -> Result<GpuSisSharedOutput> {
    validate_sis_input(input)?;

    let n_nodes = input.n_nodes;
    let n_reals = input.n_realizations;
    let n_categories = input.n_categories;
    let n_groups = input.n_groups;

    let wave_pipe = dev.cached_pipeline(
        "sis-wave",
        || format!("{PHILOX_WGSL}\n{SIS_WAVE_WGSL}"),
        "main",
    );
    let init_pipe = (!input.on_datum.is_empty())
        .then(|| dev.cached_pipeline("sis-init-datum", || SIS_INIT_DATUM_WGSL.to_owned(), "main"));

    let mut acc = GpuCategoricalAccumulator::new(Arc::clone(&dev), n_nodes, n_categories)?;
    let mut props_acc = GpuCatProportions::new(Arc::clone(&dev), n_nodes, n_reals, n_categories)?;
    let cat_to_group_buf = dev.storage_init(
        "sis-cat-to-group",
        input.cat_to_group,
        wgpu::BufferUsages::empty(),
    );

    let datum_bufs = if !input.on_datum.is_empty() {
        let nodes: Vec<u32> = input.on_datum.iter().map(|&(m, _)| m).collect();
        let words: Vec<u32> = input
            .on_datum
            .iter()
            .map(|&(_, c)| u32::from(c) * 0x0101_0101u32)
            .collect();
        Some((
            nodes.len(),
            dev.storage_init("sis-datum-nodes", &nodes, wgpu::BufferUsages::empty()),
            dev.storage_init("sis-datum-words", &words, wgpu::BufferUsages::empty()),
        ))
    } else {
        None
    };

    let wave_bufs: Vec<SisWaveBufs> = input
        .waves
        .iter()
        .enumerate()
        .filter(|(_, w)| !w.nodes.is_empty())
        .map(|(idx, w)| SisWaveBufs {
            wave_len: w.nodes.len(),
            nodes: dev.storage_init(
                &format!("sis-w{idx}-nodes"),
                &w.nodes,
                wgpu::BufferUsages::empty(),
            ),
            offsets: dev.storage_init(
                &format!("sis-w{idx}-offsets"),
                &w.offsets,
                wgpu::BufferUsages::empty(),
            ),
            nbrs: dev.storage_init(
                &format!("sis-w{idx}-nbrs"),
                &w.nbrs,
                wgpu::BufferUsages::empty(),
            ),
            constants: dev.storage_init(
                &format!("sis-w{idx}-constants"),
                &w.constants,
                wgpu::BufferUsages::empty(),
            ),
            priors: dev.storage_init(
                &format!("sis-w{idx}-priors"),
                &w.priors,
                wgpu::BufferUsages::empty(),
            ),
            group_valid: dev.storage_init(
                &format!("sis-w{idx}-valid"),
                &w.group_valid,
                wgpu::BufferUsages::empty(),
            ),
            weights: dev.storage_init(
                &format!("sis-w{idx}-weights"),
                &w.weights,
                wgpu::BufferUsages::empty(),
            ),
        })
        .collect();

    let acc_bytes = (n_nodes * n_categories * 4) as u64;
    let datum_bytes = (input.on_datum.len() * 8) as u64;
    let wave_bytes: u64 = input.waves.iter().map(sis_wave_bytes).sum();
    // Reserve up to 3 padding bytes per node for non-multiple-of-4 batch tails.
    let static_bytes =
        acc_bytes + (n_categories * 4) as u64 + datum_bytes + wave_bytes + (n_nodes * 3) as u64;

    let per_real_cats = n_nodes as u64;
    let per_real_total = per_real_cats + 8;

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

    let mut batch_cap =
        budget.batch_size(static_bytes, per_real_total, per_real_cats, n_reals, 4)?;
    batch_cap = batch_cap.min(max_reals_by_binding);
    if input.max_batch > 0 {
        batch_cap = batch_cap.min(input.max_batch).max(1);
    }
    batch_cap = batch_cap.min(65_532);
    if batch_cap > 4 && batch_cap < n_reals {
        batch_cap = (batch_cap / 4) * 4;
    }

    let max_words_per_node = batch_cap.div_ceil(4);
    let cats_buf = dev.storage_empty::<u32>(
        "sis-cats",
        n_nodes * max_words_per_node,
        wgpu::BufferUsages::COPY_SRC,
    );

    let mut kept_slots: Vec<Option<Vec<usize>>> = vec![None; input.keep_indices.len()];

    let mut start = 0;
    while start < n_reals {
        let batch = (n_reals - start).min(batch_cap);
        let words_per_node = batch.div_ceil(4);
        let keys: Vec<[u32; 2]> = (start..start + batch)
            .map(|k| philox_key(realization_seed(input.seed, k as u64)))
            .collect();
        let keys_buf = dev.storage_init("sis-keys", &keys, wgpu::BufferUsages::empty());

        let mut encoder = dev
            .device()
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("sis-batch-encoder"),
            });

        let wg_x = words_per_node.div_ceil(64) as u32;

        if let (Some(pipe), Some((n_datums, d_nodes, d_words))) = (&init_pipe, &datum_bufs) {
            let init_params = SisInitParams {
                n_datums: *n_datums as u32,
                words_per_node: words_per_node as u32,
                _p0: 0,
                _p1: 0,
            };
            let init_params_buf = dev.uniform("sis-init-params", &init_params);
            let init_bg = dev.device().create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("sis-init-bg"),
                layout: &pipe.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: init_params_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: d_nodes.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: d_words.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: cats_buf.as_entire_binding(),
                    },
                ],
            });
            let (wg_y, wg_z) = dispatch_yz(*n_datums);
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("sis-init-datum-pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(pipe);
            pass.set_bind_group(0, &init_bg, &[]);
            pass.dispatch_workgroups(wg_x, wg_y, wg_z);
        }

        for w in &wave_bufs {
            let params = SisWaveParams {
                wave_len: w.wave_len as u32,
                batch: batch as u32,
                words_per_node: words_per_node as u32,
                n_categories: n_categories as u32,
                n_groups: n_groups as u32,
                _p0: 0,
                _p1: 0,
                _p2: 0,
            };
            let params_buf = dev.uniform("sis-wave-params", &params);
            let bg = dev.device().create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("sis-wave-bg"),
                layout: &wave_pipe.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: params_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: w.nodes.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: w.offsets.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: w.nbrs.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: w.constants.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: w.priors.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: w.group_valid.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 7,
                        resource: w.weights.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 8,
                        resource: cat_to_group_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 9,
                        resource: keys_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 10,
                        resource: cats_buf.as_entire_binding(),
                    },
                ],
            });
            let (wg_y, wg_z) = dispatch_yz(w.wave_len);
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("sis-wave-pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&wave_pipe);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(wg_x, wg_y, wg_z);
        }

        acc.encode_batch(&mut encoder, &cats_buf, batch, words_per_node);
        props_acc.encode_batch(&mut encoder, &cats_buf, batch, words_per_node);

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
            let host: Vec<u32> = dev.read_buffer(&cats_buf, n_nodes * words_per_node)?;
            for (out_idx, local_b) in batch_keeps {
                let word_idx = local_b >> 2;
                let shift = (local_b & 3) * 8;
                let mut real = Vec::with_capacity(n_nodes);
                for node in 0..n_nodes {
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
    Ok(GpuSisSharedOutput {
        counts,
        proportions,
        kept,
    })
}
