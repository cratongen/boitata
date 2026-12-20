//! GPU Shared-Path Direct Sequential Simulation (DSS) execution engine.
//!
//! Executes CPU-planned topological waves across batched realizations in
//! node-major `values[node * batch + b]` layout using the `(m, s)` moment
//! lookup table and normal-score back-transform directly in VRAM, then
//! accumulates ensemble summaries on GPU.

use std::sync::Arc;

use boitata_core::rng::{philox_key, realization_seed};
use bytemuck::{Pod, Zeroable};

use crate::accumulators::{
    ContinuousAccOutput, DomainTable, GpuContinuousAccumulator, GpuNormalScoreLut, fold_workgroups,
};
use crate::device::GpuDevice;
use crate::error::{GpuError, Result};
use crate::shared::GpuSgsWave;

const PHILOX_WGSL: &str = include_str!("shaders/philox.wgsl");
const NORMAL_SCORE_WGSL: &str = include_str!("shaders/normal_score.wgsl");
const DSS_WAVE_WGSL: &str = include_str!("shaders/dss_wave.wgsl");

const DSS_INIT_DATUM_WGSL: &str = r#"
struct DssInitParams {
    n_datums: u32,
    batch: u32,
    _p0: u32,
    _p1: u32,
};

@group(0) @binding(0) var<uniform> params: DssInitParams;
@group(0) @binding(1) var<storage, read> datum_nodes: array<u32>;
@group(0) @binding(2) var<storage, read> datum_values: array<f32>;
@group(0) @binding(3) var<storage, read_write> values: array<f32>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let b = gid.x;
    let d_idx = gid.y + gid.z * 65535u;
    if b >= params.batch || d_idx >= params.n_datums {
        return;
    }
    let node = datum_nodes[d_idx];
    values[node * params.batch + b] = datum_values[d_idx];
}
"#;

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
    _p1: f32,
    _p2: f32,
    _p3: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct DssInitParams {
    n_datums: u32,
    batch: u32,
    _p0: u32,
    _p1: u32,
}

struct DssWaveBufs {
    wave_len: usize,
    nodes: wgpu::Buffer,
    offsets: wgpu::Buffer,
    nbrs: wgpu::Buffer,
    weights: wgpu::Buffer,
    meta: wgpu::Buffer,
}

fn dss_wave_bytes(w: &GpuSgsWave) -> u64 {
    ((w.nodes.len()
        + w.offsets.len()
        + w.nbrs.len()
        + w.weights.len()
        + w.constants.len()
        + w.variances.len())
        * 4) as u64
}

fn validate_dss_input(input: &GpuDssSharedInput<'_>) -> Result<()> {
    let n_nodes = input.n_nodes;
    let n_reals = input.n_realizations;
    if n_nodes == 0 || n_reals == 0 {
        return Err(GpuError::InvalidInput(
            "GPU shared-path DSS requires at least 1 node and 1 realization".into(),
        ));
    }
    if u32::try_from(n_nodes).is_err() {
        return Err(GpuError::InvalidInput("n_nodes overflows u32".into()));
    }
    let expected_lookup = DSS_MEANS * DSS_SPREADS;
    if input.lookup.means.len() != expected_lookup
        || input.lookup.variances.len() != expected_lookup
    {
        return Err(GpuError::InvalidInput(format!(
            "DSS lookup must have {expected_lookup} means and variances, got {} and {}",
            input.lookup.means.len(),
            input.lookup.variances.len(),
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
                "DSS wave array lengths are inconsistent".into(),
            ));
        }
        if (w.offsets[wlen] as usize) > w.nbrs.len() {
            return Err(GpuError::InvalidInput(
                "DSS wave CSR offset exceeds neighbor array length".into(),
            ));
        }
    }
    Ok(())
}

/// Runs Shared-Path DSS on GPU and returns the accumulated summary and kept realizations.
pub fn run_dss_shared_gpu(
    dev: Arc<GpuDevice>,
    input: &GpuDssSharedInput<'_>,
) -> Result<GpuDssSharedOutput> {
    validate_dss_input(input)?;

    let n_nodes = input.n_nodes;
    let n_reals = input.n_realizations;

    let wave_pipe = dev.cached_pipeline(
        "dss-wave",
        || format!("{PHILOX_WGSL}\n{NORMAL_SCORE_WGSL}\n{DSS_WAVE_WGSL}"),
        "main",
    );
    let init_pipe = (!input.on_datum.is_empty())
        .then(|| dev.cached_pipeline("dss-init-datum", || DSS_INIT_DATUM_WGSL.to_owned(), "main"));

    let ns_lut = GpuNormalScoreLut::new(&dev, std::slice::from_ref(input.table))?;
    let mut acc = GpuContinuousAccumulator::new(Arc::clone(&dev), n_nodes, n_reals, input.cutoffs)?;

    let lookup_packed: Vec<[f32; 2]> = input
        .lookup
        .means
        .iter()
        .zip(input.lookup.variances.iter())
        .map(|(&m, &v)| [m, v])
        .collect();
    let lookup_buf = dev.storage_init("dss-lookup", &lookup_packed, wgpu::BufferUsages::empty());
    let lookup_bytes = (lookup_packed.len() * std::mem::size_of::<[f32; 2]>()) as u64;

    let datum_bufs = if !input.on_datum.is_empty() {
        let nodes: Vec<u32> = input.on_datum.iter().map(|&(m, _)| m).collect();
        let vals: Vec<f32> = input.on_datum.iter().map(|&(_, v)| v).collect();
        Some((
            nodes.len(),
            dev.storage_init("dss-datum-nodes", &nodes, wgpu::BufferUsages::empty()),
            dev.storage_init("dss-datum-values", &vals, wgpu::BufferUsages::empty()),
        ))
    } else {
        None
    };
    let datum_bytes = (input.on_datum.len() * 8) as u64;

    let wave_bufs: Vec<DssWaveBufs> = input
        .waves
        .iter()
        .enumerate()
        .filter(|(_, w)| !w.nodes.is_empty())
        .map(|(idx, w)| {
            let meta: Vec<[f32; 2]> = w
                .constants
                .iter()
                .zip(w.variances.iter())
                .map(|(&c, &v)| [c, v])
                .collect();
            DssWaveBufs {
                wave_len: w.nodes.len(),
                nodes: dev.storage_init(
                    &format!("dss-w{idx}-nodes"),
                    &w.nodes,
                    wgpu::BufferUsages::empty(),
                ),
                offsets: dev.storage_init(
                    &format!("dss-w{idx}-offsets"),
                    &w.offsets,
                    wgpu::BufferUsages::empty(),
                ),
                nbrs: dev.storage_init(
                    &format!("dss-w{idx}-nbrs"),
                    &w.nbrs,
                    wgpu::BufferUsages::empty(),
                ),
                weights: dev.storage_init(
                    &format!("dss-w{idx}-weights"),
                    &w.weights,
                    wgpu::BufferUsages::empty(),
                ),
                meta: dev.storage_init(
                    &format!("dss-w{idx}-meta"),
                    &meta,
                    wgpu::BufferUsages::empty(),
                ),
            }
        })
        .collect();

    let wave_bytes: u64 = input.waves.iter().map(dss_wave_bytes).sum();
    let static_bytes = ns_lut.bytes() + acc.bytes() + lookup_bytes + datum_bytes + wave_bytes;

    let per_real_values = (n_nodes * 4) as u64;
    let per_real_total = per_real_values + 8;

    let budget = dev.budget(input.memory_budget);
    let mut batch_cap =
        budget.batch_size(static_bytes, per_real_total, per_real_values, n_reals, 64)?;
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
        let keys: Vec<[u32; 2]> = (start..start + batch)
            .map(|k| philox_key(realization_seed(input.seed, k as u64)))
            .collect();
        let keys_buf = dev.storage_init("dss-keys", &keys, wgpu::BufferUsages::empty());

        let mut encoder = dev
            .device()
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("dss-batch-encoder"),
            });

        let wg_x = batch.div_ceil(64) as u32;

        if let (Some(pipe), Some((n_datums, d_nodes, d_vals))) = (&init_pipe, &datum_bufs) {
            let init_params = DssInitParams {
                n_datums: *n_datums as u32,
                batch: batch as u32,
                _p0: 0,
                _p1: 0,
            };
            let init_params_buf = dev.uniform("dss-init-params", &init_params);
            let init_bg = dev.device().create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("dss-init-bg"),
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
                        resource: d_vals.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: values_buf.as_entire_binding(),
                    },
                ],
            });
            let (wg_y, wg_z) = fold_workgroups(*n_datums);
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("dss-init-datum-pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(pipe);
            pass.set_bind_group(0, &init_bg, &[]);
            pass.dispatch_workgroups(wg_x, wg_y, wg_z);
        }

        for w in &wave_bufs {
            let params = DssWaveParams {
                wave_len: w.wave_len as u32,
                batch: batch as u32,
                n_nodes: n_nodes as u32,
                _p0: 0,
                domain_mean: input.domain_mean,
                _p1: 0.0,
                _p2: 0.0,
                _p3: 0.0,
            };
            let params_buf = dev.uniform("dss-wave-params", &params);
            let bg = dev.device().create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("dss-wave-bg"),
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
                        resource: w.meta.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: lookup_buf.as_entire_binding(),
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
                        resource: keys_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 11,
                        resource: values_buf.as_entire_binding(),
                    },
                ],
            });
            // Separate compute passes guarantee storage-buffer write visibility between waves.
            let (wg_y, wg_z) = fold_workgroups(w.wave_len);
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("dss-wave-pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&wave_pipe);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(wg_x, wg_y, wg_z);
        }

        acc.encode_batch(&mut encoder, &values_buf, batch, true)?;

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
            let host: Vec<f32> = dev.read_buffer(&values_buf, n_nodes * batch)?;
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
    Ok(GpuDssSharedOutput { summary, kept })
}
