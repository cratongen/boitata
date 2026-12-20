//! Reusable GPU summary accumulators and normal-score back-transform LUTs.

use std::sync::Arc;

use bytemuck::{Pod, Zeroable};

use crate::device::GpuDevice;
use crate::error::{GpuError, Result};

const ACC_CONT_NODES_WGSL: &str = include_str!("shaders/acc_cont_nodes.wgsl");
const ACC_CONT_REALS_WGSL: &str = include_str!("shaders/acc_cont_reals.wgsl");
const ACC_CAT_NODES_WGSL: &str = include_str!("shaders/acc_cat_nodes.wgsl");
const ACC_CAT_REALS_WGSL: &str = include_str!("shaders/acc_cat_reals.wgsl");

const MAX_WG_X: u32 = 65_535;

/// Folds a 1D workgroup count `groups` into `(x, y)` with `x <= 65_535`.
pub(crate) fn fold_workgroups(groups: usize) -> (u32, u32) {
    let g = groups.max(1);
    let cap = MAX_WG_X as usize;
    if g <= cap {
        (g as u32, 1)
    } else {
        (MAX_WG_X, g.div_ceil(cap) as u32)
    }
}

/// Plain-data description of one domain's normal-score table for GPU upload.
#[derive(Debug, Clone)]
pub struct DomainTable {
    pub scores: Vec<f32>,
    pub values: Vec<f32>,
    pub tail_lo: f32,
    pub tail_hi: f32,
    pub phi_first: f32,
    pub one_minus_phi_last: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(crate) struct GpuNormalScoreDomain {
    offset: u32,
    len: u32,
    tail_lo: f32,
    tail_hi: f32,
    phi_first: f32,
    one_minus_phi_last: f32,
    _pad0: u32,
    _pad1: u32,
}

/// GPU-resident normal-score back-transform lookup tables for one or more domains.
pub struct GpuNormalScoreLut {
    pub(crate) domains: wgpu::Buffer,
    pub(crate) scores: wgpu::Buffer,
    pub(crate) values: wgpu::Buffer,
    pub(crate) bytes: u64,
}

impl GpuNormalScoreLut {
    pub fn new(dev: &GpuDevice, tables: &[DomainTable]) -> Result<Self> {
        let mut meta = Vec::with_capacity(tables.len().max(1));
        let mut all_scores = Vec::new();
        let mut all_values = Vec::new();
        for t in tables {
            if t.scores.len() != t.values.len() {
                return Err(GpuError::InvalidInput(
                    "normal-score table scores and values length mismatch".into(),
                ));
            }
            let offset = u32::try_from(all_scores.len())
                .map_err(|_| GpuError::InvalidInput("normal-score LUT too large".into()))?;
            let len = u32::try_from(t.scores.len())
                .map_err(|_| GpuError::InvalidInput("normal-score table too large".into()))?;
            all_scores.extend_from_slice(&t.scores);
            all_values.extend_from_slice(&t.values);
            meta.push(GpuNormalScoreDomain {
                offset,
                len,
                tail_lo: t.tail_lo,
                tail_hi: t.tail_hi,
                phi_first: t.phi_first,
                one_minus_phi_last: t.one_minus_phi_last,
                _pad0: 0,
                _pad1: 0,
            });
        }
        if meta.is_empty() {
            meta.push(GpuNormalScoreDomain::zeroed());
        }
        let bytes = (meta.len() * std::mem::size_of::<GpuNormalScoreDomain>()
            + (all_scores.len() + all_values.len()) * 4) as u64;
        Ok(Self {
            domains: dev.storage_init("ns-domains", &meta, wgpu::BufferUsages::empty()),
            scores: dev.storage_init("ns-scores", &all_scores, wgpu::BufferUsages::empty()),
            values: dev.storage_init("ns-values", &all_values, wgpu::BufferUsages::empty()),
            bytes,
        })
    }

    pub fn bytes(&self) -> u64 {
        self.bytes
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ContAccParams {
    n_nodes: u32,
    batch: u32,
    n_cutoffs: u32,
    node_major: u32,
    first_batch: u32,
    real_offset: u32,
    total_reals: u32,
    _pad: u32,
}

/// Host-side result read back once after all realizations have been accumulated on GPU.
#[derive(Debug, Clone)]
pub struct ContinuousAccOutput {
    pub mean: Vec<f64>,
    pub variance: Vec<f64>,
    pub probability_above: Vec<Vec<f64>>,
    pub mean_above: Vec<Vec<f64>>,
    pub realization_mean: Vec<f64>,
    pub realization_above: Vec<Vec<f64>>,
}

/// On-GPU continuous uncertainty summary accumulator.
pub struct GpuContinuousAccumulator {
    dev: Arc<GpuDevice>,
    nodes_pipeline: wgpu::ComputePipeline,
    reals_pipeline: wgpu::ComputePipeline,
    n_nodes: usize,
    n_realizations: usize,
    n_cutoffs: usize,
    accumulated: usize,
    cutoffs_buf: wgpu::Buffer,
    ref_val: wgpu::Buffer,
    sum_df: wgpu::Buffer,
    sum_sq_df: wgpu::Buffer,
    count_above: wgpu::Buffer,
    sum_above_df: wgpu::Buffer,
    real_mean: wgpu::Buffer,
    real_above: wgpu::Buffer,
    bytes: u64,
}

impl GpuContinuousAccumulator {
    pub fn new(
        dev: Arc<GpuDevice>,
        n_nodes: usize,
        n_realizations: usize,
        cutoffs: &[f64],
    ) -> Result<Self> {
        if n_nodes == 0 || n_realizations == 0 {
            return Err(GpuError::InvalidInput(
                "accumulator needs at least 1 node and 1 realization".into(),
            ));
        }
        let cut_f32: Vec<f32> = cutoffs.iter().map(|&c| c as f32).collect();
        let n_cutoffs = cutoffs.len();
        let cut_nodes = n_cutoffs * n_nodes;
        let cut_reals = n_cutoffs * n_realizations;

        let nodes_pipeline =
            dev.cached_pipeline("acc-cont-nodes", || ACC_CONT_NODES_WGSL.to_owned(), "main");
        let reals_pipeline =
            dev.cached_pipeline("acc-cont-reals", || ACC_CONT_REALS_WGSL.to_owned(), "main");

        let rw = wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST;
        let cutoffs_buf = dev.storage_init("acc-cutoffs", &cut_f32, wgpu::BufferUsages::empty());
        let ref_val = dev.storage_empty::<f32>("acc-ref", n_nodes, rw);
        let sum_df = dev.storage_empty::<[f32; 2]>("acc-sum", n_nodes, rw);
        let sum_sq_df = dev.storage_empty::<[f32; 2]>("acc-sum-sq", n_nodes, rw);
        let count_above = dev.storage_empty::<u32>("acc-count-above", cut_nodes, rw);
        let sum_above_df = dev.storage_empty::<[f32; 2]>("acc-sum-above", cut_nodes, rw);
        let real_mean = dev.storage_empty::<f32>("acc-real-mean", n_realizations, rw);
        let real_above = dev.storage_empty::<f32>("acc-real-above", cut_reals, rw);

        let bytes = Self::vram_bytes(n_nodes, n_realizations, n_cutoffs);
        Ok(Self {
            dev,
            nodes_pipeline,
            reals_pipeline,
            n_nodes,
            n_realizations,
            n_cutoffs,
            accumulated: 0,
            cutoffs_buf,
            ref_val,
            sum_df,
            sum_sq_df,
            count_above,
            sum_above_df,
            real_mean,
            real_above,
            bytes,
        })
    }

    pub fn vram_bytes(n_nodes: usize, n_realizations: usize, n_cutoffs: usize) -> u64 {
        let n = n_nodes as u64;
        let r = n_realizations as u64;
        let c = n_cutoffs as u64;
        n * (4 + 8 + 8 + c * (4 + 8)) + r * (4 + c * 4) + c * 4
    }

    pub fn bytes(&self) -> u64 {
        self.bytes
    }

    /// Encodes accumulation of a batch of `batch` realizations stored in `values_buf`.
    /// When `node_major` is false, layout is `[b * n_nodes + node]`; when true, `[node * batch + b]`.
    pub fn encode_batch(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        values_buf: &wgpu::Buffer,
        batch: usize,
        node_major: bool,
    ) -> Result<()> {
        if batch == 0 || self.accumulated + batch > self.n_realizations {
            return Err(GpuError::InvalidInput(format!(
                "batch {batch} exceeds remaining capacity ({} / {})",
                self.accumulated, self.n_realizations
            )));
        }
        let params = ContAccParams {
            n_nodes: self.n_nodes as u32,
            batch: batch as u32,
            n_cutoffs: self.n_cutoffs as u32,
            node_major: u32::from(node_major),
            first_batch: u32::from(self.accumulated == 0),
            real_offset: self.accumulated as u32,
            total_reals: self.n_realizations as u32,
            _pad: 0,
        };
        let params_buf = self.dev.uniform("acc-cont-params", &params);

        let nodes_bg = self
            .dev
            .device()
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("acc-cont-nodes-bg"),
                layout: &self.nodes_pipeline.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: params_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: values_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: self.cutoffs_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: self.ref_val.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: self.sum_df.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: self.sum_sq_df.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: self.count_above.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 7,
                        resource: self.sum_above_df.as_entire_binding(),
                    },
                ],
            });

        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("acc-cont-nodes-pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.nodes_pipeline);
            pass.set_bind_group(0, &nodes_bg, &[]);
            let (wx, wy) = fold_workgroups(self.n_nodes.div_ceil(64));
            pass.dispatch_workgroups(wx, wy, 1);
        }

        let reals_bg = self
            .dev
            .device()
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("acc-cont-reals-bg"),
                layout: &self.reals_pipeline.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: params_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: values_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: self.cutoffs_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: self.real_mean.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: self.real_above.as_entire_binding(),
                    },
                ],
            });

        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("acc-cont-reals-pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.reals_pipeline);
            pass.set_bind_group(0, &reals_bg, &[]);
            pass.dispatch_workgroups(batch as u32, 1, 1);
        }

        self.accumulated += batch;
        Ok(())
    }

    /// Reads back the accumulated summary buffers and converts to `f64` statistics.
    pub fn finish(self) -> Result<ContinuousAccOutput> {
        let n = self.n_nodes;
        let r = self.accumulated.max(1) as f64;
        let ref_val: Vec<f32> = self.dev.read_buffer(&self.ref_val, n)?;
        let sum_df: Vec<[f32; 2]> = self.dev.read_buffer(&self.sum_df, n)?;
        let sum_sq_df: Vec<[f32; 2]> = self.dev.read_buffer(&self.sum_sq_df, n)?;

        let mut mean = Vec::with_capacity(n);
        let mut variance = Vec::with_capacity(n);
        for i in 0..n {
            let s1 = f64::from(sum_df[i][0]) + f64::from(sum_df[i][1]);
            let s2 = f64::from(sum_sq_df[i][0]) + f64::from(sum_sq_df[i][1]);
            let dm = s1 / r;
            mean.push(f64::from(ref_val[i]) + dm);
            variance.push((s2 / r - dm * dm).max(0.0));
        }

        let mut probability_above = Vec::with_capacity(self.n_cutoffs);
        let mut mean_above = Vec::with_capacity(self.n_cutoffs);
        if self.n_cutoffs > 0 {
            let counts: Vec<u32> = self
                .dev
                .read_buffer(&self.count_above, self.n_cutoffs * n)?;
            let sums: Vec<[f32; 2]> = self
                .dev
                .read_buffer(&self.sum_above_df, self.n_cutoffs * n)?;
            for c in 0..self.n_cutoffs {
                let base = c * n;
                let mut probs = Vec::with_capacity(n);
                let mut means = Vec::with_capacity(n);
                for i in 0..n {
                    let cnt = counts[base + i];
                    probs.push(f64::from(cnt) / r);
                    if cnt == 0 {
                        means.push(f64::NAN);
                    } else {
                        let s = f64::from(sums[base + i][0]) + f64::from(sums[base + i][1]);
                        means.push(s / f64::from(cnt));
                    }
                }
                probability_above.push(probs);
                mean_above.push(means);
            }
        }

        let rmean_f32: Vec<f32> = self.dev.read_buffer(&self.real_mean, self.accumulated)?;
        let realization_mean: Vec<f64> = rmean_f32.into_iter().map(f64::from).collect();

        let mut realization_above = Vec::with_capacity(self.n_cutoffs);
        if self.n_cutoffs > 0 {
            let rabove_f32: Vec<f32> = self
                .dev
                .read_buffer(&self.real_above, self.n_cutoffs * self.n_realizations)?;
            for c in 0..self.n_cutoffs {
                let start = c * self.n_realizations;
                realization_above.push(
                    rabove_f32[start..start + self.accumulated]
                        .iter()
                        .map(|&x| f64::from(x))
                        .collect(),
                );
            }
        }

        Ok(ContinuousAccOutput {
            mean,
            variance,
            probability_above,
            mean_above,
            realization_mean,
            realization_above,
        })
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct CatAccParams {
    n_nodes: u32,
    batch: u32,
    n_categories: u32,
    words_per_node: u32,
}

/// On-GPU categorical summary accumulator (counts per `(node, category)`).
pub struct GpuCategoricalAccumulator {
    dev: Arc<GpuDevice>,
    pipeline: wgpu::ComputePipeline,
    n_nodes: usize,
    n_categories: usize,
    counts: wgpu::Buffer,
}

impl GpuCategoricalAccumulator {
    pub fn new(dev: Arc<GpuDevice>, n_nodes: usize, n_categories: usize) -> Result<Self> {
        if n_nodes == 0 || n_categories == 0 {
            return Err(GpuError::InvalidInput(
                "categorical accumulator needs at least 1 node and 1 category".into(),
            ));
        }
        let pipeline =
            dev.cached_pipeline("acc-cat-nodes", || ACC_CAT_NODES_WGSL.to_owned(), "main");
        let counts = dev.storage_empty::<u32>(
            "acc-cat-counts",
            n_nodes * n_categories,
            wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
        );
        Ok(Self {
            dev,
            pipeline,
            n_nodes,
            n_categories,
            counts,
        })
    }

    pub fn encode_batch(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        packed_cats: &wgpu::Buffer,
        batch: usize,
        words_per_node: usize,
    ) {
        let params = CatAccParams {
            n_nodes: self.n_nodes as u32,
            batch: batch as u32,
            n_categories: self.n_categories as u32,
            words_per_node: words_per_node as u32,
        };
        let params_buf = self.dev.uniform("acc-cat-params", &params);
        let bg = self
            .dev
            .device()
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("acc-cat-bg"),
                layout: &self.pipeline.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: params_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: packed_cats.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: self.counts.as_entire_binding(),
                    },
                ],
            });
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("acc-cat-pass"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &bg, &[]);
        let (wx, wy) = fold_workgroups(self.n_nodes.div_ceil(64));
        pass.dispatch_workgroups(wx, wy, 1);
    }

    pub fn finish(self) -> Result<Vec<u32>> {
        self.dev
            .read_buffer(&self.counts, self.n_nodes * self.n_categories)
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct CatRealParams {
    n_nodes: u32,
    batch: u32,
    n_categories: u32,
    words_per_node: u32,
    real_offset: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

/// On-GPU per-realization category proportion accumulator (`[realization][category]`).
pub struct GpuCatProportions {
    dev: Arc<GpuDevice>,
    pipeline: wgpu::ComputePipeline,
    n_nodes: usize,
    n_realizations: usize,
    n_categories: usize,
    accumulated: usize,
    props: wgpu::Buffer,
}

impl GpuCatProportions {
    pub fn new(
        dev: Arc<GpuDevice>,
        n_nodes: usize,
        n_realizations: usize,
        n_categories: usize,
    ) -> Result<Self> {
        if n_nodes == 0 || n_realizations == 0 || n_categories == 0 {
            return Err(GpuError::InvalidInput(
                "categorical proportions need positive nodes, realizations, and categories".into(),
            ));
        }
        let pipeline =
            dev.cached_pipeline("acc-cat-reals", || ACC_CAT_REALS_WGSL.to_owned(), "main");
        let props = dev.storage_empty::<f32>(
            "acc-cat-real-props",
            n_realizations * n_categories,
            wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
        );
        Ok(Self {
            dev,
            pipeline,
            n_nodes,
            n_realizations,
            n_categories,
            accumulated: 0,
            props,
        })
    }

    pub fn encode_batch(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        packed_cats: &wgpu::Buffer,
        batch: usize,
        words_per_node: usize,
    ) {
        let params = CatRealParams {
            n_nodes: self.n_nodes as u32,
            batch: batch as u32,
            n_categories: self.n_categories as u32,
            words_per_node: words_per_node as u32,
            real_offset: self.accumulated as u32,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        };
        let params_buf = self.dev.uniform("acc-cat-real-params", &params);
        let bg = self
            .dev
            .device()
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("acc-cat-real-bg"),
                layout: &self.pipeline.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: params_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: packed_cats.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: self.props.as_entire_binding(),
                    },
                ],
            });
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("acc-cat-real-pass"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &bg, &[]);
        pass.dispatch_workgroups(batch as u32, 1, 1);
        self.accumulated += batch;
    }

    pub fn finish(self) -> Result<Vec<Vec<f64>>> {
        let flat: Vec<f32> = self
            .dev
            .read_buffer(&self.props, self.n_realizations * self.n_categories)?;
        Ok(flat
            .chunks_exact(self.n_categories)
            .map(|row| row.iter().map(|&x| f64::from(x)).collect())
            .collect())
    }
}
