//! GPU SNESIM wave simulation engine (flat search-tree waves, bit-parallel TI
//! bitset intersection waves, deterministic servosystem reduction, and on-GPU
//! categorical summary accumulation).

use std::sync::Arc;

use boitata_core::rng::{philox_key, realization_seed};
use bytemuck::{Pod, Zeroable};

use crate::accumulators::{GpuCatProportions, GpuCategoricalAccumulator, fold_workgroups};
use crate::device::GpuDevice;
use crate::error::{GpuError, Result};

const PHILOX_WGSL: &str = include_str!("shaders/philox.wgsl");
const SNESIM_WAVE_TREE_WGSL: &str = include_str!("shaders/snesim_wave_tree.wgsl");
const SNESIM_WAVE_BITSET_WGSL: &str = include_str!("shaders/snesim_wave_bitset.wgsl");
const SNESIM_SERVO_REDUCE_WGSL: &str = include_str!("shaders/snesim_servo_reduce.wgsl");

/// Maximum categories supported by GPU SNESIM kernels.
pub const MAX_CATS: usize = 16;

/// Maximum template offsets supported by GPU SNESIM kernels.
pub const MAX_TEMPLATE: usize = 64;

/// Sentinel category code for uninformed / missing cells.
pub const NO_CODE: u8 = 255;

const MAX_WORKGROUPS_Y: usize = 65_535;

/// Execution mode for GPU SNESIM wave scheduling.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SnesimGpuMode {
    #[default]
    Wave,
    Sequential,
}

impl SnesimGpuMode {
    pub fn parse(name: &str) -> Result<Self> {
        match name {
            "wave" | "WAVE" => Ok(Self::Wave),
            "sequential" | "SEQUENTIAL" => Ok(Self::Sequential),
            other => Err(GpuError::InvalidInput(format!(
                "unknown SNESIM GPU mode {other:?}; expected 'wave' or 'sequential'"
            ))),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Wave => "wave",
            Self::Sequential => "sequential",
        }
    }
}

/// Offsets of one template class's search tree inside [`GpuSnesimTreeData`].
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct GpuSnesimTreeMeta {
    pub counts_offset: u32,
    pub children_offset: u32,
    pub scale_offset: u32,
    pub prior_offset: u32,
}

/// Flat GPU-ready search trees for all template classes of one multigrid level.
#[derive(Debug, Clone)]
pub struct GpuSnesimTreeData {
    pub template_len: usize,
    pub meta: Vec<GpuSnesimTreeMeta>,
    pub counts: Vec<u32>,
    pub children: Vec<u32>,
    /// Precomputed `cells_at_depth(0)[c] / cells_at_depth(d)[c]` at `scale_offset + d * k + c`.
    pub scales: Vec<f32>,
    /// Prior `P0[c]` per template class at `prior_offset + c`.
    pub priors: Vec<f32>,
}

impl GpuSnesimTreeData {
    pub fn new(template_len: usize) -> Self {
        Self {
            template_len,
            meta: Vec::new(),
            counts: Vec::new(),
            children: Vec::new(),
            scales: Vec::new(),
            priors: Vec::new(),
        }
    }

    /// Appends one template class's search tree and returns its class index.
    pub fn push_tree(
        &mut self,
        counts: &[u32],
        children: &[u32],
        cells_at_depth: &[u32],
        prior: &[f64],
        n_categories: usize,
    ) -> Result<u32> {
        if n_categories == 0 || n_categories > MAX_CATS {
            return Err(GpuError::InvalidInput(format!(
                "GPU SNESIM supports 1..={MAX_CATS} categories, got {n_categories}"
            )));
        }
        if counts.len() != children.len() || !counts.len().is_multiple_of(n_categories) {
            return Err(GpuError::InvalidInput(
                "tree counts and children must match length and be a multiple of n_categories"
                    .into(),
            ));
        }
        let expected_cells = (self.template_len + 1) * n_categories;
        if cells_at_depth.len() != expected_cells {
            return Err(GpuError::InvalidInput(format!(
                "cells_at_depth length {} does not match (template_len + 1) * k ({expected_cells})",
                cells_at_depth.len()
            )));
        }
        if prior.len() != n_categories {
            return Err(GpuError::InvalidInput(format!(
                "prior length {} does not match n_categories ({n_categories})",
                prior.len()
            )));
        }
        let counts_offset = u32::try_from(self.counts.len()).map_err(|_| {
            GpuError::InvalidInput("tree counts buffer exceeds u32 index range".into())
        })?;
        let children_offset = u32::try_from(self.children.len()).map_err(|_| {
            GpuError::InvalidInput("tree children buffer exceeds u32 index range".into())
        })?;
        let scale_offset = u32::try_from(self.scales.len()).map_err(|_| {
            GpuError::InvalidInput("tree scales buffer exceeds u32 index range".into())
        })?;
        let prior_offset = u32::try_from(self.priors.len()).map_err(|_| {
            GpuError::InvalidInput("tree priors buffer exceeds u32 index range".into())
        })?;
        let class_idx = u32::try_from(self.meta.len())
            .map_err(|_| GpuError::InvalidInput("too many template classes".into()))?;

        self.counts.extend_from_slice(counts);
        self.children.extend_from_slice(children);

        let all = &cells_at_depth[..n_categories];
        for d in 0..=self.template_len {
            let reaching = &cells_at_depth[d * n_categories..(d + 1) * n_categories];
            for c in 0..n_categories {
                let s = if reaching[c] > 0 {
                    all[c] as f32 / reaching[c] as f32
                } else {
                    0.0
                };
                self.scales.push(s);
            }
        }
        self.priors.extend(prior.iter().map(|&p| p as f32));
        self.meta.push(GpuSnesimTreeMeta {
            counts_offset,
            children_offset,
            scale_offset,
            prior_offset,
        });
        Ok(class_idx)
    }

    pub fn byte_len(&self) -> u64 {
        (self.meta.len() * std::mem::size_of::<GpuSnesimTreeMeta>()
            + (self.counts.len() + self.children.len() + self.scales.len() + self.priors.len()) * 4)
            as u64
    }
}

/// GPU-ready training image representation (packed codes + per-category bitsets).
#[derive(Debug, Clone)]
pub struct GpuTiData {
    pub dims: [usize; 3],
    pub n_categories: usize,
    /// Raw codes packed 4 `u8` cells per `u32` (`NO_CODE = 255` for missing/padding).
    pub packed_codes: Vec<u32>,
    /// `k` bitsets of `ti_words = n_cells.div_ceil(32)` `u32` words (`bitsets[c * ti_words + w]`).
    pub bitsets: Vec<u32>,
    /// Bitset of valid (non-`NO_CODE`) cells (`ti_words` words).
    pub valid_bitset: Vec<u32>,
    /// Total valid cells per category `0..k`.
    pub cat_counts: Vec<u32>,
    /// Prior `P0[c]` (image proportions or servo targets when servosystem is active).
    pub proportions: Vec<f32>,
    /// Whether any cell in the training image is `NO_CODE`.
    pub has_missing: bool,
}

impl GpuTiData {
    /// Builds packed codes and `k` category bitsets from flat x-fastest TI codes.
    pub fn from_codes(
        dims: [usize; 3],
        codes: &[u8],
        n_categories: usize,
        prior: &[f64],
    ) -> Result<Self> {
        if dims.contains(&0) {
            return Err(GpuError::InvalidInput(
                "training image dimensions must all be at least 1".into(),
            ));
        }
        if n_categories == 0 || n_categories > MAX_CATS {
            return Err(GpuError::InvalidInput(format!(
                "GPU SNESIM supports 1..={MAX_CATS} categories, got {n_categories}"
            )));
        }
        let n_cells = dims[0]
            .checked_mul(dims[1])
            .and_then(|v| v.checked_mul(dims[2]))
            .ok_or_else(|| GpuError::InvalidInput("training image size overflow".into()))?;
        if codes.len() != n_cells {
            return Err(GpuError::InvalidInput(format!(
                "expected {n_cells} TI codes for dims {dims:?}, got {}",
                codes.len()
            )));
        }
        if prior.len() != n_categories {
            return Err(GpuError::InvalidInput(format!(
                "prior length {} does not match n_categories ({n_categories})",
                prior.len()
            )));
        }

        let packed_len = n_cells.div_ceil(4);
        let mut packed_codes = vec![0xFFFF_FFFFu32; packed_len];
        let ti_words = n_cells.div_ceil(32);
        let mut bitsets = vec![0u32; n_categories * ti_words];
        let mut valid_bitset = vec![0u32; ti_words];
        let mut cat_counts = vec![0u32; n_categories];
        let mut has_missing = false;

        for (p, &code) in codes.iter().enumerate() {
            let word_idx = p >> 2;
            let shift = (p & 3) * 8;
            packed_codes[word_idx] =
                (packed_codes[word_idx] & !(0xFFu32 << shift)) | (u32::from(code) << shift);
            if code == NO_CODE {
                has_missing = true;
            } else if usize::from(code) < n_categories {
                let c = usize::from(code);
                let bw = p >> 5;
                let bit = 1u32 << (p & 31);
                bitsets[c * ti_words + bw] |= bit;
                valid_bitset[bw] |= bit;
                cat_counts[c] += 1;
            } else {
                return Err(GpuError::InvalidInput(format!(
                    "TI code {code} out of range for {n_categories} categories"
                )));
            }
        }

        Ok(Self {
            dims,
            n_categories,
            packed_codes,
            bitsets,
            valid_bitset,
            cat_counts,
            proportions: prior.iter().map(|&p| p as f32).collect(),
            has_missing,
        })
    }
}

/// One conflict-free wave of SNESIM nodes executed in parallel on the GPU.
#[derive(Debug, Clone)]
pub struct GpuSnesimWave {
    /// Multigrid level index (indexes `GpuSnesimInput::level_trees` when `!use_bitset`).
    pub level: usize,
    /// Lattice node indices simulated in this wave.
    pub nodes: Vec<u32>,
    /// Template class index per wave node (tree waves only).
    pub classes: Vec<u32>,
    /// Training image index per wave node (bitset waves only; empty defaults to TI 0).
    pub ti_indices: Vec<u32>,
    /// Pre-resolved lattice neighbor indices (`nodes.len() * template_len`), `-1` when
    /// out-of-bounds or uninformed at this wave (tree waves only).
    pub nbrs: Vec<i32>,
    /// Optional flattened soft probabilities (`nodes.len() * n_categories`); rows with no
    /// soft data set their first entry `< 0.0`.
    pub soft_probs: Option<Vec<f32>>,
    /// Dispatch the bit-parallel TI bitset kernel instead of the flat search-tree kernel.
    pub use_bitset: bool,
    /// CSR start offsets (length `nodes.len() + 1`) into `informed_nbrs` and
    /// `informed_img_offsets` for bitset waves.
    pub informed_offsets: Vec<u32>,
    /// Pre-filtered informed lattice neighbor indices for bitset waves.
    pub informed_nbrs: Vec<i32>,
    /// Pre-filtered training-image offsets `[dx, dy, dz, depth]` matching `informed_nbrs`.
    pub informed_img_offsets: Vec<[i32; 4]>,
}

/// All host-prepared inputs for a GPU SNESIM ensemble run.
pub struct GpuSnesimInput<'a> {
    pub mode: SnesimGpuMode,
    pub n_nodes: usize,
    pub n_categories: usize,
    /// Hard conditioning data `(node_index, category_code)` seeded before wave 0.
    pub hard_data: &'a [(u32, u8)],
    pub min_replicates: u32,
    /// Optional servosystem target proportions (`n_categories`) and gain `servo / (1 - servo)`.
    pub servo_targets: Option<&'a [f32]>,
    pub servo_gain: f32,
    /// Per-level GPU search-tree data (`None` for levels handled solely by bitset waves).
    pub level_trees: &'a [Option<GpuSnesimTreeData>],
    /// Training images uploaded for bitset waves (may be empty if all waves use trees).
    pub training_images: &'a [GpuTiData],
    /// Ordered sequence of waves executed for every realization batch.
    pub waves: &'a [GpuSnesimWave],
    pub n_realizations: usize,
    pub seed: u64,
    /// 0-based realization indices to read back to host.
    pub keep_indices: &'a [usize],
    /// Optional explicit batch-size cap (0 = auto from VRAM budget).
    pub max_batch: usize,
    /// VRAM budget in bytes (0 = auto from device limits).
    pub memory_budget: u64,
}

/// Result of a GPU SNESIM ensemble run.
#[derive(Debug, Clone)]
pub struct GpuSnesimOutput {
    /// Category counts across all realizations, layout `[node * n_categories + c]`.
    pub counts: Vec<u32>,
    /// Per-realization category proportions `[realization][category]`.
    pub proportions: Vec<Vec<f64>>,
    /// Kept realizations as category codes (`0..n_categories`), aligned with `keep_indices`.
    pub kept: Vec<Vec<u8>>,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct TreeWaveParams {
    wave_len: u32,
    batch: u32,
    words_per_node: u32,
    n_categories: u32,
    template_len: u32,
    min_replicates: u32,
    has_soft: u32,
    has_servo: u32,
    servo_gain: f32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct BitsetWaveParams {
    wave_len: u32,
    batch: u32,
    words_per_node: u32,
    n_categories: u32,
    min_replicates: u32,
    has_soft: u32,
    has_servo: u32,
    servo_gain: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuBitsetWaveNode {
    node: u32,
    ti_idx: u32,
    inf_start: u32,
    inf_count: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuTiMeta {
    nx: u32,
    ny: u32,
    nz: u32,
    n_ti: u32,
    ti_words: u32,
    bits_offset: u32,
    counts_offset: u32,
    has_missing: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ServoReduceParams {
    wave_len: u32,
    batch: u32,
    words_per_node: u32,
    n_categories: u32,
}

struct UploadedLevelTree {
    template_len: usize,
    meta: wgpu::Buffer,
    counts: wgpu::Buffer,
    children: wgpu::Buffer,
    scales: wgpu::Buffer,
    priors: wgpu::Buffer,
}

struct UploadedTiSet {
    meta: wgpu::Buffer,
    bits: wgpu::Buffer,
    cat_counts: wgpu::Buffer,
    priors: wgpu::Buffer,
    bytes: u64,
}

enum UploadedWaveKind {
    Tree {
        level: usize,
        classes: wgpu::Buffer,
        nbrs: wgpu::Buffer,
    },
    Bitset {
        items: wgpu::Buffer,
        inf_nbrs: wgpu::Buffer,
        inf_img_offsets: wgpu::Buffer,
    },
}

struct UploadedWave {
    len: usize,
    nodes: wgpu::Buffer,
    soft: Option<wgpu::Buffer>,
    kind: UploadedWaveKind,
}

fn wave_dispatch_yz(wave_len: usize) -> (u32, u32) {
    if wave_len <= MAX_WORKGROUPS_Y {
        (wave_len as u32, 1)
    } else {
        (
            MAX_WORKGROUPS_Y as u32,
            wave_len.div_ceil(MAX_WORKGROUPS_Y) as u32,
        )
    }
}

fn validate_input(input: &GpuSnesimInput<'_>) -> Result<()> {
    if input.n_nodes == 0 || input.n_realizations == 0 {
        return Err(GpuError::InvalidInput(
            "GPU SNESIM requires at least 1 node and 1 realization".into(),
        ));
    }
    if input.n_categories == 0 || input.n_categories > MAX_CATS {
        return Err(GpuError::InvalidInput(format!(
            "GPU SNESIM supports 1..={MAX_CATS} categories, got {}",
            input.n_categories
        )));
    }
    for &(node, code) in input.hard_data {
        if node as usize >= input.n_nodes {
            return Err(GpuError::InvalidInput(format!(
                "hard datum node {node} out of bounds for {} nodes",
                input.n_nodes
            )));
        }
        if usize::from(code) >= input.n_categories {
            return Err(GpuError::InvalidInput(format!(
                "hard datum category {code} out of range for {} categories",
                input.n_categories
            )));
        }
    }
    if let Some(targets) = input.servo_targets
        && targets.len() != input.n_categories
    {
        return Err(GpuError::InvalidInput(format!(
            "servo_targets length {} does not match n_categories ({})",
            targets.len(),
            input.n_categories
        )));
    }
    for &idx in input.keep_indices {
        if idx >= input.n_realizations {
            return Err(GpuError::InvalidInput(format!(
                "keep index {idx} out of range for {} realizations",
                input.n_realizations
            )));
        }
    }
    for (ti_idx, ti) in input.training_images.iter().enumerate() {
        if ti.n_categories != input.n_categories {
            return Err(GpuError::InvalidInput(format!(
                "training image {ti_idx} has {} categories, expected {}",
                ti.n_categories, input.n_categories
            )));
        }
    }
    for (w_idx, wave) in input.waves.iter().enumerate() {
        let len = wave.nodes.len();
        if len == 0 {
            continue;
        }
        if let Some(&bad) = wave.nodes.iter().find(|&&n| n as usize >= input.n_nodes) {
            return Err(GpuError::InvalidInput(format!(
                "wave {w_idx} node {bad} out of bounds for {} nodes",
                input.n_nodes
            )));
        }
        if let Some(soft) = &wave.soft_probs
            && soft.len() != len * input.n_categories
        {
            return Err(GpuError::InvalidInput(format!(
                "wave {w_idx} soft_probs length {} does not match wave_len * k ({})",
                soft.len(),
                len * input.n_categories
            )));
        }
        if wave.use_bitset {
            if input.training_images.is_empty() {
                return Err(GpuError::InvalidInput(format!(
                    "bitset wave {w_idx} requires at least one training image"
                )));
            }
            if !wave.ti_indices.is_empty() {
                if wave.ti_indices.len() != len {
                    return Err(GpuError::InvalidInput(format!(
                        "bitset wave {w_idx} ti_indices length {} != wave_len {len}",
                        wave.ti_indices.len()
                    )));
                }
                if let Some(&bad) = wave
                    .ti_indices
                    .iter()
                    .find(|&&t| t as usize >= input.training_images.len())
                {
                    return Err(GpuError::InvalidInput(format!(
                        "bitset wave {w_idx} references TI {bad}, only {} uploaded",
                        input.training_images.len()
                    )));
                }
            }
            if wave.informed_nbrs.len() != wave.informed_img_offsets.len() {
                return Err(GpuError::InvalidInput(format!(
                    "bitset wave {w_idx} informed_nbrs ({}) and informed_img_offsets ({}) length mismatch",
                    wave.informed_nbrs.len(),
                    wave.informed_img_offsets.len()
                )));
            }
            if !wave.informed_offsets.is_empty() {
                if wave.informed_offsets.len() != len + 1 {
                    return Err(GpuError::InvalidInput(format!(
                        "bitset wave {w_idx} informed_offsets length {} != wave_len + 1 ({})",
                        wave.informed_offsets.len(),
                        len + 1
                    )));
                }
                let total_inf = wave.informed_nbrs.len() as u32;
                for pair in wave.informed_offsets.windows(2) {
                    if pair[0] > pair[1] || pair[1] > total_inf {
                        return Err(GpuError::InvalidInput(format!(
                            "bitset wave {w_idx} informed_offsets invalid range {}..{} (len {total_inf})",
                            pair[0], pair[1]
                        )));
                    }
                }
            } else if !wave.informed_nbrs.is_empty() {
                return Err(GpuError::InvalidInput(format!(
                    "bitset wave {w_idx} has informed_nbrs without informed_offsets"
                )));
            }
        } else {
            let tree = input
                .level_trees
                .get(wave.level)
                .and_then(Option::as_ref)
                .ok_or_else(|| {
                    GpuError::InvalidInput(format!(
                        "tree wave {w_idx} references missing level_trees[{}]",
                        wave.level
                    ))
                })?;
            if tree.template_len > MAX_TEMPLATE {
                return Err(GpuError::InvalidInput(format!(
                    "level {} template_len {} exceeds GPU limit {MAX_TEMPLATE}",
                    wave.level, tree.template_len
                )));
            }
            if wave.classes.len() != len {
                return Err(GpuError::InvalidInput(format!(
                    "tree wave {w_idx} classes length {} != wave_len {len}",
                    wave.classes.len()
                )));
            }
            if let Some(&bad) = wave
                .classes
                .iter()
                .find(|&&c| c as usize >= tree.meta.len())
            {
                return Err(GpuError::InvalidInput(format!(
                    "tree wave {w_idx} class {bad} out of bounds for {} level trees",
                    tree.meta.len()
                )));
            }
            if wave.nbrs.len() != len * tree.template_len {
                return Err(GpuError::InvalidInput(format!(
                    "tree wave {w_idx} nbrs length {} != wave_len * template_len ({})",
                    wave.nbrs.len(),
                    len * tree.template_len
                )));
            }
        }
    }
    Ok(())
}

fn upload_ti_set(dev: &GpuDevice, tis: &[GpuTiData], k: usize) -> Result<UploadedTiSet> {
    let mut meta = Vec::with_capacity(tis.len().max(1));
    let mut all_bits = Vec::new();
    let mut all_counts = Vec::new();
    let mut all_priors = Vec::new();

    for ti in tis {
        let [nx, ny, nz] = ti.dims;
        let n_ti = nx * ny * nz;
        let ti_words = n_ti.div_ceil(32);
        let bits_offset = u32::try_from(all_bits.len())
            .map_err(|_| GpuError::InvalidInput("TI bitsets exceed u32 index range".into()))?;
        let counts_offset = u32::try_from(all_counts.len())
            .map_err(|_| GpuError::InvalidInput("TI counts exceed u32 index range".into()))?;
        if ti.bitsets.len() != k * ti_words || ti.valid_bitset.len() != ti_words {
            return Err(GpuError::InvalidInput(
                "TI bitset buffer length does not match dims and n_categories".into(),
            ));
        }
        all_bits.extend_from_slice(&ti.bitsets);
        all_bits.extend_from_slice(&ti.valid_bitset);
        all_counts.extend_from_slice(&ti.cat_counts);
        all_priors.extend_from_slice(&ti.proportions);
        meta.push(GpuTiMeta {
            nx: nx as u32,
            ny: ny as u32,
            nz: nz as u32,
            n_ti: n_ti as u32,
            ti_words: ti_words as u32,
            bits_offset,
            counts_offset,
            has_missing: u32::from(ti.has_missing),
        });
    }
    if meta.is_empty() {
        meta.push(GpuTiMeta::zeroed());
    }
    let bytes = (meta.len() * std::mem::size_of::<GpuTiMeta>()
        + (all_bits.len() + all_counts.len() + all_priors.len()) * 4) as u64;
    Ok(UploadedTiSet {
        meta: dev.storage_init("snesim-ti-meta", &meta, wgpu::BufferUsages::empty()),
        bits: dev.storage_init("snesim-ti-bits", &all_bits, wgpu::BufferUsages::empty()),
        cat_counts: dev.storage_init("snesim-ti-counts", &all_counts, wgpu::BufferUsages::empty()),
        priors: dev.storage_init("snesim-ti-priors", &all_priors, wgpu::BufferUsages::empty()),
        bytes,
    })
}

const SNESIM_INIT_GRID_WGSL: &str = r#"
struct InitParams {
    n_nodes: u32,
    words_per_node: u32,
    _p0: u32,
    _p1: u32,
};
@group(0) @binding(0) var<uniform> params: InitParams;
@group(0) @binding(1) var<storage, read> init_val: array<u32>;
@group(0) @binding(2) var<storage, read_write> grid: array<u32>;
@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x + gid.y * 4194240u;
    let total = params.n_nodes * params.words_per_node;
    if idx >= total { return; }
    let node = idx / params.words_per_node;
    grid[idx] = init_val[node];
}
"#;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct SnesimInitParams {
    n_nodes: u32,
    words_per_node: u32,
    _p0: u32,
    _p1: u32,
}

/// Runs SNESIM on GPU and returns accumulated category counts and kept realizations.
pub fn run_snesim_gpu(dev: Arc<GpuDevice>, input: &GpuSnesimInput<'_>) -> Result<GpuSnesimOutput> {
    validate_input(input)?;

    let n_nodes = input.n_nodes;
    let k = input.n_categories;
    let n_reals = input.n_realizations;
    let has_servo = input.servo_targets.is_some() && input.servo_gain > 0.0;

    let has_tree_waves = input
        .waves
        .iter()
        .any(|w| !w.nodes.is_empty() && !w.use_bitset);
    let has_bitset_waves = input
        .waves
        .iter()
        .any(|w| !w.nodes.is_empty() && w.use_bitset);

    let init_pipe = dev.cached_pipeline(
        "snesim-init-grid",
        || SNESIM_INIT_GRID_WGSL.to_owned(),
        "main",
    );
    let tree_pipe = has_tree_waves.then(|| {
        dev.cached_pipeline(
            "snesim-wave-tree",
            || format!("{PHILOX_WGSL}\n{SNESIM_WAVE_TREE_WGSL}"),
            "main",
        )
    });
    let bitset_pipe = has_bitset_waves.then(|| {
        dev.cached_pipeline(
            "snesim-wave-bitset",
            || format!("{PHILOX_WGSL}\n{SNESIM_WAVE_BITSET_WGSL}"),
            "main",
        )
    });
    let servo_pipe = has_servo.then(|| {
        dev.cached_pipeline(
            "snesim-servo-reduce",
            || SNESIM_SERVO_REDUCE_WGSL.to_owned(),
            "main",
        )
    });

    let mut acc = GpuCategoricalAccumulator::new(Arc::clone(&dev), n_nodes, k)?;
    let mut props_acc = GpuCatProportions::new(Arc::clone(&dev), n_nodes, n_reals, k)?;
    let acc_bytes = (n_nodes * k * 4 + n_reals * k * 4) as u64;

    let mut uploaded_trees: Vec<Option<UploadedLevelTree>> =
        Vec::with_capacity(input.level_trees.len());
    let mut tree_bytes = 0u64;
    for (lvl, opt) in input.level_trees.iter().enumerate() {
        if let Some(t) = opt {
            let bytes = t.byte_len();
            tree_bytes += bytes;
            uploaded_trees.push(Some(UploadedLevelTree {
                template_len: t.template_len,
                meta: dev.storage_init(
                    &format!("snesim-tree-meta-{lvl}"),
                    &t.meta,
                    wgpu::BufferUsages::empty(),
                ),
                counts: dev.storage_init(
                    &format!("snesim-tree-counts-{lvl}"),
                    &t.counts,
                    wgpu::BufferUsages::empty(),
                ),
                children: dev.storage_init(
                    &format!("snesim-tree-children-{lvl}"),
                    &t.children,
                    wgpu::BufferUsages::empty(),
                ),
                scales: dev.storage_init(
                    &format!("snesim-tree-scales-{lvl}"),
                    &t.scales,
                    wgpu::BufferUsages::empty(),
                ),
                priors: dev.storage_init(
                    &format!("snesim-tree-priors-{lvl}"),
                    &t.priors,
                    wgpu::BufferUsages::empty(),
                ),
            }));
        } else {
            uploaded_trees.push(None);
        }
    }

    let uploaded_ti = if has_bitset_waves {
        Some(upload_ti_set(&dev, input.training_images, k)?)
    } else {
        None
    };
    let ti_bytes = uploaded_ti.as_ref().map_or(0, |t| t.bytes);

    let mut uploaded_waves = Vec::with_capacity(input.waves.len());
    let mut wave_bytes = 0u64;
    for (w_idx, wave) in input.waves.iter().enumerate() {
        let len = wave.nodes.len();
        if len == 0 {
            continue;
        }
        let nodes = dev.storage_init(
            &format!("snesim-wave-nodes-{w_idx}"),
            &wave.nodes,
            wgpu::BufferUsages::empty(),
        );
        let soft = wave.soft_probs.as_ref().map(|s| {
            dev.storage_init(
                &format!("snesim-wave-soft-{w_idx}"),
                s,
                wgpu::BufferUsages::empty(),
            )
        });
        let soft_bytes = wave.soft_probs.as_ref().map_or(0, |s| (s.len() * 4) as u64);

        let (kind, kind_bytes) = if wave.use_bitset {
            let items_vec: Vec<GpuBitsetWaveNode> = (0..len)
                .map(|i| {
                    let ti_idx = if wave.ti_indices.is_empty() {
                        0
                    } else {
                        wave.ti_indices[i]
                    };
                    let (inf_start, inf_count) = if wave.informed_offsets.is_empty() {
                        (0, 0)
                    } else {
                        let s = wave.informed_offsets[i];
                        (s, wave.informed_offsets[i + 1] - s)
                    };
                    GpuBitsetWaveNode {
                        node: wave.nodes[i],
                        ti_idx,
                        inf_start,
                        inf_count,
                    }
                })
                .collect();
            let items = dev.storage_init(
                &format!("snesim-wave-items-{w_idx}"),
                &items_vec,
                wgpu::BufferUsages::empty(),
            );
            let inf_nbrs = dev.storage_init(
                &format!("snesim-wave-inf-nbrs-{w_idx}"),
                &wave.informed_nbrs,
                wgpu::BufferUsages::empty(),
            );
            let inf_img_offsets = dev.storage_init(
                &format!("snesim-wave-inf-ofs-{w_idx}"),
                &wave.informed_img_offsets,
                wgpu::BufferUsages::empty(),
            );
            let kb = (items_vec.len() * std::mem::size_of::<GpuBitsetWaveNode>()
                + wave.informed_nbrs.len() * 4
                + wave.informed_img_offsets.len() * 16) as u64;
            (
                UploadedWaveKind::Bitset {
                    items,
                    inf_nbrs,
                    inf_img_offsets,
                },
                kb,
            )
        } else {
            let classes = dev.storage_init(
                &format!("snesim-wave-cls-{w_idx}"),
                &wave.classes,
                wgpu::BufferUsages::empty(),
            );
            let nbrs = dev.storage_init(
                &format!("snesim-wave-nbrs-{w_idx}"),
                &wave.nbrs,
                wgpu::BufferUsages::empty(),
            );
            let kb = ((wave.classes.len() + wave.nbrs.len()) * 4) as u64;
            (
                UploadedWaveKind::Tree {
                    level: wave.level,
                    classes,
                    nbrs,
                },
                kb,
            )
        };

        wave_bytes += (len * 4) as u64 + soft_bytes + kind_bytes;
        uploaded_waves.push(UploadedWave {
            len,
            nodes,
            soft,
            kind,
        });
    }

    let static_bytes = acc_bytes + tree_bytes + ti_bytes + wave_bytes;
    let budget = dev.budget(input.memory_budget);

    // One packed word holds 4 realizations, so the minimum grid binding is 4 * n_nodes bytes.
    let min_grid_bytes = (n_nodes as u64).saturating_mul(4);
    if min_grid_bytes > budget.binding_limit() {
        return Err(GpuError::OutOfMemory(format!(
            "minimum packed grid ({:.1} MB) exceeds GPU max binding size ({:.1} MB)",
            min_grid_bytes as f64 / 1e6,
            budget.binding_limit() as f64 / 1e6,
        )));
    }

    let per_real_grid = n_nodes as u64;
    let per_real_servo = if has_servo { (k * 4) as u64 } else { 0 };
    let per_real_total = per_real_grid + per_real_servo + 8;

    let mut batch_cap =
        budget.batch_size(static_bytes, per_real_total, per_real_grid, n_reals, 4)?;
    while batch_cap > 4 && (batch_cap.div_ceil(4) * 4 * n_nodes) as u64 > budget.binding_limit() {
        batch_cap = (batch_cap - 1) & !3;
    }
    if input.max_batch > 0 {
        batch_cap = batch_cap.min(input.max_batch).max(1);
    }
    batch_cap = batch_cap.min(MAX_WORKGROUPS_Y);

    let cap_words = batch_cap.div_ceil(4);
    let grid_buf = dev.storage_empty::<u32>(
        "snesim-grid",
        n_nodes * cap_words,
        wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
    );

    let dummy_soft_buf =
        dev.storage_init("snesim-dummy-soft", &[-1.0f32], wgpu::BufferUsages::empty());
    let servo_targets_slice = input.servo_targets.unwrap_or(&[]);
    let servo_targets_buf = dev.storage_init(
        "snesim-servo-targets",
        servo_targets_slice,
        wgpu::BufferUsages::empty(),
    );
    let servo_informed_buf = dev.storage_empty::<u32>(
        "snesim-servo-informed",
        if has_servo { batch_cap * k } else { 1 },
        wgpu::BufferUsages::COPY_DST,
    );

    let mut node_init = vec![0xFFFF_FFFFu32; n_nodes];
    let mut hard_counts = vec![0u32; k];
    for &(node, code) in input.hard_data {
        node_init[node as usize] = u32::from_le_bytes([code, code, code, code]);
        hard_counts[usize::from(code)] += 1;
    }
    let node_init_buf =
        dev.storage_init("snesim-node-init", &node_init, wgpu::BufferUsages::empty());

    let mut kept_out = vec![Vec::new(); input.keep_indices.len()];
    let mut servo_init = if has_servo {
        vec![0u32; batch_cap * k]
    } else {
        Vec::new()
    };

    let mut start = 0;
    while start < n_reals {
        let batch = (n_reals - start).min(batch_cap);
        let words_per_node = batch.div_ceil(4);
        let active_words = n_nodes * words_per_node;

        if has_servo {
            for b in 0..batch {
                servo_init[b * k..(b + 1) * k].copy_from_slice(&hard_counts);
            }
            dev.queue().write_buffer(
                &servo_informed_buf,
                0,
                bytemuck::cast_slice(&servo_init[..batch * k]),
            );
        }

        let keys: Vec<[u32; 2]> = (start..start + batch)
            .map(|r| philox_key(realization_seed(input.seed, r as u64)))
            .collect();
        let keys_buf = dev.storage_init("snesim-keys", &keys, wgpu::BufferUsages::empty());

        let mut encoder = dev
            .device()
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("snesim-batch-encoder"),
            });

        // Initialize grid on-GPU (avoids multi-GB CPU allocation & PCIe upload per batch).
        let init_params = SnesimInitParams {
            n_nodes: n_nodes as u32,
            words_per_node: words_per_node as u32,
            _p0: 0,
            _p1: 0,
        };
        let init_params_buf = dev.uniform("snesim-init-params", &init_params);
        let init_bg = dev.device().create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("snesim-init-bg"),
            layout: &init_pipe.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: init_params_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: node_init_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: grid_buf.as_entire_binding(),
                },
            ],
        });
        {
            let (wx, wy) = fold_workgroups(active_words.div_ceil(64));
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("snesim-init-pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&init_pipe);
            pass.set_bind_group(0, &init_bg, &[]);
            pass.dispatch_workgroups(wx, wy, 1);
        }

        for wave in &uploaded_waves {
            let soft_buf = wave.soft.as_ref().unwrap_or(&dummy_soft_buf);
            let has_soft = u32::from(wave.soft.is_some());
            let (dy, dz) = wave_dispatch_yz(wave.len);

            match &wave.kind {
                UploadedWaveKind::Tree {
                    level,
                    classes,
                    nbrs,
                } => {
                    let pipe = tree_pipe
                        .as_ref()
                        .expect("tree pipeline compiled when tree waves exist");
                    let tree = uploaded_trees[*level]
                        .as_ref()
                        .expect("validated level tree exists");
                    let params = TreeWaveParams {
                        wave_len: wave.len as u32,
                        batch: batch as u32,
                        words_per_node: words_per_node as u32,
                        n_categories: k as u32,
                        template_len: tree.template_len as u32,
                        min_replicates: input.min_replicates,
                        has_soft,
                        has_servo: u32::from(has_servo),
                        servo_gain: input.servo_gain,
                        _p0: 0,
                        _p1: 0,
                        _p2: 0,
                    };
                    let params_buf = dev.uniform("snesim-tree-params", &params);
                    let bg = dev.device().create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("snesim-tree-bg"),
                        layout: &pipe.get_bind_group_layout(0),
                        entries: &[
                            wgpu::BindGroupEntry {
                                binding: 0,
                                resource: params_buf.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 1,
                                resource: wave.nodes.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 2,
                                resource: classes.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 3,
                                resource: nbrs.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 4,
                                resource: tree.meta.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 5,
                                resource: tree.counts.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 6,
                                resource: tree.children.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 7,
                                resource: tree.scales.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 8,
                                resource: tree.priors.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 9,
                                resource: servo_targets_buf.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 10,
                                resource: servo_informed_buf.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 11,
                                resource: soft_buf.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 12,
                                resource: keys_buf.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 13,
                                resource: grid_buf.as_entire_binding(),
                            },
                        ],
                    });
                    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("snesim-tree-pass"),
                        timestamp_writes: None,
                    });
                    pass.set_pipeline(pipe);
                    pass.set_bind_group(0, &bg, &[]);
                    pass.dispatch_workgroups(words_per_node.div_ceil(64) as u32, dy, dz);
                }
                UploadedWaveKind::Bitset {
                    items,
                    inf_nbrs,
                    inf_img_offsets,
                } => {
                    let pipe = bitset_pipe
                        .as_ref()
                        .expect("bitset pipeline compiled when bitset waves exist");
                    let ti = uploaded_ti
                        .as_ref()
                        .expect("TI buffers uploaded when bitset waves exist");
                    let params = BitsetWaveParams {
                        wave_len: wave.len as u32,
                        batch: batch as u32,
                        words_per_node: words_per_node as u32,
                        n_categories: k as u32,
                        min_replicates: input.min_replicates,
                        has_soft,
                        has_servo: u32::from(has_servo),
                        servo_gain: input.servo_gain,
                    };
                    let params_buf = dev.uniform("snesim-bitset-params", &params);
                    let bg = dev.device().create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("snesim-bitset-bg"),
                        layout: &pipe.get_bind_group_layout(0),
                        entries: &[
                            wgpu::BindGroupEntry {
                                binding: 0,
                                resource: params_buf.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 1,
                                resource: items.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 2,
                                resource: inf_nbrs.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 3,
                                resource: inf_img_offsets.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 4,
                                resource: ti.meta.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 5,
                                resource: ti.bits.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 6,
                                resource: ti.cat_counts.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 7,
                                resource: ti.priors.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 8,
                                resource: servo_targets_buf.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 9,
                                resource: servo_informed_buf.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 10,
                                resource: soft_buf.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 11,
                                resource: keys_buf.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 12,
                                resource: grid_buf.as_entire_binding(),
                            },
                        ],
                    });
                    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("snesim-bitset-pass"),
                        timestamp_writes: None,
                    });
                    pass.set_pipeline(pipe);
                    pass.set_bind_group(0, &bg, &[]);
                    pass.dispatch_workgroups(words_per_node as u32, dy, dz);
                }
            }

            if let Some(servo_pipe) = &servo_pipe {
                let s_params = ServoReduceParams {
                    wave_len: wave.len as u32,
                    batch: batch as u32,
                    words_per_node: words_per_node as u32,
                    n_categories: k as u32,
                };
                let s_params_buf = dev.uniform("snesim-servo-params", &s_params);
                let s_bg = dev.device().create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("snesim-servo-bg"),
                    layout: &servo_pipe.get_bind_group_layout(0),
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: s_params_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: wave.nodes.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: grid_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: servo_informed_buf.as_entire_binding(),
                        },
                    ],
                });
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("snesim-servo-pass"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(servo_pipe);
                pass.set_bind_group(0, &s_bg, &[]);
                pass.dispatch_workgroups(batch as u32, 1, 1);
            }
        }

        acc.encode_batch(&mut encoder, &grid_buf, batch, words_per_node);
        props_acc.encode_batch(&mut encoder, &grid_buf, batch, words_per_node);

        let batch_keeps: Vec<(usize, usize)> = input
            .keep_indices
            .iter()
            .copied()
            .enumerate()
            .filter(|&(_, r)| r >= start && r < start + batch)
            .collect();

        dev.queue().submit(Some(encoder.finish()));

        if !batch_keeps.is_empty() {
            let host: Vec<u32> = dev.read_buffer(&grid_buf, active_words)?;
            for (out_pos, r) in batch_keeps {
                let local_b = r - start;
                let w = local_b >> 2;
                let shift = (local_b & 3) * 8;
                let mut real = Vec::with_capacity(n_nodes);
                for node in 0..n_nodes {
                    real.push(((host[node * words_per_node + w] >> shift) & 0xFF) as u8);
                }
                kept_out[out_pos] = real;
            }
        }

        start += batch;
    }

    let counts = acc.finish()?;
    let proportions = props_acc.finish()?;
    Ok(GpuSnesimOutput {
        counts,
        proportions,
        kept: kept_out,
    })
}
