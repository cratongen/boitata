//! GPU image-quilting patch cost maps: direct scan and 3D radix-2 Stockham FFT
//! cross-correlation kernels.

use std::sync::{Arc, Mutex, PoisonError};

use bytemuck::{Pod, Zeroable};

use crate::accumulators::fold_workgroups;
use crate::device::GpuDevice;
use crate::error::{GpuError, Result};

const QUILTING_COST_WGSL: &str = include_str!("shaders/quilting_cost.wgsl");
const FFT_1D_RADIX2_WGSL: &str = include_str!("shaders/fft_1d_radix2.wgsl");
const FFT_MUL_ACC_WGSL: &str = include_str!("shaders/fft_mul_acc.wgsl");

const MAX_CAT_FFT_CODES: usize = 256;
const MIN_FFT_COMPARED: usize = 64;

const SPEC_VALUES: usize = 0;
const SPEC_SQUARES: usize = 1;
const SPEC_INFORMED: usize = 2;

/// One term of a patch's cost map evaluated on GPU.
#[derive(Debug, Clone, Copy)]
pub struct GpuQuiltingTerm<'a> {
    pub image_idx: usize,
    pub categorical: bool,
    pub inv_range: f32,
    pub cmp_offsets: &'a [u32],
    pub cmp_values: &'a [f32],
    pub cmp_weights: &'a [f32],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct QuiltingCostParams {
    nx: u32,
    ny: u32,
    mx: u32,
    my: u32,
    n_positions: u32,
    n_compared: u32,
    categorical: u32,
    first_term: u32,
    inv_range: f32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct FftStageParams {
    total_half: u32,
    stride: u32,
    half_n: u32,
    m: u32,
    dir: f32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct FftMulAccParams {
    n_cells: u32,
    first_term: u32,
    pad_x: u32,
    pad_y: u32,
    mx: u32,
    my: u32,
    n_positions: u32,
    _p0: u32,
    coeff: f32,
    inv_n_cells: f32,
    base_cost: f32,
    _p1: u32,
}

struct UploadedImage {
    values: wgpu::Buffer,
    valid: wgpu::Buffer,
    categorical: bool,
}

enum FftImageMeta {
    Categorical {
        spec_offset: usize,
        n_codes: usize,
    },
    Continuous {
        spec_offset: usize,
        center: f64,
        scale: f64,
    },
}

struct FftState {
    pad_dims: [usize; 3],
    pad_cells: usize,
    spectra: Vec<wgpu::Buffer>,
    image_meta: Vec<FftImageMeta>,
    fft_pipeline: wgpu::ComputePipeline,
    mul_acc_pipeline: wgpu::ComputePipeline,
    extract_pipeline: wgpu::ComputePipeline,
}

struct FftScratch {
    ping: wgpu::Buffer,
    pong: wgpu::Buffer,
    acc: wgpu::Buffer,
}

struct QuiltingScratch {
    costs: wgpu::Buffer,
    fft: Option<FftScratch>,
}

/// GPU-resident training-image buffers and optional precomputed 3D FFT spectra
/// for computing image-quilting patch cost maps.
pub struct GpuQuiltingContext {
    dev: Arc<GpuDevice>,
    ti_dims: [usize; 3],
    patch: [usize; 3],
    positions: [usize; 3],
    n_positions: usize,
    cost_pipeline: wgpu::ComputePipeline,
    images: Vec<UploadedImage>,
    fft: Option<FftState>,
    scratch: Mutex<QuiltingScratch>,
}

impl std::fmt::Debug for GpuQuiltingContext {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GpuQuiltingContext")
            .field("ti_dims", &self.ti_dims)
            .field("patch", &self.patch)
            .field("positions", &self.positions)
            .field("n_images", &self.images.len())
            .field("pad_dims", &self.pad_dims())
            .finish()
    }
}

fn checked_product(dims: [usize; 3]) -> Result<usize> {
    dims[0]
        .checked_mul(dims[1])
        .and_then(|v| v.checked_mul(dims[2]))
        .ok_or_else(|| GpuError::InvalidInput(format!("grid dimensions {dims:?} overflow usize")))
}

fn pack_valid_bitset(values: &[f32]) -> (Vec<f32>, Vec<u32>) {
    let mut clean = Vec::with_capacity(values.len());
    let mut valid = vec![0u32; values.len().div_ceil(32).max(1)];
    for (i, &v) in values.iter().enumerate() {
        if v.is_nan() {
            clean.push(0.0);
        } else {
            clean.push(v);
            valid[i >> 5] |= 1u32 << (i & 31);
        }
    }
    (clean, valid)
}

fn pad_real_to_complex(
    dims: [usize; 3],
    pad_dims: [usize; 3],
    mut value: impl FnMut(usize) -> f32,
) -> Vec<[f32; 2]> {
    let pad_cells = pad_dims[0] * pad_dims[1] * pad_dims[2];
    let mut out = vec![[0.0f32; 2]; pad_cells];
    let mut src = 0usize;
    for z in 0..dims[2] {
        for y in 0..dims[1] {
            let row = (z * pad_dims[1] + y) * pad_dims[0];
            for x in 0..dims[0] {
                out[row + x][0] = value(src);
                src += 1;
            }
        }
    }
    out
}

fn encode_fft_3d(
    dev: &GpuDevice,
    pipeline: &wgpu::ComputePipeline,
    pad_dims: [usize; 3],
    dir: f32,
    scratch: &FftScratch,
    encoder: &mut wgpu::CommandEncoder,
) -> bool {
    let total_cells = pad_dims[0] * pad_dims[1] * pad_dims[2];
    let total_half = total_cells / 2;
    let mut in_ping = true;
    let mut stride = 1usize;

    for &n in &pad_dims {
        if n > 1 {
            let half_n = n / 2;
            let stages = n.trailing_zeros();
            let (wx, wy) = fold_workgroups(total_half.div_ceil(64));
            for s in 0..stages {
                let params = FftStageParams {
                    total_half: total_half as u32,
                    stride: stride as u32,
                    half_n: half_n as u32,
                    m: 1u32 << s,
                    dir,
                    _p0: 0,
                    _p1: 0,
                    _p2: 0,
                };
                let params_buf = dev.uniform("fft-stage-params", &params);
                let (src, dst) = if in_ping {
                    (&scratch.ping, &scratch.pong)
                } else {
                    (&scratch.pong, &scratch.ping)
                };
                let bg = dev.device().create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("fft-stage-bg"),
                    layout: &pipeline.get_bind_group_layout(0),
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: params_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: src.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: dst.as_entire_binding(),
                        },
                    ],
                });
                {
                    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("fft-stage-pass"),
                        timestamp_writes: None,
                    });
                    pass.set_pipeline(pipeline);
                    pass.set_bind_group(0, &bg, &[]);
                    pass.dispatch_workgroups(wx, wy, 1);
                }
                in_ping = !in_ping;
            }
        }
        stride *= n;
    }

    in_ping
}

fn try_build_fft(
    dev: &GpuDevice,
    ti_dims: [usize; 3],
    patch: [usize; 3],
    images: &[(&[f32], bool)],
) -> Option<(FftState, FftScratch)> {
    if images.is_empty() {
        return None;
    }
    let mut pad_dims = [0usize; 3];
    for a in 0..3 {
        let sum = ti_dims[a].checked_add(patch[a] - 1)?;
        pad_dims[a] = sum.checked_next_power_of_two()?;
    }
    let pad_cells = pad_dims[0]
        .checked_mul(pad_dims[1])?
        .checked_mul(pad_dims[2])?;
    if pad_cells == 0 || u32::try_from(pad_cells).is_err() {
        return None;
    }

    let mut image_meta = Vec::with_capacity(images.len());
    let mut total_spectra = 0usize;
    for &(values, categorical) in images {
        if categorical {
            let mut max_code: Option<usize> = None;
            for &v in values {
                if v.is_nan() {
                    continue;
                }
                if v < 0.0 || v.fract() != 0.0 || v >= MAX_CAT_FFT_CODES as f32 {
                    return None;
                }
                let code = v as usize;
                max_code = Some(max_code.map_or(code, |m| m.max(code)));
            }
            let n_codes = max_code.map_or(0, |m| m + 1);
            image_meta.push(FftImageMeta::Categorical {
                spec_offset: total_spectra,
                n_codes,
            });
            total_spectra += n_codes;
        } else {
            let [lo, hi] = values
                .iter()
                .filter(|v| !v.is_nan())
                .fold([f64::INFINITY, f64::NEG_INFINITY], |[lo, hi], &v| {
                    [lo.min(f64::from(v)), hi.max(f64::from(v))]
                });
            let (center, scale) = if lo <= hi {
                let c = 0.5 * (lo + hi);
                let spread = 0.5 * (hi - lo);
                (c, if spread > 0.0 { spread } else { 1.0 })
            } else {
                (0.0, 1.0)
            };
            image_meta.push(FftImageMeta::Continuous {
                spec_offset: total_spectra,
                center,
                scale,
            });
            total_spectra += 3;
        }
    }

    if total_spectra == 0 {
        return None;
    }

    let budget = dev.budget(0);
    let spec_bytes = (pad_cells as u64).checked_mul(8)?;
    let total_bytes = (total_spectra as u64 + 3).checked_mul(spec_bytes)?;
    if spec_bytes > budget.binding_limit() || total_bytes > budget.total_bytes / 2 {
        return None;
    }

    let fft_pipeline =
        dev.cached_pipeline("fft-1d-radix2", || FFT_1D_RADIX2_WGSL.to_owned(), "main");
    let mul_acc_pipeline =
        dev.cached_pipeline("fft-mul-acc", || FFT_MUL_ACC_WGSL.to_owned(), "mul_acc");
    let extract_pipeline = dev.cached_pipeline(
        "fft-extract-costs",
        || FFT_MUL_ACC_WGSL.to_owned(),
        "extract_costs",
    );

    let rw = wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST;
    let scratch = FftScratch {
        ping: dev.storage_empty::<[f32; 2]>("fft-ping", pad_cells, rw),
        pong: dev.storage_empty::<[f32; 2]>("fft-pong", pad_cells, rw),
        acc: dev.storage_empty::<[f32; 2]>("fft-acc", pad_cells, rw),
    };

    let mut spectra = Vec::with_capacity(total_spectra);
    let mut transform_and_store = |host_data: &[[f32; 2]]| {
        dev.queue()
            .write_buffer(&scratch.ping, 0, bytemuck::cast_slice(host_data));
        let spec_buf =
            dev.storage_empty::<[f32; 2]>("fft-ti-spec", pad_cells, wgpu::BufferUsages::COPY_DST);
        let mut encoder = dev
            .device()
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("fft-precompute-spec"),
            });
        let in_ping = encode_fft_3d(dev, &fft_pipeline, pad_dims, -1.0, &scratch, &mut encoder);
        let res_buf = if in_ping {
            &scratch.ping
        } else {
            &scratch.pong
        };
        encoder.copy_buffer_to_buffer(res_buf, 0, &spec_buf, 0, spec_bytes);
        dev.queue().submit(Some(encoder.finish()));
        spectra.push(spec_buf);
    };

    for (&(values, _), meta) in images.iter().zip(&image_meta) {
        match *meta {
            FftImageMeta::Categorical { n_codes, .. } => {
                for code in 0..n_codes {
                    let target = code as f32;
                    let padded = pad_real_to_complex(ti_dims, pad_dims, |i| {
                        let v = values[i];
                        if !v.is_nan() && v == target { 1.0 } else { 0.0 }
                    });
                    transform_and_store(&padded);
                }
            }
            FftImageMeta::Continuous { center, scale, .. } => {
                let inv_scale = 1.0 / scale;
                let vals = pad_real_to_complex(ti_dims, pad_dims, |i| {
                    let v = values[i];
                    if v.is_nan() {
                        0.0
                    } else {
                        ((f64::from(v) - center) * inv_scale) as f32
                    }
                });
                transform_and_store(&vals);

                let sqs = pad_real_to_complex(ti_dims, pad_dims, |i| {
                    let v = values[i];
                    if v.is_nan() {
                        0.0
                    } else {
                        let norm = (f64::from(v) - center) * inv_scale;
                        (norm * norm) as f32
                    }
                });
                transform_and_store(&sqs);

                let informed = pad_real_to_complex(ti_dims, pad_dims, |i| {
                    if values[i].is_nan() { 0.0 } else { 1.0 }
                });
                transform_and_store(&informed);
            }
        }
    }

    Some((
        FftState {
            pad_dims,
            pad_cells,
            spectra,
            image_meta,
            fft_pipeline,
            mul_acc_pipeline,
            extract_pipeline,
        },
        scratch,
    ))
}

impl GpuQuiltingContext {
    /// Uploads training images and optionally precomputes GPU 3D FFT spectra on
    /// power-of-two padded dimensions `next_pow2(ti_dims + patch - 1)`.
    pub fn new(
        dev: Arc<GpuDevice>,
        ti_dims: [usize; 3],
        patch: [usize; 3],
        images: &[(&[f32], bool)],
        use_fft: bool,
    ) -> Result<Self> {
        for a in 0..3 {
            if ti_dims[a] == 0 || patch[a] == 0 {
                return Err(GpuError::InvalidInput(format!(
                    "ti_dims ({ti_dims:?}) and patch ({patch:?}) must be positive along all axes"
                )));
            }
            if patch[a] > ti_dims[a] {
                return Err(GpuError::InvalidInput(format!(
                    "patch ({patch:?}) exceeds ti_dims ({ti_dims:?})"
                )));
            }
        }

        let ti_cells = checked_product(ti_dims)?;
        if u32::try_from(ti_cells).is_err() {
            return Err(GpuError::InvalidInput(
                "training image cell count exceeds u32::MAX".into(),
            ));
        }

        let positions = [0, 1, 2].map(|a| ti_dims[a] - patch[a] + 1);
        let n_positions = checked_product(positions)?;
        if u32::try_from(n_positions).is_err() {
            return Err(GpuError::InvalidInput(
                "patch position count exceeds u32::MAX".into(),
            ));
        }

        let budget = dev.budget(0);
        let ti_bytes = (ti_cells as u64)
            .checked_mul(4)
            .ok_or_else(|| GpuError::InvalidInput("training image byte size overflow".into()))?;
        let pos_bytes = (n_positions as u64)
            .checked_mul(4)
            .ok_or_else(|| GpuError::InvalidInput("position buffer byte size overflow".into()))?;
        if ti_bytes > budget.binding_limit() || pos_bytes > budget.binding_limit() {
            return Err(GpuError::OutOfMemory(format!(
                "quilting buffer requires {} bytes, exceeding GPU binding limit {}",
                ti_bytes.max(pos_bytes),
                budget.binding_limit()
            )));
        }

        let mut uploaded = Vec::with_capacity(images.len());
        for (idx, &(values, categorical)) in images.iter().enumerate() {
            if values.len() != ti_cells {
                return Err(GpuError::InvalidInput(format!(
                    "image {idx} has {} cells, expected {ti_cells} for ti_dims {ti_dims:?}",
                    values.len()
                )));
            }
            let (clean, valid) = pack_valid_bitset(values);
            let values_buf =
                dev.storage_init("quilting-ti-values", &clean, wgpu::BufferUsages::empty());
            let valid_buf =
                dev.storage_init("quilting-ti-valid", &valid, wgpu::BufferUsages::empty());
            uploaded.push(UploadedImage {
                values: values_buf,
                valid: valid_buf,
                categorical,
            });
        }

        let cost_pipeline =
            dev.cached_pipeline("quilting-cost", || QUILTING_COST_WGSL.to_owned(), "main");
        let costs_buf =
            dev.storage_empty::<f32>("quilting-costs", n_positions, wgpu::BufferUsages::COPY_SRC);

        let (fft, fft_scratch) = if use_fft {
            match try_build_fft(&dev, ti_dims, patch, images) {
                Some((state, scratch)) => (Some(state), Some(scratch)),
                None => (None, None),
            }
        } else {
            (None, None)
        };

        Ok(Self {
            dev,
            ti_dims,
            patch,
            positions,
            n_positions,
            cost_pipeline,
            images: uploaded,
            fft,
            scratch: Mutex::new(QuiltingScratch {
                costs: costs_buf,
                fft: fft_scratch,
            }),
        })
    }

    /// Valid patch positions `[mx, my, mz]` along each axis.
    pub fn positions_dims(&self) -> [usize; 3] {
        self.positions
    }

    /// Whether GPU 3D FFT spectra are prepared and available for large overlaps.
    pub fn has_fft(&self) -> bool {
        self.fft.is_some()
    }

    /// Power-of-two padded 3D FFT dimensions, if FFT spectra were prepared.
    pub fn pad_dims(&self) -> Option<[usize; 3]> {
        self.fft.as_ref().map(|f| f.pad_dims)
    }

    /// Conservative upper bound on the `f32` 3D-FFT rounding error for `terms`,
    /// scaling with squared outlier template magnitudes as in CPU `CostFft`.
    pub fn fft_error_bound(&self, terms: &[GpuQuiltingTerm<'_>]) -> f64 {
        let Some(fft) = &self.fft else {
            return 0.0;
        };
        let mut scale_sum = 0.0f64;
        for term in terms {
            let meta = &fft.image_meta[term.image_idx];
            match *meta {
                FftImageMeta::Categorical { .. } => {
                    for (&val, &w) in term.cmp_values.iter().zip(term.cmp_weights) {
                        if !val.is_nan() && !w.is_nan() && w > 0.0 {
                            scale_sum += f64::from(w);
                        }
                    }
                }
                FftImageMeta::Continuous { center, scale, .. } => {
                    let sr = scale * f64::from(term.inv_range);
                    let sr2 = sr * sr;
                    for (&val, &w) in term.cmp_values.iter().zip(term.cmp_weights) {
                        if !val.is_nan() && !w.is_nan() && w > 0.0 {
                            let t_norm = (f64::from(val) - center) / scale;
                            let mag = (1.0 + t_norm.abs()).powi(2) * sr2;
                            scale_sum += f64::from(w) * mag.max(1.0);
                        }
                    }
                }
            }
        }
        let log_n = (fft.pad_cells.max(2) as f64).log2();
        2e-4 * scale_sum.max(1.0) * log_n
    }

    /// Computes the patch cost map over all `mx * my * mz` valid positions,
    /// selecting the direct kernel or GPU 3D FFT correlation automatically.
    pub fn cost_map(&self, terms: &[GpuQuiltingTerm<'_>]) -> Result<Vec<f32>> {
        self.cost_map_with_mode(terms).map(|(costs, _)| costs)
    }

    /// Computes the patch cost map and returns `(costs, used_fft)`.
    pub fn cost_map_with_mode(&self, terms: &[GpuQuiltingTerm<'_>]) -> Result<(Vec<f32>, bool)> {
        self.validate_terms(terms)?;
        let total_compared: usize = terms.iter().map(|t| t.cmp_offsets.len()).sum();
        if total_compared == 0 {
            return Ok((vec![0.0; self.n_positions], false));
        }

        if let Some(fft) = &self.fft
            && self.terms_match_fft_kinds(terms)
            && self.should_use_fft(fft, terms, total_compared)
        {
            return self.cost_map_fft(terms).map(|c| (c, true));
        }
        self.cost_map_direct(terms).map(|c| (c, false))
    }

    /// Computes the patch cost map using the direct `quilting_cost` GPU kernel.
    pub fn cost_map_direct(&self, terms: &[GpuQuiltingTerm<'_>]) -> Result<Vec<f32>> {
        self.validate_terms(terms)?;
        if terms.iter().all(|t| t.cmp_offsets.is_empty()) {
            return Ok(vec![0.0; self.n_positions]);
        }

        let scratch = self.scratch.lock().unwrap_or_else(PoisonError::into_inner);
        let mut encoder =
            self.dev
                .device()
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("quilting-cost-direct"),
                });
        let (wx, wy) = fold_workgroups(self.n_positions.div_ceil(64));

        let mut first_term = true;
        for term in terms {
            if term.cmp_offsets.is_empty() {
                continue;
            }
            let img = &self.images[term.image_idx];
            let params = QuiltingCostParams {
                nx: self.ti_dims[0] as u32,
                ny: self.ti_dims[1] as u32,
                mx: self.positions[0] as u32,
                my: self.positions[1] as u32,
                n_positions: self.n_positions as u32,
                n_compared: term.cmp_offsets.len() as u32,
                categorical: u32::from(term.categorical),
                first_term: u32::from(first_term),
                inv_range: term.inv_range,
                _p0: 0,
                _p1: 0,
                _p2: 0,
            };
            let params_buf = self.dev.uniform("quilting-cost-params", &params);
            let offsets_buf = self.dev.storage_init(
                "quilting-cmp-offsets",
                term.cmp_offsets,
                wgpu::BufferUsages::empty(),
            );
            let values_buf = self.dev.storage_init(
                "quilting-cmp-values",
                term.cmp_values,
                wgpu::BufferUsages::empty(),
            );
            let weights_buf = self.dev.storage_init(
                "quilting-cmp-weights",
                term.cmp_weights,
                wgpu::BufferUsages::empty(),
            );

            let bg = self
                .dev
                .device()
                .create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("quilting-cost-bg"),
                    layout: &self.cost_pipeline.get_bind_group_layout(0),
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: params_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: img.values.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: img.valid.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: offsets_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 4,
                            resource: values_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 5,
                            resource: weights_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 6,
                            resource: scratch.costs.as_entire_binding(),
                        },
                    ],
                });

            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("quilting-cost-pass"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.cost_pipeline);
                pass.set_bind_group(0, &bg, &[]);
                pass.dispatch_workgroups(wx, wy, 1);
            }
            first_term = false;
        }

        self.dev.queue().submit(Some(encoder.finish()));
        self.dev.read_buffer(&scratch.costs, self.n_positions)
    }

    /// Computes the patch cost map using the GPU 3D radix-2 Stockham FFT path.
    pub fn cost_map_fft(&self, terms: &[GpuQuiltingTerm<'_>]) -> Result<Vec<f32>> {
        self.validate_terms(terms)?;
        let fft = self.fft.as_ref().ok_or_else(|| {
            GpuError::InvalidInput("GPU FFT spectra were not prepared for this context".into())
        })?;
        if !self.terms_match_fft_kinds(terms) {
            return Err(GpuError::InvalidInput(
                "term categorical flag does not match registered training image kind".into(),
            ));
        }

        let [nx, ny, _] = self.ti_dims;
        let [px, py, pz] = self.patch;
        let patch_cells = px * py * pz;
        let mut kernels: Vec<Option<Vec<f64>>> = vec![None; fft.spectra.len()];
        let mut total = 0.0f64;

        for term in terms {
            let meta = &fft.image_meta[term.image_idx];
            for i in 0..term.cmp_offsets.len() {
                let val = term.cmp_values[i];
                let w = f64::from(term.cmp_weights[i]);
                if val.is_nan() || w.is_nan() || w <= 0.0 {
                    continue;
                }
                let off = term.cmp_offsets[i] as usize;
                let u = off % nx;
                let rem = off / nx;
                let v = rem % ny;
                let z = rem / ny;
                if u >= px || v >= py || z >= pz {
                    return Err(GpuError::InvalidInput(format!(
                        "compared offset {off} maps to ({u}, {v}, {z}) outside patch {:?}",
                        self.patch
                    )));
                }
                let cell = u + px * (v + py * z);
                total += w;

                match *meta {
                    FftImageMeta::Categorical {
                        spec_offset,
                        n_codes,
                    } => {
                        if val >= 0.0 && val.fract() == 0.0 {
                            let code = val as usize;
                            if code < n_codes {
                                kernels[spec_offset + code]
                                    .get_or_insert_with(|| vec![0.0; patch_cells])[cell] -= w;
                            }
                        }
                    }
                    FftImageMeta::Continuous {
                        spec_offset,
                        center,
                        scale,
                    } => {
                        let t_norm = (f64::from(val) - center) / scale;
                        let sr = scale * f64::from(term.inv_range);
                        let sr2 = sr * sr;
                        kernels[spec_offset + SPEC_SQUARES]
                            .get_or_insert_with(|| vec![0.0; patch_cells])[cell] += sr2 * w;
                        kernels[spec_offset + SPEC_VALUES]
                            .get_or_insert_with(|| vec![0.0; patch_cells])[cell] +=
                            -2.0 * sr2 * w * t_norm;
                        kernels[spec_offset + SPEC_INFORMED]
                            .get_or_insert_with(|| vec![0.0; patch_cells])[cell] +=
                            sr2 * w * t_norm * t_norm - w;
                    }
                }
            }
        }

        let used: Vec<(usize, Vec<f64>)> = kernels
            .into_iter()
            .enumerate()
            .filter_map(|(slot, k)| k.map(|k| (slot, k)))
            .collect();
        if used.is_empty() {
            return Ok(vec![total as f32; self.n_positions]);
        }

        let scratch = self.scratch.lock().unwrap_or_else(PoisonError::into_inner);
        let fft_scratch = scratch
            .fft
            .as_ref()
            .ok_or_else(|| GpuError::InvalidInput("GPU FFT scratch buffers are missing".into()))?;

        // Pack all active padded kernels once and encode every forward FFT,
        // multiply-accumulate, inverse FFT, and extraction in a single submit.
        let mut packed_kernels: Vec<[f32; 2]> = Vec::new();
        let mut active_kernels: Vec<(usize, f32)> = Vec::new();
        for (slot, kernel) in &used {
            let k_scale = kernel.iter().fold(0.0f64, |m, &v| m.max(v.abs()));
            if k_scale == 0.0 {
                continue;
            }
            let inv_k = 1.0 / k_scale;
            let base = packed_kernels.len();
            packed_kernels.resize(base + fft.pad_cells, [0.0; 2]);
            let mut src = 0usize;
            for z in 0..pz {
                for y in 0..py {
                    let row = base + (z * fft.pad_dims[1] + y) * fft.pad_dims[0];
                    for x in 0..px {
                        packed_kernels[row + x][0] = (kernel[src] * inv_k) as f32;
                        src += 1;
                    }
                }
            }
            active_kernels.push((*slot, k_scale as f32));
        }

        if active_kernels.is_empty() {
            return Ok(vec![total as f32; self.n_positions]);
        }

        let spec_bytes = (fft.pad_cells as u64) * 8;
        let kernels_buf = self.dev.storage_init(
            "quilting-fft-kernels",
            &packed_kernels,
            wgpu::BufferUsages::COPY_SRC,
        );

        let (mul_wx, mul_wy) = fold_workgroups(fft.pad_cells.div_ceil(64));
        let mut encoder =
            self.dev
                .device()
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("quilting-fft-all"),
                });

        for (k_idx, &(slot, coeff)) in active_kernels.iter().enumerate() {
            encoder.copy_buffer_to_buffer(
                &kernels_buf,
                k_idx as u64 * spec_bytes,
                &fft_scratch.ping,
                0,
                spec_bytes,
            );
            let kern_in_ping = encode_fft_3d(
                &self.dev,
                &fft.fft_pipeline,
                fft.pad_dims,
                -1.0,
                fft_scratch,
                &mut encoder,
            );
            let kern_buf = if kern_in_ping {
                &fft_scratch.ping
            } else {
                &fft_scratch.pong
            };

            let mul_params = FftMulAccParams {
                n_cells: fft.pad_cells as u32,
                first_term: u32::from(k_idx == 0),
                pad_x: fft.pad_dims[0] as u32,
                pad_y: fft.pad_dims[1] as u32,
                mx: self.positions[0] as u32,
                my: self.positions[1] as u32,
                n_positions: self.n_positions as u32,
                _p0: 0,
                coeff,
                inv_n_cells: 1.0 / fft.pad_cells as f32,
                base_cost: total as f32,
                _p1: 0,
            };
            let mul_params_buf = self.dev.uniform("fft-mul-acc-params", &mul_params);
            let mul_bg = self
                .dev
                .device()
                .create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("fft-mul-acc-bg"),
                    layout: &fft.mul_acc_pipeline.get_bind_group_layout(0),
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: mul_params_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: fft.spectra[slot].as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: kern_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: fft_scratch.acc.as_entire_binding(),
                        },
                    ],
                });
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("fft-mul-acc-pass"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&fft.mul_acc_pipeline);
                pass.set_bind_group(0, &mul_bg, &[]);
                pass.dispatch_workgroups(mul_wx, mul_wy, 1);
            }
        }

        encoder.copy_buffer_to_buffer(&fft_scratch.acc, 0, &fft_scratch.ping, 0, spec_bytes);
        let inv_in_ping = encode_fft_3d(
            &self.dev,
            &fft.fft_pipeline,
            fft.pad_dims,
            1.0,
            fft_scratch,
            &mut encoder,
        );
        let ifft_buf = if inv_in_ping {
            &fft_scratch.ping
        } else {
            &fft_scratch.pong
        };

        let ext_params = FftMulAccParams {
            n_cells: fft.pad_cells as u32,
            first_term: 0,
            pad_x: fft.pad_dims[0] as u32,
            pad_y: fft.pad_dims[1] as u32,
            mx: self.positions[0] as u32,
            my: self.positions[1] as u32,
            n_positions: self.n_positions as u32,
            _p0: 0,
            coeff: 1.0,
            inv_n_cells: 1.0 / fft.pad_cells as f32,
            base_cost: total as f32,
            _p1: 0,
        };
        let ext_params_buf = self.dev.uniform("fft-extract-params", &ext_params);
        let ext_bg = self
            .dev
            .device()
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("fft-extract-bg"),
                layout: &fft.extract_pipeline.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: ext_params_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: ifft_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: scratch.costs.as_entire_binding(),
                    },
                ],
            });
        let (ext_wx, ext_wy) = fold_workgroups(self.n_positions.div_ceil(64));
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("fft-extract-pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&fft.extract_pipeline);
            pass.set_bind_group(0, &ext_bg, &[]);
            pass.dispatch_workgroups(ext_wx, ext_wy, 1);
        }
        self.dev.queue().submit(Some(encoder.finish()));

        self.dev.read_buffer(&scratch.costs, self.n_positions)
    }

    fn validate_terms(&self, terms: &[GpuQuiltingTerm<'_>]) -> Result<()> {
        let [nx, ny, _] = self.ti_dims;
        let [px, py, pz] = self.patch;
        for (idx, term) in terms.iter().enumerate() {
            if term.image_idx >= self.images.len() {
                return Err(GpuError::InvalidInput(format!(
                    "term {idx} references image_idx {} out of {}",
                    term.image_idx,
                    self.images.len()
                )));
            }
            let n = term.cmp_offsets.len();
            if term.cmp_values.len() != n || term.cmp_weights.len() != n {
                return Err(GpuError::InvalidInput(format!(
                    "term {idx} compared slice lengths differ: offsets={n}, values={}, weights={}",
                    term.cmp_values.len(),
                    term.cmp_weights.len()
                )));
            }
            for &off_u32 in term.cmp_offsets {
                let off = off_u32 as usize;
                let u = off % nx;
                let rem = off / nx;
                let v = rem % ny;
                let z = rem / ny;
                if u >= px || v >= py || z >= pz {
                    return Err(GpuError::InvalidInput(format!(
                        "term {idx} compared offset {off} maps to ({u}, {v}, {z}) outside patch {:?}",
                        self.patch
                    )));
                }
            }
        }
        Ok(())
    }

    fn terms_match_fft_kinds(&self, terms: &[GpuQuiltingTerm<'_>]) -> bool {
        terms
            .iter()
            .all(|t| t.categorical == self.images[t.image_idx].categorical)
    }

    fn should_use_fft(
        &self,
        fft: &FftState,
        terms: &[GpuQuiltingTerm<'_>],
        total_compared: usize,
    ) -> bool {
        if total_compared < MIN_FFT_COMPARED {
            return false;
        }
        let mut active = vec![false; fft.spectra.len()];
        for term in terms {
            match fft.image_meta[term.image_idx] {
                FftImageMeta::Categorical {
                    spec_offset,
                    n_codes,
                } => {
                    for (&v, &w) in term.cmp_values.iter().zip(term.cmp_weights) {
                        if !v.is_nan() && w > 0.0 && v >= 0.0 && v.fract() == 0.0 {
                            let code = v as usize;
                            if code < n_codes {
                                active[spec_offset + code] = true;
                            }
                        }
                    }
                }
                FftImageMeta::Continuous { spec_offset, .. } => {
                    if term
                        .cmp_values
                        .iter()
                        .zip(term.cmp_weights)
                        .any(|(&v, &w)| !v.is_nan() && w > 0.0)
                    {
                        active[spec_offset] = true;
                        active[spec_offset + 1] = true;
                        active[spec_offset + 2] = true;
                    }
                }
            }
        }
        let n_kernels = active.into_iter().filter(|&b| b).count();
        let pad_cells = fft.pad_cells;
        let fft_work =
            2.0 * ((n_kernels + 1) * pad_cells) as f64 * (pad_cells.max(2) as f64).log2();
        let direct_work = self.n_positions as f64 * total_compared as f64;
        direct_work > fft_work
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn noise(i: usize, seed: u64) -> f64 {
        let h = boitata_core::rng::splitmix(i as u64 ^ seed.wrapping_mul(0x9e37_79b9));
        (h >> 11) as f64 / (1u64 << 53) as f64
    }

    fn cpu_cost_map(
        ti_dims: [usize; 3],
        patch: [usize; 3],
        images: &[(&[f32], bool)],
        terms: &[GpuQuiltingTerm<'_>],
    ) -> Vec<f64> {
        let [nx, ny, _] = ti_dims;
        let [mx, my, mz] = [0, 1, 2].map(|a| ti_dims[a] - patch[a] + 1);
        let mut out = vec![0.0; mx * my * mz];
        for tz in 0..mz {
            for ty in 0..my {
                for tx in 0..mx {
                    let start = tx + nx * (ty + ny * tz);
                    let mut sum = 0.0;
                    for term in terms {
                        let img = images[term.image_idx].0;
                        for c in 0..term.cmp_offsets.len() {
                            let w = f64::from(term.cmp_weights[c]);
                            if w.is_nan() || w <= 0.0 {
                                continue;
                            }
                            let iv = img[start + term.cmp_offsets[c] as usize];
                            let tv = term.cmp_values[c];
                            let m = if iv.is_nan() {
                                1.0
                            } else if term.categorical {
                                f64::from(u8::from(iv != tv))
                            } else {
                                let d = (f64::from(iv) - f64::from(tv)) * f64::from(term.inv_range);
                                d * d
                            };
                            sum += w * m;
                        }
                    }
                    out[tx + mx * (ty + my * tz)] = sum;
                }
            }
        }
        out
    }

    fn build_compared(
        ti_dims: [usize; 3],
        patch: [usize; 3],
        categorical: bool,
        seed: u64,
    ) -> (Vec<u32>, Vec<f32>, Vec<f32>) {
        let [nx, ny, _] = ti_dims;
        let [px, py, pz] = patch;
        let mut offsets = Vec::new();
        let mut values = Vec::new();
        let mut weights = Vec::new();
        let mut c = 0usize;
        for w in 0..pz {
            for v in 0..py {
                for u in 0..px {
                    if !c.is_multiple_of(5) && !c.is_multiple_of(7) {
                        offsets.push((u + nx * (v + ny * w)) as u32);
                        let val = if categorical {
                            (noise(c, seed) * 4.0).floor() as f32
                        } else {
                            (999.0 + 6.0 * noise(c, seed)) as f32
                        };
                        values.push(val);
                        weights.push(noise(c, seed + 9) as f32 + 0.05);
                    }
                    c += 1;
                }
            }
        }
        (offsets, values, weights)
    }

    #[test]
    fn gpu_direct_and_fft_match_cpu_in_2d_and_3d() {
        let dev = GpuDevice::global().expect("GPU adapter");
        for (dims, patch) in [([13, 11, 1], [5, 4, 1]), ([9, 7, 5], [3, 3, 2])] {
            let n: usize = dims.iter().product();
            let cont: Vec<f32> = (0..n)
                .map(|i| {
                    if i % 13 == 5 {
                        f32::NAN
                    } else {
                        (1000.0 + 4.0 * noise(i, 1)) as f32
                    }
                })
                .collect();
            let cat: Vec<f32> = (0..n)
                .map(|i| {
                    if i % 17 == 3 {
                        f32::NAN
                    } else {
                        (noise(i, 2) * 3.0).floor() as f32
                    }
                })
                .collect();
            let images: [(&[f32], bool); 2] = [(&cont, false), (&cat, true)];
            let ctx = GpuQuiltingContext::new(dev.clone(), dims, patch, &images, true).unwrap();
            assert!(ctx.has_fft());

            let t0 = build_compared(dims, patch, false, 10);
            let t1 = build_compared(dims, patch, true, 20);
            let t2 = build_compared(dims, patch, true, 30);

            let term_cont = GpuQuiltingTerm {
                image_idx: 0,
                categorical: false,
                inv_range: 0.25,
                cmp_offsets: &t0.0,
                cmp_values: &t0.1,
                cmp_weights: &t0.2,
            };
            let term_cat1 = GpuQuiltingTerm {
                image_idx: 1,
                categorical: true,
                inv_range: 0.0,
                cmp_offsets: &t1.0,
                cmp_values: &t1.1,
                cmp_weights: &t1.2,
            };
            let term_cat2 = GpuQuiltingTerm {
                image_idx: 1,
                categorical: true,
                inv_range: 0.0,
                cmp_offsets: &t2.0,
                cmp_values: &t2.1,
                cmp_weights: &t2.2,
            };

            let cases: [Vec<GpuQuiltingTerm<'_>>; 4] = [
                vec![term_cont],
                vec![term_cat1],
                vec![term_cat1, term_cont],
                vec![term_cat1, term_cat2],
            ];

            for terms in &cases {
                let want = cpu_cost_map(dims, patch, &images, terms);
                let got_direct = ctx.cost_map_direct(terms).unwrap();
                let got_fft = ctx.cost_map_fft(terms).unwrap();
                let got_auto = ctx.cost_map(terms).unwrap();
                assert_eq!(got_direct.len(), want.len());
                assert_eq!(got_fft.len(), want.len());
                assert_eq!(got_auto.len(), want.len());
                for i in 0..want.len() {
                    let tol_direct = 1e-4 * want[i].abs().max(1.0);
                    let tol_fft = 1e-3 * want[i].abs().max(1.0);
                    assert!(
                        (f64::from(got_direct[i]) - want[i]).abs() < tol_direct,
                        "direct mismatch at {i}: got={} want={}",
                        got_direct[i],
                        want[i]
                    );
                    assert!(
                        (f64::from(got_fft[i]) - want[i]).abs() < tol_fft,
                        "fft mismatch at {i}: got={} want={}",
                        got_fft[i],
                        want[i]
                    );
                    assert!(
                        (f64::from(got_auto[i]) - want[i]).abs() < tol_fft,
                        "auto mismatch at {i}: got={} want={}",
                        got_auto[i],
                        want[i]
                    );
                }
            }
        }
    }
}
