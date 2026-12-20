//! GPU compute backend for Boitatá simulations.
//!
//! Exposes device selection, VRAM budget planning, backend traits, and the
//! portable `wgpu` implementation (Vulkan / DX12 / Metal). A future `cuda`
//! feature plugs into the same traits.

#[cfg(feature = "wgpu")]
pub mod accumulators;
#[cfg(feature = "wgpu")]
pub mod device;
#[cfg(feature = "wgpu")]
pub mod dss;
pub mod error;
#[cfg(feature = "wgpu")]
pub mod multivariate;
#[cfg(feature = "wgpu")]
pub mod pgs;
#[cfg(feature = "wgpu")]
pub mod quilting;
#[cfg(feature = "wgpu")]
pub mod shared;
#[cfg(feature = "wgpu")]
pub mod snesim;
#[cfg(feature = "wgpu")]
pub mod turning_bands;

use std::sync::atomic::{AtomicU8, Ordering};

pub use error::{GpuError, Result};

#[cfg(feature = "wgpu")]
pub use device::{GpuDevice, VramBudget};

/// Execution device requested for a simulation call.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Device {
    #[default]
    Cpu,
    Gpu,
    Auto,
}

impl Device {
    pub fn parse(name: &str) -> Result<Self> {
        match name {
            "cpu" | "CPU" => Ok(Self::Cpu),
            "gpu" | "GPU" => Ok(Self::Gpu),
            "auto" | "AUTO" => Ok(Self::Auto),
            other => Err(GpuError::InvalidInput(format!(
                "unknown device {other:?}; expected 'cpu', 'gpu', or 'auto'"
            ))),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Cpu => "cpu",
            Self::Gpu => "gpu",
            Self::Auto => "auto",
        }
    }
}

static DEFAULT_DEVICE: AtomicU8 = AtomicU8::new(0);

/// Process-wide default device (`Device::Cpu` initially).
pub fn default_device() -> Device {
    match DEFAULT_DEVICE.load(Ordering::Relaxed) {
        1 => Device::Gpu,
        2 => Device::Auto,
        _ => Device::Cpu,
    }
}

/// Sets the process-wide default device used when a call omits `device`.
pub fn set_default_device(device: Device) {
    let code = match device {
        Device::Cpu => 0,
        Device::Gpu => 1,
        Device::Auto => 2,
    };
    DEFAULT_DEVICE.store(code, Ordering::Relaxed);
}

/// Description of the active GPU adapter.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GpuInfo {
    pub name: String,
    pub backend: String,
    pub device_type: String,
    pub driver: String,
    pub max_buffer_size: u64,
    pub max_storage_buffer_binding_size: u64,
    pub max_compute_invocations_per_workgroup: u32,
}

/// Whether a usable GPU compute adapter is available.
pub fn gpu_available() -> bool {
    gpu_info().is_some()
}

/// Information about the default GPU compute adapter, or `None` if unavailable.
pub fn gpu_info() -> Option<GpuInfo> {
    #[cfg(feature = "wgpu")]
    {
        GpuDevice::global().ok().map(|d| d.info().clone())
    }
    #[cfg(not(feature = "wgpu"))]
    {
        None
    }
}

#[cfg(all(test, feature = "wgpu"))]
mod tests {
    use super::*;
    use crate::accumulators::GpuContinuousAccumulator;
    use boitata_core::rng::{philox_key, philox_normals, philox4x32, realization_seed};

    #[test]
    fn gpu_device_initializes_and_reports_info() {
        let dev = GpuDevice::global().expect("GPU adapter (or software fallback) available");
        let info = dev.info();
        assert!(!info.name.is_empty());
        assert!(info.max_storage_buffer_binding_size >= 128 << 20);
        println!("Active GPU adapter: {info:?}");
    }

    #[test]
    fn wgsl_philox_matches_cpu_bit_for_bit() {
        let dev = GpuDevice::global().expect("GPU adapter");
        let src = format!(
            "{}\n{}",
            include_str!("shaders/philox.wgsl"),
            r#"
@group(0) @binding(0) var<storage, read> keys: array<vec2<u32>>;
@group(0) @binding(1) var<storage, read_write> out_u32: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read_write> out_norm: array<vec4<f32>>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if i >= 1024u { return; }
    let c = vec4<u32>(i, i * 7u, 13u, 99u);
    let k = keys[i & 3u];
    out_u32[i] = philox4x32(c, k);
    out_norm[i] = philox_normals(c, k);
}
"#
        );
        let pipe = dev.compute_pipeline("test-philox", &src, "main");
        let keys: Vec<[u32; 2]> = (0..4u64)
            .map(|k| philox_key(realization_seed(42, k)))
            .collect();
        let keys_buf = dev.storage_init("keys", &keys, wgpu::BufferUsages::empty());
        let out_u32 = dev.storage_empty::<[u32; 4]>("out-u32", 1024, wgpu::BufferUsages::COPY_SRC);
        let out_norm =
            dev.storage_empty::<[f32; 4]>("out-norm", 1024, wgpu::BufferUsages::COPY_SRC);
        let bg = dev.device().create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipe.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: keys_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: out_u32.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: out_norm.as_entire_binding(),
                },
            ],
        });
        let mut enc = dev
            .device()
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            pass.set_pipeline(&pipe);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(16, 1, 1);
        }
        dev.queue().submit(Some(enc.finish()));

        let got_u32: Vec<[u32; 4]> = dev.read_buffer(&out_u32, 1024).unwrap();
        let got_norm: Vec<[f32; 4]> = dev.read_buffer(&out_norm, 1024).unwrap();
        for i in 0..1024u32 {
            let c = [i, i * 7, 13, 99];
            let k = keys[(i & 3) as usize];
            assert_eq!(got_u32[i as usize], philox4x32(c, k), "u32 mismatch at {i}");
            let expected = philox_normals(c, k);
            for lane in 0..4 {
                assert!(
                    (got_norm[i as usize][lane] - expected[lane]).abs() < 1e-5,
                    "normal mismatch at {i}[{lane}]: gpu={} cpu={}",
                    got_norm[i as usize][lane],
                    expected[lane]
                );
            }
        }
    }

    #[test]
    fn continuous_accumulator_matches_cpu_across_batches() {
        let dev = GpuDevice::global().expect("GPU adapter");
        let n_nodes = 130;
        let n_reals = 25;
        let cutoffs = [1.0, 2.5];
        let mut all = vec![vec![0.0f32; n_nodes]; n_reals];
        for (r, row) in all.iter_mut().enumerate() {
            for (i, v) in row.iter_mut().enumerate() {
                *v = 100.0 + ((r * 37 + i * 13) % 50) as f32 * 0.1 - 100.0;
            }
        }

        let mut acc =
            GpuContinuousAccumulator::new(dev.clone(), n_nodes, n_reals, &cutoffs).unwrap();
        let mut start = 0;
        for &batch in &[7usize, 10, 8] {
            let flat: Vec<f32> = all[start..start + batch]
                .iter()
                .flat_map(|r| r.iter().copied())
                .collect();
            let buf = dev.storage_init("vals", &flat, wgpu::BufferUsages::empty());
            let mut enc = dev
                .device()
                .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
            acc.encode_batch(&mut enc, &buf, batch, false).unwrap();
            dev.queue().submit(Some(enc.finish()));
            start += batch;
        }
        let got = acc.finish().unwrap();
        for i in 0..n_nodes {
            let col: Vec<f64> = all.iter().map(|r| f64::from(r[i])).collect();
            let mean = col.iter().sum::<f64>() / n_reals as f64;
            let var = col.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / n_reals as f64;
            assert!((got.mean[i] - mean).abs() < 1e-5);
            assert!((got.variance[i] - var).abs() < 1e-4);
            for (c, &cut) in cutoffs.iter().enumerate() {
                let above: Vec<f64> = col.iter().copied().filter(|&v| v >= cut).collect();
                let prob = above.len() as f64 / n_reals as f64;
                assert!((got.probability_above[c][i] - prob).abs() < 1e-6);
                if !above.is_empty() {
                    let ma = above.iter().sum::<f64>() / above.len() as f64;
                    assert!((got.mean_above[c][i] - ma).abs() < 1e-5);
                } else {
                    assert!(got.mean_above[c][i].is_nan());
                }
            }
        }
        for r in 0..n_reals {
            let rm = all[r].iter().map(|&v| f64::from(v)).sum::<f64>() / n_nodes as f64;
            assert!((got.realization_mean[r] - rm).abs() < 1e-4);
        }
    }
}
