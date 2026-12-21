//! `wgpu` compute device, adapter discovery, VRAM budget, and staging helpers.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock, PoisonError};

use bytemuck::Pod;
use wgpu::util::DeviceExt;

use crate::GpuInfo;
use crate::error::{GpuError, Result};
use boitata_core::rng::{philox_key, realization_seed};

/// Default VRAM budget when caller leaves `memory_budget == 0`.
const FALLBACK_VRAM_BUDGET: u64 = 2 << 30;

/// Minimum storage buffers per shader stage required by Boitatá's compute kernels.
const MIN_STORAGE_BUFFERS: u32 = 13;

/// Cached process-wide GPU device handle.
static GLOBAL_DEVICE: OnceLock<std::result::Result<Arc<GpuDevice>, String>> = OnceLock::new();

/// Active `wgpu` compute device, queue, and compiled pipeline cache.
pub struct GpuDevice {
    device: wgpu::Device,
    queue: wgpu::Queue,
    info: GpuInfo,
    pipelines: Mutex<HashMap<&'static str, wgpu::ComputePipeline>>,
}

impl std::fmt::Debug for GpuDevice {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GpuDevice")
            .field("info", &self.info)
            .finish()
    }
}

/// VRAM budget and binding limits used to size realization batches and node tiles.
#[derive(Debug, Clone, Copy)]
pub struct VramBudget {
    pub total_bytes: u64,
    pub max_buffer_size: u64,
    pub max_binding_size: u64,
}

impl VramBudget {
    /// Largest usable size of a single storage buffer binding.
    pub fn binding_limit(&self) -> u64 {
        self.max_binding_size.min(self.max_buffer_size)
    }

    /// Maximum realizations `B` (rounded down to a multiple of `align`, at least 1
    /// if possible) whose per-realization VRAM `each_bytes` fits inside `total_bytes`
    /// beside `fixed_bytes`, while also keeping `largest_per_real_binding * B`
    /// within `binding_limit()`.
    pub fn batch_size(
        &self,
        fixed_bytes: u64,
        each_bytes: u64,
        largest_per_real_binding: u64,
        n: usize,
        align: usize,
    ) -> Result<usize> {
        let align = align.max(1) as u64;
        if fixed_bytes.saturating_add(each_bytes) > self.total_bytes {
            return Err(GpuError::OutOfMemory(format!(
                "needs {:.1} MB for 1 realization in flight, above GPU budget {:.1} MB",
                fixed_bytes.saturating_add(each_bytes) as f64 / 1e6,
                self.total_bytes as f64 / 1e6,
            )));
        }
        let avail = self.total_bytes - fixed_bytes;
        let by_vram = avail / each_bytes.max(1);
        let by_binding = self
            .binding_limit()
            .checked_div(largest_per_real_binding)
            .unwrap_or(u64::MAX);
        let mut b = by_vram.min(by_binding).min(n.max(1) as u64);
        if b == 0 {
            return Err(GpuError::OutOfMemory(format!(
                "single-realization buffer ({:.1} MB) exceeds GPU max binding size ({:.1} MB)",
                largest_per_real_binding as f64 / 1e6,
                self.binding_limit() as f64 / 1e6,
            )));
        }
        if b > align && b < n as u64 {
            b = (b / align) * align;
        }
        Ok(b.max(1) as usize)
    }
}

impl GpuDevice {
    /// Returns the cached process-wide GPU device, initializing it on first call.
    pub fn global() -> Result<Arc<Self>> {
        match GLOBAL_DEVICE.get_or_init(|| Self::new().map(Arc::new).map_err(|e| e.to_string())) {
            Ok(dev) => Ok(Arc::clone(dev)),
            Err(msg) => Err(GpuError::DeviceInit(msg.clone())),
        }
    }

    /// Creates a new `wgpu` compute device preferring a high-performance discrete GPU,
    /// falling back to any available adapter (including software WARP / lavapipe in CI).
    pub fn new() -> Result<Self> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let adapter = pollster::block_on(async {
            if let Ok(a) = instance
                .request_adapter(&wgpu::RequestAdapterOptions {
                    power_preference: wgpu::PowerPreference::HighPerformance,
                    force_fallback_adapter: false,
                    compatible_surface: None,
                    apply_limit_buckets: false,
                })
                .await
            {
                return Some(a);
            }
            instance
                .request_adapter(&wgpu::RequestAdapterOptions {
                    power_preference: wgpu::PowerPreference::LowPower,
                    force_fallback_adapter: true,
                    compatible_surface: None,
                    apply_limit_buckets: false,
                })
                .await
                .ok()
        })
        .ok_or(GpuError::NoAdapter)?;

        let adapter_info = adapter.get_info();
        let adapter_limits = adapter.limits();
        if adapter_limits.max_storage_buffers_per_shader_stage < MIN_STORAGE_BUFFERS {
            return Err(GpuError::DeviceInit(format!(
                "adapter '{}' supports only {} storage buffers per shader stage (need {})",
                adapter_info.name,
                adapter_limits.max_storage_buffers_per_shader_stage,
                MIN_STORAGE_BUFFERS,
            )));
        }
        let mut limits = wgpu::Limits::downlevel_defaults();
        limits.max_buffer_size = adapter_limits.max_buffer_size;
        limits.max_storage_buffer_binding_size = adapter_limits.max_storage_buffer_binding_size;
        limits.max_storage_buffers_per_shader_stage =
            adapter_limits.max_storage_buffers_per_shader_stage.min(16);
        limits.max_compute_workgroup_storage_size =
            adapter_limits.max_compute_workgroup_storage_size;
        limits.max_compute_invocations_per_workgroup =
            adapter_limits.max_compute_invocations_per_workgroup;
        limits.max_compute_workgroup_size_x = adapter_limits.max_compute_workgroup_size_x;
        limits.max_compute_workgroup_size_y = adapter_limits.max_compute_workgroup_size_y;
        limits.max_compute_workgroup_size_z = adapter_limits.max_compute_workgroup_size_z;
        limits.max_compute_workgroups_per_dimension =
            adapter_limits.max_compute_workgroups_per_dimension;

        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("boitata-gpu"),
            required_features: wgpu::Features::empty(),
            required_limits: limits,
            memory_hints: wgpu::MemoryHints::Performance,
            trace: wgpu::Trace::Off,
            experimental_features: wgpu::ExperimentalFeatures::disabled(),
        }))
        .map_err(|e| GpuError::DeviceInit(e.to_string()))?;

        let actual = device.limits();
        let info = GpuInfo {
            name: adapter_info.name,
            backend: format!("{:?}", adapter_info.backend),
            device_type: format!("{:?}", adapter_info.device_type),
            driver: adapter_info.driver,
            max_buffer_size: actual.max_buffer_size,
            max_storage_buffer_binding_size: actual.max_storage_buffer_binding_size,
            max_compute_invocations_per_workgroup: actual.max_compute_invocations_per_workgroup,
        };
        Ok(Self {
            device,
            queue,
            info,
            pipelines: Mutex::new(HashMap::new()),
        })
    }

    pub fn device(&self) -> &wgpu::Device {
        &self.device
    }

    pub fn queue(&self) -> &wgpu::Queue {
        &self.queue
    }

    pub fn info(&self) -> &GpuInfo {
        &self.info
    }

    /// Computes an effective VRAM budget capped by `requested` (if > 0) and device limits.
    pub fn budget(&self, requested: u64) -> VramBudget {
        let cap = if requested > 0 {
            requested
        } else {
            FALLBACK_VRAM_BUDGET.max(self.info.max_storage_buffer_binding_size)
        };
        VramBudget {
            total_bytes: cap,
            max_buffer_size: self.info.max_buffer_size,
            max_binding_size: self.info.max_storage_buffer_binding_size,
        }
    }

    /// Allocates a storage buffer initialized with `data`. Guarantees at least 4 bytes
    /// so empty slices still create valid WGSL bindings.
    pub fn storage_init<T: Pod>(
        &self,
        label: &str,
        data: &[T],
        usage: wgpu::BufferUsages,
    ) -> wgpu::Buffer {
        if data.is_empty() {
            let min_bytes = (std::mem::size_of::<T>().max(4) + 3) & !3;
            let zero = vec![0u8; min_bytes];
            return self
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some(label),
                    contents: &zero,
                    usage: wgpu::BufferUsages::STORAGE | usage,
                });
        }
        self.device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(label),
                contents: bytemuck::cast_slice(data),
                usage: wgpu::BufferUsages::STORAGE | usage,
            })
    }

    /// Allocates an uninitialized zero-filled storage buffer of `len` elements of `T`.
    pub fn storage_empty<T: Pod>(
        &self,
        label: &str,
        len: usize,
        usage: wgpu::BufferUsages,
    ) -> wgpu::Buffer {
        let byte_len = (len.max(1) * std::mem::size_of::<T>()) as u64;
        let aligned = (byte_len + 3) & !3;
        self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: aligned,
            usage: wgpu::BufferUsages::STORAGE | usage,
            mapped_at_creation: false,
        })
    }

    /// Allocates a uniform buffer initialized with `value`.
    pub fn uniform<T: Pod>(&self, label: &str, value: &T) -> wgpu::Buffer {
        self.device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(label),
                contents: bytemuck::bytes_of(value),
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            })
    }

    /// Allocates a read/write storage buffer initialized with `data` and no extra usages.
    pub fn storage<T: Pod>(&self, label: &str, data: &[T]) -> wgpu::Buffer {
        self.storage_init(label, data, wgpu::BufferUsages::empty())
    }

    /// Creates a command encoder with an optional label.
    pub fn encoder(&self, label: &str) -> wgpu::CommandEncoder {
        self.device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some(label) })
    }

    /// Encodes a single compute pass binding `buffers` at slots `0..buffers.len()`.
    pub fn dispatch(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        pipeline: &wgpu::ComputePipeline,
        buffers: &[&wgpu::Buffer],
        wg: (u32, u32, u32),
    ) {
        let entries: Vec<_> = buffers
            .iter()
            .enumerate()
            .map(|(i, b)| wgpu::BindGroupEntry {
                binding: i as u32,
                resource: b.as_entire_binding(),
            })
            .collect();
        self.dispatch_entries(encoder, pipeline, &entries, wg);
    }

    /// Encodes a single compute pass with explicit `(binding_index, buffer)` pairs.
    pub fn dispatch_indexed(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        pipeline: &wgpu::ComputePipeline,
        buffers: &[(u32, &wgpu::Buffer)],
        wg: (u32, u32, u32),
    ) {
        let entries: Vec<_> = buffers
            .iter()
            .map(|&(binding, b)| wgpu::BindGroupEntry {
                binding,
                resource: b.as_entire_binding(),
            })
            .collect();
        self.dispatch_entries(encoder, pipeline, &entries, wg);
    }

    fn dispatch_entries(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        pipeline: &wgpu::ComputePipeline,
        entries: &[wgpu::BindGroupEntry<'_>],
        wg: (u32, u32, u32),
    ) {
        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(0),
            entries,
        });
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &bg, &[]);
        pass.dispatch_workgroups(wg.0, wg.1, wg.2);
    }

    /// Maps a `MAP_READ` staging buffer synchronously and copies out its contents.
    pub fn map_read<T: Pod>(&self, staging: &wgpu::Buffer) -> Result<Vec<T>> {
        let slice = staging.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(|e| GpuError::Readback(format!("{e:?}")))?;
        rx.recv()
            .map_err(|e| GpuError::Readback(e.to_string()))?
            .map_err(|e| GpuError::Readback(e.to_string()))?;
        let data = slice
            .get_mapped_range()
            .map_err(|e| GpuError::Readback(e.to_string()))?;
        let out: Vec<T> = bytemuck::cast_slice(&data).to_vec();
        drop(data);
        staging.unmap();
        Ok(out)
    }

    /// Uploads Philox keys for realizations `start..start + batch`.
    pub(crate) fn keys_buf(
        &self,
        seed: u64,
        start: usize,
        batch: usize,
        sub_seed: Option<u64>,
    ) -> wgpu::Buffer {
        let keys: Vec<[u32; 2]> = (start..start + batch)
            .map(|k| {
                let s = realization_seed(seed, k as u64);
                philox_key(sub_seed.map_or(s, |sub| realization_seed(s, sub)))
            })
            .collect();
        self.storage("philox-keys", &keys)
    }

    /// Reads kept realizations from a node-major `f32` buffer `[node * batch + b]`.
    pub(crate) fn read_kept_node_major_f32(
        &self,
        buf: &wgpu::Buffer,
        n_nodes: usize,
        batch: usize,
        keeps: &[(usize, usize)],
        slots: &mut [Option<Vec<f64>>],
    ) -> Result<()> {
        if keeps.is_empty() {
            return Ok(());
        }
        let host: Vec<f32> = self.read_buffer(buf, n_nodes * batch)?;
        for &(out_idx, local_b) in keeps {
            slots[out_idx] = Some(
                (0..n_nodes)
                    .map(|node| f64::from(host[node * batch + local_b]))
                    .collect(),
            );
        }
        Ok(())
    }

    /// Reads kept realizations from a packed 4-per-`u32` categorical buffer `[node * words + w]`.
    pub(crate) fn read_kept_packed_cats<T: From<u8>>(
        &self,
        buf: &wgpu::Buffer,
        n_nodes: usize,
        words_per_node: usize,
        keeps: &[(usize, usize)],
        slots: &mut [Option<Vec<T>>],
    ) -> Result<()> {
        if keeps.is_empty() {
            return Ok(());
        }
        let host: Vec<u32> = self.read_buffer(buf, n_nodes * words_per_node)?;
        for &(out_idx, local_b) in keeps {
            let word = local_b >> 2;
            let shift = (local_b & 3) * 8;
            slots[out_idx] = Some(
                (0..n_nodes)
                    .map(|node| {
                        T::from(((host[node * words_per_node + word] >> shift) & 0xFF) as u8)
                    })
                    .collect(),
            );
        }
        Ok(())
    }

    /// Copies `len` elements of `T` starting at element `offset` from `src` to host memory.
    pub fn read_buffer_range<T: Pod>(
        &self,
        src: &wgpu::Buffer,
        offset: usize,
        len: usize,
    ) -> Result<Vec<T>> {
        if len == 0 {
            return Ok(Vec::new());
        }
        let elem = std::mem::size_of::<T>() as u64;
        let byte_offset = offset as u64 * elem;
        let byte_len = len as u64 * elem;
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("boitata-staging-readback"),
            size: byte_len,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = self.encoder("boitata-readback-copy");
        encoder.copy_buffer_to_buffer(src, byte_offset, &staging, 0, byte_len);
        self.queue.submit(Some(encoder.finish()));
        self.map_read(&staging)
    }

    /// Copies `len` elements of `T` from `src` back to host memory synchronously.
    pub fn read_buffer<T: Pod>(&self, src: &wgpu::Buffer, len: usize) -> Result<Vec<T>> {
        self.read_buffer_range(src, 0, len)
    }

    /// Returns a cached WGSL compute pipeline for `key`, compiling it on first use.
    pub fn cached_pipeline(
        &self,
        key: &'static str,
        build_wgsl: impl FnOnce() -> String,
        entry_point: &str,
    ) -> wgpu::ComputePipeline {
        let mut cache = self
            .pipelines
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if let Some(p) = cache.get(key) {
            return p.clone();
        }
        let wgsl = build_wgsl();
        let pipe = self.compute_pipeline(key, &wgsl, entry_point);
        cache.insert(key, pipe.clone());
        pipe
    }

    /// Compiles a WGSL compute pipeline with auto-derived bind group layout.
    pub fn compute_pipeline(
        &self,
        label: &str,
        wgsl: &str,
        entry_point: &str,
    ) -> wgpu::ComputePipeline {
        let module = self
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(label),
                source: wgpu::ShaderSource::Wgsl(wgsl.into()),
            });
        self.device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(label),
                layout: None,
                module: &module,
                entry_point: Some(entry_point),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: None,
            })
    }
}
