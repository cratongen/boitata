//! Errors returned by GPU compute operations.

use thiserror::Error;

pub type Result<T> = std::result::Result<T, GpuError>;

#[derive(Debug, Error)]
pub enum GpuError {
    #[error("no GPU compute adapter available")]
    NoAdapter,
    #[error("GPU backend is not compiled in (enable the `gpu` feature)")]
    Unavailable,
    #[error("failed to initialize GPU device: {0}")]
    DeviceInit(String),
    #[error("invalid GPU parameters: {0}")]
    InvalidInput(String),
    #[error("GPU memory budget exceeded: {0}")]
    OutOfMemory(String),
    #[error("GPU buffer readback failed: {0}")]
    Readback(String),
}
