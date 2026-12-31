//! CUDA backend for 0z: dynamically loaded CUDA Driver API, own kernels
//! (bf16/f32 GEMM, RMSNorm, SwiGLU, RoPE, ...) and device memory management.
//!
//! Build with `--features cuda` on a machine with the CUDA toolkit (nvcc) to
//! embed the PTX compiled from `cuda/kernels.cu`. The default build has no CUDA
//! dependency at all and is fully usable on CPU-only/Termux machines.

pub mod cuda;

pub use cuda::{device_count, CudaDevice, DeviceBuffer, DeviceInfo, Kernel};

use std::fmt;

/// Errors returned by the GPU backend.
#[derive(Debug, Clone)]
pub enum GpuError {
    /// The crate was built without the `cuda` cargo feature.
    FeatureDisabled,
    /// `libcuda.so.1` (or a required driver symbol) could not be loaded.
    DriverUnavailable(String),
    /// A CUDA driver call returned a non-zero `CUresult`.
    Cuda {
        function: &'static str,
        code: i32,
        message: String,
    },
    /// Invalid launch/shape/argument.
    InvalidArgument(String),
}

impl fmt::Display for GpuError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            GpuError::FeatureDisabled => {
                write!(
                    f,
                    "CUDA support is disabled (rebuild with `--features cuda`)"
                )
            }
            GpuError::DriverUnavailable(m) => write!(f, "CUDA driver unavailable: {m}"),
            GpuError::Cuda {
                function,
                code,
                message,
            } => {
                write!(f, "{function} failed (CUresult {code}): {message}")
            }
            GpuError::InvalidArgument(m) => write!(f, "invalid GPU argument: {m}"),
        }
    }
}

impl std::error::Error for GpuError {}

/// Returns the roadmap phase that implements this crate.
pub fn phase() -> &'static str {
    "P3"
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn phase_is_p3() {
        assert_eq!(phase(), "P3");
    }

    #[test]
    fn default_build_reports_feature_disabled() {
        #[cfg(not(feature = "cuda"))]
        {
            assert!(matches!(
                CudaDevice::open(0),
                Err(GpuError::FeatureDisabled)
            ));
            assert!(matches!(device_count(), Err(GpuError::FeatureDisabled)));
        }
    }
}
