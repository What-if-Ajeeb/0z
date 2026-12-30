//! Core primitives for 0z: dtype, device, tensor, RNG and model config.

pub mod bf16;
pub mod config;
pub mod device;
pub mod dtype;
pub mod rng;
pub mod tensor;

pub use bf16::{bf16_to_f32_slice, f32_to_bf16_slice, Bf16};
pub use config::{ConfigError, ModelConfig, ParamCount};
pub use device::Device;
pub use dtype::Dtype;
pub use rng::Rng;
pub use tensor::Tensor;
