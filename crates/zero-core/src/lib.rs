//! Core primitives for 0z: dtype, device, tensor, RNG and model config.

pub mod config;
pub mod device;
pub mod dtype;
pub mod rng;
pub mod tensor;

pub use config::{ConfigError, ModelConfig, ParamCount};
pub use device::Device;
pub use dtype::Dtype;
pub use rng::Rng;
pub use tensor::Tensor;
