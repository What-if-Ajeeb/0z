//! Training for 0z on CPU (P2): tape autograd, losses, AdamW, gradient check.

pub mod autograd;
pub mod backend;
pub mod data;
pub mod device;
pub mod gpu_backend;
pub mod graph;
pub mod metrics;
pub mod optim;
pub mod trainer;

pub use data::TokenData;
pub use device::{DeviceGraph, DeviceTrainer, ParamLayout};
pub use gpu_backend::GpuBackend;
pub use graph::{flatten_weights, weights_from_flat, write_flat, FlatParam, TrainGraph};
pub use metrics::{supervised_token_weight, LossAccumulator};
pub use optim::{AdamW, AdamWConfig};
pub use trainer::{StepStats, Trainer};
