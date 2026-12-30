//! Training for 0z on CPU (P2): tape autograd, losses, AdamW, gradient check.

pub mod autograd;
pub mod data;
pub mod graph;
pub mod optim;
pub mod trainer;

pub use data::TokenData;
pub use graph::{flatten_weights, write_flat, FlatParam, TrainGraph};
pub use optim::{AdamW, AdamWConfig};
pub use trainer::{StepStats, Trainer};
