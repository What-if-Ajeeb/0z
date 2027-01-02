//! 0z model: weight-shared looped MoE decoder.
//!
//! Forward pass is the fp32 CPU reference implementation (P1). GPU backends
//! (`zero-gpu`) will mirror the exact same math.

pub mod kvcache;
pub mod model;
pub mod paged;
pub mod weights;
pub mod workspace;

pub use kvcache::{KvCache, KvStore};
pub use model::Model;
pub use paged::{
    decode_kv_batch, encode_kv_batch, kv_block_size_for_model, try_encode_kv_batch, KvBlock,
    KvError, PagedKvCache,
};
pub use weights::{BlockWeights, ExpertWeights, Weights};
pub use workspace::{ModelWorkspace, PREFILL_BATCH_MAX};

use zero_core::ConfigError;
use zero_format::FormatError;

#[derive(Debug)]
pub enum ModelError {
    Format(FormatError),
    Config(ConfigError),
    MissingTensor(String),
    ShapeMismatch {
        name: String,
        expected: Vec<usize>,
        got: Vec<usize>,
    },
    ContextOverflow {
        pos: usize,
        max_seq: usize,
    },
    InvalidToken {
        token: u32,
        vocab_size: u32,
    },
    Kv(KvError),
}

impl std::fmt::Display for ModelError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ModelError::Format(e) => write!(f, "format error: {e}"),
            ModelError::Config(e) => write!(f, "config error: {e}"),
            ModelError::MissingTensor(n) => write!(f, "missing tensor '{n}'"),
            ModelError::ShapeMismatch {
                name,
                expected,
                got,
            } => {
                write!(
                    f,
                    "shape mismatch for '{name}': expected {expected:?}, got {got:?}"
                )
            }
            ModelError::ContextOverflow { pos, max_seq } => {
                write!(f, "context overflow: pos {pos} >= max_seq {max_seq}")
            }
            ModelError::InvalidToken { token, vocab_size } => {
                write!(f, "token {token} >= vocab_size {vocab_size}")
            }
            ModelError::Kv(e) => write!(f, "KV error: {e}"),
        }
    }
}

impl std::error::Error for ModelError {}

impl From<FormatError> for ModelError {
    fn from(e: FormatError) -> Self {
        ModelError::Format(e)
    }
}

impl From<ConfigError> for ModelError {
    fn from(e: ConfigError) -> Self {
        ModelError::Config(e)
    }
}

impl From<KvError> for ModelError {
    fn from(e: KvError) -> Self {
        ModelError::Kv(e)
    }
}
