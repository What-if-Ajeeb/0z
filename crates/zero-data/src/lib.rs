//! Dataset pipeline for 0z: document record streams, script/language ID,
//! cleaning, exact + MinHash near-dedup, tokenization and `.0zdata` shard
//! packing.
//!
//! Everything is pure Rust std + our own crates (no regex/unicode crates).
//! The CLI binaries under `src/bin/` map to the pipeline stages described in
//! `docs/dataset.md`:
//!
//! ```text
//! fetch -> extract -> clean -> tok -> pack
//! ```
//!
//! Intermediate documents live in a tiny length-prefixed stream format
//! (see [`record`]). Tokenized outputs are standard `.0zdata` shards.

pub mod clean;
pub mod dedup;
pub mod fetch;
pub mod fsutil;
pub mod langid;
pub mod record;
pub mod tokenize;

use std::fmt;

pub use clean::{clean_text, CleanConfig, RejectReason};
pub use dedup::{ExactDeduper, MinHashConfig, MinHashDeduper};
pub use langid::{detect_language, script_stats, Language, ScriptStats};
pub use record::{DocReader, DocWriter};
pub use tokenize::{tokenize_documents, PackResult, TokenizeConfig};

/// Errors produced by the data pipeline.
#[derive(Debug)]
pub enum DataError {
    Io(std::io::Error),
    Format(zero_format::FormatError),
    Tokenizer(zero_tokenizer::TokenizerError),
    Invalid(String),
}

impl fmt::Display for DataError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            DataError::Io(e) => write!(f, "io error: {e}"),
            DataError::Format(e) => write!(f, "format error: {e}"),
            DataError::Tokenizer(e) => write!(f, "tokenizer error: {e}"),
            DataError::Invalid(m) => write!(f, "invalid input: {m}"),
        }
    }
}

impl std::error::Error for DataError {}

impl From<std::io::Error> for DataError {
    fn from(e: std::io::Error) -> Self {
        DataError::Io(e)
    }
}

impl From<zero_format::FormatError> for DataError {
    fn from(e: zero_format::FormatError) -> Self {
        DataError::Format(e)
    }
}

impl From<zero_tokenizer::TokenizerError> for DataError {
    fn from(e: zero_tokenizer::TokenizerError) -> Self {
        DataError::Tokenizer(e)
    }
}

pub type DResult<T> = Result<T, DataError>;

/// Returns the roadmap phase that implements this crate.
pub fn phase() -> &'static str {
    "P4"
}
