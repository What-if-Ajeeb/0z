//! Tokenized dataset loading (`.0zdata` shards) and sequence batch slicing.

use zero_format::{DataShard, FormatError};

#[derive(Debug, Clone)]
pub struct TokenData {
    pub tokens: Vec<u32>,
}

impl TokenData {
    pub fn from_shard_bytes(bytes: &[u8]) -> Result<Self, FormatError> {
        let shard = DataShard::parse(bytes)?;
        Ok(TokenData {
            tokens: shard.tokens(),
        })
    }

    pub fn open<P: AsRef<std::path::Path>>(path: P) -> Result<Self, FormatError> {
        Self::from_shard_bytes(&std::fs::read(path)?)
    }

    pub fn len(&self) -> usize {
        self.tokens.len()
    }

    pub fn is_empty(&self) -> bool {
        self.tokens.is_empty()
    }

    /// Input/target pair for next-token prediction starting at `start`.
    pub fn batch(&self, start: usize, seq_len: usize) -> Option<(Vec<u32>, Vec<u32>)> {
        if seq_len == 0 || start + seq_len + 1 > self.tokens.len() {
            return None;
        }
        let input = self.tokens[start..start + seq_len].to_vec();
        let targets = self.tokens[start + 1..start + 1 + seq_len].to_vec();
        Some((input, targets))
    }
}
