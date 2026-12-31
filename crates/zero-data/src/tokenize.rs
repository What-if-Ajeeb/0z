//! Tokenize cleaned documents with the own BPE tokenizer and pack them into
//! fixed-size `.0zdata` shards.

use std::path::{Path, PathBuf};

use zero_format::{DataShard, DataShardWriter};
use zero_tokenizer::{encode, encode_with_specials, BpeVocab};

use crate::dedup::fnv1a_64;
use crate::{DResult, DataError};

/// Tokenization / packing configuration.
#[derive(Debug, Clone)]
pub struct TokenizeConfig {
    /// Target number of tokens per `.0zdata` shard. Shards are split at token
    /// boundaries; the final shard may be smaller.
    pub tokens_per_shard: usize,
    /// Deterministic validation split in permille (0..=1000) based on document
    /// hash. Default 10 = 1% validation.
    pub val_permille: u32,
    /// Wrap each document with `<|bos|>` ... `<|eos|>`.
    pub add_specials: bool,
}

impl Default for TokenizeConfig {
    fn default() -> Self {
        TokenizeConfig {
            tokens_per_shard: 1_000_000,
            val_permille: 10,
            add_specials: true,
        }
    }
}

struct ShardPacker {
    vocab_size: u32,
    target: usize,
    current: Option<DataShardWriter>,
    current_tokens: usize,
    shards: Vec<Vec<u8>>,
    total_tokens: u64,
}

impl ShardPacker {
    fn new(vocab_size: u32, target: usize) -> DResult<Self> {
        if target == 0 {
            return Err(DataError::Invalid("tokens_per_shard must be > 0".into()));
        }
        Ok(ShardPacker {
            vocab_size,
            target,
            current: None,
            current_tokens: 0,
            shards: Vec::new(),
            total_tokens: 0,
        })
    }

    fn push_tokens(&mut self, mut ids: &[u32]) -> DResult<()> {
        while !ids.is_empty() {
            if self.current.is_none() {
                self.current = Some(DataShardWriter::new(self.vocab_size));
                self.current_tokens = 0;
            }
            let space = self.target - self.current_tokens;
            let take = space.min(ids.len());
            self.current.as_mut().unwrap().extend(&ids[..take]);
            self.current_tokens += take;
            self.total_tokens += take as u64;
            ids = &ids[take..];
            if self.current_tokens == self.target {
                let writer = self.current.take().unwrap();
                self.shards.push(writer.finish()?);
                self.current_tokens = 0;
            }
        }
        Ok(())
    }

    fn finish(mut self) -> DResult<(Vec<Vec<u8>>, u64)> {
        if let Some(writer) = self.current.take() {
            if self.current_tokens > 0 {
                self.shards.push(writer.finish()?);
            }
        }
        Ok((self.shards, self.total_tokens))
    }
}

/// Result of tokenizing a document set.
#[derive(Debug, Clone)]
pub struct PackResult {
    pub train: Vec<Vec<u8>>,
    pub val: Vec<Vec<u8>>,
    pub train_tokens: u64,
    pub val_tokens: u64,
    pub train_docs: u64,
    pub val_docs: u64,
}

impl PackResult {
    pub fn total_tokens(&self) -> u64 {
        self.train_tokens + self.val_tokens
    }
}

/// Tokenize documents and split them deterministically into train / val
/// shards. Empty documents are skipped (but tokenized as BOS/EOS if
/// `add_specials` is on only when non-empty text).
pub fn tokenize_documents(
    docs: &[String],
    vocab: &BpeVocab,
    cfg: &TokenizeConfig,
) -> DResult<PackResult> {
    if cfg.val_permille > 1000 {
        return Err(DataError::Invalid("val_permille must be <= 1000".into()));
    }
    let vocab_size = vocab.len();
    let mut train = ShardPacker::new(vocab_size, cfg.tokens_per_shard)?;
    let mut val = ShardPacker::new(vocab_size, cfg.tokens_per_shard)?;
    let (mut train_docs, mut val_docs) = (0u64, 0u64);

    for doc in docs {
        if doc.trim().is_empty() {
            continue;
        }
        let ids = if cfg.add_specials {
            encode_with_specials(doc, vocab)
        } else {
            encode(doc, vocab)
        };
        if ids.is_empty() {
            continue;
        }
        let bucket = fnv1a_64(doc.as_bytes()) % 1000;
        if (bucket as u32) < cfg.val_permille {
            val_docs += 1;
            val.push_tokens(&ids)?;
        } else {
            train_docs += 1;
            train.push_tokens(&ids)?;
        }
    }
    let (train_shards, train_tokens) = train.finish()?;
    let (val_shards, val_tokens) = val.finish()?;
    Ok(PackResult {
        train: train_shards,
        val: val_shards,
        train_tokens,
        val_tokens,
        train_docs,
        val_docs,
    })
}

/// Re-chunk existing `.0zdata` shards into fixed-size shards (the `pack`
/// pipeline stage).
pub fn pack_shards(shards: &[Vec<u8>], tokens_per_shard: usize) -> DResult<Vec<Vec<u8>>> {
    let mut parsed = Vec::with_capacity(shards.len());
    let mut vocab_size: Option<u32> = None;
    for bytes in shards {
        let shard = DataShard::parse(bytes)?;
        if let Some(v) = vocab_size {
            if v != shard.vocab_size {
                return Err(DataError::Invalid(format!(
                    "shards have different vocab sizes: {v} vs {}",
                    shard.vocab_size
                )));
            }
        } else {
            vocab_size = Some(shard.vocab_size);
        }
        parsed.push(shard.tokens());
    }
    let Some(vocab_size) = vocab_size else {
        return Ok(Vec::new());
    };
    let mut packer = ShardPacker::new(vocab_size, tokens_per_shard)?;
    for tokens in &parsed {
        packer.push_tokens(tokens)?;
    }
    let (out, _) = packer.finish()?;
    Ok(out)
}

/// Write shards to `dir` as `prefix-000000.0zdata`, `prefix-000001.0zdata`, ...
pub fn write_shards(dir: &Path, prefix: &str, shards: &[Vec<u8>]) -> std::io::Result<Vec<PathBuf>> {
    std::fs::create_dir_all(dir)?;
    let mut paths = Vec::with_capacity(shards.len());
    for (i, bytes) in shards.iter().enumerate() {
        let path = dir.join(format!("{prefix}-{i:06}.0zdata"));
        std::fs::write(&path, bytes)?;
        paths.push(path);
    }
    Ok(paths)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sharding_splits_at_token_boundaries() {
        let vocab = BpeVocab::base();
        let docs = vec!["hello world".repeat(10), "another document here".repeat(10)];
        let cfg = TokenizeConfig {
            tokens_per_shard: 7,
            val_permille: 0,
            add_specials: true,
        };
        let res = tokenize_documents(&docs, &vocab, &cfg).unwrap();
        assert_eq!(res.train_docs, 2);
        assert_eq!(res.val_docs, 0);
        let mut all = Vec::new();
        for (i, bytes) in res.train.iter().enumerate() {
            let shard = DataShard::parse(bytes).unwrap();
            assert_eq!(shard.vocab_size, vocab.len());
            if i + 1 < res.train.len() {
                assert_eq!(shard.token_count as usize, 7);
            } else {
                assert!((1..=7).contains(&(shard.token_count as usize)));
            }
            all.extend(shard.tokens());
        }
        assert_eq!(all.len() as u64, res.train_tokens);
    }

    #[test]
    fn val_split_is_deterministic_and_pack_roundtrips() {
        let vocab = BpeVocab::base();
        let docs: Vec<String> = (0..50)
            .map(|i| format!("document number {i} with some words"))
            .collect();
        let cfg = TokenizeConfig {
            tokens_per_shard: 100,
            val_permille: 200,
            add_specials: true,
        };
        let a = tokenize_documents(&docs, &vocab, &cfg).unwrap();
        let b = tokenize_documents(&docs, &vocab, &cfg).unwrap();
        assert_eq!(a.val_docs, b.val_docs);
        assert_eq!(a.train_docs + a.val_docs, 50);
        assert!(a.val_docs > 0 && a.train_docs > 0);
        let repacked = pack_shards(&a.train, 64).unwrap();
        let total: u64 = repacked
            .iter()
            .map(|b| DataShard::parse(b).unwrap().token_count)
            .sum();
        assert_eq!(total, a.train_tokens);
    }
}
