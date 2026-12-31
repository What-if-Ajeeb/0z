use std::collections::HashMap;
use std::fmt;
use std::io::Write;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::BYTE_TOKENS;

pub const BOS_ID: u32 = 256;
pub const EOS_ID: u32 = 257;
pub const UNK_ID: u32 = 258;
pub const FIRST_MERGE_ID: u32 = 259;

pub const SPECIAL_TOKENS: [&str; 3] = ["<|bos|>", "<|eos|>", "<|unk|>"];

const TOKEN_FILE_MAGIC: [u8; 8] = *b"0ZTOK\0\0\0";
const TOKEN_FILE_VERSION: u32 = 1;

#[derive(Debug)]
pub enum TokenizerError {
    BadMagic,
    UnsupportedVersion(u32),
    InvalidFormat(String),
    InvalidUtf8,
}

impl fmt::Display for TokenizerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            TokenizerError::BadMagic => write!(f, "bad tokenizer magic"),
            TokenizerError::UnsupportedVersion(v) => {
                write!(f, "unsupported tokenizer file version {v}")
            }
            TokenizerError::InvalidFormat(m) => write!(f, "invalid tokenizer file: {m}"),
            TokenizerError::InvalidUtf8 => write!(f, "invalid utf-8 in tokenizer file"),
        }
    }
}

impl std::error::Error for TokenizerError {}

/// Trained BPE vocabulary with merge ranks.
#[derive(Debug, Clone)]
pub struct BpeVocab {
    /// id -> raw bytes. Specials store their literal name bytes.
    pub(crate) tokens: Vec<Vec<u8>>,
    /// raw bytes -> id
    pub(crate) token_to_id: HashMap<Vec<u8>, u32>,
    /// (left_id, right_id) in merge-rank order; result id = FIRST_MERGE_ID + rank.
    pub(crate) merges: Vec<(u32, u32)>,
    /// (left_id, right_id) -> rank
    pub(crate) rank: HashMap<(u32, u32), u32>,
    pub vocab_size: u32,
}

impl BpeVocab {
    /// Build a fresh vocab with only byte tokens and the three special tokens.
    pub fn base() -> Self {
        let mut tokens = Vec::with_capacity(FIRST_MERGE_ID as usize);
        let mut token_to_id = HashMap::new();
        for b in 0..BYTE_TOKENS {
            let tok = vec![b as u8];
            tokens.push(tok.clone());
            token_to_id.insert(tok, b);
        }
        // Make sure raw byte tokens are never overwritten by identical special bytes.
        for (i, name) in SPECIAL_TOKENS.iter().enumerate() {
            let id = BYTE_TOKENS + i as u32;
            debug_assert_eq!(id, BOS_ID + i as u32);
            tokens.push(name.as_bytes().to_vec());
        }
        BpeVocab {
            tokens,
            token_to_id,
            merges: Vec::new(),
            rank: HashMap::new(),
            vocab_size: FIRST_MERGE_ID,
        }
    }

    pub fn token_bytes(&self, id: u32) -> Option<&[u8]> {
        self.tokens.get(id as usize).map(|v| v.as_slice())
    }

    pub fn token_id(&self, bytes: &[u8]) -> Option<u32> {
        self.token_to_id.get(bytes).copied()
    }

    pub fn merges(&self) -> &[(u32, u32)] {
        &self.merges
    }

    pub fn len(&self) -> u32 {
        self.vocab_size
    }

    pub fn is_empty(&self) -> bool {
        self.vocab_size == 0
    }

    /// Add one merge rule. Returns the new token id.
    pub(crate) fn add_merge(&mut self, left: u32, right: u32) -> u32 {
        let id = FIRST_MERGE_ID + self.merges.len() as u32;
        let rank = self.merges.len() as u32;
        let mut bytes = self.tokens[left as usize].clone();
        bytes.extend_from_slice(&self.tokens[right as usize]);
        self.tokens.push(bytes.clone());
        self.token_to_id.insert(bytes, id);
        self.merges.push((left, right));
        self.rank.insert((left, right), rank);
        self.vocab_size = id + 1;
        id
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(&TOKEN_FILE_MAGIC);
        out.extend_from_slice(&TOKEN_FILE_VERSION.to_le_bytes());
        out.extend_from_slice(&self.vocab_size.to_le_bytes());
        out.extend_from_slice(&(self.merges.len() as u32).to_le_bytes());
        for t in &self.tokens {
            out.extend_from_slice(&(t.len() as u32).to_le_bytes());
            out.extend_from_slice(t);
        }
        for &(l, r) in &self.merges {
            out.extend_from_slice(&l.to_le_bytes());
            out.extend_from_slice(&r.to_le_bytes());
        }
        out
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self, TokenizerError> {
        let mut off = 0usize;
        let read_u32 = |off: &mut usize| -> Result<u32, TokenizerError> {
            let end = off
                .checked_add(4)
                .ok_or_else(|| TokenizerError::InvalidFormat("offset overflow".into()))?;
            let slice = bytes
                .get(*off..end)
                .ok_or_else(|| TokenizerError::InvalidFormat("truncated".into()))?;
            let arr: [u8; 4] = slice
                .try_into()
                .map_err(|_| TokenizerError::InvalidFormat("truncated".into()))?;
            *off = end;
            Ok(u32::from_le_bytes(arr))
        };

        if bytes.len() < 8 || bytes[0..8] != TOKEN_FILE_MAGIC {
            return Err(TokenizerError::BadMagic);
        }
        off += 8;
        let version = read_u32(&mut off)?;
        if version != TOKEN_FILE_VERSION {
            return Err(TokenizerError::UnsupportedVersion(version));
        }
        let vocab_size = read_u32(&mut off)?;
        let merge_count = read_u32(&mut off)?;
        let expected_vocab = merge_count
            .checked_add(FIRST_MERGE_ID)
            .ok_or_else(|| TokenizerError::InvalidFormat("vocab size overflow".into()))?;
        if vocab_size != expected_vocab {
            return Err(TokenizerError::InvalidFormat(
                "vocab_size does not match byte/special/merge layout".into(),
            ));
        }
        // Every token entry needs at least a 4-byte length prefix; every merge
        // needs 8 bytes. Bound pre-allocation by the actual remaining bytes so
        // untrusted headers cannot request huge allocations.
        let remaining = bytes.len().saturating_sub(off);
        let mut tokens = Vec::with_capacity((vocab_size as usize).min(remaining / 4));
        let mut token_to_id = HashMap::new();
        for id in 0..vocab_size {
            let len = read_u32(&mut off)? as usize;
            let end = off
                .checked_add(len)
                .ok_or_else(|| TokenizerError::InvalidFormat("token length overflow".into()))?;
            if end > bytes.len() {
                return Err(TokenizerError::InvalidFormat("truncated token".into()));
            }
            let tok = bytes[off..end].to_vec();
            off = end;
            // Specials are not added to token_to_id (byte tokens always win).
            if !(BYTE_TOKENS..FIRST_MERGE_ID).contains(&id) {
                token_to_id.insert(tok.clone(), id);
            }
            tokens.push(tok);
        }

        let remaining = bytes.len().saturating_sub(off);
        let mut merges = Vec::with_capacity((merge_count as usize).min(remaining / 8));
        let mut rank = HashMap::new();
        for i in 0..merge_count {
            let l = read_u32(&mut off)?;
            let r = read_u32(&mut off)?;
            let available = FIRST_MERGE_ID
                .checked_add(i)
                .ok_or_else(|| TokenizerError::InvalidFormat("merge id overflow".into()))?;
            if l >= available || r >= available {
                return Err(TokenizerError::InvalidFormat(format!(
                    "merge {i} references future token ids ({l}, {r})"
                )));
            }
            merges.push((l, r));
            rank.insert((l, r), i);
        }
        if off != bytes.len() {
            return Err(TokenizerError::InvalidFormat(
                "trailing bytes after tokenizer data".into(),
            ));
        }
        Ok(BpeVocab {
            tokens,
            token_to_id,
            merges,
            rank,
            vocab_size,
        })
    }

    pub fn save<P: AsRef<std::path::Path>>(&self, path: P) -> std::io::Result<()> {
        let path = path.as_ref();
        let dir = path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| std::path::Path::new("."));
        let name = path
            .file_name()
            .ok_or_else(|| {
                std::io::Error::new(std::io::ErrorKind::InvalidInput, "invalid tokenizer path")
            })?
            .to_string_lossy();
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let mut last_err = None;
        for _ in 0..16 {
            let tmp = dir.join(format!(
                ".{name}.tmp.{}.{}",
                std::process::id(),
                COUNTER.fetch_add(1, Ordering::Relaxed)
            ));
            match std::fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&tmp)
            {
                Ok(mut file) => {
                    let result = (|| -> std::io::Result<()> {
                        file.write_all(&self.to_bytes())?;
                        file.sync_all()?;
                        drop(file);
                        std::fs::rename(&tmp, path)
                    })();
                    if let Err(e) = result {
                        let _ = std::fs::remove_file(&tmp);
                        return Err(e);
                    }
                    return Ok(());
                }
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => last_err = Some(e),
                Err(e) => return Err(e),
            }
        }
        Err(last_err.unwrap_or_else(|| {
            std::io::Error::new(
                std::io::ErrorKind::AlreadyExists,
                "could not allocate temporary tokenizer file",
            )
        }))
    }

    pub fn load<P: AsRef<std::path::Path>>(path: P) -> Result<Self, TokenizerError> {
        let bytes =
            std::fs::read(path).map_err(|e| TokenizerError::InvalidFormat(e.to_string()))?;
        Self::from_bytes(&bytes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn save_is_atomic_and_replaces_existing_file() {
        let dir = std::env::temp_dir().join(format!(
            "0z-vocab-save-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("vocab.0ztok");
        std::fs::write(&path, b"old").unwrap();
        let vocab = BpeVocab::base();
        vocab.save(&path).unwrap();
        assert_eq!(BpeVocab::load(&path).unwrap().to_bytes(), vocab.to_bytes());
        let leftovers = std::fs::read_dir(&dir)
            .unwrap()
            .filter_map(|e| e.ok())
            .filter(|e| e.file_name() != "vocab.0ztok")
            .count();
        assert_eq!(leftovers, 0);
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
