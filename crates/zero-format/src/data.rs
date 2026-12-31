//! `.0zdata` tokenized dataset shards.

use std::io::Write;

use crate::error::FormatError;
use crate::{read_u32, read_u64, DATA_MAGIC, DATA_VERSION};

const FIXED_HEADER_LEN: usize = 32;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum ShardDtype {
    U16 = 2,
    U32 = 4,
}

impl ShardDtype {
    fn from_code(code: u32) -> Result<Self, FormatError> {
        match code {
            2 => Ok(ShardDtype::U16),
            4 => Ok(ShardDtype::U32),
            other => Err(FormatError::InvalidHeader(format!(
                "unknown shard dtype {other}"
            ))),
        }
    }

    pub fn bytes_per_token(self) -> usize {
        match self {
            ShardDtype::U16 => 2,
            ShardDtype::U32 => 4,
        }
    }
}

/// Read-only view over a `.0zdata` shard.
#[derive(Debug, Clone)]
pub struct DataShard {
    pub vocab_size: u32,
    pub dtype: ShardDtype,
    pub token_count: u64,
    payload: Vec<u8>,
}

impl DataShard {
    pub fn parse(bytes: &[u8]) -> Result<Self, FormatError> {
        if bytes.len() < FIXED_HEADER_LEN {
            return Err(FormatError::InvalidHeader(
                "shard smaller than header".into(),
            ));
        }
        let magic: [u8; 8] = bytes[0..8].try_into().unwrap();
        if magic != DATA_MAGIC {
            return Err(FormatError::BadMagic {
                expected: "0ZDATA\0\0",
                got: magic,
            });
        }
        let mut off = 8;
        let version = read_u32(bytes, &mut off)?;
        if version != DATA_VERSION {
            return Err(FormatError::UnsupportedVersion(version));
        }
        let vocab_size = read_u32(bytes, &mut off)?;
        let dtype = ShardDtype::from_code(read_u32(bytes, &mut off)?)?;
        let _reserved = read_u32(bytes, &mut off)?;
        let token_count = read_u64(bytes, &mut off)?;

        let need = token_count
            .checked_mul(dtype.bytes_per_token() as u64)
            .ok_or_else(|| FormatError::InvalidHeader("token count overflow".into()))?;
        let raw_payload = &bytes[FIXED_HEADER_LEN..];
        if raw_payload.len() as u64 != need {
            return Err(FormatError::InvalidHeader(format!(
                "shard payload size mismatch: have {}, need {need}",
                raw_payload.len()
            )));
        }
        let mut payload = Vec::new();
        payload
            .try_reserve_exact(raw_payload.len())
            .map_err(|_| FormatError::InvalidHeader("out of memory while parsing shard".into()))?;
        payload.extend_from_slice(raw_payload);
        Ok(DataShard {
            vocab_size,
            dtype,
            token_count,
            payload,
        })
    }

    pub fn open<P: AsRef<std::path::Path>>(path: P) -> Result<Self, FormatError> {
        Self::parse(&std::fs::read(path)?)
    }

    /// Decode all tokens into u32 ids.
    pub fn tokens(&self) -> Vec<u32> {
        match self.dtype {
            ShardDtype::U16 => self
                .payload
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| u16::from_le_bytes(*c) as u32)
                .collect(),
            ShardDtype::U32 => self
                .payload
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| u32::from_le_bytes(*c))
                .collect(),
        }
    }
}

/// Writer for `.0zdata` shards. Uses u16 when `vocab_size <= 65535`.
pub struct DataShardWriter {
    vocab_size: u32,
    dtype: ShardDtype,
    tokens: Vec<u32>,
}

impl DataShardWriter {
    pub fn new(vocab_size: u32) -> Self {
        let dtype = if vocab_size <= u16::MAX as u32 + 1 {
            ShardDtype::U16
        } else {
            ShardDtype::U32
        };
        DataShardWriter {
            vocab_size,
            dtype,
            tokens: Vec::new(),
        }
    }

    pub fn dtype(&self) -> ShardDtype {
        self.dtype
    }

    pub fn push(&mut self, token: u32) {
        self.tokens.push(token);
    }

    pub fn extend(&mut self, tokens: &[u32]) {
        self.tokens.extend_from_slice(tokens);
    }

    pub fn finish(self) -> Result<Vec<u8>, FormatError> {
        if self.tokens.iter().any(|&t| t >= self.vocab_size) {
            return Err(FormatError::InvalidHeader("token id >= vocab_size".into()));
        }
        let payload_len = self
            .tokens
            .len()
            .checked_mul(self.dtype.bytes_per_token())
            .and_then(|n| n.checked_add(FIXED_HEADER_LEN))
            .ok_or_else(|| FormatError::InvalidHeader("shard size overflow".into()))?;
        let mut out = Vec::new();
        out.try_reserve_exact(payload_len).map_err(|_| {
            FormatError::InvalidHeader("out of memory while serializing shard".into())
        })?;
        out.extend_from_slice(&DATA_MAGIC);
        out.extend_from_slice(&DATA_VERSION.to_le_bytes());
        out.extend_from_slice(&self.vocab_size.to_le_bytes());
        out.extend_from_slice(&(self.dtype as u32).to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&(self.tokens.len() as u64).to_le_bytes());
        debug_assert_eq!(out.len(), FIXED_HEADER_LEN);
        match self.dtype {
            ShardDtype::U16 => {
                for t in self.tokens {
                    out.extend_from_slice(&(t as u16).to_le_bytes());
                }
            }
            ShardDtype::U32 => {
                for t in self.tokens {
                    out.extend_from_slice(&t.to_le_bytes());
                }
            }
        }
        Ok(out)
    }

    pub fn write_to<W: Write>(self, mut w: W) -> Result<(), FormatError> {
        let bytes = self.finish()?;
        w.write_all(&bytes)?;
        Ok(())
    }
}
