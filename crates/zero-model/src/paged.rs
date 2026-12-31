//! Paged KV cache and KV-block transfer format.
//!
//! The paged cache stores KV state in fixed-size pages (`block_size` token
//! slots) mapped through a logical block table, so prompt KV computed by a
//! prefill worker can be exported, shipped and installed into a decode worker.
//!
//! ## KV block wire format (`0ZKVBLK`, version 1, little-endian)
//!
//! ```text
//! magic:          8 bytes  b"0ZKVBLK\0"
//! version:        u32      1
//! dtype:          u32      0 = f32 (bf16/fp16 reserved)
//! block_size:     u32
//! kv_layers:      u32
//! n_kv_heads:     u32
//! head_dim:       u32
//! filled:         u32      valid token slots in this block (<= block_size)
//! checksum:       u64      FNV-1a 64 of payload
//! payload:        [f32; kv_layers * block_size * n_kv_heads * head_dim] keys
//!                 followed by the same count of values, each little-endian
//! ```
//!
//! A batch envelope (`0ZKVBAT`, version 1) is `magic(8) version(u32) count(u32)`
//! followed by `count` complete KV block records (each starting with `0ZKVBLK`).

use std::fmt;

use zero_core::ModelConfig;

use crate::kvcache::KvStore;

pub const KV_BLOCK_MAGIC: [u8; 8] = *b"0ZKVBLK\0";
pub const KV_BATCH_MAGIC: [u8; 8] = *b"0ZKVBAT\0";
pub const KV_FORMAT_VERSION: u32 = 1;
pub const KV_DTYPE_F32: u32 = 0;
const KV_HEADER_LEN: usize = 8 + 4 * 7 + 8; // 52 bytes

/// Errors from KV block serialization / paged cache operations.
#[derive(Debug, Clone, PartialEq)]
pub enum KvError {
    Io(String),
    BadMagic,
    UnsupportedVersion(u32),
    UnsupportedDtype(u32),
    Truncated { expected: usize, got: usize },
    Corrupt(String),
    ShapeMismatch(String),
    CapacityExceeded { requested: usize, max: usize },
}

impl fmt::Display for KvError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            KvError::Io(m) => write!(f, "kv error: {m}"),
            KvError::BadMagic => write!(f, "bad KV magic"),
            KvError::UnsupportedVersion(v) => write!(f, "unsupported KV format version {v}"),
            KvError::UnsupportedDtype(d) => write!(f, "unsupported KV dtype code {d}"),
            KvError::Truncated { expected, got } => {
                write!(
                    f,
                    "truncated KV data: expected at least {expected} bytes, got {got}"
                )
            }
            KvError::Corrupt(m) => write!(f, "corrupt KV block: {m}"),
            KvError::ShapeMismatch(m) => write!(f, "KV shape mismatch: {m}"),
            KvError::CapacityExceeded { requested, max } => {
                write!(
                    f,
                    "KV capacity exceeded: requested {requested} tokens, max {max}"
                )
            }
        }
    }
}

impl std::error::Error for KvError {}

fn fnv1a_64(data: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in data {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

fn read_u32(bytes: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap())
}

fn read_u64(bytes: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(bytes[at..at + 8].try_into().unwrap())
}

/// One KV page: `block_size` token slots for every KV layer (`kv_layers * loops`) and both K/V.
#[derive(Debug, Clone, PartialEq)]
pub struct KvBlock {
    pub block_size: usize,
    pub kv_layers: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    /// Number of valid token slots (0..=block_size).
    pub filled: usize,
    /// Layout: `[kv_layers][block_size * kv_dim]`, row-major positions.
    pub keys: Vec<f32>,
    pub values: Vec<f32>,
}

impl KvBlock {
    pub fn new(kv_layers: usize, n_kv_heads: usize, head_dim: usize, block_size: usize) -> Self {
        let per_layer = block_size
            .checked_mul(n_kv_heads)
            .and_then(|v| v.checked_mul(head_dim))
            .expect("KV block dimensions overflow");
        let total = kv_layers
            .checked_mul(per_layer)
            .expect("KV block dimensions overflow");
        KvBlock {
            block_size,
            kv_layers,
            n_kv_heads,
            head_dim,
            filled: 0,
            keys: vec![0.0; total],
            values: vec![0.0; total],
        }
    }

    pub fn kv_dim(&self) -> usize {
        self.n_kv_heads.saturating_mul(self.head_dim)
    }

    pub fn payload_floats(&self) -> usize {
        self.keys.len()
    }

    pub fn payload_bytes(&self) -> usize {
        self.keys.len().saturating_mul(8)
    }

    /// Position slice inside unique block `block` at slot `slot`.
    pub fn key_at(&self, block: usize, slot: usize) -> &[f32] {
        assert!(block < self.kv_layers);
        assert!(slot < self.block_size);
        let kv_dim = self.kv_dim();
        let base = block * self.block_size * kv_dim + slot * kv_dim;
        &self.keys[base..base + kv_dim]
    }

    pub fn value_at(&self, block: usize, slot: usize) -> &[f32] {
        assert!(block < self.kv_layers);
        assert!(slot < self.block_size);
        let kv_dim = self.kv_dim();
        let base = block * self.block_size * kv_dim + slot * kv_dim;
        &self.values[base..base + kv_dim]
    }

    /// Write one token slot for unique block `block`.
    pub fn write_position(&mut self, block: usize, slot: usize, k: &[f32], v: &[f32]) {
        let kv_dim = self.kv_dim();
        assert_eq!(k.len(), kv_dim);
        assert_eq!(v.len(), kv_dim);
        assert!(block < self.kv_layers);
        assert!(slot < self.block_size);
        let per_layer = self.block_size * kv_dim;
        let base = block * per_layer + slot * kv_dim;
        self.keys[base..base + kv_dim].copy_from_slice(k);
        self.values[base..base + kv_dim].copy_from_slice(v);
    }

    /// Mark position slots up to `filled` as valid, zeroing invalid tail slots
    /// so exported pages never leak stale memory.
    pub fn normalize_tail(&mut self) {
        if self.filled >= self.block_size {
            return;
        }
        let kv_dim = self.kv_dim();
        let per_layer = self.block_size * kv_dim;
        let start = self.filled * kv_dim;
        for u in 0..self.kv_layers {
            let base = u * per_layer;
            self.keys[base + start..base + per_layer].fill(0.0);
            self.values[base + start..base + per_layer].fill(0.0);
        }
    }

    pub fn validate(&self) -> Result<(), KvError> {
        if self.block_size == 0 || self.kv_layers == 0 || self.n_kv_heads == 0 || self.head_dim == 0
        {
            return Err(KvError::ShapeMismatch("zero dimension in KV block".into()));
        }
        if self.filled > self.block_size {
            return Err(KvError::Corrupt(format!(
                "filled {} > block_size {}",
                self.filled, self.block_size
            )));
        }
        let expected = self
            .kv_layers
            .checked_mul(self.block_size)
            .and_then(|v| v.checked_mul(self.n_kv_heads))
            .and_then(|v| v.checked_mul(self.head_dim))
            .ok_or_else(|| KvError::ShapeMismatch("KV block dimensions overflow".into()))?;
        if self.keys.len() != expected || self.values.len() != expected {
            return Err(KvError::ShapeMismatch(format!(
                "expected {expected} floats per K/V, got {} / {}",
                self.keys.len(),
                self.values.len()
            )));
        }
        Ok(())
    }

    /// Validate and serialize this block in the `0ZKVBLK` v1 wire format.
    pub fn try_to_bytes(&self) -> Result<Vec<u8>, KvError> {
        self.validate()?;
        let fields = [
            self.block_size,
            self.kv_layers,
            self.n_kv_heads,
            self.head_dim,
            self.filled,
        ];
        for v in fields {
            u32::try_from(v)
                .map_err(|_| KvError::ShapeMismatch("KV block dimension exceeds u32".into()))?;
        }
        let payload_bytes = self
            .keys
            .len()
            .checked_mul(8)
            .ok_or_else(|| KvError::ShapeMismatch("KV block payload size overflow".into()))?;
        let total = KV_HEADER_LEN
            .checked_add(payload_bytes)
            .ok_or_else(|| KvError::ShapeMismatch("KV block size overflow".into()))?;
        let mut out = Vec::new();
        out.try_reserve_exact(total)
            .map_err(|_| KvError::ShapeMismatch("KV block allocation failed".into()))?;
        out.extend_from_slice(&KV_BLOCK_MAGIC);
        out.extend_from_slice(&KV_FORMAT_VERSION.to_le_bytes());
        out.extend_from_slice(&KV_DTYPE_F32.to_le_bytes());
        out.extend_from_slice(&(self.block_size as u32).to_le_bytes());
        out.extend_from_slice(&(self.kv_layers as u32).to_le_bytes());
        out.extend_from_slice(&(self.n_kv_heads as u32).to_le_bytes());
        out.extend_from_slice(&(self.head_dim as u32).to_le_bytes());
        out.extend_from_slice(&(self.filled as u32).to_le_bytes());
        let mut payload = Vec::new();
        payload
            .try_reserve_exact(payload_bytes)
            .map_err(|_| KvError::ShapeMismatch("KV block allocation failed".into()))?;
        for &v in self.keys.iter().chain(self.values.iter()) {
            payload.extend_from_slice(&v.to_le_bytes());
        }
        out.extend_from_slice(&fnv1a_64(&payload).to_le_bytes());
        out.extend_from_slice(&payload);
        Ok(out)
    }

    /// Serialize this block in the `0ZKVBLK` v1 wire format.
    ///
    /// Panics if the block fails validation; use [`KvBlock::try_to_bytes`] to
    /// handle invalid blocks without panicking.
    pub fn to_bytes(&self) -> Vec<u8> {
        self.try_to_bytes().expect("invalid KvBlock")
    }

    /// Parse one `0ZKVBLK` record starting at byte 0; returns `(block, consumed)`.
    pub fn from_bytes_prefix(bytes: &[u8]) -> Result<(KvBlock, usize), KvError> {
        if bytes.len() < 8 {
            return Err(KvError::Truncated {
                expected: 8,
                got: bytes.len(),
            });
        }
        if bytes[0..8] != KV_BLOCK_MAGIC {
            return Err(KvError::BadMagic);
        }
        if bytes.len() < KV_HEADER_LEN {
            return Err(KvError::Truncated {
                expected: KV_HEADER_LEN,
                got: bytes.len(),
            });
        }
        let version = read_u32(bytes, 8);
        if version != KV_FORMAT_VERSION {
            return Err(KvError::UnsupportedVersion(version));
        }
        let dtype = read_u32(bytes, 12);
        if dtype != KV_DTYPE_F32 {
            return Err(KvError::UnsupportedDtype(dtype));
        }
        let block_size = read_u32(bytes, 16) as usize;
        let kv_layers = read_u32(bytes, 20) as usize;
        let n_kv_heads = read_u32(bytes, 24) as usize;
        let head_dim = read_u32(bytes, 28) as usize;
        let filled = read_u32(bytes, 32) as usize;
        let checksum = read_u64(bytes, 36);

        if block_size == 0 || kv_layers == 0 || n_kv_heads == 0 || head_dim == 0 {
            return Err(KvError::ShapeMismatch("zero dimension in KV header".into()));
        }
        if filled > block_size {
            return Err(KvError::Corrupt(format!(
                "filled {filled} > block_size {block_size}"
            )));
        }
        let floats = kv_layers
            .checked_mul(block_size)
            .and_then(|v| v.checked_mul(n_kv_heads))
            .and_then(|v| v.checked_mul(head_dim))
            .ok_or_else(|| KvError::Corrupt("KV block dimensions overflow".into()))?;
        let payload_bytes = floats
            .checked_mul(8)
            .ok_or_else(|| KvError::Corrupt("KV block payload overflows".into()))?;
        let total = KV_HEADER_LEN
            .checked_add(payload_bytes)
            .ok_or_else(|| KvError::Corrupt("KV block size overflows".into()))?;
        if bytes.len() < total {
            return Err(KvError::Truncated {
                expected: total,
                got: bytes.len(),
            });
        }
        let payload = &bytes[KV_HEADER_LEN..total];
        if fnv1a_64(payload) != checksum {
            return Err(KvError::Corrupt("checksum mismatch".into()));
        }
        let key_bytes = floats
            .checked_mul(4)
            .ok_or_else(|| KvError::Corrupt("KV block payload overflows".into()))?;
        let mut keys = Vec::new();
        let mut values = Vec::new();
        keys.try_reserve_exact(floats)
            .map_err(|_| KvError::Corrupt("KV block allocation failed".into()))?;
        values
            .try_reserve_exact(floats)
            .map_err(|_| KvError::Corrupt("KV block allocation failed".into()))?;
        keys.extend(
            payload[..key_bytes]
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c)),
        );
        values.extend(
            payload[key_bytes..]
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c)),
        );
        Ok((
            KvBlock {
                block_size,
                kv_layers,
                n_kv_heads,
                head_dim,
                filled,
                keys,
                values,
            },
            total,
        ))
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<KvBlock, KvError> {
        let (block, consumed) = Self::from_bytes_prefix(bytes)?;
        if consumed != bytes.len() {
            return Err(KvError::Corrupt(format!(
                "trailing bytes after KV block: {}",
                bytes.len() - consumed
            )));
        }
        Ok(block)
    }

    pub fn estimated_bytes(
        kv_layers: usize,
        n_kv_heads: usize,
        head_dim: usize,
        block_size: usize,
    ) -> usize {
        kv_layers
            .checked_mul(block_size)
            .and_then(|v| v.checked_mul(n_kv_heads))
            .and_then(|v| v.checked_mul(head_dim))
            .and_then(|v| v.checked_mul(8))
            .and_then(|v| v.checked_add(KV_HEADER_LEN))
            .unwrap_or(usize::MAX)
    }
}

/// Fallibly encode a sequence of KV blocks in the `0ZKVBAT` v1 batch envelope.
pub fn try_encode_kv_batch(blocks: &[KvBlock]) -> Result<Vec<u8>, KvError> {
    let count = u32::try_from(blocks.len())
        .map_err(|_| KvError::ShapeMismatch("KV batch has too many blocks".into()))?;
    let mut out = Vec::new();
    out.try_reserve(16)
        .map_err(|_| KvError::ShapeMismatch("KV batch allocation failed".into()))?;
    out.extend_from_slice(&KV_BATCH_MAGIC);
    out.extend_from_slice(&KV_FORMAT_VERSION.to_le_bytes());
    out.extend_from_slice(&count.to_le_bytes());
    for b in blocks {
        let encoded = b.try_to_bytes()?;
        out.try_reserve(encoded.len())
            .map_err(|_| KvError::ShapeMismatch("KV batch allocation failed".into()))?;
        out.extend_from_slice(&encoded);
    }
    Ok(out)
}

/// Encode a sequence of KV blocks in the `0ZKVBAT` v1 batch envelope.
///
/// Panics if any block fails validation; use [`try_encode_kv_batch`] to handle
/// invalid blocks without panicking.
pub fn encode_kv_batch(blocks: &[KvBlock]) -> Vec<u8> {
    try_encode_kv_batch(blocks).expect("invalid KV batch")
}

/// Decode a `0ZKVBAT` v1 batch; validates dims are consistent across blocks.
pub fn decode_kv_batch(bytes: &[u8]) -> Result<Vec<KvBlock>, KvError> {
    if bytes.len() < 8 {
        return Err(KvError::Truncated {
            expected: 8,
            got: bytes.len(),
        });
    }
    if bytes[0..8] != KV_BATCH_MAGIC {
        return Err(KvError::BadMagic);
    }
    if bytes.len() < 16 {
        return Err(KvError::Truncated {
            expected: 16,
            got: bytes.len(),
        });
    }
    let version = read_u32(bytes, 8);
    if version != KV_FORMAT_VERSION {
        return Err(KvError::UnsupportedVersion(version));
    }
    let count = read_u32(bytes, 12) as usize;
    // Each block record is at least the 52-byte header + 8-byte minimum
    // payload; cap the pre-allocation by what the actual buffer could hold so
    // an untrusted count cannot trigger a huge allocation before validation.
    let mut out = Vec::with_capacity(count.min(bytes.len().saturating_sub(16) / 60));
    let mut at = 16usize;
    for i in 0..count {
        let (block, consumed) = KvBlock::from_bytes_prefix(&bytes[at..])?;
        if let Some(first) = out.first() {
            let b: &KvBlock = first;
            if block.block_size != b.block_size
                || block.kv_layers != b.kv_layers
                || block.n_kv_heads != b.n_kv_heads
                || block.head_dim != b.head_dim
            {
                return Err(KvError::ShapeMismatch(format!(
                    "batch block {i} dimensions differ from block 0"
                )));
            }
        }
        out.push(block);
        at += consumed;
    }
    if at != bytes.len() {
        return Err(KvError::Corrupt(format!(
            "trailing bytes after KV batch: {}",
            bytes.len() - at
        )));
    }
    Ok(out)
}

/// One physical page in a [`PagedKvCache`].
#[derive(Debug, Clone)]
struct Page {
    keys: Vec<f32>,
    values: Vec<f32>,
    filled: usize,
}

/// Paged KV cache with fixed-size pages and a logical block table.
///
/// Pages are allocated lazily from a free list up to the capacity implied by
/// `max_seq`; `export_blocks` snapshots the pages for positions
/// `0..num_tokens` into transferable [`KvBlock`]s and `import_blocks` installs
/// them (used to hand off prefill KV to a decode worker).
#[derive(Debug, Clone)]
pub struct PagedKvCache {
    pub max_seq: usize,
    pub len: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub kv_layers: usize,
    pub block_size: usize,
    pages: Vec<Page>,
    free: Vec<usize>,
    /// logical block index -> physical page id
    block_table: Vec<usize>,
}

impl PagedKvCache {
    pub fn new(cfg: &ModelConfig, block_size: usize) -> Self {
        Self::with_capacity(cfg, cfg.context_len, block_size)
    }

    pub fn with_capacity(cfg: &ModelConfig, max_seq: usize, block_size: usize) -> Self {
        assert!(block_size > 0, "block_size must be > 0");
        let kv_dim = cfg
            .n_kv_heads
            .checked_mul(cfg.head_dim)
            .expect("KV cache dimensions overflow");
        let per_layer = block_size
            .checked_mul(kv_dim)
            .expect("KV cache dimensions overflow");
        let kv_layers = cfg.effective_depth();
        let total = kv_layers
            .checked_mul(per_layer)
            .expect("KV cache dimensions overflow");
        let max_blocks = max_seq.div_ceil(block_size);
        // Pre-allocate capacity lazily? Keep pool sized to max_blocks up front
        // so capacity checks are simple and pages are reused without churn.
        let mut pages = Vec::new();
        pages
            .try_reserve_exact(max_blocks)
            .expect("KV cache allocation failed");
        for _ in 0..max_blocks {
            let mut keys = Vec::new();
            let mut values = Vec::new();
            keys.try_reserve_exact(total)
                .expect("KV cache allocation failed");
            values
                .try_reserve_exact(total)
                .expect("KV cache allocation failed");
            keys.resize(total, 0.0);
            values.resize(total, 0.0);
            pages.push(Page {
                keys,
                values,
                filled: 0,
            });
        }
        let free = (0..max_blocks).rev().collect();
        PagedKvCache {
            max_seq,
            len: 0,
            n_kv_heads: cfg.n_kv_heads,
            head_dim: cfg.head_dim,
            kv_layers,
            block_size,
            pages,
            free,
            block_table: Vec::new(),
        }
    }

    pub fn kv_dim(&self) -> usize {
        self.n_kv_heads * self.head_dim
    }

    pub fn num_logical_blocks(&self) -> usize {
        self.block_table.len()
    }

    pub fn block_table(&self) -> &[usize] {
        &self.block_table
    }

    pub fn filled_in_page(&self, physical_page: usize) -> usize {
        self.pages[physical_page].filled
    }

    fn reset_page(&mut self, id: usize) {
        let p = &mut self.pages[id];
        p.keys.fill(0.0);
        p.values.fill(0.0);
        p.filled = 0;
    }

    fn alloc_page(&mut self) -> Result<usize, KvError> {
        let Some(id) = self.free.pop() else {
            return Err(KvError::CapacityExceeded {
                requested: self.block_table.len() + 1,
                max: self.pages.len(),
            });
        };
        self.reset_page(id);
        Ok(id)
    }

    fn release_page(&mut self, id: usize) {
        self.reset_page(id);
        self.free.push(id);
    }

    fn ensure_logical_block(&mut self, logical: usize) -> Result<usize, KvError> {
        while self.block_table.len() <= logical {
            let page = self.alloc_page()?;
            self.block_table.push(page);
        }
        Ok(self.block_table[logical])
    }

    /// Export pages covering positions `0..num_tokens` as transferable blocks.
    /// The final partial page has `filled` set to the valid token count and
    /// its unused tail zeroed.
    pub fn export_blocks(&self, num_tokens: usize) -> Result<Vec<KvBlock>, KvError> {
        if num_tokens > self.max_seq {
            return Err(KvError::CapacityExceeded {
                requested: num_tokens,
                max: self.max_seq,
            });
        }
        if num_tokens == 0 {
            return Ok(Vec::new());
        }
        let nblocks = num_tokens.div_ceil(self.block_size);
        if nblocks > self.block_table.len() {
            return Err(KvError::Corrupt(format!(
                "requested {nblocks} logical blocks but cache has {}",
                self.block_table.len()
            )));
        }
        let mut out = Vec::with_capacity(nblocks);
        for logical in 0..nblocks {
            let page_id = self.block_table[logical];
            let page = &self.pages[page_id];
            let start = logical.checked_mul(self.block_size).ok_or_else(|| {
                KvError::Corrupt("logical block offset overflow".into())
            })?;
            let valid = self.block_size.min(num_tokens.saturating_sub(start));
            if page.filled < valid {
                return Err(KvError::Corrupt(format!(
                    "logical block {logical} has {} filled slots, need {valid}",
                    page.filled
                )));
            }
            let mut block = KvBlock {
                block_size: self.block_size,
                kv_layers: self.kv_layers,
                n_kv_heads: self.n_kv_heads,
                head_dim: self.head_dim,
                filled: valid,
                keys: page.keys.clone(),
                values: page.values.clone(),
            };
            block.normalize_tail();
            out.push(block);
        }
        Ok(out)
    }

    /// Install blocks produced by `export_blocks` on a fresh sequence. The
    /// cache is reset first; block metadata (dims, block size, filled counts)
    /// must match this cache's configuration.
    pub fn import_blocks(&mut self, blocks: &[KvBlock]) -> Result<(), KvError> {
        let kv_dim = self
            .n_kv_heads
            .checked_mul(self.head_dim)
            .ok_or_else(|| KvError::ShapeMismatch("cache dimensions overflow".into()))?;
        let per_layer = self
            .block_size
            .checked_mul(kv_dim)
            .ok_or_else(|| KvError::ShapeMismatch("cache dimensions overflow".into()))?;
        let expected = self
            .kv_layers
            .checked_mul(per_layer)
            .ok_or_else(|| KvError::ShapeMismatch("cache dimensions overflow".into()))?;
        let mut total_tokens = 0usize;
        for (i, b) in blocks.iter().enumerate() {
            b.validate()?;
            if b.block_size != self.block_size
                || b.kv_layers != self.kv_layers
                || b.n_kv_heads != self.n_kv_heads
                || b.head_dim != self.head_dim
            {
                return Err(KvError::ShapeMismatch(format!(
                    "block {i} dims ({}/{}/{}/{}) do not match cache ({}/{}/{}/{})",
                    b.block_size,
                    b.kv_layers,
                    b.n_kv_heads,
                    b.head_dim,
                    self.block_size,
                    self.kv_layers,
                    self.n_kv_heads,
                    self.head_dim
                )));
            }
            if b.keys.len() != expected || b.values.len() != expected {
                return Err(KvError::ShapeMismatch(format!(
                    "block {i} payload floats {}, expected {expected}",
                    b.keys.len()
                )));
            }
            if i + 1 < blocks.len() && b.filled != self.block_size {
                return Err(KvError::Corrupt(format!(
                    "non-final block {i} is only {}/{} filled",
                    b.filled, self.block_size
                )));
            }
            if b.filled == 0 {
                return Err(KvError::Corrupt(format!("block {i} has zero filled slots")));
            }
            total_tokens = total_tokens
                .checked_add(b.filled)
                .ok_or_else(|| KvError::Corrupt("filled token count overflow".into()))?;
        }
        if total_tokens > self.max_seq {
            return Err(KvError::CapacityExceeded {
                requested: total_tokens,
                max: self.max_seq,
            });
        }
        if blocks.len() > self.pages.len() {
            return Err(KvError::CapacityExceeded {
                requested: blocks
                    .len()
                    .checked_mul(self.block_size)
                    .unwrap_or(usize::MAX),
                max: self.max_seq,
            });
        }
        self.reset();
        for b in blocks {
            let page_id = self.alloc_page()?;
            let page = &mut self.pages[page_id];
            page.keys.copy_from_slice(&b.keys);
            page.values.copy_from_slice(&b.values);
            page.filled = b.filled;
            self.block_table.push(page_id);
        }
        self.len = total_tokens;
        Ok(())
    }

    /// Release all pages and clear the block table. Does not touch the backing
    /// page pool allocation (pages are reused).
    pub fn reset(&mut self) {
        while let Some(page) = self.block_table.pop() {
            self.release_page(page);
        }
        self.len = 0;
    }
}

impl KvStore for PagedKvCache {
    fn max_seq(&self) -> usize {
        self.max_seq
    }

    fn cached_len(&self) -> usize {
        self.len
    }

    fn set_cached_len(&mut self, len: usize) {
        self.len = len;
    }

    fn kv_dim(&self) -> usize {
        self.kv_dim()
    }

    fn store(&mut self, block: usize, pos: usize, k: &[f32], v: &[f32]) {
        debug_assert!(pos < self.max_seq);
        debug_assert!(block < self.kv_layers);
        let kv_dim = self.kv_dim();
        debug_assert_eq!(k.len(), kv_dim);
        debug_assert_eq!(v.len(), kv_dim);
        let logical = pos / self.block_size;
        let slot = pos % self.block_size;
        let Ok(page_id) = self.ensure_logical_block(logical) else {
            // KvStore::store cannot return an error; model::forward_token
            // already rejects pos >= max_seq before reaching here, so a
            // failure means a direct caller exceeded cache capacity.
            return;
        };
        let per_layer = self.block_size * kv_dim;
        let base = block * per_layer + slot * kv_dim;
        let page = &mut self.pages[page_id];
        page.keys[base..base + kv_dim].copy_from_slice(k);
        page.values[base..base + kv_dim].copy_from_slice(v);
        if slot + 1 > page.filled {
            page.filled = slot + 1;
        }
    }

    fn key_at(&self, block: usize, pos: usize) -> &[f32] {
        let logical = pos / self.block_size;
        let slot = pos % self.block_size;
        let page_id = self.block_table[logical];
        let kv_dim = self.kv_dim();
        let per_layer = self.block_size * kv_dim;
        let base = block * per_layer + slot * kv_dim;
        &self.pages[page_id].keys[base..base + kv_dim]
    }

    fn value_at(&self, block: usize, pos: usize) -> &[f32] {
        let logical = pos / self.block_size;
        let slot = pos % self.block_size;
        let page_id = self.block_table[logical];
        let kv_dim = self.kv_dim();
        let per_layer = self.block_size * kv_dim;
        let base = block * per_layer + slot * kv_dim;
        &self.pages[page_id].values[base..base + kv_dim]
    }

    fn reset(&mut self) {
        PagedKvCache::reset(self);
    }
}

/// Detect whether a KV block/cache shape is compatible with `cfg`.
pub fn kv_block_size_for_model(cfg: &ModelConfig, block_size: usize) -> usize {
    KvBlock::estimated_bytes(
        cfg.effective_depth(),
        cfg.n_kv_heads,
        cfg.head_dim,
        block_size,
    )
}
