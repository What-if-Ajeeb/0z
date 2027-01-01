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
    Unwritten { layer: usize, pos: usize },
    OutOfOrder { pos: usize, written_len: usize },
    AllocationFailed,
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
            KvError::Unwritten { layer, pos } => {
                write!(f, "KV layer {layer} position {pos} has not been written")
            }
            KvError::OutOfOrder { pos, written_len } => {
                write!(
                    f,
                    "KV write out of order: position {pos}, written_len {written_len}"
                )
            }
            KvError::AllocationFailed => write!(f, "KV cache allocation failed"),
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
#[derive(Debug, Clone, PartialEq)]
struct Page {
    keys: Vec<f32>,
    values: Vec<f32>,
    filled: usize,
}

/// Allocate one zero-initialized physical page, reporting allocation failure
/// instead of panicking. In unit tests this is also the fault-injection point
/// for allocator failures; the hook is compiled out in production.
fn allocate_page_buffers(total: usize) -> Result<Page, KvError> {
    #[cfg(test)]
    if tests::take_alloc_failure() {
        return Err(KvError::AllocationFailed);
    }
    let mut keys = Vec::new();
    let mut values = Vec::new();
    keys.try_reserve_exact(total)
        .map_err(|_| KvError::AllocationFailed)?;
    values
        .try_reserve_exact(total)
        .map_err(|_| KvError::AllocationFailed)?;
    keys.resize(total, 0.0);
    values.resize(total, 0.0);
    Ok(Page {
        keys,
        values,
        filled: 0,
    })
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
    len: usize,
    written_len: usize,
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
        // Validate per-page dimension arithmetic eagerly, but do not allocate
        // any physical page buffers until the first store/import needs them.
        let kv_dim = cfg
            .n_kv_heads
            .checked_mul(cfg.head_dim)
            .expect("KV cache dimensions overflow");
        let per_layer = block_size
            .checked_mul(kv_dim)
            .expect("KV cache dimensions overflow");
        let kv_layers = cfg.effective_depth();
        let _page_floats = kv_layers
            .checked_mul(per_layer)
            .expect("KV cache dimensions overflow");
        PagedKvCache {
            max_seq,
            len: 0,
            written_len: 0,
            n_kv_heads: cfg.n_kv_heads,
            head_dim: cfg.head_dim,
            kv_layers,
            block_size,
            pages: Vec::new(),
            free: Vec::new(),
            block_table: Vec::new(),
        }
    }

    pub fn kv_dim(&self) -> usize {
        self.n_kv_heads * self.head_dim
    }

    pub fn cached_len(&self) -> usize {
        self.len
    }

    pub fn written_len(&self) -> usize {
        self.written_len
    }

    pub fn num_logical_blocks(&self) -> usize {
        self.block_table.len()
    }

    /// Number of physical page buffers currently allocated in the committed
    /// cache state (pages mapped to logical blocks plus reusable free pages).
    pub fn backing_pages(&self) -> usize {
        self.pages.len()
    }

    /// Number of physical pages currently mapped into logical blocks.
    pub fn mapped_pages(&self) -> usize {
        self.block_table.len()
    }

    /// Number of released, zeroed pages available for reuse.
    pub fn free_pages(&self) -> usize {
        self.free.len()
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

    fn max_pages(&self) -> usize {
        self.max_seq.div_ceil(self.block_size)
    }

    fn page_floats(&self) -> usize {
        let kv_dim = self.kv_dim();
        let per_layer = self
            .block_size
            .checked_mul(kv_dim)
            .expect("KV cache dimensions overflow");
        self.kv_layers
            .checked_mul(per_layer)
            .expect("KV cache dimensions overflow")
    }

    fn alloc_page(&mut self) -> Result<usize, KvError> {
        // Reuse a released, already-zeroed page when available.
        if let Some(id) = self.free.pop() {
            debug_assert!(id < self.pages.len());
            debug_assert_eq!(self.pages[id].filled, 0);
            return Ok(id);
        }
        let max_pages = self.max_pages();
        if self.pages.len() >= max_pages {
            return Err(KvError::CapacityExceeded {
                requested: self.block_table.len() + 1,
                max: max_pages,
            });
        }
        // Reserve page metadata first, then lazily allocate the K/V buffers.
        self.pages
            .try_reserve(1)
            .map_err(|_| KvError::AllocationFailed)?;
        let page = allocate_page_buffers(self.page_floats())?;
        self.pages.push(page);
        Ok(self.pages.len() - 1)
    }

    fn release_page(&mut self, id: usize) {
        debug_assert!(id < self.pages.len());
        let already_free = self.free.contains(&id);
        debug_assert!(!already_free, "KV page {id} released twice");
        self.reset_page(id);
        if !already_free {
            self.free.push(id);
        }
    }

    fn ensure_logical_block(&mut self, logical: usize) -> Result<usize, KvError> {
        if logical < self.block_table.len() {
            return Ok(self.block_table[logical]);
        }
        if logical != self.block_table.len() {
            return Err(KvError::Corrupt(format!(
                "cannot map logical block {logical} after {} blocks",
                self.block_table.len()
            )));
        }
        self.block_table
            .try_reserve(1)
            .map_err(|_| KvError::AllocationFailed)?;
        let page = self.alloc_page()?;
        self.block_table.push(page);
        Ok(page)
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
            let start = logical
                .checked_mul(self.block_size)
                .ok_or_else(|| KvError::Corrupt("logical block offset overflow".into()))?;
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
        if blocks.len() > self.max_pages() {
            return Err(KvError::CapacityExceeded {
                requested: blocks.len().saturating_mul(self.block_size),
                max: self.max_seq,
            });
        }
        // Stage all pages and the new block table before touching committed
        // state. Any failure drops the staged allocations and leaves the cache
        // exactly as it was before this call.
        let page_floats = self.page_floats();
        let mut staged_pages = Vec::new();
        staged_pages
            .try_reserve_exact(blocks.len())
            .map_err(|_| KvError::AllocationFailed)?;
        let mut staged_table = Vec::new();
        staged_table
            .try_reserve_exact(blocks.len())
            .map_err(|_| KvError::AllocationFailed)?;
        for (i, b) in blocks.iter().enumerate() {
            let mut page = allocate_page_buffers(page_floats)?;
            page.keys.copy_from_slice(&b.keys);
            page.values.copy_from_slice(&b.values);
            page.filled = b.filled;
            staged_pages.push(page);
            staged_table.push(i);
        }

        // Commit is infallible: swap staged state in and drop old pages.
        let old_pages = std::mem::replace(&mut self.pages, staged_pages);
        let old_table = std::mem::replace(&mut self.block_table, staged_table);
        let old_free = std::mem::take(&mut self.free);
        self.len = total_tokens;
        self.written_len = total_tokens;
        debug_assert!(self.len <= self.written_len && self.written_len <= self.max_seq);
        drop(old_pages);
        drop(old_table);
        drop(old_free);
        Ok(())
    }

    /// Release all pages and clear the block table. Does not touch the backing
    /// page pool allocation (pages are reused).
    pub fn reset(&mut self) {
        while let Some(page) = self.block_table.pop() {
            self.release_page(page);
        }
        self.len = 0;
        self.written_len = 0;
    }

    /// Fallible cached-length update preserving `cached_len <= written_len <= max_seq`.
    pub fn try_set_cached_len(&mut self, len: usize) -> Result<(), KvError> {
        if len > self.max_seq {
            return Err(KvError::CapacityExceeded {
                requested: len,
                max: self.max_seq,
            });
        }
        if len > self.written_len {
            return Err(KvError::OutOfOrder {
                pos: len,
                written_len: self.written_len,
            });
        }
        self.len = len;
        debug_assert!(self.len <= self.written_len && self.written_len <= self.max_seq);
        Ok(())
    }

    /// Fallible store with append/overwrite/gap validation and no partial mutation.
    pub fn try_store(
        &mut self,
        layer: usize,
        pos: usize,
        k: &[f32],
        v: &[f32],
    ) -> Result<(), KvError> {
        let kv_dim = self.kv_dim();
        if layer >= self.kv_layers {
            return Err(KvError::ShapeMismatch(format!(
                "KV layer {layer} out of range for {} layers",
                self.kv_layers
            )));
        }
        if k.len() != kv_dim || v.len() != kv_dim {
            return Err(KvError::ShapeMismatch(format!(
                "KV vectors ({}, {}) do not match kv_dim {kv_dim}",
                k.len(),
                v.len()
            )));
        }
        if pos >= self.max_seq {
            return Err(KvError::CapacityExceeded {
                requested: pos.saturating_add(1),
                max: self.max_seq,
            });
        }
        if pos > self.written_len {
            return Err(KvError::OutOfOrder {
                pos,
                written_len: self.written_len,
            });
        }

        let logical = pos / self.block_size;
        let slot = pos % self.block_size;
        let is_append = pos == self.written_len;
        if logical >= self.block_table.len() {
            if !is_append {
                return Err(KvError::Corrupt(format!(
                    "written position {pos} maps to missing logical block {logical}"
                )));
            }
            self.ensure_logical_block(logical)?;
        }
        let page_id = self.block_table[logical];
        let per_layer = self.block_size * kv_dim;
        let base = layer * per_layer + slot * kv_dim;
        let page = &mut self.pages[page_id];
        page.keys[base..base + kv_dim].copy_from_slice(k);
        page.values[base..base + kv_dim].copy_from_slice(v);
        if slot + 1 > page.filled {
            page.filled = slot + 1;
        }
        if is_append {
            self.written_len = pos + 1;
        }
        debug_assert!(self.len <= self.written_len && self.written_len <= self.max_seq);
        Ok(())
    }

    fn read_location(&self, layer: usize, pos: usize) -> Result<(&Page, usize, usize), KvError> {
        if self.block_size == 0 {
            return Err(KvError::Corrupt("KV cache block size is zero".into()));
        }
        if layer >= self.kv_layers {
            return Err(KvError::ShapeMismatch(format!(
                "KV layer {layer} out of range for {} layers",
                self.kv_layers
            )));
        }
        if pos >= self.max_seq {
            return Err(KvError::CapacityExceeded {
                requested: pos.saturating_add(1),
                max: self.max_seq,
            });
        }
        if pos >= self.written_len {
            return Err(KvError::Unwritten { layer, pos });
        }
        let kv_dim = self
            .n_kv_heads
            .checked_mul(self.head_dim)
            .ok_or_else(|| KvError::Corrupt("KV dimensions overflow".into()))?;
        let logical = pos / self.block_size;
        let slot = pos % self.block_size;
        let page_id = *self
            .block_table
            .get(logical)
            .ok_or_else(|| KvError::Corrupt(format!("logical KV block {logical} is not mapped")))?;
        let page = self.pages.get(page_id).ok_or_else(|| {
            KvError::Corrupt(format!("physical KV page {page_id} is unavailable"))
        })?;
        if slot >= page.filled {
            return Err(KvError::Unwritten { layer, pos });
        }
        let per_layer = self
            .block_size
            .checked_mul(kv_dim)
            .ok_or_else(|| KvError::Corrupt("KV layer stride overflow".into()))?;
        let layer_base = layer
            .checked_mul(per_layer)
            .ok_or_else(|| KvError::Corrupt("KV layer offset overflow".into()))?;
        let slot_base = slot
            .checked_mul(kv_dim)
            .ok_or_else(|| KvError::Corrupt("KV slot offset overflow".into()))?;
        let base = layer_base
            .checked_add(slot_base)
            .ok_or_else(|| KvError::Corrupt("KV position offset overflow".into()))?;
        Ok((page, base, kv_dim))
    }

    /// Fallible key read; invalid layer/position/page or unwritten data returns `Err`.
    pub fn try_key_at(&self, layer: usize, pos: usize) -> Result<&[f32], KvError> {
        let (page, base, kv_dim) = self.read_location(layer, pos)?;
        let end = base
            .checked_add(kv_dim)
            .ok_or_else(|| KvError::Corrupt("KV key range overflow".into()))?;
        page.keys
            .get(base..end)
            .ok_or_else(|| KvError::Corrupt("KV key storage is unavailable".into()))
    }

    /// Fallible value read; invalid layer/position/page or unwritten data returns `Err`.
    pub fn try_value_at(&self, layer: usize, pos: usize) -> Result<&[f32], KvError> {
        let (page, base, kv_dim) = self.read_location(layer, pos)?;
        let end = base
            .checked_add(kv_dim)
            .ok_or_else(|| KvError::Corrupt("KV value range overflow".into()))?;
        page.values
            .get(base..end)
            .ok_or_else(|| KvError::Corrupt("KV value storage is unavailable".into()))
    }
}

impl KvStore for PagedKvCache {
    fn max_seq(&self) -> usize {
        self.max_seq
    }

    fn cached_len(&self) -> usize {
        self.len
    }

    fn written_len(&self) -> usize {
        self.written_len
    }

    fn try_set_cached_len(&mut self, len: usize) -> Result<(), KvError> {
        PagedKvCache::try_set_cached_len(self, len)
    }

    fn kv_dim(&self) -> usize {
        self.kv_dim()
    }

    fn try_store(&mut self, layer: usize, pos: usize, k: &[f32], v: &[f32]) -> Result<(), KvError> {
        PagedKvCache::try_store(self, layer, pos, k, v)
    }

    fn try_key_at(&self, layer: usize, pos: usize) -> Result<&[f32], KvError> {
        PagedKvCache::try_key_at(self, layer, pos)
    }

    fn try_value_at(&self, layer: usize, pos: usize) -> Result<&[f32], KvError> {
        PagedKvCache::try_value_at(self, layer, pos)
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kvcache::KvCache;
    use std::cell::Cell;
    use std::collections::HashSet;
    use zero_core::ModelConfig;

    const TINY: &str = include_str!("../../../configs/model/0z-tiny.toml");

    thread_local! {
        static FAIL_AFTER_ALLOCS: Cell<Option<usize>> = const { Cell::new(None) };
    }

    /// Test-only allocation fault injection. Returns true once when the
    /// configured number of successful page allocations has been skipped.
    pub(super) fn take_alloc_failure() -> bool {
        FAIL_AFTER_ALLOCS.with(|cell| match cell.get() {
            Some(0) => {
                cell.set(None);
                true
            }
            Some(n) => {
                cell.set(Some(n - 1));
                false
            }
            None => false,
        })
    }

    struct AllocFailureGuard;

    fn fail_alloc_after(skip: usize) -> AllocFailureGuard {
        FAIL_AFTER_ALLOCS.with(|cell| cell.set(Some(skip)));
        AllocFailureGuard
    }

    impl Drop for AllocFailureGuard {
        fn drop(&mut self) {
            FAIL_AFTER_ALLOCS.with(|cell| cell.set(None));
        }
    }

    fn tiny_cfg() -> ModelConfig {
        ModelConfig::from_toml_str(TINY).unwrap()
    }

    #[derive(Debug, PartialEq)]
    struct CacheSnapshot {
        pages: Vec<Page>,
        free: Vec<usize>,
        block_table: Vec<usize>,
        len: usize,
        written_len: usize,
    }

    fn snapshot(cache: &PagedKvCache) -> CacheSnapshot {
        CacheSnapshot {
            pages: cache.pages.clone(),
            free: cache.free.clone(),
            block_table: cache.block_table.clone(),
            len: cache.len,
            written_len: cache.written_len,
        }
    }

    fn block_with_fill(cfg: &ModelConfig, block_size: usize, filled: usize, value: f32) -> KvBlock {
        let mut block = KvBlock::new(
            cfg.effective_depth(),
            cfg.n_kv_heads,
            cfg.head_dim,
            block_size,
        );
        block.filled = filled;
        block.keys.fill(value);
        block.values.fill(-value);
        block
    }

    fn kv_pair(cache: &PagedKvCache, value: f32) -> (Vec<f32>, Vec<f32>) {
        let d = cache.kv_dim();
        (vec![value; d], vec![-value; d])
    }

    fn assert_ownership_invariants(cache: &PagedKvCache) {
        // Every created page is either mapped exactly once or on the free list
        // exactly once; no duplicates and no overlap.
        let mut mapped = HashSet::new();
        for &id in &cache.block_table {
            assert!(id < cache.pages.len());
            assert!(mapped.insert(id), "page {id} mapped twice");
        }
        let mut free = HashSet::new();
        for &id in &cache.free {
            assert!(id < cache.pages.len());
            assert!(free.insert(id), "page {id} freed twice");
            assert!(!mapped.contains(&id), "page {id} both mapped and free");
        }
        assert_eq!(
            cache.pages.len(),
            cache.block_table.len() + cache.free.len()
        );
        let backing = cache.backing_pages();
        let mapped = cache.mapped_pages();
        let free = cache.free_pages();
        assert_eq!(backing, cache.pages.len());
        assert_eq!(mapped, cache.block_table.len());
        assert_eq!(mapped, cache.num_logical_blocks());
        assert_eq!(free, cache.free.len());
        assert_eq!(backing, mapped + free);
        assert!(free <= backing);
        assert!(
            cache.cached_len() <= cache.written_len(),
            "cached_len {} > written_len {}",
            cache.cached_len(),
            cache.written_len()
        );
        assert!(
            cache.written_len() <= cache.max_seq,
            "written_len {} > max_seq {}",
            cache.written_len(),
            cache.max_seq
        );
    }

    #[test]
    fn alloc_failure_seam_is_thread_local_one_shot_and_reset_by_guard() {
        let other = std::thread::spawn(|| {
            let _guard = fail_alloc_after(0);
            assert!(take_alloc_failure());
            assert!(!take_alloc_failure());
        });
        {
            let _guard = fail_alloc_after(1);
            assert!(!take_alloc_failure());
            other.join().unwrap();
            assert!(take_alloc_failure());
            assert!(!take_alloc_failure(), "failure injection must be one-shot");
        }

        // Dropping the guard clears a still-pending injection.
        {
            let _guard = fail_alloc_after(1);
            assert!(!take_alloc_failure());
        }
        assert!(!take_alloc_failure());
        assert!(!take_alloc_failure());
    }

    #[test]
    fn with_capacity_allocates_no_physical_pages() {
        let cfg = tiny_cfg();
        // Capacity for 256 pages (4096 / 16), but none should be allocated yet.
        let cache = PagedKvCache::with_capacity(&cfg, 4096, 16);
        assert!(cache.pages.is_empty());
        assert!(cache.free.is_empty());
        assert!(cache.block_table.is_empty());
        assert_eq!(cache.cached_len(), 0);
        assert_eq!(cache.num_logical_blocks(), 0);
        assert_eq!(cache.backing_pages(), 0);
        assert_eq!(cache.mapped_pages(), 0);
        assert_eq!(cache.free_pages(), 0);
        assert_ownership_invariants(&cache);
    }

    #[test]
    fn first_store_allocates_one_page_and_reuses_same_block() {
        let cfg = tiny_cfg();
        // Capacity for 8 pages (32 / 4); partial allocation should start at 0.
        let mut cache = PagedKvCache::with_capacity(&cfg, 32, 4);
        assert_eq!(
            (
                cache.backing_pages(),
                cache.mapped_pages(),
                cache.free_pages()
            ),
            (0, 0, 0)
        );
        let (k0, v0) = kv_pair(&cache, 1.0);
        cache.try_store(0, 0, &k0, &v0).unwrap();
        assert_eq!(cache.pages.len(), 1);
        assert_eq!(cache.block_table.len(), 1);
        assert!(cache.free.is_empty());
        assert_eq!(
            (
                cache.backing_pages(),
                cache.mapped_pages(),
                cache.free_pages()
            ),
            (1, 1, 0),
            "only the first needed page should be backed"
        );
        assert_eq!(cache.try_key_at(0, 0).unwrap(), &k0[..]);
        assert_eq!(cache.try_value_at(0, 0).unwrap(), &v0[..]);

        for pos in 1..4usize {
            let (k, v) = kv_pair(&cache, (pos + 1) as f32);
            cache.try_store(0, pos, &k, &v).unwrap();
            assert_eq!(cache.pages.len(), 1, "pos {pos} allocated a new page");
            assert_eq!(cache.try_key_at(0, pos).unwrap(), &k[..]);
        }
        assert_eq!(cache.num_logical_blocks(), 1);
        assert_eq!(
            (
                cache.backing_pages(),
                cache.mapped_pages(),
                cache.free_pages()
            ),
            (1, 1, 0)
        );
        assert_ownership_invariants(&cache);
    }

    #[test]
    fn crossing_block_boundary_allocates_next_page() {
        let cfg = tiny_cfg();
        let mut cache = PagedKvCache::with_capacity(&cfg, 32, 4);
        for pos in 0..4usize {
            let (k, v) = kv_pair(&cache, (pos + 1) as f32);
            cache.try_store(0, pos, &k, &v).unwrap();
        }
        assert_eq!(cache.pages.len(), 1);
        assert_eq!(cache.num_logical_blocks(), 1);
        assert_eq!(
            (
                cache.backing_pages(),
                cache.mapped_pages(),
                cache.free_pages()
            ),
            (1, 1, 0)
        );

        let (k4, v4) = kv_pair(&cache, 5.0);
        cache.try_store(0, 4, &k4, &v4).unwrap();
        assert_eq!(cache.pages.len(), 2);
        assert_eq!(cache.num_logical_blocks(), 2);
        assert_eq!(
            (
                cache.backing_pages(),
                cache.mapped_pages(),
                cache.free_pages()
            ),
            (2, 2, 0)
        );
        assert_eq!(cache.try_key_at(0, 4).unwrap(), &k4[..]);
        assert_ownership_invariants(&cache);
    }

    #[test]
    fn reset_zeroes_and_reuses_pages_without_duplicate_free() {
        let cfg = tiny_cfg();
        let mut cache = PagedKvCache::with_capacity(&cfg, 16, 4);
        for pos in 0..6usize {
            let (k, v) = kv_pair(&cache, (pos + 1) as f32);
            cache.try_store(0, pos, &k, &v).unwrap();
        }
        assert_eq!(cache.pages.len(), 2);
        assert_eq!(
            (
                cache.backing_pages(),
                cache.mapped_pages(),
                cache.free_pages()
            ),
            (2, 2, 0)
        );
        assert_ownership_invariants(&cache);

        cache.reset();
        assert_eq!(cache.cached_len(), 0);
        assert_eq!(cache.num_logical_blocks(), 0);
        assert!(cache.block_table.is_empty());
        assert_eq!(cache.free.len(), 2);
        assert_eq!(cache.pages.len(), 2);
        assert_eq!(
            (
                cache.backing_pages(),
                cache.mapped_pages(),
                cache.free_pages()
            ),
            (2, 0, 2)
        );
        assert_ownership_invariants(&cache);
        for page in &cache.pages {
            assert!(page.keys.iter().all(|&x| x == 0.0));
            assert!(page.values.iter().all(|&x| x == 0.0));
            assert_eq!(page.filled, 0);
        }

        // New writes reuse freed pages instead of allocating more backing pages.
        let (k_new, v_new) = kv_pair(&cache, 9.0);
        cache.try_store(0, 0, &k_new, &v_new).unwrap();
        assert_eq!(cache.pages.len(), 2);
        assert_eq!(cache.num_logical_blocks(), 1);
        assert_eq!(cache.free.len(), 1);
        assert_eq!(
            (
                cache.backing_pages(),
                cache.mapped_pages(),
                cache.free_pages()
            ),
            (2, 1, 1)
        );
        assert_eq!(cache.try_key_at(0, 0).unwrap(), &k_new[..]);
        assert_eq!(cache.try_value_at(0, 0).unwrap(), &v_new[..]);
        assert_ownership_invariants(&cache);
    }

    #[test]
    fn import_blocks_allocates_only_imported_pages() {
        let cfg = tiny_cfg();
        let mut cache = PagedKvCache::with_capacity(&cfg, 128, 4);
        assert_eq!(
            (
                cache.backing_pages(),
                cache.mapped_pages(),
                cache.free_pages()
            ),
            (0, 0, 0)
        );
        let mut b1 = KvBlock::new(cfg.effective_depth(), cfg.n_kv_heads, cfg.head_dim, 4);
        b1.filled = 4;
        let mut b2 = KvBlock::new(cfg.effective_depth(), cfg.n_kv_heads, cfg.head_dim, 4);
        b2.filled = 2;
        cache.import_blocks(&[b1, b2]).unwrap();
        assert_eq!(cache.pages.len(), 2);
        assert_eq!(cache.block_table.len(), 2);
        assert!(cache.free.is_empty());
        assert_eq!(cache.cached_len(), 6);
        assert_eq!(
            (
                cache.backing_pages(),
                cache.mapped_pages(),
                cache.free_pages()
            ),
            (2, 2, 0)
        );
        assert_ownership_invariants(&cache);
    }

    #[test]
    fn counters_unchanged_after_failed_operations() {
        let cfg = tiny_cfg();
        // max_seq=8, block_size=4 -> exactly 2 physical pages possible.
        let mut cache = PagedKvCache::with_capacity(&cfg, 8, 4);
        for pos in 0..8usize {
            let (k, v) = kv_pair(&cache, (pos + 1) as f32);
            cache.try_store(0, pos, &k, &v).unwrap();
        }
        assert_eq!(
            (
                cache.backing_pages(),
                cache.mapped_pages(),
                cache.free_pages()
            ),
            (2, 2, 0)
        );
        let last_k = cache.try_key_at(0, 7).unwrap().to_vec();
        let last_v = cache.try_value_at(0, 7).unwrap().to_vec();

        // Overwriting an existing position must not change page counters.
        let (k_overwrite, v_overwrite) = kv_pair(&cache, 42.0);
        cache.try_store(0, 7, &k_overwrite, &v_overwrite).unwrap();
        assert_eq!(
            (
                cache.backing_pages(),
                cache.mapped_pages(),
                cache.free_pages()
            ),
            (2, 2, 0)
        );
        assert_eq!(cache.try_key_at(0, 7).unwrap(), &k_overwrite[..]);
        assert_eq!(cache.try_value_at(0, 7).unwrap(), &v_overwrite[..]);
        // Restore the original values for the failed-import state check below.
        cache.try_store(0, 7, &last_k, &last_v).unwrap();

        // Failed export past capacity.
        assert!(matches!(
            cache.export_blocks(9),
            Err(KvError::CapacityExceeded { .. })
        ));
        assert_eq!(
            (
                cache.backing_pages(),
                cache.mapped_pages(),
                cache.free_pages()
            ),
            (2, 2, 0)
        );

        // Failed import (non-final block not full) must leave committed
        // state and counters untouched.
        let mut partial = KvBlock::new(cfg.effective_depth(), cfg.n_kv_heads, cfg.head_dim, 4);
        partial.filled = 3;
        let mut tail = KvBlock::new(cfg.effective_depth(), cfg.n_kv_heads, cfg.head_dim, 4);
        tail.filled = 1;
        assert!(cache.import_blocks(&[partial, tail]).is_err());
        assert_eq!(
            (
                cache.backing_pages(),
                cache.mapped_pages(),
                cache.free_pages()
            ),
            (2, 2, 0)
        );
        assert_eq!(cache.cached_len(), 0);
        assert_eq!(cache.try_key_at(0, 7).unwrap(), &last_k[..]);
        assert_eq!(cache.try_value_at(0, 7).unwrap(), &last_v[..]);
        assert_ownership_invariants(&cache);
    }

    #[test]
    fn b1_b2_append_and_overwrite_update_written_len_without_changing_cached_len() {
        let cfg = tiny_cfg();
        let mut cache = PagedKvCache::with_capacity(&cfg, 8, 4);
        let (k0, v0) = kv_pair(&cache, 1.0);
        let (k0b, v0b) = kv_pair(&cache, 2.0);
        let (k1, v1) = kv_pair(&cache, 3.0);

        cache.try_store(0, 0, &k0, &v0).unwrap();
        assert_eq!(cache.written_len(), 1);
        assert_eq!(cache.cached_len(), 0);
        // Other KV layers at the same position overwrite, not append again.
        cache.try_store(1, 0, &k0b, &v0b).unwrap();
        assert_eq!(cache.written_len(), 1);
        assert_eq!(
            cache.try_key_at(1, 0).unwrap(),
            &vec![2.0; cache.kv_dim()][..],
            "second layer at the same position must be stored"
        );

        cache.try_store(0, 1, &k1, &v1).unwrap();
        assert_eq!(cache.written_len(), 2);
        assert_eq!(cache.cached_len(), 0);
        cache.try_set_cached_len(2).unwrap();
        assert_eq!(cache.cached_len(), 2);
        assert_eq!(cache.written_len(), 2);

        let (k0_new, v0_new) = kv_pair(&cache, 9.0);
        let before = snapshot(&cache);
        cache.try_store(0, 0, &k0_new, &v0_new).unwrap();
        assert_eq!(cache.try_key_at(0, 0).unwrap(), &k0_new[..]);
        assert_eq!(cache.try_value_at(0, 0).unwrap(), &v0_new[..]);
        assert_eq!(
            cache.written_len(),
            2,
            "overwrite must not move written_len"
        );
        assert_eq!(cache.cached_len(), 2);
        assert_eq!(cache.backing_pages(), before.pages.len());
        assert_eq!(cache.mapped_pages(), before.block_table.len());
        assert_ownership_invariants(&cache);

        let mut flat = KvCache::with_capacity(&cfg, 8);
        flat.try_store(0, 0, &k0, &v0).unwrap();
        flat.try_store(1, 0, &k0b, &v0b).unwrap();
        assert_eq!(flat.written_len(), 1);
        flat.try_store(0, 1, &k1, &v1).unwrap();
        assert_eq!(flat.written_len(), 2);
        assert_eq!(flat.cached_len(), 0);
        flat.try_set_cached_len(1).unwrap();
        flat.try_set_cached_len(2).unwrap();
        flat.try_store(0, 0, &k0_new, &v0_new).unwrap();
        assert_eq!(flat.written_len(), 2);
        assert_eq!(flat.cached_len(), 2);
        assert_eq!(flat.try_key_at(0, 0).unwrap(), &k0_new[..]);
    }

    #[test]
    fn b3_b4_gaps_invalid_inputs_and_bad_cached_len_do_not_mutate() {
        let cfg = tiny_cfg();
        let mut cache = PagedKvCache::with_capacity(&cfg, 8, 4);
        let (k, v) = kv_pair(&cache, 4.0);
        cache.try_store(0, 0, &k, &v).unwrap();
        cache.try_set_cached_len(1).unwrap();
        let before = snapshot(&cache);

        // Gap: position 2 while written_len is 1. Must not allocate block 1
        // or any intermediate page.
        assert_eq!(
            cache.try_store(0, 2, &k, &v),
            Err(KvError::OutOfOrder {
                pos: 2,
                written_len: 1
            })
        );
        assert_eq!(snapshot(&cache), before);
        assert_eq!(cache.backing_pages(), 1);
        assert_eq!(cache.mapped_pages(), 1);
        assert!(cache.free_pages() == 0);

        // Validation failures: invalid layer, dimensions, and max_seq capacity.
        assert!(matches!(
            cache.try_store(99, 1, &k, &v),
            Err(KvError::ShapeMismatch(_))
        ));
        assert!(matches!(
            cache.try_store(0, 1, &k[..k.len() - 1], &v),
            Err(KvError::ShapeMismatch(_))
        ));
        assert!(matches!(
            cache.try_store(0, 1, &k, &v[..v.len() - 1]),
            Err(KvError::ShapeMismatch(_))
        ));
        assert_eq!(
            cache.try_store(0, 8, &k, &v),
            Err(KvError::CapacityExceeded {
                requested: 9,
                max: 8
            })
        );
        assert_eq!(snapshot(&cache), before);

        // Cached length cannot exceed written_len or max_seq.
        assert_eq!(
            cache.try_set_cached_len(2),
            Err(KvError::OutOfOrder {
                pos: 2,
                written_len: 1
            })
        );
        assert_eq!(
            cache.try_set_cached_len(9),
            Err(KvError::CapacityExceeded {
                requested: 9,
                max: 8
            })
        );
        assert_eq!(snapshot(&cache), before);

        // Empty cache rejects a gap without allocating any pages.
        let mut empty = PagedKvCache::with_capacity(&cfg, 8, 4);
        assert_eq!(
            empty.try_store(0, 1, &k, &v),
            Err(KvError::OutOfOrder {
                pos: 1,
                written_len: 0
            })
        );
        assert_eq!(empty.backing_pages(), 0);
        assert_eq!(empty.mapped_pages(), 0);
        assert_eq!(empty.written_len(), 0);

        let mut flat = KvCache::with_capacity(&cfg, 8);
        flat.try_store(0, 0, &k, &v).unwrap();
        let flat_before = (flat.cached_len(), flat.written_len());
        assert_eq!(
            flat.try_store(0, 2, &k, &v),
            Err(KvError::OutOfOrder {
                pos: 2,
                written_len: 1
            })
        );
        assert!(matches!(
            flat.try_store(99, 1, &k, &v),
            Err(KvError::ShapeMismatch(_))
        ));
        assert_eq!((flat.cached_len(), flat.written_len()), flat_before);
    }

    #[test]
    fn b7_b8_b9_store_allocation_failure_is_atomic_and_retry_leaks_no_pages() {
        let cfg = tiny_cfg();
        let mut cache = PagedKvCache::with_capacity(&cfg, 8, 4);
        for pos in 0..4usize {
            let (k, v) = kv_pair(&cache, (pos + 1) as f32);
            cache.try_store(0, pos, &k, &v).unwrap();
            cache.try_set_cached_len(pos + 1).unwrap();
        }
        assert_eq!(
            (
                cache.backing_pages(),
                cache.mapped_pages(),
                cache.free_pages()
            ),
            (1, 1, 0)
        );
        let (k_new, v_new) = kv_pair(&cache, 99.0);
        let before = snapshot(&cache);

        // Cross into the next logical block; fail page buffer allocation
        // repeatedly. Every failure leaves committed state, pages and the
        // not-yet-written position unchanged.
        for _ in 0..4 {
            let _guard = fail_alloc_after(0);
            assert_eq!(
                cache.try_store(0, 4, &k_new, &v_new),
                Err(KvError::AllocationFailed)
            );
            assert_eq!(snapshot(&cache), before);
            assert_eq!(cache.backing_pages(), 1);
            assert_eq!(cache.mapped_pages(), 1);
            assert_eq!(cache.written_len(), 4);
            assert_eq!(cache.cached_len(), 4);
            assert_eq!(
                cache.try_key_at(0, 4),
                Err(KvError::Unwritten { layer: 0, pos: 4 })
            );
            assert_eq!(
                cache.try_value_at(0, 4),
                Err(KvError::Unwritten { layer: 0, pos: 4 })
            );
            assert!(cache.try_key_at(0, 3).is_ok());
            assert_ownership_invariants(&cache);
        }

        // Retry without injection succeeds and allocates exactly one page.
        cache.try_store(0, 4, &k_new, &v_new).unwrap();
        assert_eq!(cache.written_len(), 5);
        assert_eq!(cache.cached_len(), 4);
        assert_eq!(
            (
                cache.backing_pages(),
                cache.mapped_pages(),
                cache.free_pages()
            ),
            (2, 2, 0)
        );
        assert_eq!(cache.try_key_at(0, 4).unwrap(), &k_new[..]);
        assert_ownership_invariants(&cache);
    }

    #[test]
    fn import_blocks_is_atomic_on_malformed_blocks() {
        let cfg = tiny_cfg();
        let mut cache = PagedKvCache::with_capacity(&cfg, 16, 4);
        let kv_dim = cache.kv_dim();
        for pos in 0..6usize {
            let k = vec![(pos + 1) as f32; kv_dim];
            let v = vec![-(pos as f32); kv_dim];
            cache.try_store(0, pos, &k, &v).unwrap();
        }
        cache.try_set_cached_len(5).unwrap();
        let before = snapshot(&cache);

        // First valid block, second invalid (non-final block not full).
        let good = block_with_fill(&cfg, 4, 4, 7.0);
        let partial = block_with_fill(&cfg, 4, 2, 8.0);
        let tail = block_with_fill(&cfg, 4, 1, 9.0);
        assert!(matches!(
            cache.import_blocks(&[good.clone(), partial, tail]),
            Err(KvError::Corrupt(_))
        ));
        assert_eq!(snapshot(&cache), before);

        // Invalid payload shape found after an earlier valid block.
        let mut bad_payload = block_with_fill(&cfg, 4, 1, 3.0);
        bad_payload.keys.pop();
        assert!(matches!(
            cache.import_blocks(&[good, bad_payload]),
            Err(KvError::ShapeMismatch(_))
        ));
        assert_eq!(snapshot(&cache), before);
        assert_ownership_invariants(&cache);
    }

    #[test]
    fn import_blocks_is_atomic_on_capacity_errors() {
        let cfg = tiny_cfg();
        // max_seq=6, block_size=4 -> two logical pages max, but 6 tokens max.
        let mut cache = PagedKvCache::with_capacity(&cfg, 6, 4);
        let (k, v) = kv_pair(&cache, 1.0);
        cache.try_store(0, 0, &k, &v).unwrap();
        cache.try_set_cached_len(1).unwrap();
        let before = snapshot(&cache);

        let b1 = block_with_fill(&cfg, 4, 4, 2.0);
        let b2 = block_with_fill(&cfg, 4, 4, 3.0);
        assert_eq!(
            cache.import_blocks(&[b1, b2]),
            Err(KvError::CapacityExceeded {
                requested: 8,
                max: 6
            })
        );
        assert_eq!(snapshot(&cache), before);
        assert_ownership_invariants(&cache);
    }

    #[test]
    fn first_store_allocation_failure_leaves_empty_cache_and_retries_cleanly() {
        let cfg = tiny_cfg();
        let mut cache = PagedKvCache::with_capacity(&cfg, 8, 4);
        let (k, v) = kv_pair(&cache, 7.0);
        let before = snapshot(&cache);
        for _ in 0..3 {
            let _guard = fail_alloc_after(0);
            assert_eq!(
                cache.try_store(0, 0, &k, &v),
                Err(KvError::AllocationFailed)
            );
            assert_eq!(snapshot(&cache), before);
            assert_eq!(cache.backing_pages(), 0);
            assert_eq!(cache.mapped_pages(), 0);
            assert_eq!(cache.written_len(), 0);
            assert_eq!(cache.cached_len(), 0);
            assert_eq!(
                cache.try_key_at(0, 0),
                Err(KvError::Unwritten { layer: 0, pos: 0 })
            );
            assert_ownership_invariants(&cache);
        }
        cache.try_store(0, 0, &k, &v).unwrap();
        assert_eq!(cache.backing_pages(), 1);
        assert_eq!(cache.mapped_pages(), 1);
        assert_eq!(cache.try_key_at(0, 0).unwrap(), &k[..]);
        assert_eq!(cache.try_value_at(0, 0).unwrap(), &v[..]);
        assert_ownership_invariants(&cache);
    }

    #[test]
    fn import_blocks_staging_allocation_failure_is_atomic_and_retry_succeeds() {
        let cfg = tiny_cfg();
        let mut cache = PagedKvCache::with_capacity(&cfg, 16, 4);
        let kv_dim = cache.kv_dim();
        for pos in 0..3usize {
            let k = vec![(pos + 1) as f32; kv_dim];
            let v = vec![10.0 + pos as f32; kv_dim];
            cache.try_store(0, pos, &k, &v).unwrap();
        }
        cache.try_set_cached_len(2).unwrap();
        let before = snapshot(&cache);

        let b1 = block_with_fill(&cfg, 4, 4, 5.0);
        let b2 = block_with_fill(&cfg, 4, 2, 6.0);
        for _ in 0..3 {
            // Allow the first staged page allocation, then fail the second.
            let _guard = fail_alloc_after(1);
            assert_eq!(
                cache.import_blocks(&[b1.clone(), b2.clone()]),
                Err(KvError::AllocationFailed)
            );
            assert_eq!(snapshot(&cache), before);
            assert_eq!(cache.written_len(), 3);
            assert_eq!(cache.cached_len(), 2);
            assert_eq!(
                (
                    cache.backing_pages(),
                    cache.mapped_pages(),
                    cache.free_pages()
                ),
                (1, 1, 0)
            );
            // The staged K/V data (5.0 / -5.0 etc.) never became readable;
            // old committed data remains readable at its original positions.
            assert_eq!(cache.try_key_at(0, 2).unwrap(), &vec![3.0; kv_dim][..]);
            assert_eq!(cache.try_value_at(0, 2).unwrap(), &vec![12.0; kv_dim][..]);
            assert_eq!(
                cache.try_key_at(0, 3),
                Err(KvError::Unwritten { layer: 0, pos: 3 })
            );
            assert_eq!(
                cache.try_value_at(0, 3),
                Err(KvError::Unwritten { layer: 0, pos: 3 })
            );
            assert_ownership_invariants(&cache);
        }

        // Retry succeeds; old committed pages are replaced without leaking.
        cache.import_blocks(&[b1, b2]).unwrap();
        assert_eq!(cache.written_len(), 6);
        assert_eq!(cache.cached_len(), 6);
        assert_eq!(
            (
                cache.backing_pages(),
                cache.mapped_pages(),
                cache.free_pages()
            ),
            (2, 2, 0)
        );
        assert_eq!(cache.block_table(), &[0, 1]);
        assert_eq!(cache.filled_in_page(0), 4);
        assert_eq!(cache.filled_in_page(1), 2);
        assert_eq!(cache.try_key_at(0, 0).unwrap(), &vec![5.0; kv_dim][..]);
        assert_eq!(cache.try_value_at(0, 0).unwrap(), &vec![-5.0; kv_dim][..]);
        assert_ownership_invariants(&cache);
    }

    #[test]
    fn invalid_or_missing_page_reads_return_err_without_panicking() {
        let cfg = tiny_cfg();
        let mut cache = PagedKvCache::with_capacity(&cfg, 8, 4);
        let (k, v) = kv_pair(&cache, 1.0);
        cache.try_store(0, 0, &k, &v).unwrap();

        // Corrupt the logical -> physical page mapping to point out of bounds.
        cache.block_table[0] = 999;
        assert!(matches!(cache.try_key_at(0, 0), Err(KvError::Corrupt(_))));
        assert!(matches!(cache.try_value_at(0, 0), Err(KvError::Corrupt(_))));

        // Missing logical block mapping.
        let mut missing = PagedKvCache::with_capacity(&cfg, 8, 4);
        missing.try_store(0, 0, &k, &v).unwrap();
        missing.block_table.clear();
        assert!(matches!(missing.try_key_at(0, 0), Err(KvError::Corrupt(_))));
        assert!(matches!(
            missing.try_value_at(0, 0),
            Err(KvError::Corrupt(_))
        ));

        // Unavailable page storage (page mapping valid but page filler lower
        // than requested slot reports Unwritten instead of slicing blindly).
        let mut short = PagedKvCache::with_capacity(&cfg, 8, 4);
        let (k0, v0) = kv_pair(&short, 1.0);
        let (k1, v1) = kv_pair(&short, 2.0);
        short.try_store(0, 0, &k0, &v0).unwrap();
        short.try_store(0, 1, &k1, &v1).unwrap();
        short.pages[0].filled = 1;
        assert!(matches!(
            short.try_key_at(0, 1),
            Err(KvError::Unwritten { layer: 0, pos: 1 })
        ));
        assert!(matches!(
            short.try_value_at(0, 1),
            Err(KvError::Unwritten { layer: 0, pos: 1 })
        ));
    }
}
