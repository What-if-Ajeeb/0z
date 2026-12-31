//! KV handoff metadata and shared validation for transports.

use std::fmt;

use zero_model::{decode_kv_batch, try_encode_kv_batch, KvBlock};

/// Metadata describing one KV handoff from prefill to decode.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KvHandle {
    pub request_id: u64,
    /// Number of prompt tokens whose KV is contained in the blocks.
    pub token_count: usize,
    pub block_size: usize,
    pub kv_layers: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub num_blocks: usize,
}

impl KvHandle {
    pub fn new(
        request_id: u64,
        token_count: usize,
        block_size: usize,
        kv_layers: usize,
        n_kv_heads: usize,
        head_dim: usize,
    ) -> Self {
        let num_blocks = if token_count == 0 || block_size == 0 {
            0
        } else {
            token_count / block_size + usize::from(!token_count.is_multiple_of(block_size))
        };
        KvHandle {
            request_id,
            token_count,
            block_size,
            kv_layers,
            n_kv_heads,
            head_dim,
            num_blocks,
        }
    }

    pub fn for_model(
        cfg: &zero_core::ModelConfig,
        request_id: u64,
        token_count: usize,
        block_size: usize,
    ) -> Self {
        Self::new(
            request_id,
            token_count,
            block_size,
            cfg.effective_depth(),
            cfg.n_kv_heads,
            cfg.head_dim,
        )
    }
}

/// Transport / handoff errors.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TransportError {
    DuplicateRequest(u64),
    NotFound(u64),
    HandleMismatch(String),
    Corrupt(String),
    Io(String),
}

impl fmt::Display for TransportError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            TransportError::DuplicateRequest(id) => {
                write!(f, "duplicate KV transfer for request {id}")
            }
            TransportError::NotFound(id) => write!(f, "no KV transfer queued for request {id}"),
            TransportError::HandleMismatch(m) => write!(f, "KV handle mismatch: {m}"),
            TransportError::Corrupt(m) => write!(f, "corrupt KV transfer: {m}"),
            TransportError::Io(m) => write!(f, "KV transport I/O error: {m}"),
        }
    }
}

impl std::error::Error for TransportError {}

/// Validate that `blocks` exactly matches `handle`:
/// shape dims, block count, full non-final blocks, token count == sum filled.
pub fn validate_transfer(handle: &KvHandle, blocks: &[KvBlock]) -> Result<(), TransportError> {
    if handle.block_size == 0
        || handle.kv_layers == 0
        || handle.n_kv_heads == 0
        || handle.head_dim == 0
    {
        return Err(TransportError::HandleMismatch(
            "zero dimension in handle".into(),
        ));
    }
    if handle.token_count == 0 && !blocks.is_empty() {
        return Err(TransportError::HandleMismatch(
            "token_count is 0 but blocks are non-empty".into(),
        ));
    }
    let expected_blocks = if handle.token_count == 0 {
        0
    } else {
        handle.token_count / handle.block_size
            + usize::from(!handle.token_count.is_multiple_of(handle.block_size))
    };
    if handle.num_blocks != expected_blocks {
        return Err(TransportError::HandleMismatch(format!(
            "num_blocks {} != expected {expected_blocks} for {} tokens / {} block_size",
            handle.num_blocks, handle.token_count, handle.block_size
        )));
    }
    if blocks.len() != handle.num_blocks {
        return Err(TransportError::HandleMismatch(format!(
            "block count {} != handle.num_blocks {}",
            blocks.len(),
            handle.num_blocks
        )));
    }
    let mut total = 0usize;
    for (i, b) in blocks.iter().enumerate() {
        b.validate()
            .map_err(|e| TransportError::Corrupt(format!("block {i}: {e}")))?;
        if b.block_size != handle.block_size
            || b.kv_layers != handle.kv_layers
            || b.n_kv_heads != handle.n_kv_heads
            || b.head_dim != handle.head_dim
        {
            return Err(TransportError::HandleMismatch(format!(
                "block {i} dims {}/{}/{}/{} != handle {}/{}/{}/{}",
                b.block_size,
                b.kv_layers,
                b.n_kv_heads,
                b.head_dim,
                handle.block_size,
                handle.kv_layers,
                handle.n_kv_heads,
                handle.head_dim
            )));
        }
        if i + 1 < blocks.len() && b.filled != b.block_size {
            return Err(TransportError::Corrupt(format!(
                "non-final block {i} filled {}/{}",
                b.filled, b.block_size
            )));
        }
        total = total
            .checked_add(b.filled)
            .ok_or_else(|| TransportError::Corrupt("filled token count overflow".into()))?;
    }
    if total != handle.token_count {
        return Err(TransportError::HandleMismatch(format!(
            "blocks hold {total} tokens but handle says {}",
            handle.token_count
        )));
    }
    if handle.num_blocks != 0 && total == 0 {
        return Err(TransportError::Corrupt("blocks hold zero tokens".into()));
    }
    Ok(())
}

/// Magic for a framed KV transfer record (TCP / message-oriented transports).
pub const KV_FRAME_MAGIC: [u8; 8] = *b"0ZKVTX\0\0";
/// Wire format version for `0ZKVTX`.
pub const KV_FRAME_VERSION: u32 = 1;
/// Fixed header size before the encoded KV batch payload.
pub const KV_FRAME_HEADER_LEN: usize = 48;

fn push_u32(out: &mut Vec<u8>, v: u32) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn frame_read_u32(bytes: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap())
}

fn frame_read_u64(bytes: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(bytes[at..at + 8].try_into().unwrap())
}

/// Encode one KV transfer as a self-contained `0ZKVTX` frame:
/// `magic(8) version(u32) request_id(u64) token_count(u32) block_size(u32)
///  kv_layers(u32) n_kv_heads(u32) head_dim(u32) num_blocks(u32)
///  payload_len(u32) payload(encoded 0ZKVBAT batch)`.
pub fn encode_transfer_frame(
    handle: &KvHandle,
    blocks: &[KvBlock],
) -> Result<Vec<u8>, TransportError> {
    validate_transfer(handle, blocks)?;
    let payload = try_encode_kv_batch(blocks)
        .map_err(|e| TransportError::Corrupt(format!("KV batch encode failed: {e}")))?;
    let payload_len = u32::try_from(payload.len())
        .map_err(|_| TransportError::HandleMismatch("KV frame payload too large".into()))?;
    let u32_ok = |v: usize, name: &str| -> Result<u32, TransportError> {
        u32::try_from(v)
            .map_err(|_| TransportError::HandleMismatch(format!("{name} does not fit in u32")))
    };
    let mut out = Vec::with_capacity(KV_FRAME_HEADER_LEN + payload.len());
    out.extend_from_slice(&KV_FRAME_MAGIC);
    push_u32(&mut out, KV_FRAME_VERSION);
    out.extend_from_slice(&handle.request_id.to_le_bytes());
    push_u32(&mut out, u32_ok(handle.token_count, "token_count")?);
    push_u32(&mut out, u32_ok(handle.block_size, "block_size")?);
    push_u32(&mut out, u32_ok(handle.kv_layers, "kv_layers")?);
    push_u32(&mut out, u32_ok(handle.n_kv_heads, "n_kv_heads")?);
    push_u32(&mut out, u32_ok(handle.head_dim, "head_dim")?);
    push_u32(&mut out, u32_ok(handle.num_blocks, "num_blocks")?);
    push_u32(&mut out, payload_len);
    out.extend_from_slice(&payload);
    Ok(out)
}

/// Parse one complete `0ZKVTX` frame (header + payload). Rejects trailing
/// bytes, version/magic mismatches, corrupt batch payloads and handle/block
/// inconsistencies.
pub fn decode_transfer_frame(bytes: &[u8]) -> Result<(KvHandle, Vec<KvBlock>), TransportError> {
    if bytes.len() < 8 {
        return Err(TransportError::Corrupt("short KV frame header".into()));
    }
    if bytes[0..8] != KV_FRAME_MAGIC {
        return Err(TransportError::Corrupt("bad KV frame magic".into()));
    }
    if bytes.len() < KV_FRAME_HEADER_LEN {
        return Err(TransportError::Corrupt(format!(
            "KV frame header {} bytes, expected at least {KV_FRAME_HEADER_LEN}",
            bytes.len()
        )));
    }
    let version = frame_read_u32(bytes, 8);
    if version != KV_FRAME_VERSION {
        return Err(TransportError::Corrupt(format!(
            "unsupported KV frame version {version}"
        )));
    }
    let request_id = frame_read_u64(bytes, 12);
    let token_count = frame_read_u32(bytes, 20) as usize;
    let block_size = frame_read_u32(bytes, 24) as usize;
    let kv_layers = frame_read_u32(bytes, 28) as usize;
    let n_kv_heads = frame_read_u32(bytes, 32) as usize;
    let head_dim = frame_read_u32(bytes, 36) as usize;
    let num_blocks = frame_read_u32(bytes, 40) as usize;
    let payload_len = frame_read_u32(bytes, 44) as usize;
    let expected_len = KV_FRAME_HEADER_LEN
        .checked_add(payload_len)
        .ok_or_else(|| TransportError::Corrupt("KV frame length overflow".into()))?;
    if bytes.len() != expected_len {
        return Err(TransportError::Corrupt(format!(
            "KV frame length {} != header {KV_FRAME_HEADER_LEN} + payload {payload_len}",
            bytes.len()
        )));
    }
    let blocks = decode_kv_batch(&bytes[KV_FRAME_HEADER_LEN..])
        .map_err(|e| TransportError::Corrupt(format!("KV batch decode failed: {e}")))?;
    let handle = KvHandle {
        request_id,
        token_count,
        block_size,
        kv_layers,
        n_kv_heads,
        head_dim,
        num_blocks,
    };
    validate_transfer(&handle, &blocks)?;
    Ok((handle, blocks))
}
