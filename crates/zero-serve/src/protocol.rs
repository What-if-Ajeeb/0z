//! KV handoff metadata and shared validation for transports.

use std::fmt;

use zero_model::KvBlock;

/// Metadata describing one KV handoff from prefill to decode.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KvHandle {
    pub request_id: u64,
    /// Number of prompt tokens whose KV is contained in the blocks.
    pub token_count: usize,
    pub block_size: usize,
    pub unique_blocks: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub num_blocks: usize,
}

impl KvHandle {
    pub fn new(
        request_id: u64,
        token_count: usize,
        block_size: usize,
        unique_blocks: usize,
        n_kv_heads: usize,
        head_dim: usize,
    ) -> Self {
        let num_blocks = if token_count == 0 {
            0
        } else {
            (token_count + block_size - 1) / block_size
        };
        KvHandle {
            request_id,
            token_count,
            block_size,
            unique_blocks,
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
            cfg.unique_blocks,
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
}

impl fmt::Display for TransportError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            TransportError::DuplicateRequest(id) => write!(f, "duplicate KV transfer for request {id}"),
            TransportError::NotFound(id) => write!(f, "no KV transfer queued for request {id}"),
            TransportError::HandleMismatch(m) => write!(f, "KV handle mismatch: {m}"),
            TransportError::Corrupt(m) => write!(f, "corrupt KV transfer: {m}"),
        }
    }
}

impl std::error::Error for TransportError {}

/// Validate that `blocks` exactly matches `handle`:
/// shape dims, block count, full non-final blocks, token count == sum filled.
pub fn validate_transfer(handle: &KvHandle, blocks: &[KvBlock]) -> Result<(), TransportError> {
    if handle.block_size == 0
        || handle.unique_blocks == 0
        || handle.n_kv_heads == 0
        || handle.head_dim == 0
    {
        return Err(TransportError::HandleMismatch("zero dimension in handle".into()));
    }
    if handle.token_count == 0 && !blocks.is_empty() {
        return Err(TransportError::HandleMismatch(
            "token_count is 0 but blocks are non-empty".into(),
        ));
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
        b.validate().map_err(|e| TransportError::Corrupt(format!("block {i}: {e}")))?;
        if b.block_size != handle.block_size
            || b.unique_blocks != handle.unique_blocks
            || b.n_kv_heads != handle.n_kv_heads
            || b.head_dim != handle.head_dim
        {
            return Err(TransportError::HandleMismatch(format!(
                "block {i} dims {}/{}/{}/{} != handle {}/{}/{}/{}",
                b.block_size,
                b.unique_blocks,
                b.n_kv_heads,
                b.head_dim,
                handle.block_size,
                handle.unique_blocks,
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
        total += b.filled;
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
