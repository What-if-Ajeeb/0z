use zero_core::ModelConfig;

/// Backing store for per-layer key/value caches consumed by the model.
///
/// Implementations: [`KvCache`] (contiguous reference) and
/// [`crate::PagedKvCache`] (fixed-size pages + logical block table).
pub trait KvStore {
    /// Maximum sequence length this cache can hold.
    fn max_seq(&self) -> usize;
    /// Number of positions currently cached.
    fn cached_len(&self) -> usize;
    /// Update the cached length (called after a forward pass).
    fn set_cached_len(&mut self, len: usize);
    /// KV width per position (`n_kv_heads * head_dim`).
    fn kv_dim(&self) -> usize;
    /// Store key/value for unique block `block` at absolute position `pos`.
    fn store(&mut self, block: usize, pos: usize, k: &[f32], v: &[f32]);
    /// Key slice for unique block `block` at absolute position `pos`.
    fn key_at(&self, block: usize, pos: usize) -> &[f32];
    /// Value slice for unique block `block` at absolute position `pos`.
    fn value_at(&self, block: usize, pos: usize) -> &[f32];
    /// Drop all cached positions.
    fn reset(&mut self);
}

/// Contiguous KV cache for all unique blocks, allocated up front for
/// `max_seq` positions.
///
/// Layout per block: `[pos * kv_dim + kv_head * head_dim + d]`.
#[derive(Debug, Clone)]
pub struct KvCache {
    pub max_seq: usize,
    /// Number of positions currently cached.
    pub len: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    keys: Vec<Vec<f32>>,
    values: Vec<Vec<f32>>,
}

impl KvCache {
    pub fn new(cfg: &ModelConfig) -> Self {
        Self::with_capacity(cfg, cfg.context_len)
    }

    pub fn with_capacity(cfg: &ModelConfig, max_seq: usize) -> Self {
        let kv_dim = cfg.n_kv_heads * cfg.head_dim;
        let per_block = max_seq * kv_dim;
        KvCache {
            max_seq,
            len: 0,
            n_kv_heads: cfg.n_kv_heads,
            head_dim: cfg.head_dim,
            keys: vec![vec![0.0; per_block]; cfg.unique_blocks],
            values: vec![vec![0.0; per_block]; cfg.unique_blocks],
        }
    }

    pub fn kv_dim(&self) -> usize {
        self.n_kv_heads * self.head_dim
    }

    pub fn reset(&mut self) {
        self.len = 0;
    }

    /// Store key/value for unique block `block` at position `pos`.
    pub fn store(&mut self, block: usize, pos: usize, k: &[f32], v: &[f32]) {
        debug_assert!(pos < self.max_seq);
        let kv_dim = self.kv_dim();
        debug_assert_eq!(k.len(), kv_dim);
        debug_assert_eq!(v.len(), kv_dim);
        let start = pos * kv_dim;
        self.keys[block][start..start + kv_dim].copy_from_slice(k);
        self.values[block][start..start + kv_dim].copy_from_slice(v);
    }

    pub fn keys(&self, block: usize) -> &[f32] {
        &self.keys[block]
    }

    pub fn values(&self, block: usize) -> &[f32] {
        &self.values[block]
    }
}

impl KvStore for KvCache {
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
        KvCache::store(self, block, pos, k, v);
    }

    fn key_at(&self, block: usize, pos: usize) -> &[f32] {
        let kv_dim = self.kv_dim();
        let start = pos * kv_dim;
        &self.keys[block][start..start + kv_dim]
    }

    fn value_at(&self, block: usize, pos: usize) -> &[f32] {
        let kv_dim = self.kv_dim();
        let start = pos * kv_dim;
        &self.values[block][start..start + kv_dim]
    }

    fn reset(&mut self) {
        self.len = 0;
    }
}
