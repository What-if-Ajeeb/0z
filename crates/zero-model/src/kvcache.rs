use zero_core::ModelConfig;

/// KV cache for all unique blocks, allocated up front for `max_seq` positions.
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
