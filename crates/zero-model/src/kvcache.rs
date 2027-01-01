use zero_core::ModelConfig;

use crate::paged::KvError;

/// Backing store for per-layer key/value caches consumed by the model.
///
/// Implementations: [`KvCache`] (contiguous reference) and
/// [`crate::PagedKvCache`] (fixed-size pages + logical block table).
pub trait KvStore {
    /// Maximum sequence length this cache can hold.
    fn max_seq(&self) -> usize;
    /// Number of positions currently cached.
    fn cached_len(&self) -> usize;
    /// Highest contiguous written position + 1.
    fn written_len(&self) -> usize;
    /// Fallible cached-length update preserving `cached_len <= written_len <= max_seq`.
    fn try_set_cached_len(&mut self, len: usize) -> Result<(), KvError>;
    /// KV width per position (`n_kv_heads * head_dim`).
    fn kv_dim(&self) -> usize;
    /// Fallible store with append/overwrite/gap validation and no partial mutation.
    /// A looped model has `unique_blocks * loops` distinct KV layers.
    fn try_store(&mut self, layer: usize, pos: usize, k: &[f32], v: &[f32]) -> Result<(), KvError>;
    /// Fallible key read; invalid layer/position or unwritten data returns `Err`.
    fn try_key_at(&self, layer: usize, pos: usize) -> Result<&[f32], KvError>;
    /// Fallible value read; invalid layer/position or unwritten data returns `Err`.
    fn try_value_at(&self, layer: usize, pos: usize) -> Result<&[f32], KvError>;
    /// Drop all cached positions.
    fn reset(&mut self);
}

/// Contiguous KV cache for all KV layers (`unique_blocks * loops`), allocated
/// up front for `max_seq` positions.
///
/// Layout per layer: `[pos * kv_dim + kv_head * head_dim + d]`.
#[derive(Debug, Clone)]
pub struct KvCache {
    pub max_seq: usize,
    /// Number of positions currently cached.
    len: usize,
    /// Highest contiguous written position + 1.
    written_len: usize,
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
            written_len: 0,
            n_kv_heads: cfg.n_kv_heads,
            head_dim: cfg.head_dim,
            keys: vec![vec![0.0; per_block]; cfg.effective_depth()],
            values: vec![vec![0.0; per_block]; cfg.effective_depth()],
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

    pub fn reset(&mut self) {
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
        if layer >= self.keys.len() {
            return Err(KvError::ShapeMismatch(format!(
                "KV layer {layer} out of range for {} layers",
                self.keys.len()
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
        let start = pos * kv_dim;
        self.keys[layer][start..start + kv_dim].copy_from_slice(k);
        self.values[layer][start..start + kv_dim].copy_from_slice(v);
        if pos == self.written_len {
            self.written_len = pos + 1;
        }
        debug_assert!(self.len <= self.written_len && self.written_len <= self.max_seq);
        Ok(())
    }

    pub fn keys(&self, layer: usize) -> &[f32] {
        &self.keys[layer]
    }

    pub fn values(&self, layer: usize) -> &[f32] {
        &self.values[layer]
    }

    fn validate_read(&self, layer: usize, pos: usize) -> Result<usize, KvError> {
        let kv_dim = self.kv_dim();
        if layer >= self.keys.len() {
            return Err(KvError::ShapeMismatch(format!(
                "KV layer {layer} out of range for {} layers",
                self.keys.len()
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
        pos.checked_mul(kv_dim)
            .ok_or_else(|| KvError::Corrupt("KV position offset overflow".into()))
    }

    /// Fallible key read; invalid layer/position or unwritten data returns `Err`.
    pub fn try_key_at(&self, layer: usize, pos: usize) -> Result<&[f32], KvError> {
        let kv_dim = self.kv_dim();
        let start = self.validate_read(layer, pos)?;
        let end = start
            .checked_add(kv_dim)
            .ok_or_else(|| KvError::Corrupt("KV position offset overflow".into()))?;
        self.keys
            .get(layer)
            .and_then(|layer_keys| layer_keys.get(start..end))
            .ok_or_else(|| KvError::Corrupt("KV key storage is unavailable".into()))
    }

    /// Fallible value read; invalid layer/position or unwritten data returns `Err`.
    pub fn try_value_at(&self, layer: usize, pos: usize) -> Result<&[f32], KvError> {
        let kv_dim = self.kv_dim();
        let start = self.validate_read(layer, pos)?;
        let end = start
            .checked_add(kv_dim)
            .ok_or_else(|| KvError::Corrupt("KV position offset overflow".into()))?;
        self.values
            .get(layer)
            .and_then(|layer_values| layer_values.get(start..end))
            .ok_or_else(|| KvError::Corrupt("KV value storage is unavailable".into()))
    }
}

impl KvStore for KvCache {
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
        KvCache::try_set_cached_len(self, len)
    }

    fn kv_dim(&self) -> usize {
        self.kv_dim()
    }

    fn try_store(&mut self, layer: usize, pos: usize, k: &[f32], v: &[f32]) -> Result<(), KvError> {
        KvCache::try_store(self, layer, pos, k, v)
    }

    fn try_key_at(&self, layer: usize, pos: usize) -> Result<&[f32], KvError> {
        KvCache::try_key_at(self, layer, pos)
    }

    fn try_value_at(&self, layer: usize, pos: usize) -> Result<&[f32], KvError> {
        KvCache::try_value_at(self, layer, pos)
    }

    fn reset(&mut self) {
        KvCache::reset(self);
    }
}
