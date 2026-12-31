//! Block-level prefix cache map: token prefix (multiple of `block_size`) ->
//! exported `KvBlock`s. Bounded by entry count and total cached tokens (LRU).

use std::collections::{HashMap, VecDeque};

use zero_model::KvBlock;

pub struct PrefixCache {
    max_entries: usize,
    max_tokens: usize,
    entries: HashMap<Vec<u32>, Vec<KvBlock>>,
    order: VecDeque<Vec<u32>>,
    total_tokens: usize,
}

impl PrefixCache {
    pub fn new(max_entries: usize, max_tokens: usize) -> Self {
        PrefixCache {
            max_entries,
            max_tokens,
            entries: HashMap::new(),
            order: VecDeque::new(),
            total_tokens: 0,
        }
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn total_tokens(&self) -> usize {
        self.total_tokens
    }

    /// Longest cached full-block prefix of `prompt`. Returns
    /// `(prefix_token_len, blocks)` with `prefix_token_len % block_size == 0`.
    pub fn lookup(&mut self, prompt: &[u32], block_size: usize) -> Option<(usize, Vec<KvBlock>)> {
        if block_size == 0 || self.entries.is_empty() {
            return None;
        }
        let max_blocks = prompt.len() / block_size;
        for nblocks in (1..=max_blocks).rev() {
            let plen = nblocks * block_size;
            let key = &prompt[..plen];
            if let Some(blocks) = self.entries.get(key).cloned() {
                // Refresh recency so eviction is actually LRU rather than FIFO.
                if let Some(pos) = self.order.iter().position(|k| k.as_slice() == key) {
                    if let Some(touched) = self.order.remove(pos) {
                        self.order.push_back(touched);
                    }
                }
                return Some((plen, blocks));
            }
        }
        None
    }

    /// Insert a prefix's full blocks. `prefix.len()` must be a positive
    /// multiple of the block size; existing keys are kept as-is.
    pub fn insert(&mut self, prefix: &[u32], blocks: Vec<KvBlock>) -> bool {
        if self.max_entries == 0 || self.max_tokens == 0 {
            return false;
        }
        if prefix.is_empty() || prefix.len() > self.max_tokens {
            return false;
        }
        let key = prefix.to_vec();
        if self.entries.contains_key(&key) {
            return false;
        }
        while self.order.len() >= self.max_entries
            || self.total_tokens + key.len() > self.max_tokens
        {
            let Some(old) = self.order.pop_front() else {
                break;
            };
            if let Some(removed) = self.entries.remove(&old) {
                let _ = removed;
                self.total_tokens -= old.len();
            }
        }
        self.total_tokens += key.len();
        self.entries.insert(key.clone(), blocks);
        self.order.push_back(key);
        true
    }

    pub fn clear(&mut self) {
        self.entries.clear();
        self.order.clear();
        self.total_tokens = 0;
    }
}

#[cfg(test)]
#[path = "prefix_tests.rs"]
mod tests;
