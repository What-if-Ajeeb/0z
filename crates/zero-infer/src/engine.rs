use std::sync::Arc;

use zero_core::Rng;
use zero_model::{KvCache, KvStore, Model, ModelError, PagedKvCache};

use crate::sampler::{sample, SamplerConfig};

/// Stateful generation engine around a shared `Model` + KV store (contiguous
/// [`KvCache`] by default, or paged [`PagedKvCache`] via `new_paged`).
///
/// The model is stored as `Arc<Model>` so a serving scheduler can create many
/// per-request sequence states without copying weights.
pub struct Engine<C: KvStore = KvCache> {
    pub model: Arc<Model>,
    pub cache: C,
    pub sampler: SamplerConfig,
    rng: Rng,
}

impl Engine<KvCache> {
    pub fn new(model: Model, sampler: SamplerConfig) -> Self {
        Self::from_shared_model(Arc::new(model), sampler)
    }

    pub fn from_shared_model(model: Arc<Model>, sampler: SamplerConfig) -> Self {
        let cache = KvCache::new(&model.cfg);
        Engine::with_shared_cache(model, sampler, cache)
    }

    /// Engine backed by a paged KV cache with the given page size.
    pub fn new_paged(
        model: Model,
        sampler: SamplerConfig,
        block_size: usize,
    ) -> Engine<PagedKvCache> {
        Self::from_shared_model_paged(Arc::new(model), sampler, block_size)
    }

    pub fn from_shared_model_paged(
        model: Arc<Model>,
        sampler: SamplerConfig,
        block_size: usize,
    ) -> Engine<PagedKvCache> {
        let cache = PagedKvCache::new(&model.cfg, block_size);
        Engine::with_shared_cache(model, sampler, cache)
    }
}

impl<C: KvStore> Engine<C> {
    pub fn with_cache(model: Model, sampler: SamplerConfig, cache: C) -> Self {
        Engine::with_shared_cache(Arc::new(model), sampler, cache)
    }

    pub fn with_shared_cache(model: Arc<Model>, sampler: SamplerConfig, cache: C) -> Self {
        let rng = Rng::new(sampler.seed);
        Engine {
            model,
            cache,
            sampler,
            rng,
        }
    }

    pub fn reset(&mut self) {
        self.cache.reset();
    }

    /// Replace the sampler and reset the RNG to its configured seed. Used by
    /// workers serving per-request sampling overrides so seeded output matches
    /// a fresh per-request engine.
    pub fn set_sampler(&mut self, sampler: SamplerConfig) {
        self.rng = Rng::new(sampler.seed);
        self.sampler = sampler;
    }

    /// Consume one RNG step so a decode worker can resume the RNG stream after
    /// the prefill worker sampled the first token (stochastic sampling always
    /// consumes exactly one RNG step; greedy consumes none).
    pub fn advance_rng_one(&mut self) {
        let _ = self.rng.next_u64();
    }

    /// Run all prompt tokens and return logits for the last prompt token.
    /// Earlier prompt tokens update the KV cache without running the LM head.
    pub fn prefill(&mut self, prompt: &[u32]) -> Result<Vec<f32>, ModelError> {
        let mut logits = Vec::new();
        for (i, &tok) in prompt.iter().enumerate() {
            let pos = self.cache.cached_len();
            if i + 1 == prompt.len() {
                logits = self.model.forward_token(tok, &mut self.cache, pos)?;
            } else {
                self.model
                    .forward_token_no_logits(tok, &mut self.cache, pos)?;
            }
            self.cache.try_set_cached_len(pos + 1)?;
        }
        Ok(logits)
    }

    /// Run one more token and return its logits.
    pub fn step(&mut self, token: u32) -> Result<Vec<f32>, ModelError> {
        let pos = self.cache.cached_len();
        let logits = self.model.forward_token(token, &mut self.cache, pos)?;
        self.cache.try_set_cached_len(pos + 1)?;
        Ok(logits)
    }

    /// Sample one token from `logits` using this engine's sampler state.
    /// Returns the token id; used by prefill workers for the first token.
    pub fn sample_next(&mut self, logits: &[f32], recent: &[u32]) -> u32 {
        sample(logits, recent, &self.sampler, &mut self.rng)
    }

    /// Generate up to `max_new` tokens after `prompt`.
    ///
    /// Stops early on `eos` (if given) or when the context is full.
    /// `on_token` is called for every generated token (streaming).
    pub fn generate<F: FnMut(u32)>(
        &mut self,
        prompt: &[u32],
        max_new: usize,
        eos: Option<u32>,
        mut on_token: F,
    ) -> Result<Vec<u32>, ModelError> {
        self.reset();
        if max_new == 0 {
            return Ok(Vec::new());
        }
        // Empty prompts are treated as BOS (matching `encode_prompt("")`)
        // rather than NUL byte token 0.
        let fallback_bos;
        let prompt = if prompt.is_empty() {
            fallback_bos = [if self.model.cfg.vocab_size > 256 {
                256u32
            } else {
                0u32
            }];
            &fallback_bos[..]
        } else {
            prompt
        };
        let mut logits = self.prefill(prompt)?;
        let mut recent: Vec<u32> = prompt.to_vec();
        if recent.len() > 128 {
            let drop = recent.len() - 128;
            recent.drain(0..drop);
        }
        let mut out = Vec::with_capacity(max_new);

        for i in 0..max_new {
            if self.cache.cached_len() >= self.cache.max_seq() {
                break;
            }
            let tok = sample(&logits, &recent, &self.sampler, &mut self.rng);
            out.push(tok);
            recent.push(tok);
            if recent.len() > 128 {
                let drop = recent.len() - 128;
                recent.drain(0..drop);
            }
            on_token(tok);
            if Some(tok) == eos {
                break;
            }
            if i + 1 == max_new {
                break;
            }
            if self.cache.cached_len() >= self.cache.max_seq() {
                break;
            }
            logits = self.step(tok)?;
        }
        Ok(out)
    }
}
