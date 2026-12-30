use zero_core::Rng;
use zero_model::{KvCache, Model, ModelError};

use crate::sampler::{sample, SamplerConfig};

/// Stateful generation engine around a `Model` + `KvCache`.
pub struct Engine {
    pub model: Model,
    pub cache: KvCache,
    pub sampler: SamplerConfig,
    rng: Rng,
}

impl Engine {
    pub fn new(model: Model, sampler: SamplerConfig) -> Self {
        let cache = KvCache::new(&model.cfg);
        let rng = Rng::new(sampler.seed);
        Engine { model, cache, sampler, rng }
    }

    pub fn reset(&mut self) {
        self.cache.reset();
    }

    /// Run all prompt tokens and return logits for the last prompt token.
    pub fn prefill(&mut self, prompt: &[u32]) -> Result<Vec<f32>, ModelError> {
        let mut logits = Vec::new();
        for &tok in prompt {
            let pos = self.cache.len;
            logits = self.model.forward_token(tok, &mut self.cache, pos)?;
            self.cache.len += 1;
        }
        Ok(logits)
    }

    /// Run one more token and return its logits.
    pub fn step(&mut self, token: u32) -> Result<Vec<f32>, ModelError> {
        let pos = self.cache.len;
        let logits = self.model.forward_token(token, &mut self.cache, pos)?;
        self.cache.len += 1;
        Ok(logits)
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
        let prompt = if prompt.is_empty() { &[0u32][..] } else { prompt };
        let mut logits = self.prefill(prompt)?;
        let mut recent: Vec<u32> = prompt.to_vec();
        let mut out = Vec::with_capacity(max_new);

        for _ in 0..max_new {
            if self.cache.len >= self.cache.max_seq {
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
            logits = self.step(tok)?;
        }
        Ok(out)
    }
}
