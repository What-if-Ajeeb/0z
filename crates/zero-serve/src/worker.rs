//! Prefill and decode workers over a `KvTransport`.

use std::fmt;
use std::sync::Arc;

use zero_infer::{Engine, SamplerConfig};
use zero_model::{KvBlock, KvError, KvStore, Model, ModelError, PagedKvCache};

use crate::protocol::{validate_transfer, KvHandle, TransportError};
use crate::transport::KvTransport;

#[derive(Debug)]
pub enum ServeError {
    Model(ModelError),
    Kv(KvError),
    Transport(TransportError),
    Invalid(String),
}

impl fmt::Display for ServeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ServeError::Model(e) => write!(f, "model error: {e}"),
            ServeError::Kv(e) => write!(f, "kv error: {e}"),
            ServeError::Transport(e) => write!(f, "transport error: {e}"),
            ServeError::Invalid(m) => write!(f, "invalid request: {m}"),
        }
    }
}

impl std::error::Error for ServeError {}

impl From<ModelError> for ServeError {
    fn from(e: ModelError) -> Self {
        ServeError::Model(e)
    }
}

impl From<KvError> for ServeError {
    fn from(e: KvError) -> Self {
        ServeError::Kv(e)
    }
}

impl From<TransportError> for ServeError {
    fn from(e: TransportError) -> Self {
        ServeError::Transport(e)
    }
}

/// Result of a prefill handoff. The router forwards `handle`, `first_token`
/// and `context_tail` to a decode worker.
#[derive(Debug, Clone)]
pub struct PrefillResult {
    pub handle: KvHandle,
    pub first_token: u32,
    /// Last up-to-128 prompt tokens for sampler repetition penalty continuity.
    pub context_tail: Vec<u32>,
}

/// Runs the prefill phase and exports prompt KV blocks.
pub struct PrefillWorker<T: KvTransport> {
    pub engine: Engine<PagedKvCache>,
    pub transport: T,
    pub block_size: usize,
    logits: Vec<f32>,
}

impl<T: KvTransport> PrefillWorker<T> {
    pub fn new(
        model: Model,
        sampler: zero_infer::SamplerConfig,
        block_size: usize,
        transport: T,
    ) -> Self {
        Self::new_shared(Arc::new(model), sampler, block_size, transport)
    }

    /// Same as [`PrefillWorker::new`] but shares an existing model via `Arc`.
    pub fn new_shared(
        model: Arc<Model>,
        sampler: zero_infer::SamplerConfig,
        block_size: usize,
        transport: T,
    ) -> Self {
        let vocab_size = model.cfg.vocab_size as usize;
        let engine = Engine::from_shared_model_paged(model, sampler, block_size);
        PrefillWorker {
            engine,
            transport,
            block_size,
            logits: vec![0.0f32; vocab_size],
        }
    }

    /// Prefill `prompt`, sample the first token, export the prompt KV blocks
    /// and send them over the transport under `request_id`.
    pub fn prefill_and_handoff(
        &mut self,
        request_id: u64,
        prompt: &[u32],
    ) -> Result<PrefillResult, ServeError> {
        let sampler = self.engine.sampler.clone();
        self.prefill_and_handoff_with_sampler(request_id, prompt, &sampler)
    }

    /// Prefill using a per-request sampler configuration (and matching RNG
    /// seed). The worker's persistent engine RNG is reset for the request so
    /// seeded output matches a fresh single-request engine.
    pub fn prefill_and_handoff_with_sampler(
        &mut self,
        request_id: u64,
        prompt: &[u32],
        sampler: &SamplerConfig,
    ) -> Result<PrefillResult, ServeError> {
        if prompt.is_empty() {
            return Err(ServeError::Invalid("prompt must be non-empty".into()));
        }
        sampler.validate().map_err(ServeError::Invalid)?;
        self.engine.set_sampler(sampler.clone());
        self.engine.reset();
        self.engine.prefill_into(prompt, &mut self.logits)?;
        let tail_start = prompt.len().saturating_sub(128);
        let context_tail = prompt[tail_start..].to_vec();
        // Repetition penalty uses the same last-128 prompt tail as the local
        // scheduler / single engine (not the full untrimmed prompt).
        let first_token = self.engine.sample_next(&self.logits, &context_tail);
        let blocks: Vec<KvBlock> = self.engine.cache.export_blocks(prompt.len())?;
        let handle = KvHandle::for_model(
            &self.engine.model.cfg,
            request_id,
            prompt.len(),
            self.block_size,
        );
        validate_transfer(&handle, &blocks)?;
        self.transport.send_blocks(&handle, blocks)?;
        Ok(PrefillResult {
            handle,
            first_token,
            context_tail,
        })
    }
}

/// Request passed from the router to a decode worker.
#[derive(Debug, Clone)]
pub struct DecodeRequest {
    pub handle: KvHandle,
    pub first_token: u32,
    /// Total tokens to return including `first_token`.
    pub max_new: usize,
    pub eos: Option<u32>,
    /// Prompt tail from `PrefillResult::context_tail` (repetition penalty).
    pub context_tail: Vec<u32>,
}

#[derive(Debug, Clone)]
pub struct DecodeResult {
    pub request_id: u64,
    pub tokens: Vec<u32>,
}

/// Runs the decode phase after importing KV blocks.
pub struct DecodeWorker<T: KvTransport> {
    pub engine: Engine<PagedKvCache>,
    pub transport: T,
    logits: Vec<f32>,
}

impl<T: KvTransport> DecodeWorker<T> {
    pub fn new(
        model: Model,
        sampler: zero_infer::SamplerConfig,
        block_size: usize,
        transport: T,
    ) -> Self {
        Self::new_shared(Arc::new(model), sampler, block_size, transport)
    }

    /// Same as [`DecodeWorker::new`] but shares an existing model via `Arc`.
    pub fn new_shared(
        model: Arc<Model>,
        sampler: zero_infer::SamplerConfig,
        block_size: usize,
        transport: T,
    ) -> Self {
        let vocab_size = model.cfg.vocab_size as usize;
        let engine = Engine::from_shared_model_paged(model, sampler, block_size);
        DecodeWorker {
            engine,
            transport,
            logits: vec![0.0f32; vocab_size],
        }
    }

    /// Receive/import prompt KV and stream up to `max_new` tokens.
    pub fn decode<F: FnMut(u32)>(
        &mut self,
        req: &DecodeRequest,
        on_token: F,
    ) -> Result<DecodeResult, ServeError> {
        let sampler = self.engine.sampler.clone();
        self.decode_with_sampler(req, &sampler, on_token)
    }

    /// Decode using a per-request sampler configuration. The RNG is seeded
    /// from the sampler and advanced by the first-token draw made by the
    /// prefill worker, preserving seeded parity with a single engine.
    pub fn decode_with_sampler<F: FnMut(u32)>(
        &mut self,
        req: &DecodeRequest,
        sampler: &SamplerConfig,
        mut on_token: F,
    ) -> Result<DecodeResult, ServeError> {
        self.decode_controlled_with_sampler(req, sampler, |tok| {
            on_token(tok);
            true
        })
    }

    /// Like [`DecodeWorker::decode`], but `on_token` returns `false` to stop
    /// generation early (used by streaming RPC when the consumer disconnects).
    /// The returned `DecodeResult` contains tokens emitted so far.
    pub fn decode_controlled<F: FnMut(u32) -> bool>(
        &mut self,
        req: &DecodeRequest,
        on_token: F,
    ) -> Result<DecodeResult, ServeError> {
        let sampler = self.engine.sampler.clone();
        self.decode_controlled_with_sampler(req, &sampler, on_token)
    }

    pub fn decode_controlled_with_sampler<F: FnMut(u32) -> bool>(
        &mut self,
        req: &DecodeRequest,
        sampler: &SamplerConfig,
        mut on_token: F,
    ) -> Result<DecodeResult, ServeError> {
        sampler.validate().map_err(ServeError::Invalid)?;
        let vocab_size = self.engine.model.cfg.vocab_size;
        if req.first_token >= vocab_size {
            return Err(ServeError::Invalid(format!(
                "first_token {} >= vocab_size {}",
                req.first_token, vocab_size
            )));
        }
        if let Some(eos) = req.eos {
            if eos >= vocab_size {
                return Err(ServeError::Invalid(format!(
                    "eos token {} >= vocab_size {}",
                    eos, vocab_size
                )));
            }
        }
        let blocks = self.transport.recv_blocks(&req.handle)?;
        validate_transfer(&req.handle, &blocks)?;
        self.engine.reset();
        self.engine.cache.import_blocks(&blocks)?;
        self.engine.set_sampler(sampler.clone());
        // The prefill worker already drew the first token; stochastic sampling
        // consumes exactly one RNG step (greedy consumes none).
        if sampler.temperature > 0.0 {
            self.engine.advance_rng_one();
        }

        let mut tokens = Vec::new();
        // Match Engine::generate: an empty context limit or max_new == 0
        // returns no tokens at all.
        if req.max_new == 0 || self.engine.cache.cached_len() >= self.engine.cache.max_seq() {
            return Ok(DecodeResult {
                request_id: req.handle.request_id,
                tokens,
            });
        }

        let first = req.first_token;
        tokens.push(first);
        if !on_token(first) {
            return Ok(DecodeResult {
                request_id: req.handle.request_id,
                tokens,
            });
        }
        if req.max_new == 1 || Some(first) == req.eos {
            return Ok(DecodeResult {
                request_id: req.handle.request_id,
                tokens,
            });
        }
        // Context is now full after emitting the first token: cannot step, so
        // stop exactly like a single engine would.
        if self.engine.cache.cached_len() >= self.engine.cache.max_seq() {
            return Ok(DecodeResult {
                request_id: req.handle.request_id,
                tokens,
            });
        }

        // Single engine recent buffer after first token: (prompt + first)
        // trimmed to the last 128 tokens.
        let mut recent = req.context_tail.clone();
        recent.push(first);
        if recent.len() > 128 {
            let drop = recent.len() - 128;
            recent.drain(0..drop);
        }

        // Feed the first token into the KV cache to get logits for token #2.
        self.engine.step_into(first, &mut self.logits)?;
        while tokens.len() < req.max_new {
            if self.engine.cache.cached_len() >= self.engine.cache.max_seq() {
                break;
            }
            let tok = self.engine.sample_next(&self.logits, &recent);
            tokens.push(tok);
            recent.push(tok);
            if recent.len() > 128 {
                let drop = recent.len() - 128;
                recent.drain(0..drop);
            }
            if !on_token(tok) {
                break;
            }
            if Some(tok) == req.eos {
                break;
            }
            // If we already collected enough tokens, skip the extra step.
            if tokens.len() >= req.max_new {
                break;
            }
            if self.engine.cache.cached_len() >= self.engine.cache.max_seq() {
                break;
            }
            self.engine.step_into(tok, &mut self.logits)?;
        }
        Ok(DecodeResult {
            request_id: req.handle.request_id,
            tokens,
        })
    }
}
