//! Continuous-batching scheduler with per-sequence paged KV caches and a
//! shared block-level prefix cache.
//!
//! Reference implementation: sequences are interleaved one token at a time on
//! a dedicated scheduler thread (model forward calls are still sequential, so
//! this is scheduler-level continuous batching; vectorized GPU batching is a
//! later kernel optimization).

use std::sync::{mpsc, Arc, Mutex};
use std::thread;

use zero_infer::{Engine, SamplerConfig, SamplerOverrides};
use zero_model::{KvStore, Model, PagedKvCache};

use crate::prefix::PrefixCache;

#[derive(Debug, Clone)]
pub struct SchedulerConfig {
    pub block_size: usize,
    pub max_active: usize,
    pub prefix_cache_entries: usize,
    pub prefix_cache_max_tokens: usize,
    pub max_new_limit: usize,
}

impl Default for SchedulerConfig {
    fn default() -> Self {
        SchedulerConfig {
            block_size: 16,
            max_active: 8,
            prefix_cache_entries: 64,
            prefix_cache_max_tokens: 262_144,
            max_new_limit: 4096,
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct SchedulerStats {
    pub admitted: u64,
    pub completed: u64,
    pub failed: u64,
    pub canceled: u64,
    pub tokens_generated: u64,
    pub prefix_lookups: u64,
    pub prefix_hits: u64,
    pub prefix_tokens_saved: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Generation {
    pub tokens: Vec<u32>,
    pub prefix_cache_hit_tokens: usize,
}

/// Incremental events emitted by a streaming scheduler request.
#[derive(Debug, Clone)]
pub enum StreamEvent {
    /// One newly sampled token.
    Token(u32),
    /// Request finished; carries the full generation record.
    Done(Generation),
    /// Request was rejected or failed.
    Error(String),
}

struct Job {
    prompt: Vec<u32>,
    max_new: usize,
    eos: Option<u32>,
    sampler: SamplerOverrides,
    events: mpsc::Sender<StreamEvent>,
}

/// Cloneable handle used by HTTP connection threads to submit requests.
#[derive(Clone)]
pub struct SchedulerHandle {
    tx: mpsc::Sender<Job>,
    stats: Arc<Mutex<SchedulerStats>>,
}

impl SchedulerHandle {
    /// Submit a generation request and return the stream-event receiver.
    /// Dropping the receiver cancels the request at the next token tick.
    pub fn submit(
        &self,
        prompt: Vec<u32>,
        max_new: usize,
        eos: Option<u32>,
    ) -> Result<mpsc::Receiver<StreamEvent>, String> {
        self.submit_with_sampler(prompt, max_new, eos, SamplerOverrides::default())
    }

    /// Submit a generation request with per-request sampling overrides.
    pub fn submit_with_sampler(
        &self,
        prompt: Vec<u32>,
        max_new: usize,
        eos: Option<u32>,
        sampler: SamplerOverrides,
    ) -> Result<mpsc::Receiver<StreamEvent>, String> {
        let (etx, erx) = mpsc::channel();
        self.tx
            .send(Job {
                prompt,
                max_new,
                eos,
                sampler,
                events: etx,
            })
            .map_err(|_| "scheduler is not running".to_string())?;
        Ok(erx)
    }

    /// Submit one generation request and block until the scheduler finishes.
    pub fn generate(
        &self,
        prompt: Vec<u32>,
        max_new: usize,
        eos: Option<u32>,
    ) -> Result<Generation, String> {
        self.generate_with_sampler(prompt, max_new, eos, SamplerOverrides::default())
    }

    pub fn generate_with_sampler(
        &self,
        prompt: Vec<u32>,
        max_new: usize,
        eos: Option<u32>,
        sampler: SamplerOverrides,
    ) -> Result<Generation, String> {
        let rx = self.submit_with_sampler(prompt, max_new, eos, sampler)?;
        loop {
            match rx.recv() {
                Ok(StreamEvent::Token(_)) => continue,
                Ok(StreamEvent::Done(gen)) => return Ok(gen),
                Ok(StreamEvent::Error(e)) => return Err(e),
                Err(_) => return Err("scheduler dropped the request".to_string()),
            }
        }
    }

    /// Submit one streaming request; `on_token` is called per sampled token.
    pub fn generate_stream<F: FnMut(u32)>(
        &self,
        prompt: Vec<u32>,
        max_new: usize,
        eos: Option<u32>,
        mut on_token: F,
    ) -> Result<Generation, String> {
        self.generate_stream_with_sampler(
            prompt,
            max_new,
            eos,
            SamplerOverrides::default(),
            &mut on_token,
        )
    }

    pub fn generate_stream_with_sampler<F: FnMut(u32)>(
        &self,
        prompt: Vec<u32>,
        max_new: usize,
        eos: Option<u32>,
        sampler: SamplerOverrides,
        mut on_token: F,
    ) -> Result<Generation, String> {
        let rx = self.submit_with_sampler(prompt, max_new, eos, sampler)?;
        loop {
            match rx.recv() {
                Ok(StreamEvent::Token(tok)) => on_token(tok),
                Ok(StreamEvent::Done(gen)) => return Ok(gen),
                Ok(StreamEvent::Error(e)) => return Err(e),
                Err(_) => return Err("scheduler dropped the request".to_string()),
            }
        }
    }

    pub fn stats(&self) -> SchedulerStats {
        self.stats
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone()
    }
}

struct Active {
    engine: Engine<PagedKvCache>,
    events: mpsc::Sender<StreamEvent>,
    logits: Vec<f32>,
    recent: Vec<u32>,
    out: Vec<u32>,
    max_new: usize,
    eos: Option<u32>,
    prefix_cache_hit_tokens: usize,
}

impl Active {
    fn finish(&self) -> Generation {
        Generation {
            tokens: self.out.clone(),
            prefix_cache_hit_tokens: self.prefix_cache_hit_tokens,
        }
    }
}

/// Spawn the scheduler thread, returning an error if the OS cannot create it.
pub fn try_spawn_scheduler(
    model: Arc<Model>,
    sampler: SamplerConfig,
    cfg: SchedulerConfig,
) -> std::io::Result<SchedulerHandle> {
    let cfg = SchedulerConfig {
        block_size: cfg.block_size.max(1),
        max_active: cfg.max_active.max(1),
        ..cfg
    };
    let (tx, rx) = mpsc::channel::<Job>();
    let stats = Arc::new(Mutex::new(SchedulerStats::default()));
    let stats_thread = Arc::clone(&stats);
    thread::Builder::new()
        .name("0z-scheduler".into())
        .spawn(move || scheduler_loop(model, sampler, cfg, rx, stats_thread))?;
    Ok(SchedulerHandle { tx, stats })
}

/// Spawn the scheduler thread and return its handle.
///
/// Panics only if the OS refuses to create the scheduler thread; callers that
/// need fallible startup should use [`try_spawn_scheduler`].
pub fn spawn_scheduler(
    model: Arc<Model>,
    sampler: SamplerConfig,
    cfg: SchedulerConfig,
) -> SchedulerHandle {
    try_spawn_scheduler(model, sampler, cfg).expect("failed to spawn 0z scheduler thread")
}

fn bump<F: FnOnce(&mut SchedulerStats)>(stats: &Arc<Mutex<SchedulerStats>>, f: F) {
    f(&mut stats
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner()));
}

/// Rewind a fully prefix-cached sequence by one token and re-run that final
/// prompt token to obtain next-token logits. Both the cached-length update and
/// the model step errors are propagated to the caller.
fn rewind_full_prefix_hit_into<C: KvStore>(
    engine: &mut Engine<C>,
    prompt: &[u32],
    prefix_cache_hit_tokens: usize,
    logits: &mut [f32],
) -> Result<(), String> {
    engine
        .cache
        .try_set_cached_len(prefix_cache_hit_tokens - 1)
        .map_err(|e| e.to_string())?;
    engine
        .step_into(prompt[prefix_cache_hit_tokens - 1], logits)
        .map_err(|e| e.to_string())
}

#[cfg(test)]
fn rewind_full_prefix_hit<C: KvStore>(
    engine: &mut Engine<C>,
    prompt: &[u32],
    prefix_cache_hit_tokens: usize,
) -> Result<Vec<f32>, String> {
    let mut logits = vec![0.0f32; engine.model.cfg.vocab_size as usize];
    rewind_full_prefix_hit_into(engine, prompt, prefix_cache_hit_tokens, &mut logits)?;
    Ok(logits)
}

fn admit(
    job: Job,
    model: &Arc<Model>,
    base_sampler: &SamplerConfig,
    cfg: &SchedulerConfig,
    cache: &mut PrefixCache,
    stats: &Arc<Mutex<SchedulerStats>>,
) -> Result<Active, String> {
    let prompt = if job.prompt.is_empty() {
        vec![if model.cfg.vocab_size > 256 {
            256u32
        } else {
            0u32
        }]
    } else {
        job.prompt
    };
    if job.max_new > cfg.max_new_limit {
        return Err(format!(
            "max_new {} exceeds limit {}",
            job.max_new, cfg.max_new_limit
        ));
    }
    for &t in &prompt {
        if t >= model.cfg.vocab_size {
            return Err(format!("token {t} >= vocab_size {}", model.cfg.vocab_size));
        }
    }
    if let Some(eos) = job.eos {
        if eos >= model.cfg.vocab_size {
            return Err(format!(
                "eos token {eos} >= vocab_size {}",
                model.cfg.vocab_size
            ));
        }
    }
    let sampler = job.sampler.apply(base_sampler);
    sampler.validate()?;
    if job.max_new == 0 {
        bump(stats, |s| s.admitted += 1);
        return Ok(Active {
            engine: Engine::from_shared_model_paged(Arc::clone(model), sampler, cfg.block_size),
            events: job.events,
            logits: Vec::new(),
            recent: Vec::new(),
            out: Vec::new(),
            max_new: 0,
            eos: job.eos,
            prefix_cache_hit_tokens: 0,
        });
    }

    let mut engine = Engine::from_shared_model_paged(Arc::clone(model), sampler, cfg.block_size);
    let mut prefix_cache_hit_tokens = 0usize;
    let mut hit_blocks = None;
    if cfg.prefix_cache_entries > 0 && cfg.prefix_cache_max_tokens > 0 {
        bump(stats, |s| s.prefix_lookups += 1);
        if let Some((plen, blocks)) = cache.lookup(&prompt, cfg.block_size) {
            prefix_cache_hit_tokens = plen;
            hit_blocks = Some(blocks);
        }
    }

    let mut logits = vec![0.0f32; model.cfg.vocab_size as usize];
    if let Some(blocks) = hit_blocks {
        engine
            .cache
            .import_blocks(&blocks)
            .map_err(|e| e.to_string())?;
        bump(stats, |s| {
            s.prefix_hits += 1;
            s.prefix_tokens_saved += prefix_cache_hit_tokens as u64;
        });
        if prefix_cache_hit_tokens < prompt.len() {
            engine
                .prefill_into(&prompt[prefix_cache_hit_tokens..], &mut logits)
                .map_err(|e| e.to_string())?;
        } else {
            // Full prompt is cached: re-run the final token at its position to
            // obtain next-token logits (KV at that position is rewritten
            // identically).
            rewind_full_prefix_hit_into(
                &mut engine,
                &prompt,
                prefix_cache_hit_tokens,
                &mut logits,
            )?;
        }
    } else {
        engine.reset();
        engine
            .prefill_into(&prompt, &mut logits)
            .map_err(|e| e.to_string())?;
    }

    // Populate the prefix cache with complete blocks of this prompt's KV.
    let aligned = (prompt.len() / cfg.block_size) * cfg.block_size;
    if aligned >= cfg.block_size && cfg.prefix_cache_entries > 0 && cfg.prefix_cache_max_tokens > 0
    {
        if let Ok(blocks) = engine.cache.export_blocks(aligned) {
            let _ = cache.insert(&prompt[..aligned], blocks);
        }
    }

    let mut recent = prompt;
    if recent.len() > 128 {
        let drop = recent.len() - 128;
        recent.drain(0..drop);
    }

    bump(stats, |s| s.admitted += 1);
    Ok(Active {
        engine,
        events: job.events,
        logits,
        recent,
        out: Vec::with_capacity(job.max_new),
        max_new: job.max_new,
        eos: job.eos,
        prefix_cache_hit_tokens,
    })
}

enum Tick {
    Continue,
    Done,
    Canceled,
}

/// Run one decode tick for a sequence.
fn step(active: &mut Active, stats: &Arc<Mutex<SchedulerStats>>) -> Result<Tick, String> {
    if active.max_new == 0 || active.out.len() >= active.max_new {
        return Ok(Tick::Done);
    }
    if active.engine.cache.cached_len() >= active.engine.cache.max_seq() {
        return Ok(Tick::Done);
    }
    let tok = active.engine.sample_next(&active.logits, &active.recent);
    active.out.push(tok);
    bump(stats, |s| s.tokens_generated += 1);
    active.recent.push(tok);
    if active.recent.len() > 128 {
        let drop = active.recent.len() - 128;
        active.recent.drain(0..drop);
    }
    // Stream the token; if the receiver is gone, the client disconnected and
    // the sequence is canceled immediately.
    if active.events.send(StreamEvent::Token(tok)).is_err() {
        return Ok(Tick::Canceled);
    }
    if active.out.len() >= active.max_new || Some(tok) == active.eos {
        return Ok(Tick::Done);
    }
    // Mirror Engine::generate: advance the model with the sampled token for
    // the next token's logits (only needed when more tokens may follow).
    if active.engine.cache.cached_len() >= active.engine.cache.max_seq() {
        return Ok(Tick::Done);
    }
    {
        let Active { engine, logits, .. } = active;
        engine.step_into(tok, logits).map_err(|e| e.to_string())?;
    }
    Ok(Tick::Continue)
}

fn handle_job(
    job: Job,
    model: &Arc<Model>,
    sampler: &SamplerConfig,
    cfg: &SchedulerConfig,
    cache: &mut PrefixCache,
    stats: &Arc<Mutex<SchedulerStats>>,
    active: &mut Vec<Active>,
) {
    let events = job.events.clone();
    match admit(job, model, sampler, cfg, cache, stats) {
        Ok(seq) => active.push(seq),
        Err(e) => {
            bump(stats, |s| s.failed += 1);
            let _ = events.send(StreamEvent::Error(e));
        }
    }
}

fn scheduler_loop(
    model: Arc<Model>,
    sampler: SamplerConfig,
    cfg: SchedulerConfig,
    rx: mpsc::Receiver<Job>,
    stats: Arc<Mutex<SchedulerStats>>,
) {
    let mut cache = PrefixCache::new(cfg.prefix_cache_entries, cfg.prefix_cache_max_tokens);
    let mut active: Vec<Active> = Vec::new();
    let mut disconnected = false;

    loop {
        // Admit queued work up to the concurrency limit.
        while active.len() < cfg.max_active && !disconnected {
            match rx.try_recv() {
                Ok(job) => handle_job(job, &model, &sampler, &cfg, &mut cache, &stats, &mut active),
                Err(mpsc::TryRecvError::Empty) => break,
                Err(mpsc::TryRecvError::Disconnected) => {
                    disconnected = true;
                    break;
                }
            }
        }

        if active.is_empty() {
            if disconnected {
                break;
            }
            // Block until a request arrives instead of busy-spinning.
            match rx.recv() {
                Ok(job) => handle_job(job, &model, &sampler, &cfg, &mut cache, &stats, &mut active),
                Err(_) => break,
            }
            continue;
        }

        // One continuous-batching tick: advance every active sequence by one
        // token in round-robin order; finished sequences reply and are dropped.
        let mut next = Vec::with_capacity(active.len());
        for mut seq in active.drain(..) {
            match step(&mut seq, &stats) {
                Ok(Tick::Continue) => next.push(seq),
                Ok(Tick::Done) => {
                    let result = seq.finish();
                    // Count completion before delivering Done so callers that
                    // read stats immediately after Done always observe it. If
                    // the receiver hung up in between, reclassify as canceled.
                    bump(&stats, |s| s.completed += 1);
                    if seq.events.send(StreamEvent::Done(result)).is_err() {
                        bump(&stats, |s| {
                            s.completed = s.completed.saturating_sub(1);
                            s.canceled += 1;
                        });
                    }
                }
                Ok(Tick::Canceled) => {
                    bump(&stats, |s| s.canceled += 1);
                }
                Err(e) => {
                    bump(&stats, |s| s.failed += 1);
                    let _ = seq.events.send(StreamEvent::Error(e));
                }
            }
        }
        active = next;
    }
    // Wake any callers that are still waiting for a reply.
    for seq in active.drain(..) {
        let _ = seq
            .events
            .send(StreamEvent::Error("scheduler shut down".into()));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use zero_core::{ModelConfig, Rng};
    use zero_model::{KvCache, KvError, KvStore, Weights};

    struct FailSetLenCache {
        inner: KvCache,
    }

    impl FailSetLenCache {
        fn new(inner: KvCache) -> Self {
            Self { inner }
        }
    }

    impl KvStore for FailSetLenCache {
        fn max_seq(&self) -> usize {
            self.inner.max_seq()
        }

        fn cached_len(&self) -> usize {
            self.inner.cached_len()
        }

        fn written_len(&self) -> usize {
            self.inner.written_len()
        }

        fn try_set_cached_len(&mut self, len: usize) -> Result<(), KvError> {
            Err(KvError::OutOfOrder {
                pos: len,
                written_len: self.inner.written_len(),
            })
        }

        fn kv_dim(&self) -> usize {
            self.inner.kv_dim()
        }

        fn try_store(
            &mut self,
            layer: usize,
            pos: usize,
            k: &[f32],
            v: &[f32],
        ) -> Result<(), KvError> {
            self.inner.try_store(layer, pos, k, v)
        }

        fn try_key_at(&self, layer: usize, pos: usize) -> Result<&[f32], KvError> {
            KvStore::try_key_at(&self.inner, layer, pos)
        }

        fn try_value_at(&self, layer: usize, pos: usize) -> Result<&[f32], KvError> {
            KvStore::try_value_at(&self.inner, layer, pos)
        }

        fn reset(&mut self) {
            self.inner.reset();
        }
    }

    #[test]
    fn full_prefix_hit_cached_len_error_propagates() {
        let cfg = ModelConfig::from_toml_str(include_str!("../../../configs/model/0z-demo.toml"))
            .unwrap();
        let mut rng = Rng::new(97);
        let weights = Weights::random(&cfg, &mut rng);
        let model = Model::new(cfg, weights);
        let cache = FailSetLenCache::new(KvCache::new(&model.cfg));
        let mut engine = Engine::with_cache(model, SamplerConfig::default(), cache);
        let prompt = [1u32, 2, 3, 4];

        let err = rewind_full_prefix_hit(&mut engine, &prompt, prompt.len()).unwrap_err();
        assert!(err.contains("out of order"), "unexpected error: {err}");
        // The failed cached-length update prevented any step/store work.
        assert_eq!(engine.cache.cached_len(), 0);
        assert_eq!(engine.cache.written_len(), 0);
    }
}
