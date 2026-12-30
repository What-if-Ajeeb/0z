//! Continuous-batching scheduler with per-sequence paged KV caches and a
//! shared block-level prefix cache.
//!
//! Reference implementation: sequences are interleaved one token at a time on
//! a dedicated scheduler thread (model forward calls are still sequential, so
//! this is scheduler-level continuous batching; vectorized GPU batching is a
//! later kernel optimization).

use std::sync::{mpsc, Arc, Mutex};
use std::thread;

use zero_infer::{Engine, SamplerConfig};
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

struct Job {
    prompt: Vec<u32>,
    max_new: usize,
    eos: Option<u32>,
    reply: mpsc::Sender<Result<Generation, String>>,
}

/// Cloneable handle used by HTTP connection threads to submit requests.
#[derive(Clone)]
pub struct SchedulerHandle {
    tx: mpsc::Sender<Job>,
    stats: Arc<Mutex<SchedulerStats>>,
}

impl SchedulerHandle {
    /// Submit one generation request and block until the scheduler replies.
    pub fn generate(
        &self,
        prompt: Vec<u32>,
        max_new: usize,
        eos: Option<u32>,
    ) -> Result<Generation, String> {
        let (rtx, rrx) = mpsc::channel();
        self.tx
            .send(Job { prompt, max_new, eos, reply: rtx })
            .map_err(|_| "scheduler is not running".to_string())?;
        rrx.recv().map_err(|_| "scheduler dropped the request".to_string())?
    }

    pub fn stats(&self) -> SchedulerStats {
        self.stats.lock().unwrap().clone()
    }
}

struct Active {
    engine: Engine<PagedKvCache>,
    reply: mpsc::Sender<Result<Generation, String>>,
    logits: Vec<f32>,
    recent: Vec<u32>,
    out: Vec<u32>,
    max_new: usize,
    eos: Option<u32>,
    prefix_cache_hit_tokens: usize,
}

impl Active {
    fn finish(&self) -> Result<Generation, String> {
        Ok(Generation {
            tokens: self.out.clone(),
            prefix_cache_hit_tokens: self.prefix_cache_hit_tokens,
        })
    }
}

/// Spawn the scheduler thread and return its handle.
pub fn spawn_scheduler(
    model: Arc<Model>,
    sampler: SamplerConfig,
    cfg: SchedulerConfig,
) -> SchedulerHandle {
    let cfg = SchedulerConfig {
        block_size: cfg.block_size.max(1),
        max_active: cfg.max_active.max(1),
        ..cfg
    };
    let (tx, rx) = mpsc::channel::<Job>();
    let stats = Arc::new(Mutex::new(SchedulerStats::default()));
    let stats_thread = Arc::clone(&stats);
    let handle = thread::Builder::new()
        .name("0z-scheduler".into())
        .spawn(move || scheduler_loop(model, sampler, cfg, rx, stats_thread))
        .expect("failed to spawn 0z scheduler thread");
    drop(handle);
    SchedulerHandle { tx, stats }
}

fn bump<F: FnOnce(&mut SchedulerStats)>(stats: &Arc<Mutex<SchedulerStats>>, f: F) {
    f(&mut stats.lock().unwrap());
}

fn admit(
    job: Job,
    model: &Arc<Model>,
    sampler: &SamplerConfig,
    cfg: &SchedulerConfig,
    cache: &mut PrefixCache,
    stats: &Arc<Mutex<SchedulerStats>>,
) -> Result<Active, String> {
    let prompt = if job.prompt.is_empty() { vec![0u32] } else { job.prompt };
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
    if job.max_new == 0 {
        bump(stats, |s| s.admitted += 1);
        return Ok(Active {
            engine: Engine::from_shared_model_paged(Arc::clone(model), sampler.clone(), cfg.block_size),
            reply: job.reply,
            logits: Vec::new(),
            recent: Vec::new(),
            out: Vec::new(),
            max_new: 0,
            eos: job.eos,
            prefix_cache_hit_tokens: 0,
        });
    }

    let mut engine = Engine::from_shared_model_paged(Arc::clone(model), sampler.clone(), cfg.block_size);
    let mut prefix_cache_hit_tokens = 0usize;
    let mut hit_blocks = None;
    if cfg.prefix_cache_entries > 0 && cfg.prefix_cache_max_tokens > 0 {
        bump(stats, |s| s.prefix_lookups += 1);
        if let Some((plen, blocks)) = cache.lookup(&prompt, cfg.block_size) {
            prefix_cache_hit_tokens = plen;
            hit_blocks = Some(blocks);
            bump(stats, |s| {
                s.prefix_hits += 1;
                s.prefix_tokens_saved += plen as u64;
            });
        }
    }

    let logits = if let Some(blocks) = hit_blocks {
        engine.cache.import_blocks(&blocks).map_err(|e| e.to_string())?;
        if prefix_cache_hit_tokens < prompt.len() {
            engine
                .prefill(&prompt[prefix_cache_hit_tokens..])
                .map_err(|e| e.to_string())?
        } else {
            // Full prompt is cached: re-run the final token at its position to
            // obtain next-token logits (KV at that position is rewritten
            // identically).
            engine.cache.set_cached_len(prefix_cache_hit_tokens - 1);
            engine
                .step(prompt[prefix_cache_hit_tokens - 1])
                .map_err(|e| e.to_string())?
        }
    } else {
        engine.reset();
        engine.prefill(&prompt).map_err(|e| e.to_string())?
    };

    // Populate the prefix cache with complete blocks of this prompt's KV.
    let aligned = (prompt.len() / cfg.block_size) * cfg.block_size;
    if aligned >= cfg.block_size && cfg.prefix_cache_entries > 0 && cfg.prefix_cache_max_tokens > 0 {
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
        reply: job.reply,
        logits,
        recent,
        out: Vec::with_capacity(job.max_new),
        max_new: job.max_new,
        eos: job.eos,
        prefix_cache_hit_tokens,
    })
}

/// Run one decode tick for a sequence. Returns `Ok(true)` to keep it active,
/// `Ok(false)` when finished; replies are sent by the caller on completion.
fn step(active: &mut Active, stats: &Arc<Mutex<SchedulerStats>>) -> Result<bool, String> {
    if active.max_new == 0 || active.out.len() >= active.max_new {
        return Ok(false);
    }
    if active.engine.cache.cached_len() >= active.engine.cache.max_seq() {
        return Ok(false);
    }
    let tok = active.engine.sample_next(&active.logits, &active.recent);
    active.out.push(tok);
    bump(stats, |s| s.tokens_generated += 1);
    active.recent.push(tok);
    if active.recent.len() > 128 {
        let drop = active.recent.len() - 128;
        active.recent.drain(0..drop);
    }
    if active.out.len() >= active.max_new || Some(tok) == active.eos {
        return Ok(false);
    }
    // Mirror Engine::generate: advance the model with the sampled token for
    // the next token's logits (only needed when more tokens may follow).
    if active.engine.cache.cached_len() >= active.engine.cache.max_seq() {
        return Ok(false);
    }
    active.logits = active.engine.step(tok).map_err(|e| e.to_string())?;
    Ok(true)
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
                Ok(job) => {
                    let reply = job.reply.clone();
                    match admit(job, &model, &sampler, &cfg, &mut cache, &stats) {
                        Ok(seq) => active.push(seq),
                        Err(e) => {
                            bump(&stats, |s| s.failed += 1);
                            let _ = reply.send(Err(e));
                        }
                    }
                }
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
                Ok(job) => {
                    let reply = job.reply.clone();
                    match admit(job, &model, &sampler, &cfg, &mut cache, &stats) {
                        Ok(seq) => active.push(seq),
                        Err(e) => {
                            bump(&stats, |s| s.failed += 1);
                            let _ = reply.send(Err(e));
                        }
                    }
                }
                Err(_) => break,
            }
            continue;
        }

        // One continuous-batching tick: advance every active sequence by one
        // token in round-robin order; finished sequences reply and are dropped.
        let mut next = Vec::with_capacity(active.len());
        for mut seq in active.drain(..) {
            match step(&mut seq, &stats) {
                Ok(true) => next.push(seq),
                Ok(false) => {
                    let result = seq.finish();
                    bump(&stats, |s| s.completed += 1);
                    let _ = seq.reply.send(result);
                }
                Err(e) => {
                    bump(&stats, |s| s.failed += 1);
                    let _ = seq.reply.send(Err(e));
                }
            }
        }
        active = next;
    }
    // Wake any callers that are still waiting for a reply.
    for seq in active.drain(..) {
        let _ = seq.reply.send(Err("scheduler shut down".into()));
    }
}
