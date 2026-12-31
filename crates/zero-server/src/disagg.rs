//! Router backend that dispatches generation across pools of remote prefill
//! and decode worker services over TCP (`zero-serve` RPC).
//!
//! Replica selection uses least in-flight requests with round-robin tie-break
//! so concurrent traffic is spread across identical workers.

use std::net::SocketAddr;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Mutex, MutexGuard};

use zero_infer::SamplerOverrides;
use zero_serve::{DecodeClient, DecodeRequest, PrefillClient};

use crate::scheduler::{Generation, SchedulerStats};

struct Replica<C> {
    client: C,
    inflight: AtomicUsize,
}

struct Pool<C> {
    replicas: Vec<Replica<C>>,
    state: Mutex<usize>,
}

struct LoadGuard<'a>(&'a AtomicUsize);

impl Drop for LoadGuard<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::SeqCst);
    }
}

impl<C> Pool<C> {
    fn new(clients: Vec<C>) -> Self {
        Pool {
            replicas: clients
                .into_iter()
                .map(|client| Replica {
                    client,
                    inflight: AtomicUsize::new(0),
                })
                .collect(),
            state: Mutex::new(0),
        }
    }

    fn len(&self) -> usize {
        self.replicas.len()
    }

    fn loads(&self) -> Vec<usize> {
        self.replicas
            .iter()
            .map(|r| r.inflight.load(Ordering::Relaxed))
            .collect()
    }

    /// Select the least-loaded replica (ties broken by round-robin cursor) and
    /// bump its in-flight count until the returned guard is dropped.
    fn pick(&self) -> (&C, LoadGuard<'_>) {
        let mut cursor: MutexGuard<'_, usize> = self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let n = self.replicas.len();
        let start = *cursor % n;
        *cursor = cursor.wrapping_add(1);
        let mut best = start;
        let mut best_load = usize::MAX;
        for k in 0..n {
            let idx = (start + k) % n;
            let load = self.replicas[idx].inflight.load(Ordering::Relaxed);
            if load < best_load {
                best = idx;
                best_load = load;
            }
        }
        drop(cursor);
        let replica = &self.replicas[best];
        replica.inflight.fetch_add(1, Ordering::SeqCst);
        (&replica.client, LoadGuard(&replica.inflight))
    }
}

/// Client-side router for pools of remote prefill and decode services.
pub struct DisaggRouter {
    prefill: Pool<PrefillClient>,
    decode: Pool<DecodeClient>,
    next_id: AtomicU64,
    stats: Mutex<SchedulerStats>,
    max_new_limit: usize,
    bos_id: u32,
}

impl DisaggRouter {
    /// Single prefill + single decode worker.
    pub fn new(prefill_addr: SocketAddr, decode_addr: SocketAddr) -> Self {
        Self::with_replicas(vec![prefill_addr], vec![decode_addr])
            .expect("single-replica router is always valid")
    }

    /// Router over replica pools. Both pools must be non-empty.
    pub fn with_replicas(
        prefill_addrs: Vec<SocketAddr>,
        decode_addrs: Vec<SocketAddr>,
    ) -> Result<Self, String> {
        if prefill_addrs.is_empty() {
            return Err("at least one prefill replica is required".into());
        }
        if decode_addrs.is_empty() {
            return Err("at least one decode replica is required".into());
        }
        Ok(DisaggRouter {
            prefill: Pool::new(prefill_addrs.into_iter().map(PrefillClient::new).collect()),
            decode: Pool::new(decode_addrs.into_iter().map(DecodeClient::new).collect()),
            next_id: AtomicU64::new(1),
            stats: Mutex::new(SchedulerStats::default()),
            max_new_limit: 4096,
            bos_id: 256,
        })
    }

    /// Configure the maximum accepted `max_new` (matching local scheduler's
    /// `SchedulerConfig::max_new_limit`).
    pub fn with_max_new_limit(mut self, limit: usize) -> Self {
        self.max_new_limit = limit;
        self
    }

    /// BOS token used when a caller passes an empty prompt directly to the
    /// router (HTTP already normalizes empty prompts against the model config).
    pub fn with_bos_id(mut self, bos_id: u32) -> Self {
        self.bos_id = bos_id;
        self
    }

    pub fn max_new_limit(&self) -> usize {
        self.max_new_limit
    }

    pub fn prefill_addr(&self) -> SocketAddr {
        self.prefill.replicas[0].client.addr()
    }

    pub fn decode_addr(&self) -> SocketAddr {
        self.decode.replicas[0].client.addr()
    }

    pub fn prefill_replicas(&self) -> usize {
        self.prefill.len()
    }

    pub fn decode_replicas(&self) -> usize {
        self.decode.len()
    }

    /// Current in-flight request counts per replica `(prefill, decode)`.
    pub fn replica_loads(&self) -> (Vec<usize>, Vec<usize>) {
        (self.prefill.loads(), self.decode.loads())
    }

    pub fn stats(&self) -> SchedulerStats {
        self.stats
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone()
    }

    fn next_request_id(&self) -> u64 {
        self.next_id.fetch_add(1, Ordering::Relaxed)
    }

    fn validate_max_new(&self, max_new: usize) -> Result<(), String> {
        if max_new > self.max_new_limit {
            return Err(format!(
                "max_new {} exceeds limit {}",
                max_new, self.max_new_limit
            ));
        }
        if max_new > u32::MAX as usize {
            return Err(format!("max_new {max_new} does not fit in RPC u32"));
        }
        Ok(())
    }

    /// Run one full prefill -> KV handoff -> blocking decode request.
    pub fn generate(
        &self,
        prompt: Vec<u32>,
        max_new: usize,
        eos: Option<u32>,
    ) -> Result<Generation, String> {
        self.generate_with_sampler(prompt, max_new, eos, &SamplerOverrides::default())
    }

    pub fn generate_with_sampler(
        &self,
        prompt: Vec<u32>,
        max_new: usize,
        eos: Option<u32>,
        sampler: &SamplerOverrides,
    ) -> Result<Generation, String> {
        let prompt = if prompt.is_empty() {
            vec![self.bos_id]
        } else {
            prompt
        };
        let request_id = self.next_request_id();
        let result = (|| {
            self.validate_max_new(max_new)?;
            if max_new == 0 {
                return Ok(Generation {
                    tokens: Vec::new(),
                    prefix_cache_hit_tokens: 0,
                });
            }
            let (pre, pre_guard) = self.prefill.pick();
            let (pr, blocks) = pre
                .prefill_with_sampler(request_id, &prompt, sampler)
                .map_err(|e| e.to_string())?;
            drop(pre_guard);
            let req = DecodeRequest {
                handle: pr.handle,
                first_token: pr.first_token,
                max_new,
                eos,
                context_tail: pr.context_tail,
            };
            let (dec, dec_guard) = self.decode.pick();
            let decoded = dec
                .decode_with_sampler(&req, &blocks, sampler)
                .map_err(|e| e.to_string())?;
            drop(dec_guard);
            Ok(Generation {
                tokens: decoded.tokens,
                prefix_cache_hit_tokens: 0,
            })
        })();
        let mut stats = self
            .stats
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        stats.admitted += 1;
        match &result {
            Ok(gen) => {
                stats.completed += 1;
                stats.tokens_generated += gen.tokens.len() as u64;
            }
            Err(_) => stats.failed += 1,
        }
        result
    }

    /// Run one request with token-level streaming from the decode worker.
    /// `on_token` returns `false` to abort early (closes the decode RPC).
    pub fn generate_stream<F: FnMut(u32) -> bool>(
        &self,
        prompt: Vec<u32>,
        max_new: usize,
        eos: Option<u32>,
        on_token: F,
    ) -> Result<Generation, String> {
        self.generate_stream_with_sampler(
            prompt,
            max_new,
            eos,
            &SamplerOverrides::default(),
            on_token,
        )
    }

    pub fn generate_stream_with_sampler<F: FnMut(u32) -> bool>(
        &self,
        prompt: Vec<u32>,
        max_new: usize,
        eos: Option<u32>,
        sampler: &SamplerOverrides,
        mut on_token: F,
    ) -> Result<Generation, String> {
        let prompt = if prompt.is_empty() {
            vec![self.bos_id]
        } else {
            prompt
        };
        let request_id = self.next_request_id();
        let mut stopped = false;
        let result = (|| {
            self.validate_max_new(max_new)?;
            if max_new == 0 {
                return Ok(Generation {
                    tokens: Vec::new(),
                    prefix_cache_hit_tokens: 0,
                });
            }
            let (pre, pre_guard) = self.prefill.pick();
            let (pr, blocks) = pre
                .prefill_with_sampler(request_id, &prompt, sampler)
                .map_err(|e| e.to_string())?;
            drop(pre_guard);
            let req = DecodeRequest {
                handle: pr.handle,
                first_token: pr.first_token,
                max_new,
                eos,
                context_tail: pr.context_tail,
            };
            let (dec, dec_guard) = self.decode.pick();
            let decoded = dec
                .decode_stream_with_sampler(&req, &blocks, sampler, |tok| {
                    let keep = on_token(tok);
                    if !keep {
                        stopped = true;
                    }
                    keep
                })
                .map_err(|e| e.to_string())?;
            drop(dec_guard);
            Ok(Generation {
                tokens: decoded.tokens,
                prefix_cache_hit_tokens: 0,
            })
        })();
        let mut stats = self
            .stats
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        stats.admitted += 1;
        match &result {
            Ok(gen) => {
                stats.tokens_generated += gen.tokens.len() as u64;
                if stopped {
                    stats.canceled += 1;
                } else {
                    stats.completed += 1;
                }
            }
            Err(_) => stats.failed += 1,
        }
        result
    }
}
