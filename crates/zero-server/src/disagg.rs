//! Router backend that dispatches generation across remote prefill and
//! decode worker services over TCP (`zero-serve` RPC).

use std::net::SocketAddr;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;

use zero_serve::{DecodeClient, DecodeRequest, PrefillClient};

use crate::scheduler::{Generation, SchedulerStats};

/// Client-side router for one remote prefill service + one remote decode
/// service. Each request:
/// 1. RPC to prefill service (`0ZPREQ`) -> `PrefillResult` + `KvBlock`s,
/// 2. RPC to decode service (`0ZDREQ`) with those blocks -> token ids.
///
/// Requests are stateless on the router (one TCP connection per RPC), so
/// `DisaggRouter` is `Send + Sync` and can be shared across HTTP threads.
pub struct DisaggRouter {
    prefill: PrefillClient,
    decode: DecodeClient,
    next_id: AtomicU64,
    stats: Mutex<SchedulerStats>,
}

impl DisaggRouter {
    pub fn new(prefill_addr: SocketAddr, decode_addr: SocketAddr) -> Self {
        DisaggRouter {
            prefill: PrefillClient::new(prefill_addr),
            decode: DecodeClient::new(decode_addr),
            next_id: AtomicU64::new(1),
            stats: Mutex::new(SchedulerStats::default()),
        }
    }

    pub fn prefill_addr(&self) -> SocketAddr {
        self.prefill.addr()
    }

    pub fn decode_addr(&self) -> SocketAddr {
        self.decode.addr()
    }

    pub fn stats(&self) -> SchedulerStats {
        self.stats.lock().unwrap().clone()
    }

    /// Run one full prefill -> KV handoff -> decode request.
    pub fn generate(
        &self,
        prompt: Vec<u32>,
        max_new: usize,
        eos: Option<u32>,
    ) -> Result<Generation, String> {
        let prompt = if prompt.is_empty() { vec![0u32] } else { prompt };
        let request_id = self.next_id.fetch_add(1, Ordering::Relaxed);
        let result = (|| {
            let (pre, blocks) = self
                .prefill
                .prefill(request_id, &prompt)
                .map_err(|e| e.to_string())?;
            let req = DecodeRequest {
                handle: pre.handle,
                first_token: pre.first_token,
                max_new,
                eos,
                context_tail: pre.context_tail,
            };
            let decoded = self.decode.decode(&req, &blocks).map_err(|e| e.to_string())?;
            Ok(Generation {
                tokens: decoded.tokens,
                prefix_cache_hit_tokens: 0,
            })
        })();
        let mut stats = self.stats.lock().unwrap();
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
}
