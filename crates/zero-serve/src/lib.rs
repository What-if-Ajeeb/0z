//! Disaggregated serving primitives for 0z (mock/in-process reference).
//!
//! A prefill worker computes the prompt KV cache and hands it to a decode
//! worker over a [`KvTransport`]. The reference transport is in-process and
//! synchronous (`InProcessTransport`); the same protocol is what a TCP/RDMA
//! transport will implement later.
//!
//! Flow per request:
//! 1. `PrefillWorker::prefill_and_handoff(request_id, prompt)` prefills the
//!    prompt, samples the first token and sends the `0ZKVBLK` blocks with a
//!    [`KvHandle`].
//! 2. The caller (router) passes the returned handle + first token (and the
//!    prompt tail for repetition penalty) to `DecodeWorker::decode`.
//! 3. `DecodeWorker::decode` receives/imports the KV blocks into a paged cache
//!    and streams the remaining tokens.
//!
//! Greedy sampling produces bit-identical text to a single `Engine`; for
//! stochastic sampling the prefill and decode workers hold independent RNG
//! streams (a real deployment would carry the RNG state in the handoff if
//! exact seeded parity were required).

pub mod protocol;
pub mod rpc;
pub mod transport;
pub mod worker;

pub use protocol::{
    decode_transfer_frame, encode_transfer_frame, validate_transfer, KvHandle, TransportError,
    KV_FRAME_HEADER_LEN, KV_FRAME_MAGIC, KV_FRAME_VERSION,
};
pub use rpc::{
    spawn_decode_service, spawn_decode_service_with_config, spawn_prefill_service,
    spawn_prefill_service_with_config, CaptureTransport, DecodeClient, OneShotTransport,
    PrefillClient, RpcConfig, ServiceHandle,
};
pub use transport::{InProcessTransport, KvTransport, TcpTransport};
pub use worker::{
    DecodeRequest, DecodeResult, DecodeWorker, PrefillResult, PrefillWorker, ServeError,
};

/// Returns the roadmap phase that implements this crate.
pub fn phase() -> &'static str {
    "P4-prep"
}
