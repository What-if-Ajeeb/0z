# Disaggregated Prefill/Decode (mock/in-process)

`zero-serve` holds the first end-to-end prefill → KV handoff → decode path.

## Flow

1. `PrefillWorker::prefill_and_handoff(request_id, prompt)` (or
   `prefill_and_handoff_with_sampler(..., &SamplerConfig)`):
   - validates non-empty prompt + sampler (direct prefill calls still reject
     an empty prompt; HTTP/router normalize empty prompts to BOS),
   - resets its paged-KV engine and RNG (`Engine::set_sampler`), prefills the
     prompt,
   - samples the **first token** with its sampler (`Engine::sample_next`)
     using the trimmed ≤128-token `context_tail` (not the full prompt) so
     repetition penalty matches a single engine,
   - exports `0ZKVBLK` blocks covering `0..prompt.len()` via
     `PagedKvCache::export_blocks`,
   - validates the blocks against `KvHandle` and ships them over
     `KvTransport::send_blocks`,
   - returns `PrefillResult { handle, first_token, context_tail }` to the
     router (the last ≤128 prompt tokens keep repetition-penalty continuity).
2. The router calls
   `DecodeWorker::decode(...)` / `decode_with_sampler(&DecodeRequest { handle, first_token, max_new, eos, context_tail }, &SamplerConfig, on_token)`:
   - validates sampler, `first_token < vocab_size`, `eos < vocab_size` before
     consuming the KV transfer,
   - receives blocks with `KvTransport::recv_blocks`,
   - validates and imports them into its own paged KV cache,
   - resets its sampler/RNG to the request seed and advances the RNG by one
     step when `temperature > 0` (prefill already consumed exactly one RNG
     step drawing the first token; greedy consumes none), giving seeded
     single-engine parity,
   - emits `first_token` (unless `max_new == 0` or the context is already
     full), steps it through the model, and streams the remaining tokens.

Both workers own separate `Model` replicas and paged caches; only the KV blocks
and small handoff metadata cross the boundary.

## Transport trait & mock

```rust
pub trait KvTransport {
    fn send_blocks(&mut self, handle: &KvHandle, blocks: Vec<KvBlock>) -> Result<(), TransportError>;
    fn recv_blocks(&mut self, handle: &KvHandle) -> Result<Vec<KvBlock>, TransportError>;
}
```

- `KvHandle`: `request_id`, `token_count`, `block_size`, model KV dims
  (`kv_layers = unique_blocks * loops`, `n_kv_heads`, `head_dim`), `num_blocks`.
- `validate_transfer`: checks block count, shape dims, all non-final blocks
  full, and `sum(filled) == token_count`.
- `InProcessTransport::pair()`: shared FIFO map keyed by request id (moves
  `KvBlock`s by value). Errors: `DuplicateRequest`, `NotFound`,
  `HandleMismatch`, `Corrupt`.

## Remote RPC services & HTTP router

`zero-serve/src/rpc.rs` adds TCP services and clients that wrap the workers:

- **Prefill service** (`spawn_prefill_service(addr, Arc<Model>, sampler, block_size)`):
  one length-prefixed binary request (`0ZPREQ` v1: request id + prompt tokens
  + optional trailing sampler-override block) per connection; merges
  overrides with the service base sampler and runs
  `PrefillWorker::prefill_and_handoff_with_sampler`, replies `0ZPRSP` with
  `PrefillResult` metadata + encoded `0ZKVBAT` KV blocks. Errors are returned
  as error replies. Blocks are captured in-memory via `CaptureTransport`.
  Older request frames without the trailing override block remain accepted.
- **Decode service** (`spawn_decode_service(...)`): request `0ZDREQ` carries
  the handle, first token, decode params, prompt tail (validated ≤128 tokens),
  `0ZKVBAT` payload, and optional sampler overrides; validates/decodes blocks,
  imports via `OneShotTransport`, replies `0ZDRSP` with tokens or an error.
- **Streaming decode** (`0ZDSTM` request, same payload as `0ZDREQ`): the
  worker emits one `0ZDTKN` frame per token on the connection (`magic`,
  `version`, `token`) followed by a final `0ZDRSP` token list or error frame.
  `DecodeWorker::decode_controlled` accepts a callback returning `false` to
  stop; if the client disconnects its token frame send fails and the worker
  aborts, dropping the sequence (best-effort cancellation).
- **Clients**: `PrefillClient::prefill(request_id, prompt)` /
  `prefill_with_sampler(..., &SamplerOverrides)`,
  `DecodeClient::decode(&DecodeRequest, &[KvBlock])` /
  `decode_with_sampler`, and `decode_stream` / `decode_stream_with_sampler`.
  Returning `false` closes the connection early and the result holds tokens
  seen so far. Decode requests reject `max_new > u32::MAX`; RPC length-prefix
  reads grow with actual received bytes and worker mutex poisoning is
  recovered rather than panicking the service thread.
- `ServiceHandle::requests()` reports how many RPC requests a service parsed
  (useful for load-balancing tests/metrics). Each connection gets its own
  thread, but the worker `Model` is behind a mutex so forwards on one service
  are serialized; run a pool of replicas for parallelism.
- **Binaries**: `0z-prefill` and `0z-decode` (same model/sampler/block-size
  flags, `--addr` to bind, default `:9101` / `:9102`).

`zero-server`'s `DisaggRouter` chains prefill client → decode client per
request (stateless, one TCP connection per RPC), tracks stats, and
`Server::start_remote` exposes the same HTTP API backed by the router.

`DisaggRouter::with_replicas(prefill_addrs, decode_addrs)` takes non-empty
pools of worker addresses. Selection is least in-flight request count with a
round-robin tie-break cursor; each pool exposes `replica_loads()` and
`prefill_replicas()` / `decode_replicas()` for introspection. `generate()`
uses the blocking decode RPC; `generate_stream(prompt, max_new, eos, cb)`
uses `0ZDSTM` streaming so HTTP `"stream": true` emits tokens as the decode
worker produces them, and a disconnected HTTP client closes the decode
connection so the worker stops early (counted in `canceled`).
`generate_with_sampler` / `generate_stream_with_sampler` take
`&SamplerOverrides` and forward them in both RPCs; `with_max_new_limit(n)`
(default 4096) enforces the same cap as the local scheduler, rejects
`max_new > u32::MAX`, and `max_new == 0` returns an empty generation without
contacting workers.

`0z-server --prefill-addr A[,B...] --decode-addr C[,D...] --config FILE` runs
as the router without loading model weights. End-to-end tests cover HTTP →
remote prefill service → KV blocks → remote decode service → token ids matching
a single-engine greedy run, replica-pool balancing, streaming early stop, and
HTTP SSE disconnect cancelling the remote decode worker. Multi-process smoke
tests verified with the tiny config.

## Parity and limitations

- Greedy split generation is **bit-identical** to a single `Engine::generate`
  across block sizes 1–16, EOS stops, and context-limit boundaries (tested on
  the tiny config).
- Stochastic sampling with matching sampler config/overrides (including long
  prompts where the ≤128 `context_tail` difference matters and repetition
  penalty) is **bit-identical** to a single seeded engine: prefill and decode
  both reset to the request seed and decode advances one RNG step for the
  first-token draw. Verified for blocking and streaming paths, and across
  repeated requests on persistent workers.
- In-process transport moves blocks by value; `TcpTransport`/`0ZKVTX` and the
  RPC services serialize framing the KV blocks over real TCP loopback.
- Remote router mode opens a fresh TCP connection per RPC (no connection
  pooling), has no KV transport pooling/compression, no router-side prefix
  cache, and no retry/failover when a worker fails (failures are counted and
  returned; socket timeouts exist). Load balancing is client-side
  least-inflight over configured replicas, with no health checks or drain.
- Streaming cancellation is best-effort: it relies on the next token write
  failing after the client closes the connection; there is no explicit cancel
  frame. A worker's forward calls are serialized behind its mutex, so use
  replica pools for concurrency. Prefill workers do not have a streaming
  handoff yet (blocks are sent in one reply frame).
- No prefix-cache sharing between requests yet in the worker/router path;
  the local `zero-server` scheduler has an in-process LRU block prefix cache.
