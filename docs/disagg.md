# Disaggregated Prefill/Decode (mock/in-process)

`zero-serve` holds the first end-to-end prefill → KV handoff → decode path.

## Flow

1. `PrefillWorker::prefill_and_handoff(request_id, prompt)`:
   - resets its paged-KV engine, prefills the prompt,
   - samples the **first token** with its sampler (`Engine::sample_next`),
   - exports `0ZKVBLK` blocks covering `0..prompt.len()` via
     `PagedKvCache::export_blocks`,
   - validates the blocks against `KvHandle` and ships them over
     `KvTransport::send_blocks`,
   - returns `PrefillResult { handle, first_token, context_tail }` to the
     router (the last ≤128 prompt tokens keep repetition-penalty continuity).
2. The router calls
   `DecodeWorker::decode(&DecodeRequest { handle, first_token, max_new, eos, context_tail }, on_token)`:
   - receives blocks with `KvTransport::recv_blocks`,
   - validates and imports them into its own paged KV cache,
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
  (`unique_blocks`, `n_kv_heads`, `head_dim`), `num_blocks`.
- `validate_transfer`: checks block count, shape dims, all non-final blocks
  full, and `sum(filled) == token_count`.
- `InProcessTransport::pair()`: shared FIFO map keyed by request id (moves
  `KvBlock`s by value). Errors: `DuplicateRequest`, `NotFound`,
  `HandleMismatch`, `Corrupt`.

## Remote RPC services & HTTP router

`zero-serve/src/rpc.rs` adds TCP services and clients that wrap the workers:

- **Prefill service** (`spawn_prefill_service(addr, Arc<Model>, sampler, block_size)`):
  one length-prefixed binary request (`0ZPREQ` v1: request id + prompt tokens)
  per connection; runs `PrefillWorker`, replies `0ZPRSP` with `PrefillResult`
  metadata + encoded `0ZKVBAT` KV blocks. Errors are returned as error
  replies. Blocks are captured in-memory via `CaptureTransport`.
- **Decode service** (`spawn_decode_service(...)`): request `0ZDREQ` carries
  the handle, first token, decode params, prompt tail and `0ZKVBAT` payload;
  validates/decodes blocks, imports via `OneShotTransport`, replies `0ZDRSP`
  with tokens or an error.
- **Clients**: `PrefillClient::prefill(request_id, prompt)` and
  `DecodeClient::decode(&DecodeRequest, &[KvBlock])`.
- **Binaries**: `0z-prefill` and `0z-decode` (same model/sampler/block-size
  flags, `--addr` to bind, default `:9101` / `:9102`).

`zero-server`'s `DisaggRouter` chains prefill client → decode client per
request (stateless, one TCP connection per RPC), tracks stats, and
`Server::start_remote` exposes the same HTTP API backed by the router.
`0z-server --prefill-addr A --decode-addr B --config FILE` runs as the router
without loading model weights. End-to-end test: HTTP → remote prefill service →
KV blocks → remote decode service → token ids, matching a single-engine greedy
run. Three-process smoke test verified with the tiny config.

## Parity and limitations

- Greedy split generation is **bit-identical** to a single `Engine::generate`
  across block sizes 1–16, EOS stops, and context-limit boundaries (tested on
  the tiny config).
- Stochastic sampling: prefill and decode workers currently keep independent
  RNG streams; seeded exact parity would require carrying RNG state in the
  handoff.
- In-process transport moves blocks by value; `TcpTransport`/`0ZKVTX` and the
  RPC services serialize framing the KV blocks over real TCP loopback.
- Remote router mode opens a fresh TCP connection per RPC and has no KV
  transport pooling, no prefix cache integration, and no retry/timeout
  recovery beyond socket timeouts; it is single prefill service + single
  decode service (no load balancing across replicas yet).
- HTTP `stream: true` over the remote router buffers the decode RPC result and
  then emits SSE events; token-level streaming from the decode worker is not
  yet in the RPC protocol. Client disconnect still cancels the HTTP thread's
  emission, though the decode RPC itself is not cancellable mid-flight.
- No prefix-cache sharing between requests yet in the worker/router path;
  the local `zero-server` scheduler has an in-process block prefix cache.
