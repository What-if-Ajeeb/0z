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

## Parity and limitations

- Greedy split generation is **bit-identical** to a single `Engine::generate`
  across block sizes 1–16, EOS stops, and context-limit boundaries (tested on
  the tiny config).
- Stochastic sampling: prefill and decode workers currently keep independent
  RNG streams; seeded exact parity would require carrying RNG state in the
  handoff.
- In-process only: no serialization copy, no network. Next step is a
  TCP/framed `KvTransport` (framing KV batch bytes + handle), `zero-server`
  HTTP API with continuous batching/prefix caching, and then RDMA/multi-node.
- No prefix-cache sharing between requests yet; every request exports its own
  pages.
