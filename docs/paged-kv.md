# Paged KV Cache & KV Block Transfer Format

Implemented in `zero-model` (`kvcache.rs`, `paged.rs`), foundation for
disaggregated prefill/decode serving.

## API

- `KvStore` trait (`max_seq`, `cached_len`, `written_len`, `kv_dim`,
  `try_set_cached_len`, `try_store`, `try_key_at`, `try_value_at`, `reset`) —
  implemented by contiguous `KvCache` and `PagedKvCache`.
  - All cache mutation and reads are fallible and return `KvError`
    (`ShapeMismatch`, `CapacityExceeded`, `OutOfOrder`, `Unwritten`, `Corrupt`,
    `AllocationFailed`, and serialization/IO variants).
  - `try_store(layer, pos, k, v)` validates layer, vector width, position
    order and capacity before mutating; appends advance `written_len`, while
    overwrites preserve it. Invalid calls leave the cache unchanged.
  - `try_set_cached_len(len)` enforces
    `cached_len <= written_len <= max_seq` and never mutates on error.
  - `try_key_at` / `try_value_at` return `Unwritten` for gaps/reset pages,
    `ShapeMismatch` for invalid layers, `CapacityExceeded` past `max_seq`, and
    `Corrupt` for broken page mappings instead of panicking.
- `Model::forward_token<K: KvStore>` is generic; `Engine<C: KvStore = KvCache>`
  keeps existing `Engine::new` behaviour and adds
  `Engine::new_paged(model, sampler, block_size)`. Store/read/cached-length
  failures propagate as `ModelError::Kv(KvError)`.
- `PagedKvCache::with_capacity(cfg, max_seq, block_size)`:
  - starts with no physical page buffers; pages and the logical block table
    (`block_table()`) are allocated lazily on first use, with a free list for
    released pages. `reset()` un-maps and zeroes pages for reuse.
  - Ownership counters: `backing_pages()`, `mapped_pages()`, `free_pages()`
    satisfy `backing == mapped + free`; mapped IDs and free IDs are unique and
    disjoint, and `cached_len <= written_len <= max_seq`.
  - `try_store` is atomic on validation or allocation failure: the committed
    block table, page counters and written position do not change.
  - `export_blocks(num_tokens) -> Result<Vec<KvBlock>, KvError>` snapshots
    positions `0..num_tokens`; the trailing partial page gets `filled` and a
    zeroed tail.
  - `import_blocks(&[KvBlock]) -> Result<(), KvError>` validates shapes/fill
    ordering/capacity, stages all pages, then swaps them in atomically. Any
    validation or allocation failure leaves the previously committed cache
    intact and no staged K/V data readable.
  - Repeated store/import allocation failures do not leak backing pages or
    duplicate page IDs; a later retry reuses the same ownership slots.
- In unit tests only, allocator failures can be injected through a
  thread-local, one-shot `#[cfg(test)]` hook reset by an RAII guard; no
  production failpoint flag or environment hook exists.
- Paged vs contiguous parity is tested for forward logits, greedy generation
  and export/import continuation on the tiny config.

## KV block wire format (`0ZKVBLK` v1, little-endian)

```text
magic:          8 bytes  b"0ZKVBLK\0"
version:        u32      1
dtype:          u32      0 = f32 (bf16/fp16 reserved codes)
block_size:     u32
kv_layers:      u32      unique_blocks * loops
n_kv_heads:     u32
head_dim:       u32
filled:         u32      valid slots (<= block_size)
checksum:       u64      FNV-1a 64 over payload
payload:        keys [f32; kv_layers * block_size * kv_dim]
                then values (same count), little-endian f32
```

- `KvBlock::try_to_bytes` (fallible validation/serialization) and `from_bytes`
  (checksum + truncation + shape checks, rejects trailing bytes);
  `to_bytes` is the panic-on-invalid convenience wrapper.
- `try_encode_kv_batch` / `decode_kv_batch`: envelope `0ZKVBAT` v1:
  `magic(8) version(u32) count(u32)` + complete KV block records; validates
  consistent block dims. `encode_kv_batch` is the panic-on-invalid wrapper.
- KV bytes per token for the target model (U=6, loops=2, 4 KV heads,
  head_dim 128, f32): `2 * (6 * 2) * 4 * 128 * 4 = 49,152` bytes/token
  (~25.2 MiB for a 512-token prompt). Looped blocks keep a distinct KV layer
  per `(unique block, loop)` because each loop computes different K/V states.

## Current limitations / next

- Only fp32 payloads (bf16/fp16 dtype codes reserved for a later optimization).
- No prefix-cache sharing between sequences yet; pages are per-sequence.
- Block transfer is in-memory bytes; network transport (`KvTransport`) and
  mock prefill/decode workers are the next step.
