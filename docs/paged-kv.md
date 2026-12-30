# Paged KV Cache & KV Block Transfer Format

Implemented in `zero-model` (`kvcache.rs`, `paged.rs`), foundation for
disaggregated prefill/decode serving.

## API

- `KvStore` trait (`max_seq`, `cached_len`, `set_cached_len`, `kv_dim`, `store`,
  `key_at`, `value_at`, `reset`) — implemented by contiguous `KvCache` and
  `PagedKvCache`.
- `Model::forward_token<K: KvStore>` is generic; `Engine<C: KvStore = KvCache>`
  keeps existing `Engine::new` behaviour and adds
  `Engine::new_paged(model, sampler, block_size)`.
- `PagedKvCache::with_capacity(cfg, max_seq, block_size)`:
  - pre-allocated page pool, lazy logical block table (`block_table()`),
    and a free list; `reset()` releases pages back to the pool and zeroes them.
  - `export_blocks(num_tokens) -> Vec<KvBlock>` snapshots positions
    `0..num_tokens`; the trailing partial page gets `filled` and zeroed tail.
  - `import_blocks(&[KvBlock])` validates dims/fill ordering, resets, installs
    pages and sets `len` to the total filled tokens (prefill -> decode handoff).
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

- `KvBlock::to_bytes` / `from_bytes` (checksum + truncation + shape checks,
  rejects trailing bytes).
- `encode_kv_batch` / `decode_kv_batch`: envelope `0ZKVBAT` v1:
  `magic(8) version(u32) count(u32)` + complete KV block records; validates
  consistent block dims.
- KV bytes per token for the target model (U=6, loops=2, 4 KV heads,
  head_dim 128, f32): `2 * (6 * 2) * 4 * 128 * 4 = 49,152` bytes/token
  (~25.2 MiB for a 512-token prompt). Looped blocks keep a distinct KV layer
  per `(unique block, loop)` because each loop computes different K/V states.

## Current limitations / next

- Only fp32 payloads (bf16/fp16 dtype codes reserved for a later optimization).
- No prefix-cache sharing between sequences yet; pages are per-sequence.
- Block transfer is in-memory bytes; network transport (`KvTransport`) and
  mock prefill/decode workers are the next step.
