# `.0z` Weight Format (v0 draft)

Little-endian. Designed for mmap-friendly loading and quantization.

## Header

| Offset | Size | Field |
|---|---|---|
| 0 | 8 | magic `"0ZMODEL\0"` |
| 8 | 4 | format version (`u32`, currently 1) |
| 12 | 4 | header length in bytes (`u32`) |
| 16 | 4 | tensor count (`u32`) |
| 20 | 4 | config length (`u32`) |
| 24 | 4 | reserved (`u32`, 0) |

Followed by:
- `config_len` bytes: UTF-8 TOML model config (same keys as `configs/model/*.toml`).
- `tensor_count` tensor descriptors, each variable length:

```
name_len: u16
name: [u8; name_len]          UTF-8
dtype: u8                     0=f32, 1=f16, 2=bf16, 3=i8, 4=q4_0
ndim: u8
shape: [u32; ndim]
offset: u64                   byte offset from start of data section
nbytes: u64
group_size: u32               for quantized dtypes, else 0
```

- Payload is aligned to 64 bytes.
- Data section: raw tensor bytes at `data_start + offset`.

## Quantized dtypes

- `i8`: symmetric per-row (row = last dim blocks of `group_size`), `f32` scale per group.
  Layout: scales table first (`n_blocks * 4` bytes), then `int8` data.
- `q4_0`: two 4-bit values per byte, low nibble first; `f16` scale + `f16` min per
  block of `group_size` (default 32).

## `.0zdata` shard format (tokenized dataset)

| Offset | Size | Field |
|---|---|---|
| 0 | 8 | magic `"0ZDATA\0\0"` |
| 8 | 4 | version (`u32`, 1) |
| 12 | 4 | vocab size (`u32`) |
| 16 | 4 | dtype (`u32`: 2 = u16, 4 = u32) |
| 20 | 4 | reserved |
| 24 | 8 | token count (`u64`) |

Tokens follow immediately, little-endian.
