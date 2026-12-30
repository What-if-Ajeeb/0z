# Benchmark & Cluster Economics (Phase 1)

Goal: measure a real single-stream engine and compute cost, SLO attainment,
bottleneck and the optimal prefill:decode GPU split **before** building a
disaggregated serving stack. No cluster is required to run this.

## CLI

```sh
# 1. Measure prefill + decode on any engine (random tiny or a .0z model)
0z bench --random --config configs/model/0z-tiny.toml \
         --prompt-tokens 32 --decode-tokens 16 --out bench.json
# or: 0z bench --model model.0z --vocab tok.0ztok --prompt-tokens 512 --decode-tokens 128 --out bench.json

# 2. Economics report (human-readable stdout + optional JSON)
0z econ --report bench.json \
        --prompt-tokens 512 --output-tokens 256 \
        --ttft-ms 1000 --tpot-ms 50 \
        --gpu-usd-hour 2.5 --gpus 8 \
        --kv-bandwidth-gbps 25 --kv-latency-ms 0.05 \
        --out econ.json
```

`zero-econ` is pure Rust (std + own crates) with a tiny dependency-free JSON
parser/writer.

## Benchmark report (`0z.bench.v1`)

`0z bench` runs one prefill of `prompt_tokens` tokens and then `decode_tokens`
autoregressive steps (greedy argmax to pick the next token) on an `Engine`,
timing both with `Instant`. Reported fields:

- `prefill_ms`, `prefill_tokens_per_sec`, `ttft_ms` (prefill latency)
- `decode_ms`, `decode_tokens_per_sec`, `tpot_ms` (ms per decode token)
- model dimensions (`unique_blocks`, `loops`, `d_model`, `vocab_size`,
  `n_kv_heads`, `head_dim`) and `kv_bytes_per_token`
  (`2 * unique_blocks * loops * n_kv_heads * head_dim * 4` at fp32)

Current numbers come from the CPU fp32 reference engine; on CUDA builds the
same report format will measure GPU engines later.

## Economics model (`0z.econ.v1`)

Inputs: workload (`prompt_tokens`, `output_tokens`), SLO (`ttft_ms`,
`tpot_ms`), cluster (`gpu_usd_per_hour`, `gpus`, `kv_bandwidth_gbps`,
`kv_latency_ms`).

Outputs:

- **Per-GPU costs**: prefill GPU-seconds `P / prefill_tps`, decode GPU-seconds
  `D / decode_tps`, request latency, requests/hour/GPU, `$/1M` input tokens,
  `$/1M` output tokens, `$/1M` requests.
- **SLO checks**: TTFT `= P / prefill_tps`, TPOT `= 1000 / decode_tps`,
  disaggregated TTFT includes KV transfer.
- **Optimal P:D split**: prefill GPU share
  `(P/prefill_tps) / (P/prefill_tps + D/decode_tps)`; with `N` GPUs this yields
  `N * share` prefill GPUs and the rest decode GPUs. Steady-state cluster rate
  is `min(prefill_capacity/P, decode_capacity/D)`.
- **KV handoff cost**: `prompt_tokens * kv_bytes_per_token` bytes transferred
  once; time `= bytes / (GB/s * 1e9) * 1000 + latency_ms`.
- **Bottleneck** (`prefill` / `decode` / `balanced`) and a **verdict**:
  `single_pool_sufficient`, `prefill_slo_violated`, `decode_slo_violated`,
  `kv_transfer_breaks_ttft`, `both_slo_violated`.

### Key modeling assumption (honest result)

Raw GPU-seconds are split-invariant in this linear model: pooled and
disaggregated serving pay the same total GPU cost. Disaggregation only wins
through independent pool scaling, queue isolation and avoiding head-of-line
blocking; the extra cost is KV transfer. This report quantifies the split and
the KV transfer penalty so that decision can be made from measured numbers
instead of guesses.

## Next steps (after this)

1. ~~Paged KV cache + KV block transfer format~~ — done in `zero-model`
   (see `docs/paged-kv.md`).
2. ~~Mock in-process prefill/decode workers + `KvTransport` protocol~~ — done
   in `zero-serve` (see `docs/disagg.md`); TCP framed `0ZKVTX` transport and
   `zero-server` HTTP API with scheduler + prefix cache (see `docs/server.md`).
3. TCP transport, `zero-server` HTTP + continuous batching, prefix caching.
4. Multi-node RDMA transport, autoscaling and replay of measured cluster data.
