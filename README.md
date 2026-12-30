# 0z — Synthetic Intelligence

0z is a from-scratch, weight-shared **Looped MoE** language model together with its own
Rust training and inference engine. No PyTorch, no third-party ML runtime.

## Target model: 0z-v0 (1.5B)

| Item | Value |
|---|---|
| Type | Decoder-only, weight-shared looped MoE |
| Unique blocks (U) | 6 |
| Loops (L) | 2 (effective depth 12) |
| d_model / heads | 2048 / 16 Q heads, 4 KV heads (GQA), head_dim 128 |
| Positional | RoPE, RMSNorm |
| MoE FFN | 1 shared + 32 routed experts, top-2, expert dim 1024, SwiGLU |
| Tokenizer | own BPE, vocab 48k (Bangla + Devanagari + English + code) |
| Context | 2048–4096 |
| Regularization | load-balance aux loss + router z-loss |
| Loop training | deep supervision per loop + loop-index embedding |
| Total / active params | ~1.41B / ~274M per pass |

## Languages

English, Bangla (বাংলা), Hindi / Devanagari (हिन्दी).

## Workspace

```
crates/
  zero-format     .0z weight format + .0zdata shard format
  zero-tokenizer  own BPE tokenizer
  zero-core       Tensor, dtype, device, config, RNG
  zero-cpu        CPU kernels (NEON / AVX2)
  zero-model      Looped MoE model, contiguous + paged KV cache, KV block format
  zero-train      autograd, AdamW, losses, data loader, trainer
  zero-infer      inference engine, sampling, quantization
  zero-gpu        CUDA backend (FFI + own kernels)
  zero-dist       DP / EP collectives
  zero-econ       prefill/decode benchmark + cluster economics / P:D split
  zero-serve      prefill/decode workers, KvTransport (in-process mock)
  zero-data       dataset pipeline (fetch, extract, clean, dedup, tokenize, pack)
  zero-cli        CLI (chat, generate, inspect, tokenize, convert, train)
  zero-server     HTTP API (later)
```

## Status

- **P0** (done): workspace scaffold, `.0z` format, BPE tokenizer, core primitives
- **P1** (done, reference fp32): CPU kernels, looped MoE forward, KV cache, sampling,
  CLI `tokenize` / `generate` / `chat` / `convert` (random tiny model for smoke tests)
- **P2** (done, reference fp32 CPU): tape autograd for the full looped MoE graph,
  CE + load-balance + router z-loss + deep supervision per loop, AdamW with grad
  clip, `.0zdata` token loader, `0z train`; numerical gradient check on tiny config
- **P4 prep** (done): `zero-data` pipeline (fetch/extract/clean/lang-ID/dedup/
  tokenize/pack) with CLI tools `0z-data-*`; `zero-econ` benchmark +
  cluster-economics calculator (`0z bench`, `0z econ`, see `docs/economics.md`);
  paged KV cache + `0ZKVBLK`/`0ZKVBAT` transfer format in `zero-model`
  (see `docs/paged-kv.md`); mock disaggregated prefill/decode workers +
  `KvTransport` protocol in `zero-serve` (see `docs/disagg.md`); TCP-framed
  `0ZKVTX` transport; TCP RPC prefill/decode worker services + clients
  (`0z-prefill`, `0z-decode`); `zero-server` HTTP API + continuous-batching
  scheduler + block prefix cache (`0z-server`, see `docs/server.md`), including
  chat template with trailing `\nassistant:` prefill, remote disaggregated
  router mode with prefill/decode replica pools
  (`--prefill-addr A,B --decode-addr C,D`), least-inflight selection, and
  token-streamed decode RPC (`0ZDSTM`/`0ZDTKN`) with early-stop cancellation;
  SSE token streaming (`stream: true`) with incremental UTF-8 decoding and
  client-disconnect cancellation; `0z-harness` simulated-user concurrent HTTP
  test suite; `0z swe-bench` executable 56-task Rust/Python/JS/C repair benchmark
  (see `docs/swe-bench.md`); embedded **0z Web** UI at `GET /` (chat with
  streaming + stop and localStorage sessions, browser harness tab, live status tab)
- **P3** (in progress): bf16 (`zero-core`), dynamic CUDA Driver API + own
  forward/backward kernel set + PTX build (`zero-gpu`), backend-neutral device
  training graph with gradient checkpointing + CUDA backend (`zero-train`),
  DP ring all-reduce + EP dispatch plan (`zero-dist`), `0z gpu` / `0z train-gpu`;
  real-GPU validation (Colab), bf16 mixed precision and NCCL transport still
  pending — see `docs/cuda.md`
- P4: 1.5B pretrain (~30B tokens, 8×A100/H100)
- P5: Q4/int8 quantization + NEON (Termux / Android)
- P6: Vulkan GPU inference (optional), HTTP server

## Build

```sh
cargo build --workspace
cargo test --workspace
```

## CLI quick start

```sh
cargo build -p zero-cli
BIN=target/debug/0z

# create a random tiny .0z model, inspect it
$BIN convert --random --config configs/model/0z-tiny.toml --out /tmp/tiny.0z
$BIN inspect /tmp/tiny.0z

# train a small BPE vocab on some text and tokenize (newlines and code
# indentation are preserved by normalization / pre-tokenization)
$BIN tokenize --train 280 --save /tmp/tiny.0ztok "আমি 0z, একটি সিন্থেটিক ইন্টেলিজেন্স"

# generate / chat (random weights -> gibberish, just proves the pipeline)
$BIN generate --random --prompt "hello 0z" --max-new 8 --temperature 0
$BIN generate --model /tmp/tiny.0z --vocab /tmp/tiny.0ztok --prompt "hello" --max-new 5
$BIN chat --random --max-new 16

# CPU reference training (P2): synthetic pattern or .0zdata shard
$BIN train --config configs/model/0z-tiny.toml --steps 20 --seq-len 8 \
           --lr 0.003 --save /tmp/tiny-trained.0z
$BIN train --config configs/model/0z-tiny.toml --data /tmp/tiny.0zdata \
           --steps 20 --seq-len 8 --save /tmp/tiny-trained.0z
# document-aligned mode keeps each BOS..EOS document intact (good for chat
# prompt/answer pairs); --shuffle shuffles docs per epoch, --mask-prompt with
# --vocab trains loss only on the assistant reply, --lr-min/--warmup enable
# cosine decay, --val-data/--eval-every evaluate held-out loss, and checkpoints
# write an AdamW `.opt` sidecar restored by --resume
# $BIN train --config configs/model/0z-chat.toml --data /tmp/train.0zdata \
#            --steps 5000 --by-doc --shuffle --vocab /tmp/demo.0ztok --mask-prompt \
#            --lr 0.001 --lr-min 0.00005 --warmup 500 --val-data /tmp/val.0zdata \
#            --eval-every 1000 --resume /tmp/tiny-trained.0z \
#            --save /tmp/tiny-trained.0z --save-every 1000

# data pipeline (own tokenizer -> .0zdata shards; see docs/dataset.md)
$BIN tokenize --train 280 --save /tmp/tiny.0ztok "some corpus text ..."
# (build crate binaries with: cargo build -p zero-data --bins)
0z-data-extract --input raw/ --out docs.0zdocs
0z-data-clean --input docs.0zdocs --out clean.0zdocs
0z-data-tok --input clean.0zdocs --vocab /tmp/tiny.0ztok --out /tmp/shards
0z-data-pack --out-dir /tmp/packed --tokens-per-shard 1000000 /tmp/shards/train-*.0zdata

# 0z Web UI (embedded in 0z-server) + simulated-user HTTP harness (see docs/server.md)
cargo build -p zero-server --bins
# open http://localhost:8080/ in a browser (Chat / Harness / Status)
target/debug/0z-harness --base http://127.0.0.1:8080 --users 4 --requests 4 \
  --prompt "0z is a" --max-tokens 12

# executable SWE repair benchmark (see docs/swe-bench.md)
$BIN swe-bench --self-test
$BIN swe-bench --base http://127.0.0.1:8080 --out /tmp/swe_bench_report.json

# benchmark + cluster economics (no GPU needed; see docs/economics.md)
$BIN bench --random --config configs/model/0z-tiny.toml --prompt-tokens 16 \
           --decode-tokens 8 --out /tmp/bench.json
$BIN econ --report /tmp/bench.json --prompt-tokens 512 --output-tokens 256 \
          --gpus 8 --gpu-usd-hour 2.5 --out /tmp/econ.json

# GPU training (build with `--features zero-gpu/cuda` and an NVIDIA GPU)
$BIN train-gpu --config configs/model/0z-tiny.toml --steps 20 --seq-len 8 \
               --save /tmp/tiny-gpu-trained.0z
```

## License

Apache-2.0
