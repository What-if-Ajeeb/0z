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
| Loop training | deep supervision only on the last unique block (`u=U-1`) for each loop pass (loss `1/L` each) + loop-index embedding |
| Total / active params | ~1.41B / ~274M per pass |
| Loop order | unique block outer (`u = 0..U`), loop pass inner (`l = 0..L`); KV layer = `u * L + l` |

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
  CE + load-balance + router z-loss + deep supervision on the last unique
  block's loop passes only, AdamW with grad clip, `.0zdata` token loader,
  `0z train`; numerical gradient check on tiny config;
  staged pipeline (`pretrain` / `midtrain` / `posttrain` SFT / `finetune`) with
  recipes, multi-shard loading, shuffled windows, masked chat JSONL loader,
  batch/grad accumulation, shared serving/SFT chat template, optional
  `<think>...</think>` reasoning traces, checkpoint/AdamW resume and held-out
  eval — see `docs/training.md`, `docs/evaluation.md`, and `docs/reasoning.md`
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
  streaming + stop, optional thinking/reasoning panel, and localStorage sessions,
  browser harness tab, live status tab)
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
$BIN chat --model /tmp/sft.0z --vocab /tmp/tiny.0ztok --thinking

# expose the local model as an OpenAI-compatible HTTP API + Web UI
# (optional Bearer auth for /v1/* and /stats; use --api-key-env, not --api-key,
# on shared machines so the secret is not in process arguments)
export ZERO_API_KEY=change-me
$BIN serve --model /tmp/sft.0z --vocab /tmp/tiny.0ztok \
           --addr 127.0.0.1:8080 --api-key-env ZERO_API_KEY
curl -H "Authorization: Bearer $ZERO_API_KEY" http://127.0.0.1:8080/v1/models
curl -H "Authorization: Bearer $ZERO_API_KEY" \
     -H 'Content-Type: application/json' \
     -d '{"model":"0z","messages":[{"role":"user","content":"hi"}],"max_tokens":16}' \
     http://127.0.0.1:8080/v1/chat/completions
# Users on other machines: bind --addr 0.0.0.0:8080 with --api-key-env.
# The built-in server is plain HTTP (no TLS); put it behind a TLS reverse
# proxy if exposing it beyond a trusted network.

# CPU reference training (P2): synthetic pattern or .0zdata shard
$BIN train --config configs/model/0z-tiny.toml --steps 20 --seq-len 8 \
           --lr 0.003 --save /tmp/tiny-trained.0z
$BIN train --config configs/model/0z-tiny.toml --data /tmp/tiny.0zdata \
           --steps 20 --seq-len 8 --save /tmp/tiny-trained.0z
# staged pipeline: pretrain -> midtrain -> posttrain (SFT JSONL) -> finetune
# (see docs/training.md for all stages, JSONL shapes, recipes and fixes;
# --train-config consumes configs/train/*.toml; --data accepts shards/dirs/JSONL;
# --shuffle also shuffles pretrain windows; --batch-size/--grad-accum average
# token-weighted gradients per update; --val-data/--eval-every report held-out
# loss and .0z + .opt sidecars resume optimizer state/global step)
$BIN train --config configs/model/0z-chat.toml --stage posttrain \
           --data /tmp/sft_train.jsonl --val-data /tmp/sft_val.jsonl \
           --vocab /tmp/demo.0ztok --resume /tmp/mid.0z --save /tmp/sft.0z \
           --steps 400 --seq-len 256 --lr 0.0001 --eval-every 100
# full 8xA100 stage recipes: configs/train/{pretrain,midtrain,posttrain-sft,finetune}-8xa100.toml

# data pipeline (own tokenizer -> .0zdata shards; see docs/dataset.md)
$BIN tokenize --train 280 --save /tmp/tiny.0ztok "some corpus text ..."
# (build crate binaries with: cargo build -p zero-data --bins)
0z-data-extract --input raw/ --out docs.0zdocs
0z-data-clean --input docs.0zdocs --out clean.0zdocs
0z-data-tok --input clean.0zdocs --vocab /tmp/tiny.0ztok --out /tmp/shards
0z-data-pack --out-dir /tmp/packed --tokens-per-shard 1000000 /tmp/shards/train-*.0zdata

# 0z Web UI (embedded in 0z-server / 0z serve) + simulated-user HTTP harness
# (see docs/server.md); open http://localhost:8080/ in a browser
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
