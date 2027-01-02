# Staged Training Pipeline

0z trains in four explicit stages with one CPU reference trainer (`0z train`)
and stage recipes under `configs/train/`:

| Stage | Data | Objective | Checkpoint requirement |
|---|---|---|---|
| `pretrain` | `.0zdata` shards or synthetic smoke data | full next-token LM loss | random init or `--resume` |
| `midtrain` | curated `.0zdata` shards (continued pretraining) | full next-token LM loss | `--resume` required |
| `posttrain` (`sft`) | chat/instruction JSONL or chat shards | SFT loss masked to assistant replies | `--resume` required |
| `finetune` | task/domain JSONL or chat shards | same masked SFT loss, lower LR/short schedule | `--resume` required |

`posttrain` and `finetune` use the **same chat template and encoder as serving**
(`zero-tokenizer::chat`). For JSONL examples the loss is masked to every
assistant reply (including the separating space after `assistant:` because
serving prefills `assistant:` without a trailing space) plus the trailing EOS;
user/context tokens contribute no loss. Tokenized chat shards use `--by-doc`
plus `--mask-prompt` (applied automatically for supervised stages).

## Training data formats

### Tokenized shards (`.0zdata`)

```sh
0z-data-extract --input raw/ --out docs.0zdocs
0z-data-clean --input docs.0zdocs --out clean.0zdocs
0z-data-tok --input clean.0zdocs --vocab tok.0ztok --out shards/ \
            --tokens-per-shard 1000000 --val-permille 10
```

- `--data` accepts one or more files/directories (repeatable). Directories are
  scanned in sorted order; `train-*.0zdata` is selected for training and
  `val-*.0zdata` for validation when present.
- All shards are concatenated in order before EOS-delimited document splitting,
  so a document split across shard boundaries stays intact.
- Document chunks overlap by one token (`off = end - 1`) so every next-token
  transition, including chunk boundaries, is trained exactly once. Chunks with
  no supervised target after masking are skipped.
- `--shuffle` shuffles both document samples and fixed-window pretraining
  windows deterministically per epoch from `--seed`.

### Instruction/chat JSONL (`posttrain`/`finetune`)

One JSON object per line; accepted shapes:

```json
{"messages":[{"role":"user","content":"Hi"},{"role":"assistant","content":"Hello!"}]}
{"prompt":"Hi","response":"Hello!"}
{"user":"Hi","assistant":"Hello!"}
{"instruction":"Add","input":"1+1","output":"2","thinking":"1 + 1 = 2"}
```

- `messages` may contain multiple turns; every assistant turn is supervised.
  The final message must be an assistant reply.
- Optional reasoning is accepted as `reasoning`, `reasoning_content` or
  `thinking` on assistant messages (or top level for the single-turn shapes).
  It trains the `<think>...</think>` block: the forced `assistant: <think>`
  serving prefill is masked out, while the reasoning body, closing tag and
  final answer are supervised before EOS. See `docs/reasoning.md`.
- Validation can be a separate JSONL file or directory (`val.jsonl` etc).
- A directory may mix `.jsonl` files; mixing `.0zdata` and `.jsonl` in one
  dataset is rejected.

## Optimizer, batching, schedule, checkpoints

- `--train-config FILE` loads a recipe (`model_config`, `[run]`, `[data]`,
  `[optim]`, `[log]`); explicit CLI flags override recipe values. Unknown
  GPU-only fields (`[parallel]`, `bf16`, ...) are ignored by the CPU trainer.
- `--batch-size` × `--grad-accum` gives the number of samples per optimizer
  step. Gradients are averaged token-weighted across all samples (active target
  tokens) and the weights are updated once.
- LR schedule: optional linear warmup then cosine decay to `--lr-min` over
  `--total-steps` (default: current global step + `--steps`). Global step comes
  from the resumed AdamW `.opt` sidecar, so resuming continues the schedule
  instead of rewinding.
- Checkpoints write `<model>.0z` plus optional `<model>.0z.opt` (AdamW moments
  + step count). `--no-checkpoint` starts a fresh optimizer on resume and skips
  writing the sidecar (useful when changing stage/objective).
- Recipes with `checkpoint_dir` save periodic `NAME-stepNNNNNNN.0z` and final
  `NAME-final.0z` checkpoints (also `.opt` sidecars).
- `--val-data` plus `--eval-every N` evaluates held-out loss (initial, periodic
  and final); validation shards use fixed windows or masked docs to match the
  current stage. `val_loss` is canonical token-weighted masked loss over
  supervised tokens; `val_sample_loss` is reported separately as the
  unweighted sample-mean diagnostic (see `docs/evaluation.md`).
- `--data` with no files falls back to the synthetic repeating token pattern
  for quick CPU smoke tests.

## Commands

```sh
cargo build --release -p zero-cli

# 1) pretrain (CPU demo config; use configs/train/pretrain-8xa100.toml on GPU)
0z train --config configs/model/0z-chat.toml --stage pretrain \
  --data /tmp/opencode/demo_focus8/shards --by-doc --shuffle \
  --vocab /tmp/opencode/demo-v2.0ztok --steps 2000 --seq-len 256 \
  --lr 0.0005 --lr-min 0.00005 --warmup 100 \
  --save run/pre.0z --save-every 500

# 2) midtrain (continued pretraining from a checkpoint)
0z train --config configs/model/0z-chat.toml --stage midtrain \
  --data /tmp/opencode/demo_focus8/shards --resume run/pre.0z \
  --shuffle --steps 300 --seq-len 128 --lr 0.0001 \
  --save run/mid.0z --save-every 100

# 3) posttrain / SFT from chat JSONL with masked assistant loss
0z train --config configs/model/0z-chat.toml --stage posttrain \
  --data sft_train.jsonl --val-data sft_val.jsonl \
  --vocab /tmp/opencode/demo-v2.0ztok --resume run/mid.0z \
  --steps 400 --seq-len 256 --batch-size 2 --grad-accum 1 \
  --lr 0.0001 --eval-every 100 --save run/post.0z

# 4) finetune on task/domain JSONL
0z train --config configs/model/0z-chat.toml --stage finetune \
  --data task.jsonl --val-data task_val.jsonl \
  --vocab /tmp/opencode/demo-v2.0ztok --resume run/post.0z \
  --steps 300 --seq-len 128 --shuffle --lr 0.00005 --eval-every 100 \
  --save run/final.0z

# recipe form (CLI flags override recipe fields; 8xA100 recipes expect their
# datasets/checkpoints to exist and are targets for a GPU host)
0z train --train-config /tmp/local-stage-recipe.toml
```

Stage recipes included:

- CPU tiny smoke/target: `configs/train/{pretrain,midtrain,posttrain-sft,finetune}-cpu-tiny.toml`
- 0z-v0 1.5B target (8×A100/H100): `configs/train/{pretrain,midtrain,posttrain-sft,finetune}-8xa100.toml`

## Fixes made for this pipeline

- Fixed document chunking off-by-one that skipped the transition at every chunk
  boundary; added one-token overlap and skipped all-masked chunks.
- `--shuffle` now shuffles fixed-window pretraining too, not just `--by-doc`.
- Multi-shard/directory loading, recipe TOML consumption, `batch_size` ×
  `grad_accum` accumulation, beta/eps settings, global-step LR resume.
- Shared serving/SFT chat template with byte-marked normalization so assistant
  masking keeps leading reply spaces, newlines/code indentation and Bangla/
  Devanagari scripts; JSONL instruction loader for `messages`/`prompt`/
  `instruction` formats; optional `<think>...</think>` reasoning traces with
  masked opening prefill and supervised trace/answer (see `docs/reasoning.md`).
- Checkpoint/optimizer resume restores the trainer global step.

## Local verification (tiny CPU demo, 2026-12-31)

This is the ~287k-parameter `configs/model/0z-chat.toml` synthetic demo model
(not the 1.5B model). Full `cargo test --workspace` passes, including new tests
for chunk overlap, masked loss alignment, window shuffling determinism,
recipe parsing, JSONL loading, shared chat template/masking, batch/masked
gradient parity and optimizer step restore.

End-to-end stage smoke from a random init on the demo data:
- `pretrain` 60 steps: train loss 7.0405 -> 5.5895
- `midtrain` 30 steps (resumed weights + `.opt` at step 60): loss 6.3353 -> 6.0512
- `posttrain` SFT 60 steps on 195 JSONL examples (batch 2): val loss
  6.1124 -> 5.7863
- `finetune` 80 steps on multiplication JSONL (batch 2 × accum 2): val loss
  5.7685 -> 4.6252
All four models and `.opt` sidecars were saved and resumed correctly.

Fine-tuning experiment from the deployed demo-v2 checkpoint:
- Task: multiplication QA JSONL (`What is A * B?`), 65 train / 16 held-out.
- Pure task SFT (400 steps, lr 2e-4): held-out loss 1.0898 -> 0.0491 and
  16/16 held-out exact, while legacy eval stayed 11/11; however SWE-bench
  dropped 3/56 -> 2/56, exposing forgetting.
- Replay-mixed fine-tune (`demo-v3`, 260 examples = 195 chat/code + 65 multiply,
  700 steps, lr 1e-4, seq 128, shuffle, seed 42): held-out multiply loss
  1.0898 -> 0.0767, exact 15/16 (misses e.g. `6 * 6 -> 42`, `7 * 8 -> 54`),
  legacy eval 11/11, SWE-bench 3/56 (5.4%), `0z-harness` PASS.
- The replay-mixed checkpoint is deployed as `/tmp/opencode/demo-v3.0z`
  (vocab `/tmp/opencode/demo-v2.0ztok`) on the live 8080/9101/9102 stack.


## Colab verification (CPU-only runtime, 2026-12-31)

Attempted on the Colab browser connection available from this environment:
`nvidia-smi` absent, `torch.cuda.is_available() == False`, 2 vCPUs and
13 GB RAM (no GPU runtime). Rust 1.101 was installed in the notebook and the
repository was built and tested there:

- `cargo build --release --workspace --bins` and
  `cargo test --workspace --quiet` pass (including a scheduler stats race
  fixed: completion is now counted before delivering `StreamEvent::Done`, so
  callers reading `/stats` immediately after Done always see the update).
- Full stage smoke (pretrain 60 / midtrain 30 / posttrain 60 / finetune 80)
  reproduced the local losses exactly.
- Replay-mixed fine-tune from `demo-v2` (260 JSONL examples = 195 chat/code +
  65 multiply, 700 steps, lr 1e-4, seq 128, shuffle, seed 42) finished in
  14.4 s on 2 vCPUs: held-out multiply loss 1.0898 -> 0.0767, held-out exact
  15/16, `eval_demo.py` 11/11, `0z-harness` PASS, `0z swe-bench` 2/56.
  The resulting checkpoint SHA-256 is identical to the local
  `demo-v3.0z` (`6ee1ff6a...`); the 1-task SWE-bench difference from the
  local 3/56 is one borderline Rust repair whose greedy output flips under
  different CPU floating-point numerics on this tiny model.
- Because this Colab runtime has no GPU, the 0z-v0 1.5B stage was not run; the
  CPU reference trainer fine-tuning pipeline was verified end-to-end there.

Limitations: this is a tiny synthetic model; it memorizes small patterns and
does not reliably generalize arithmetic. Real 1.5B pretraining (30B tokens) is
still blocked by the absence of a corpus and GPU capacity: the 8×A100 stage
recipes are prepared but have not been executed here. The CPU `0z train`
executes all four stages end-to-end.
Post-training currently implements SFT; preference optimization (DPO) is not
part of this change.


## Colab T4 GPU verification (2026-12-31)

The Colab runtime was switched to a Tesla T4 (15,360 MiB, driver 580.82.07,
CUDA 13.0). `zero-gpu` builds with `CUDA_ARCH=compute_75` (T4 is sm_75):

```bash
PATH=/root/.cargo/bin:/usr/local/cuda/bin:$PATH CUDA_ARCH=compute_75 \
  cargo build --release -p zero-cli --features zero-gpu/cuda
```

GPU path additions in `0z train-gpu` / `zero-train` / `zero-gpu`:
- Same staged data pipeline as CPU `0z train`: `.0zdata` windows,
  `--stage posttrain|finetune` JSONL with shared chat template + assistant-only
  prompt masking, `--val-data` masked validation loss, shuffle, batch × grad
  accumulation with token-weighted averaging, cosine/warmup LR schedule.
- Masked cross-entropy CUDA kernels (`cross_entropy_masked_{fwd,bwd}_f32`) and
  backend/device-graph masked forward/backward/eval paths.
- `--resume FILE.0z` plus `.opt` AdamW sidecar save/load on the device trainer,
  `--save`, `--save-every`, `--checkpoint-dir` and periodic/final checkpoints.

Verified on the T4:
- `cargo test -p zero-gpu --features cuda -- --nocapture`: 5/5 kernel parity
  tests pass (also fixed the AdamW kernel test to use non-negative second
  moments so its host reference is finite).
- `cargo test -p zero-train --test gpu_device --features zero-gpu/cuda --
  --nocapture`: 2/2 pass, now also covering masked SFT loss/gradients and
  optimizer-state save/restore resume parity against the CPU tape trainer.
- Real T4 fine-tune of `demo-v2` with the same replay-mixed recipe as the CPU
  run (260 examples = 195 chat/code + 65 multiply, 700 steps, lr 1e-4,
  lr_min 1e-5, warmup 20, seq_len 128, batch 1 × accum 1, shuffle, seed 42,
  gradient checkpointing on): 9.3 s on the T4. Held-out multiply loss
  1.0898 -> 0.0769 (CPU run was 0.0767), held-out exact 3/16 -> 15/16
  (only `6 * 6 -> 42` wrong), `eval_demo.py` 11/11, `0z-harness` PASS,
  `0z swe-bench` 2/56 (same as the Colab CPU run for `demo-v3`).
- The `.0z` + `.opt` sidecar resume was also exercised on GPU: resuming at
  global step 700 loaded the optimizer state and continued to step 701.
- Checkpoint downloaded to `/tmp/opencode/demo-v3-t4.0z`
  (SHA-256 `a350e50a9022eb988631ccbd81abb929df43ccff70e3d0b6ea619dcfc96d342d`)
  and `/tmp/opencode/demo-v3-t4.0z.opt`
  (SHA-256 `d952ec35228f63c35304ca8d911fa136d9ae3c8fa6d962a9a6712c0b01ae3a32`);
  the local server loads it and scores 11/11 on `eval_demo.py`.

Still honest about scale: this run fine-tunes the tiny `0z-chat` demo model
(~1.1 MB `.0z`) that fits on a T4 in fp32. It is not the 0z-v0 1.5B run — full
1.5B fp32 weights + grads + AdamW moments exceed 15 GiB, the requester has no
30B-token corpus yet, and mixed-precision/bf16 GPU training is not implemented.
The 8×A100 recipes remain deployment targets.

## Dataset → train → evaluate workflow (added)

```sh
# Generate/validate/tokenize (see docs/dataset.md), then create an initial
# random checkpoint (dataset/tokenizer files and checkpoints are gitignored).
0z convert --random --config configs/model/0z-tiny.toml \
  --out checkpoints/exp/initial.0z --seed 42

# SFT from JSONL with epoch-derived steps; saves .0z + .opt + config + tokenizer.
0z train --config configs/model/0z-tiny.toml --stage posttrain \
  --resume checkpoints/exp/initial.0z \
  --data data/processed/ds/train.jsonl --val-data data/processed/ds/val.jsonl \
  --vocab data/tokenized/ds.0ztok --seq-len 128 --batch-size 4 \
  --epochs 3 --total-steps 750 --warmup 50 --lr 5e-4 --lr-min 5e-5 \
  --shuffle --seed 42 --eval-every 125 \
  --checkpoint-dir checkpoints/exp --run-name sft1 \
  --save checkpoints/exp/stage1.0z --device cpu

# Resume weights + AdamW state and continue the same schedule.
0z train --config configs/model/0z-tiny.toml --stage posttrain \
  --resume checkpoints/exp/stage1.0z \
  --data data/processed/ds/train.jsonl --val-data data/processed/ds/val.jsonl \
  --vocab data/tokenized/ds.0ztok --seq-len 128 --batch-size 4 \
  --epochs 3 --total-steps 750 --warmup 50 --lr 5e-4 --lr-min 5e-5 \
  --shuffle --seed 42 --eval-every 125 \
  --checkpoint-dir checkpoints/exp --run-name sft2 \
  --save checkpoints/exp/trained.0z --device cpu

# Token-weighted masked loss/perplexity on splits + deterministic generation
# diagnostics (v2 separates empty generation, reasoning-format failure,
# repetition, token-limit truncation, EOS termination, exact and safe answer
# match; legacy fields are retained; see docs/evaluation.md).
0z evaluate --model checkpoints/exp/trained.0z \
  --vocab data/tokenized/ds.0ztok --data data/processed/ds --split all \
  --seq-len 128 --gen-split test --gen-samples 30 --max-new 64 \
  --temperature 0 --seed 42 --report checkpoints/exp/eval_trained.json

# Checked-in reproducible 80-prompt benchmark (arithmetic, reasoning, code,
# language; 20 each) using the same evaluate harness.
0z evaluate --model checkpoints/exp/trained.0z \
  --vocab data/tokenized/ds.0ztok --data data/eval/benchmark-v1.jsonl \
  --split all --seq-len 128 --gen-split test --gen-samples 80 \
  --max-new 64 --temperature 0 --seed 42 \
  --report /tmp/opencode/benchmark-v1-report.json
```

See `docs/evaluation.md` for metric v2 definitions, legacy v1 compatibility,
token-weighted loss rules, parameter accounting, and benchmark details.

New training controls/safeguards: `--epochs` (requires explicit `--data`),
`--device cpu` for `train` and CUDA ordinals for `train-gpu` (CUDA selected
with `cuda`/`cuda:N`/legacy `N`), `--overwrite` opt-in for existing checkpoint
files, sidecar `.config.toml` + `.0ztok` next to every checkpoint, unique
periodic checkpoint paths, and preflight RAM (CPU) / free-VRAM (CUDA) checks
before weight allocation.

Local genuine tiny experiment (2026-12-31, CPU, 119,296-param `0z-tiny`,
600-record original dataset, 750 updates in two resumed stages):
train/val/test loss 6.2514/6.2525/6.2586 -> 2.7396/2.8123/2.8442
(perplexity 518.75/519.32/522.48 -> 15.48/16.65/17.19). Deterministic
generation on 30 test prompts still showed 86.7% repetition and 0% exact
match (10% answer substring), so format/domain loss improved while
open-ended reasoning quality remains weak at this scale.

## Original v2 dataset SFT experiment (2026-12-31, CPU)

Dataset/artifacts are gitignored; the v1 experiment above was left untouched.

- Dataset: `data/processed/0z-original-v2` (seed 4242, 5,000 records;
  train/val/test 3,500/750/750; 7 domains, 127 task families, 231 multi-turn
  records, 4,167 with reasoning traces, 156 explicitly curated basic-fact
  records). 1,147,862 characters; 521,720 BPE tokens (260,964 supervised);
  25–232 tokens per record (mean 104.3) fitting the 256-token context.
- Quality checks: `valid=true`, 0 duplicates/empty/malformed/leakage,
  checksums match metadata, tokenizer 1024/1024 vocab compatible, 0
  over-context records. External validation compiled/ran 1,370 Python/Rust
  records with 1,592 checks (Python 791, Rust 801) and all 1,592 passed.
- Tokenizer: `data/tokenized/0z-original-v2.0ztok` (1,024 vocab, trained on the
  train split).
- Model: existing `configs/model/0z-chat.toml` (1024 vocab, d_model 96,
  context 256, 2 unique blocks × 2 loops): 287,136 total stored parameters
  (231,840 active per pass), 1,148,544 bytes of f32 tensor data (~1.1 MiB);
  no model size increase. Earlier reports recorded 286,464 / 231,168 before
  norm weights and loop-index embeddings were included in parameter
  accounting (see `docs/evaluation.md`); historical result JSON is unchanged.
  Resource estimate for batch 4 × seq 256: ~5.5 MiB weights/grads/AdamW
  parameter state plus ~33 MiB conservative activation estimate (~38.5 MiB
  total), well below host memory.
- Hardware: 8 CPU cores, 5.4 GiB total RAM (~1.3 GiB available), no NVIDIA
  GPU/CUDA toolkit (CPU-only run).
- Initial checkpoint: `checkpoints/0z-original-v2/initial.0z` (random seed 42).
- Training: two resumed CPU SFT stages, 875 optimizer updates each, global
  step 0 → 1750; batch size 4 (grad_accum 1), seq_len 256, AdamW, cosine LR
  5e-4 → 5e-5 with 100 warmup steps, weight decay 0.1, masked assistant loss,
  shuffle seed 42 then 43; 362,925 input tokens seen per stage (725,850 total).
  Stage 1 took ~7.0 min and stage 2 (resuming weights + `.opt` at step 875)
  ~6.5 min: ~13.5 min wall clock total. Stage 1 held-out val loss 7.0039 →
  2.9995; stage 2 final held-out val loss 2.4423 (historical pre-fix logs:
  sample-averaged validation loss; current logs report token-weighted
  `val_loss` plus separate `val_sample_loss`).
- Evaluation (`0z evaluate --split all --seq-len 256`, token-weighted masked
  loss/perplexity): initial train/val/test loss 7.0060/7.0044/7.0073
  (perplexity 1103.27/1101.52/1104.72); trained
  2.4650/2.5584/2.4535 (perplexity 11.76/12.92/11.63).
- Generation (70 test prompts, greedy, max_new 64, 0 prompt truncations;
  **historical legacy v1 metrics** — see `docs/evaluation.md` for v2
  separation of empty generation, reasoning-format failure, and token-limit
  truncation): initial empty 82.9%, repetition 100%, malformed 82.9%,
  truncation 100%, exact/substring match 0%/0%; trained empty 12.9%,
  repetition 80.0%, malformed 15.7%, truncation 24.3%, exact/substring match
  0%/0%, distinct-1/distinct-2 0.515/0.625. Tuned sampling
  (`--temperature 0.7 --top-k 40 --top-p 0.9 --repetition-penalty 1.15`)
  lowered repetition to 7.1% but malformed rose to 24.3% and exact/substring
  remained 0%/0%. Greedy max_new 128 also remained 0%/0%. Manual chat spot
  checks still gave wrong/repetitive answers.
- Honest limitations: loss and perplexity improved strongly, but the 287k-
  parameter model trained on two epochs of programmatically generated tasks
  still fails held-out answer accuracy and often repeats or produces
  malformed/truncated text. The 5,000-record corpus is template/family
  generated rather than natural web text; curated facts are manually authored
  and not externally cross-checked; exact/substring matching is a simple
  diagnostic, not a semantic judge. CUDA/GPU training was not available here,
  and the 1.5B target was not attempted (no GPU and only 5.4 GiB host RAM).
  Remaining generation quality is limited by model scale, data diversity and
  training budget, not hidden with decoding post-processing.
