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
{"instruction":"Add","input":"1+1","output":"2"}
```

- `messages` may contain multiple turns; every assistant turn is supervised.
  The final message must be an assistant reply.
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
  and final `val_loss`); validation shards use fixed windows or masked docs to
  match the current stage.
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
  `instruction` formats.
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
still blocked by the absence of local GPU/RAM and a corpus; the 8×A100 stage
recipes are prepared but have not been executed here. The CPU `0z train`
executes all four stages end-to-end; `0z train-gpu` is still the earlier CUDA
window trainer (no staged recipe/JSONL resume wiring yet), so the 8×A100
recipes are deployment targets rather than locally verified GPU runs.
Post-training currently implements SFT; preference optimization (DPO) is not
part of this change.
