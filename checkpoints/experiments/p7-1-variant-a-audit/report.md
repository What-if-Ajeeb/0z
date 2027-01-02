# P7.1 Read-Only Root-Cause Diagnostic Audit — P7 Variant A Final

**Audit date:** 2027-01-02
**Audited checkpoint:** `checkpoints/experiments/p7-data-mixture/variant_a/checkpoints/p7-variant-a-final.0z`
**Checkpoint SHA-256:** `a3c039290e31d14ef84770509e4e2bbbd67c185ba9d48d9bb8634034e944b643`
**Audit workspace:** `checkpoints/experiments/p7-1-variant-a-audit/`
**Mode:** read-only diagnostic analysis plus PR merge-readiness/strict Git cleanup confined to `checkpoints/experiments/p7-1-variant-a-audit/`. No training, fine-tuning, source, tokenizer, dataset, checkpoint, optimizer, config, decoding-default, or historical-report edits.

---

## 1. Executive summary

The P7 Variant A final checkpoint is structurally and numerically intact. The audited failure is **not explained by any confirmed defect** in the checkpoint, tokenizer, chat template/SFT masking, logits/softmax, MoE router/experts, loop/recurrent stack, attention/RoPE/KV cache, training artifacts, or production CLI/engine implementation.

What the evidence does show:

1. **Strong evidence of a tiny-model capacity/data-scale and data-coverage limit.** Variant A has only 789,888 parameters, was trained on 3,495 unique records for 2 epochs, and reached canonical test loss 1.4689 but only **7/750 exact matches (0.93%)** with **45.47% repetition** and **12.8% reasoning-format failure**.
2. **Strong evidence of a severe reasoning-target / target-mode distribution mismatch.** 79.53% of realized training target turns are reasoning targets, while the default CLI runs non-thinking. Non-reasoning targets are **0/108 exact across all 24 P7 checkpoints** (86.11% repetition and 55.56% truncation for Variant A's 108 non-reasoning examples). Even thinking mode produces short/wrong answers and one truncated unclosed-reasoning response.
3. **Strong evidence of repetition/EOS/termination calibration failure.** Non-thinking greedy mode hits the 64-token limit on 5/6 prompts; EOS is in the top-10 only 2/347 steps and is rank 1 only 1/347 steps. Thinking greedy terminates with EOS on 5/6 prompts but produces malformed reasoning and wrong/short content.
4. **Confirmed operational mismatch between default CLI and canonical evaluation.** Default `0z chat` uses the non-thinking template, sampled decoding (`T=0.8`, top-k 40, top-p 0.9, seed 42), and `max_new=48`; canonical evaluation is target-matched thinking/non-thinking, greedy, `max_new=64`. `0z generate` uses raw prompts. The CLI implementation faithfully reproduces the engine, but users comparing default chat with canonical P7 metrics are comparing different protocols.
5. **Two confirmed documentation issues, neither causing a model/runtime bug:** `docs/reasoning.md:80` incorrectly says non-`--thinking` chat uses raw prompts, and the template's displayed double space before `<think` is collapsed by the tokenizer normalizer identically in SFT and serving.

No P7-specific runtime regression was found. P3 step 500, P5 step 1500, and P7 Variant A show the same qualitative pattern: healthy finite internals and exact numerical/cache equivalence, with severe malformed/degenerate text and near-zero strict exact correctness.

---

## 2. Method, evidence base, and protected baseline

### 2.1 Protected baseline

Before analysis, `protected-sha256.txt` was created with **1,649 entries** covering protected repository files. The pre-analysis, post-analysis, pre-commit, and post-cleanup checks each reported **1,649/1,649 OK**. The manifest is retained and can be re-verified at any time with:

```sh
sha256sum -c checkpoints/experiments/p7-1-variant-a-audit/protected-sha256.txt
```

No protected file was modified. Check logs are generated artifacts and are not committed; see Sections 8–10.

### 2.2 Raw diagnostic evidence

An isolated Rust diagnostic crate is retained under:

`checkpoints/experiments/p7-1-variant-a-audit/scripts/audit_diag/`

with local build target directory `checkpoints/experiments/p7-1-variant-a-audit/build/audit_diag` (generated and not committed). The harness replicates `Model::forward_hidden` bit-for-bit and uses the public `Engine`, tokenizer, and cache APIs. It was run read-only against:

- P7 Variant A final → generated raw JSONL `raw/a_step1750_final.jsonl` (31,094,771 bytes; 19 records)
- P5 step 1500 historical → `raw/p5_step1500.jsonl` (22,965,283 bytes; 19 records)
- P3 step 500 historical → `raw/p3_step500.jsonl` (16,474,396 bytes; 19 records)

Each raw JSONL contains six prompt generations, twelve greedy trajectories (six non-thinking + six thinking), and one tokenizer summary. **The generated raw JSONL dumps and CLI probe dump (`raw/cli_probes.json`) are intentionally not committed** under strict Git cleanup: they are large generated outputs reproducible from the retained harness and protected checkpoints/tokenizer, while the compact diagnostic JSON summaries retain the findings and hashes. The production CLI was probed by `scripts/run_cli_probes.py` → local `raw/cli_probes.json` (18 `chat` probes + 12 `generate` probes, each with a duplicate-run determinism check). `scripts/analyze_p7_1.py` rebuilds the ten retained JSON artifacts from locally generated raw inputs plus existing read-only P7/P6.1 artifacts. Exact regeneration commands are in Section 10.

### 2.3 Classification legend

- **Confirmed bug** — a source/documentation/behavior defect directly demonstrated by code and reproduction.
- **Confirmed protocol mismatch** — different inputs/settings used by two paths; not necessarily an implementation defect.
- **Strong evidence** — consistent quantitative evidence from multiple independent checks, but not a single deterministic code defect.
- **Possible contributor** — plausible amplifying factor with partial evidence.
- **No issue** — checked and found healthy/aligned.
- **Unable to verify** — cannot be tested on this host.

### 2.4 Strict Git cleanup, removed generated artifacts, and PR size

A strict cleanup removed generated raw diagnostic dumps, CLI probe raw output, and logs from the PR tree. Raw JSONLs had previously been compressed deterministically with `gzip -n -9`; before removal, each `.jsonl.gz` decompressed byte-for-byte to the original JSONL SHA-256, all 19 records parsed as valid JSONL, and no field/token/raw output changed:

| Generated evidence (removed from PR tree) | Original JSONL bytes | `.jsonl.gz` bytes | Original SHA-256 (verified before removal) | `.jsonl.gz` SHA-256 (verified before removal) |
|---|---:|---:|---|---|
| `raw/a_step1750_final.jsonl` | 31,094,771 | 8,539,536 | `f2a622475199fcfec4a277e5656fe0b9c8f31d00eee4bdce91d1df73129d0ca0` | `0af64878a1cd50dd74dec42024b89b69b4334dad513ff169288090e0f25206a3` |
| `raw/p5_step1500.jsonl` | 22,965,283 | 6,290,591 | `edd5a83b2c006862543b7b335451a1db938adf67beab980adf4795401d0cf0ad` | `2fbc166006fa67dafe7eff16d837042226aa400bf350ada1f7d4d1a2beac4ddd` |
| `raw/p3_step500.jsonl` | 16,474,396 | 4,128,298 | `fe68190ec5ab2a5b1af557ab08c4c0095afe3fff1660c33bc438060fe8f0d3a9` | `d95bd7312bb2130469eb856a94953132190382ccfd0c82ba3bb868b5610c763e` |
| **Total** | **70,534,450** | **18,958,425** | — | — |

These raw files and `raw/cli_probes.json` (26,583 bytes) are not essential to preserve as committed bytes: the retained Rust harness and Python scripts regenerate them from protected inputs, and their SHA-256 values above remain reproducibility checks. All 10 `logs/*.log` files (550,391 bytes) were also removed from Git; protected checks are reproducible via `protected-sha256.txt`. In total, strict cleanup removed 14 generated files (19,535,399 bytes) from the PR tree and added audit-local `.gitignore` rules for local raw/build/log/cache outputs.

PR-tracked audit tree sizes:

- **Original audit commit** (`99b78ad`): 31 files, **73,424,882 bytes**; whole HEAD tree 248 files, **76,359,124 bytes**.
- **After compression commit** (`c50126a`, before strict cleanup): 32 files, **21,867,046 bytes**; whole HEAD tree 249 files, **24,801,288 bytes**.
- **After strict cleanup** (this commit): 19 files, **2,337,046 bytes**; whole HEAD tree 236 files, **5,271,288 bytes**.

The current PR tree retains only `report.md`, the ten compact diagnostic summary JSON artifacts, `protected-sha256.txt`, reproduction/verification scripts plus their minimal Cargo manifest/lock/source, and audit-local `.gitignore` (see Section 9).

Trade-off / known limitation: existing commit history was preserved and no force-push/history rewrite was performed. Earlier commits (`99b78ad`, `c50126a`) therefore still contain the original/compressed raw blobs and logs in Git history even though they are absent from the current PR tree/diff. The PR checkout and current diff are small; clone/Git-object history retains old blobs. No evidence was lost from repository history, and the raw outputs remain reproducible from retained scripts and protected checkpoints/tokenizer.

---

## 3. Detailed findings by artifact

### 3.1 `checkpoint_integrity.json` — **No issue**

- Final checkpoint SHA-256 matches expected: `a3c039290e31d14ef84770509e4e2bbbd67c185ba9d48d9bb8634034e944b643`.
- File size: 3,165,248 bytes; 91 f32 tensors; 789,888 total parameters; data bytes 3,159,552.
- Header tensor count 91 and data-byte count match on-disk layout.
- All Variant A checkpoints (step 0 through 1750) pass integrity checks; existing P7 checkpoint integrity cross-check also passes.
- `.opt` sidecar passes magic/version/step-1750/tensor-count-91/length-sum-789888/lengths-match-manifest/file-bytes-6319492/trailing-zero checks.
- Optimizer moments are all finite: `m` range `[-0.04598, 0.03820]`, `v` range `[1.46e-12, 0.006297]`, zero negative `v` values.
- No corruption, truncation, shape mismatch, or optimizer-step mismatch was found.

**Tensor/layout note:** 91 tensors include embeddings, loop embeddings, norm weights, per-block attention, router, shared expert, four routed experts, and output weights; all parameter counts and shapes match the `.config.toml` manifest. No individual tensor is implicated.

---

### 3.2 `tokenizer_audit.json` — **No issue**

- Frozen tokenizer `data/tokenized/0z-original-v2.0ztok` SHA-256:
  `043812ed85e0c99fe4e2c66895cbdbd5e9e41d2e3621f187a30a2de29c49e17b` — matches expected and final checkpoint `.0ztok` sidecar.
- `vocab_size=1024`, `BOS=256`, `EOS=257`, `UNK=258`.
- `<think`/`</think` are ordinary BPE text, not special token IDs.
- All six prompt encodings (`hi`, `Hello`, `2+8-5`, `What is red?`, `Who are you?`, `tum kon ho`):
  - stay within vocab range,
  - start with BOS 256,
  - contain no EOS 257,
  - are identical across A/P5/P3,
  - and thinking prefill is an exact extension of the non-thinking prompt by the six-token suffix `[32, 60, 328, 259, 107, 62]`.
- All piece concatenations match normalized rendered text.

**Double-space note:** The literal rendered thinking prompt contains two spaces after `assistant:` because the template separator plus `THINK_OPEN` (`" <think"`) both contribute a space. `crates/zero-tokenizer/src/normalize.rs` collapses horizontal whitespace runs before BPE, so the actual token sequence contains **one** space token (id 32). SFT and serving use the same normalizer, so there is no train/serve token mismatch. This is a documentation representation issue (C3 below), not a runtime tokenizer bug.

---

### 3.3 `prompt_format_audit.json` — **No structural template/SFT-masking bug; strong target-mode mismatch for default CLI**

**Aligned:**
- SFT and canonical target-matched evaluation share the same chat template (`crates/zero-tokenizer/src/chat.rs`), BOS/EOS handling, and `mask_prompt` pipeline.
- For all 3,495 v3 training, 749 validation, and 80 benchmark-v2 records in the historical P6 format audit, the prompt token sequence is an exact token prefix of the SFT encoding.
- Mask checks: BOS at index 0 with mask 0; EOS at final index with mask 1; no extra EOS beyond final; final assistant suffix all supervised; 164/3495 train records are multi-turn with earlier assistant turn supervised as designed.
- No reasoning tags leaked into wrong fields; no training/evaluation template divergence.

**Mismatches:**
- Variant A realized training: 5,828 reasoning target draws vs 1,500 non-reasoning target draws = **79.53% reasoning** of 7,328 assistant-target-turn draws (from 7,000 whole-record sample draws; reconciliation in §3.8.1). Dataset records: 2,910/3,495 last-target reasoning (83.26% of last turns); final-target counts 2,910 reasoning / 585 non-reasoning. v3 train reasoning fraction 0.8326; v3 val 0.8211.
- Canonical v3 test protocol: target-matched mode per example — 642 reasoning / 108 non-reasoning.
- Default CLI chat: non-thinking template (`thinking=false`), sampled decoding, `max_new=48`.
- Default `0z generate`: raw prompt, no chat template, sampled, `max_new=64`.
- Variant A has 79.53% reasoning-target draws while default chat is non-thinking; this is a strong alignment mismatch, not a template bug.

**Confirmed documentation/behavior mismatch:** see C1 (`docs/reasoning.md:80`).

---

### 3.4 `logit_diagnostics.json` — **No numerical logit/softmax defect; strong behavioral degeneration**

**Numerical checks:**
- All logits finite; no non-finite values.
- Greedy top-1 matches every generated token (347/347 non-thinking steps and 233/233 thinking steps for A).
- Softmax sums ≈ 1; no numerical instability or masked-token leakage.

**Six-prompt greedy behavior (Variant A):**

| Mode | Prompt | Termination | Len | Output summary |
|---|---|---|---:|---|
| Non-thinking | `hi` | token_limit | 64 | ` Me recccccccc...` |
| Non-thinking | `Hello` | token_limit | 64 | ` the scald d dcccc...` |
| Non-thinking | `2+8-5` | token_limit | 64 | ` scy sced sced sced, writtcccc...` |
| Non-thinking | `What is red?` | token_limit | 64 | ` S Scccccccc...` |
| Non-thinking | `Who are you?` | token_limit | 64 | ` S S S S S S ...` |
| Non-thinking | `tum kon ho` | eos | 27 | ` Scededededededed... to the the the ... met.` |
| Thinking | `hi` | eos | 18 | reasoning unclosed/truncated: `The palfersers = 3/3 + 3 = 3...`, empty content |
| Thinking | `Hello` | eos | 33 | malformed reasoning then content `12` |
| Thinking | `2+8-5` | token_limit | 64 | malformed reasoning, then content `DCCCCCCCCCCCCCCCCCCCCCCCCCCCC` |
| Thinking | `What is red?` | eos | 41 | malformed reasoning, content `22` |
| Thinking | `Who are you?` | eos | 36 | malformed reasoning, content `2` |
| Thinking | `tum kon ho` | eos | 41 | malformed reasoning, content `120 J` |

**Aggregate greedy statistics:**

- **Non-thinking (347 steps):** EOS emitted 1/6 prompts; token limit 5/6; median entropy **4.081 nats**; median EOS probability **0.000510**; EOS in top-10 **2/347**, EOS rank 1 **1/347**.
- **Thinking (233 steps):** EOS emitted 5/6; token limit 1/6; reasoning truncated 1/6; closing `</think` present in 5/6; median entropy **3.412 nats**; median EOS probability **0.000672**; EOS in top-10 **35/233**, EOS rank 1 **5/233**.
- First-step top-1 margins are often small; the committed `logit_diagnostics.json` records per-step compact series and first/last top-10 summaries. Full per-step top-10/full-logit raw output is regenerated locally by `scripts/audit_diag` (`raw/a_step1750_final.jsonl`, not committed; Section 10) and referenced by location from `logit_diagnostics.json`.

**Conclusion:** Logits/softmax and greedy sampling implementation are numerically correct. The outputs are genuinely what the model prefers: repetition loops, weak EOS calibration, and malformed reasoning/answers. This is strong behavioral evidence of capacity/data/decoding failure, not a logit bug.

---

### 3.5 `moe_routing_diagnostics.json` — **No issue**

For Variant A:
- Router entropy median **1.3431 nats** (0.9689 of maximum ln 4 = 1.3863).
- Selected-weight median 0.5000; maximum 0.8910; no saturated selected weights >0.99 (count 0).
- Expert selection totals (8 router-layer passes over 12 trajectories): expert 0: 2,309; expert 1: 2,833; expert 2: 3,276; expert 3: 2,878.
- All four experts used in every block/loop; dead experts `[]`; non-finite router/MoE layer evaluations = 0.
- Modest layer skew exists (e.g., block 2/loop 0 favors expert 0 at 417 vs expert 1 at 215; block 2/loop 1 favors expert 0 at 456 vs expert 1 at 200), but routing is not collapsed and all experts remain active.
- P5/P3 show the same broad health with similar moderate skew.

No router collapse, dead-expert failure, saturation, or MoE non-finite defect.

---

### 3.6 `loop_diagnostics.json` — **No issue; smooth measurable norm growth**

Variant A observes 8 loop-layer passes (4 unique blocks × 2 loops):

- Median hidden norm grows from **0.6996** before pass 0 to **1.5411** after pass 7; sequence medians: 0.700 → 0.714 → 0.903 → 0.954 → 1.017 → 1.060 → 1.189 → 1.304 → 1.541.
- Median cosine similarity: after attention **0.9682**, after MoE **0.9743**.
- Maximum post-MoE norm **4.4644**; non-finite layer evaluations = 0.
- Loop-embedding relative norm delta median ≈ 0.0101 (small consistent perturbation).
- P5 max post-MoE norm 3.9138; P3 max 2.4090; all finite. No explosion, saturation, divergence, or non-finite state.

---

### 3.7 `attention_diagnostics.json` — **No issue**

Variant A:
- Head entropy mean median **3.060 nats**; first-token attention mass median **0.0310**.
- Attention score range **[-14.494, 12.043]**; all finite.
- RoPE q/k norm preservation max absolute deviation **3.09e-08 / 4.60e-08** (floating-point round-off scale).
- KV store failures **0/5,648**; layer-count mismatches **0**.
- Manual attention vs model reference: max absolute logit difference **0.0**, bit mismatches **0** across 12 trajectories / 706 checked positions.
- KV incremental vs full-prefix equivalence: max absolute prefix difference **0.0** across 580 checked positions.
- Paged KV vs contiguous KV greedy equivalence: **True** for all trajectories, 580 generated IDs checked.
- No non-finite values.

P5 and P3 pass identical equivalence checks with 0.0 differences and true paged-vs-contiguous greedy matching. No attention/RoPE/KV implementation bug.

---

### 3.8 `training_artifact_audit.json` — **No artifact corruption; live GPU parity unable to verify**

- Training command (`0z train-gpu`), config, environment, status, mixture manifest, checkpoint files, and canonical evaluation cross-checks are complete and internally consistent.
- Config SHA-256 `282f112f...` matches expected; deterministic mixture SHA-256 `39f107ca...` matches P7 manifest.
- Realized schedule: 1,750 optimizer updates, batch 4, grad accumulation 1, 7,000 whole-record sample draws (= 7,328 assistant-target-turn draws: 5,828 R / 1,500 N; §3.8.1), 726,670 trainer input-feed tokens, **367,327 supervised assistant-mask tokens**, 2 epochs, all 3,495 unique IDs drawn, no oversampling.
- Training log: 71 logged step points matching 1 + every 25 through 1750; all losses and grad norms finite; `any_nan_or_inf_in_log=false`.
- Initial val loss 7.0492 → final val loss **1.5869**; final val sample loss 1.5486; final test loss **1.4689**; periodic val losses decrease monotonically through step 1750.
- Done line confirms `steps=1750`, `data_samples=3495`, `epochs=2`, `tokens_seen=726670`.
- Every P7 checkpoint target-matched output (750 examples each) matches canonical `0z evaluate` metrics, per-domain aggregates, and published examples: total mismatches **0**.
- GPU environment provenance: Tesla T4, CUDA 13.0, binary SHA `f57c47d6...`, f32 kernels with gradient checkpointing. Archived aborted local CPU run (~step 1050) was never resumed/merged/evaluated and is excluded.

**Limitation — unable to verify live GPU kernel parity:** this audit host is aarch64 CPU-only with no CUDA/GPU, so GPU forward/backward kernels cannot be replayed live here. Artifact-level checks show no evidence of GPU corruption. This is recorded as `unable to verify live GPU kernel parity`, not as a confirmed defect.

#### 3.8.1 Training token/draw accounting reconciliation — **Resolved**

The figures 5,828; 1,500; and 7,000 use different counting units; they reconcile exactly from the source artifacts and scripts:

- **7,000 training sample draws** are whole-record/sequence sample draws, not tokens and not assistant turns: 1,750 optimizer updates × batch size 4 = 7,000 draws, where each draw selects one materialized JSONL record (one training sequence/example for a batch slot).
- **5,828 reasoning target draws + 1,500 non-reasoning target draws = 7,328 assistant-target-turn draws** are supervised assistant message turns (mask=1), not records and not tokens. Every assistant turn is supervised. A single-turn record contributes one target-turn draw; a two-assistant-turn record contributes two target-turn draws (both assistant turns).
- The source v3 training set has 3,495 unique records and 3,659 assistant target turns (2,910 reasoning / 749 non-reasoning); 164 records contain two assistant turns and the rest contain one. Across the realized 7,000 whole-record sample draws, **6,672 draws are single-assistant-turn records** and **328 draws are two-assistant-turn records** (the 164 multi-turn records drawn twice over two full epochs; the 10 partial-epoch draws are single-turn).
- Therefore the exact identity is: **7,000 whole-record sample draws + 328 extra turns from two-turn record draws = 7,328 assistant-target-turn draws**. Category breakdown of the 7,000 record draws: 5,748 draws of 1R/0N → 5,748 R; 80 draws of 1R/1N → 80 R + 80 N; 924 draws of 0R/1N → 924 N; and 248 draws of 0R/2N → 496 N. Thus 5,828 R + 1,500 N = 7,328 target turns, and the reasoning fraction is **5,828 / 7,328 = 79.5306%** (not 5,828 / 7,000). The dataset-level fraction is 2,910 / 3,659 = 79.5299%.
- **Token units are separate:** the same 7,000 draws consumed 726,670 trainer input-feed tokens and 367,327 supervised assistant-mask tokens. None of 5,828, 1,500, or 7,000 is a token count.

Source evidence: `checkpoints/experiments/p7-data-mixture/scripts/build_mixtures.py` (`realized_schedule`, lines 162–204) loops over 7,000 sample draws and each draw adds the selected record's `reasoning_targets`, `nonreasoning_targets`, `input_tokens`, and `supervised_tokens`; `checkpoints/experiments/p7-data-mixture/mixture_manifest.json` (`variants.variant_a.realized_training_schedule_seed42` and `p5_baseline_schedule_audit`) stores the resulting counts; `checkpoints/experiments/p7-data-mixture/preflight/preflight_report.md` lines 53–54 and 130–143 document the same units; `checkpoints/experiments/p7-data-mixture/scripts/verify_mixtures.py` lines 132–184 independently replays the seeded shuffle and asserts agreement. `scripts/verify_token_accounting.py` in this audit directory independently replays the same deterministic schedule from the materialized Variant A mixture and TSV, verifies all counts and the identity above, and reports `all_ok=true` (15/15 checks true). **Status: fully reconciled; no missing evidence or unresolved discrepancy.**

---

### 3.9 `inference_path_comparison.json` — **Confirmed CLI-vs-canonical protocol mismatch; CLI implementation faithful to engine**

**Implementation check:** All 18 `0z chat` probes and 12 `0z generate` probes returned exit code 0, were deterministic on duplicate runs, and matched independent engine reproductions:
- chat parsed content matches engine for all conditions and six prompts;
- chat parsed thinking matches engine for thinking probes;
- truncated-reasoning warning matches engine;
- `0z generate` stdout matches raw engine output exactly for all conditions.

**Protocol difference (reference):**

| Path | Prompt encoding | Decoding | `max_new` |
|---|---|---|---:|
| Canonical `evaluate` | target-matched chat template; thinking prefill iff expected assistant has reasoning | greedy `T=0.0`, top-k 0, top-p 1.0, seed 42 | 64 |
| `0z chat` default | non-thinking chat template | sampled `T=0.8`, top-k 40, top-p 0.9, seed 42 | 48 |
| `0z chat --thinking` | thinking chat template | same sampled defaults unless overridden | 48 |
| `0z generate` | raw BOS + prompt, no chat roles | sampled defaults | 64 |

- Default CLI chat outputs often differ qualitatively from canonical output; for example, on `2+8-5` default sampled chat produced `" = 350 g. L, so the concal mL. W: C7400 g s sugar."` whereas canonical protocol is greedy/target-matched.
- Even when matching greedy/max-64 (and even thinking greedy), outputs remain malformed/short-wrong on these prompts — so protocol mismatch is a major **operational/interpretive** cause but not the sole root cause of the model's failures.

---

### 3.10 `historical_comparison.json` — **No P7-specific runtime regression; shared scale/data/format limitation**

Historical comparison uses the same frozen tokenizer and v3 held-out test split under target-matched greedy evaluation:

| Model | Exact | Repetition | Format fail | Truncation | EOS terminated | Test loss |
|---|---:|---:|---:|---:|---:|---:|
| P3 step 500 (287,136 params) | 3/750 (0.40%) | 532 (70.93%) | 197 (26.27%) | 237 (31.60%) | 513 (68.40%) | n/a in P6.1 summary |
| P5 step 1500 (789,888 params) | 7/750 (0.93%) | 321 (42.80%) | 105 (14.00%) | 76 (10.13%) | 674 (89.87%) | 1.5519 |
| P7 Variant A final (789,888 params) | 7/750 (0.93%) | 341 (45.47%) | 96 (12.80%) | 130 (17.33%) | 620 (82.67%) | 1.4689 |
| P7 Variant B (50/50 mix) | 4/750 (0.53%) | 588 (78.40%) | 253 (33.73%) | 234 (31.20%) | 516 (68.80%) | 2.0953 |
| P7 Variant C (25/75 mix) | 1/750 (0.13%) | 350 (46.67%) | 121 (16.13%) | 92 (12.27%) | 658 (87.73%) | 2.0502 |

- P5 vs fresh A exact-match difference: 0.0 (7 vs 7; exact McNemar two-sided p = 1.0). A improves test loss modestly (1.5519 → 1.4689) but not exact correctness; truncation is higher (130 vs 76).
- All 24 P7 checkpoints have **0/108 exact on non-reasoning targets**; P3/P5 benchmark-v2 exact is **0/80**.
- Counterfactual secondary (evaluation-mode mismatch applied uniformly) is worse for all models: P3 0/750 exact, P5 0/750, A 0/750, with high format failure (A 386/750) and repetition (A 479/750).
- P3 has a different smaller architecture (d_model 96, 2 blocks, 287,136 params), so P3→P5 is not an architecture-isolated causal experiment. P5 and P7 A share architecture/config family but are distinct training runs/weights; P5 is not P7's training baseline.

**Conclusion:** P7 A is not a new runtime regression. All checked historical models show normal/finite internal numerical behavior alongside severe repetition/format/termination failure and near-zero exact correctness. This supports a shared small-model/scale/data/format capability limitation.

---

## 4. Confirmed issues with exact reproduction and fixes

### C1 — Confirmed documentation/behavior bug: non-thinking `0z chat` does not use a raw prompt

- **Classification:** Confirmed bug (documentation/implementation behavior mismatch). Not a model-runtime defect.
- **File/line:** `docs/reasoning.md:80`.
- **Code:** `crates/zero-cli/src/cmd/chat.rs`, `run()` lines 73–75:
  - builds `ChatMessage::new("user", text)` and calls `encode_chat_prompt_with_thinking(&msgs, &vocab, a.thinking)` regardless of `a.thinking`;
  - with `--thinking` absent, it still renders `user: ...\nassistant:` rather than a raw prompt.
- **Function/tensor:** `chat::run`; tensor N/A.
- **Reproduction:**
  ```sh
  cd /root/0z
  printf 'hi\nexit\n' | target/release/0z chat \
    --model checkpoints/experiments/p7-data-mixture/variant_a/checkpoints/p7-variant-a-final.0z \
    --vocab data/tokenized/0z-original-v2.0ztok
  ```
  Compare the prompt path in `tokenizer_audit.json` / `prompt_format_audit.json`, and in local generated `raw/cli_probes.json` if CLI probes are re-run (Section 10).
- **Expected per docs:** existing raw-prompt REPL behavior for `hi` → raw IDs `[256, 524]`.
- **Actual:** chat non-thinking prompt IDs `[256, 292, 366, 105, 294]` (chat template `user: hi\nassistant:`), not raw `[256, 524]`.
- **Impact:** docs misdescribe CLI prompt behavior; model/SFT behavior is unaffected because chat deliberately uses the chat template.
- **Recommended fix (not applied in this read-only audit):** update `docs/reasoning.md` to state that `0z chat` always uses the chat template (thinking prefill only when `--thinking`), and that `0z generate` uses raw completion. If raw chat behavior is actually required, implement an explicit raw mode and document it.
- **Deferred from this PR:** documentation/production edits are out of scope for the P7.1 audit PR. Recommended correction is recorded here for a separate documentation-only PR; this PR does not modify `docs/reasoning.md` or production code.

### C2 — Confirmed operational protocol mismatch: default CLI vs canonical evaluation

- **Classification:** Confirmed protocol mismatch; CLI implementation itself is faithful to the engine. Not a model-runtime bug.
- **Files/functions:**
  - `crates/zero-cli/src/cmd/chat.rs`: `effective_max_new()` lines 16–22 (default 48), `run()` lines 73–75 (chat template always; thinking flag false unless passed);
  - `crates/zero-cli/src/cmd/common.rs`: model/sampler defaults (`T=0.8`, top-k 40, top-p 0.9, seed 42);
  - `crates/zero-cli/src/cmd/evaluate.rs`: target-matched mode; greedy, `max_new=64` (around lines 721, 765–767);
  - `crates/zero-cli/src/cmd/generate.rs`: line 41 raw `encode_prompt`.
- **Tensor:** N/A (decoding/config path).
- **Reproduction:**
  ```sh
  cd /root/0z
  printf '2+8-5\nexit\n' | target/release/0z chat \
    --model checkpoints/experiments/p7-data-mixture/variant_a/checkpoints/p7-variant-a-final.0z \
    --vocab data/tokenized/0z-original-v2.0ztok
  ```
  Compare with canonical evaluation settings in `inference_path_comparison.json` and greedy engine output in `logit_diagnostics.json` (or locally regenerated `raw/a_step1750_final.jsonl`; not committed).
- **Expected if comparing to canonical metrics:** target-matched prompt mode, greedy decoding, max_new 64.
- **Actual default chat:** non-thinking prompt, sampled decoding, max_new 48. On `2+8-5`, default chat returned `" = 350 g. L, so the concal mL. W: C7400 g s sugar."`
- **Impact:** users see outputs from a different protocol than the canonical P7 evaluation; this amplifies apparent degradation and makes casual comparisons invalid. However, canonical greedy/thinking outputs are still malformed on the six probes.
- **Recommended fix:** document the exact protocol distinction prominently; add a canonical-evaluation-compatible CLI flag/preset (e.g. target-matched mode + greedy + 64) or a clear warning when comparing CLI output to canonical metrics; do not alter model weights/checkpoints.

### C3 — Confirmed documentation/representation note: displayed double space collapses in tokenization

- **Classification:** Confirmed documentation/representation note; no train/eval mismatch.
- **Files/functions:** `crates/zero-tokenizer/src/chat.rs` template + `crates/zero-tokenizer/src/normalize.rs` normalization.
- **Tensor:** N/A.
- **Reproduction/evidence:** `tokenizer_audit.json.double_space_normalization` and `prompt_tokenizations`. Literal thinking prefill renders `assistant:  <think` (two spaces), but encoded prompt contains single space token id 32 followed by `[60, 328, 259, 107, 62]` (`<`, `th`, `in`, `k`, `>`). SFT and serving both normalize identically.
- **Expected per docs:** visual double-space depiction `assistant:  <think`.
- **Actual tokenized sequence:** one space token before `<think`; no loss of semantic content.
- **Impact:** none on training/serving consistency.
- **Recommended fix:** note in `docs/reasoning.md` that horizontal whitespace is normalized to a single space before BPE; do not change template spacing unless normalization semantics are intentionally changed.

---

## 5. Ranked top five causes / contributors

No confirmed runtime/model implementation bug explains the failure. The best-supported causal ranking is:

1. **Strong evidence — Model capacity and training-data scale.**
   789,888 parameters, d_model 128, 4 unique blocks × 2 loops, 4 routed experts, vocab 1024; only 3,495 unique training records, max frequency 1, no oversampling, 2 epochs, 367,327 supervised mask tokens. Canonical test loss 1.4689 yet 7/750 exact (0.93%), benchmark-v2 0/80, and identical qualitative failure across P3/P5/P7. This is the dominant hypothesis.

2. **Strong evidence — Reasoning-heavy target distribution and target-mode mismatch.**
   79.53% reasoning-target draws in training (2,910/3,495 last assistant reasoning; 83.26% record reasoning fraction), while default chat is non-thinking. Non-reasoning targets are 0/108 exact across all 24 P7 checkpoints; A non-reasoning has 86.11% repetition and 55.56% truncation. Thinking mode yields EOS 5/6 and closing tags 5/6, but still malformed/short-wrong content. This is a strong contributor, not the sole cause.

3. **Strong evidence — Repetition/EOS/termination calibration and general degeneration.**
   Canonical A: repetition 341/750 (45.47%), format failure 96/750 (12.80%), truncation 130/750 (17.33%). Non-thinking greedy EOS rank 1 only 1/347 steps, top-10 2/347, median entropy 4.081 nats, median EOS probability 0.000510; 5/6 prompts hit the token limit. Thinking mode median entropy 3.412, EOS rank 1 5/233, EOS top-10 35/233; one unclosed/truncated reasoning. A numerically correct model can still produce this behavioral pathology.

4. **Possible contributor / confirmed operational mismatch — Default CLI protocol vs canonical evaluation.**
   Default chat: non-thinking prompt, sampled (`T=0.8`, top-k 40, top-p 0.9, seed 42), `max_new=48`. Canonical: target-matched prompt, greedy, `max_new=64`. Generate: raw prompt. This mismatch amplifies user-visible garbage and invalidates direct CLI-to-canonical comparisons, but even canonical greedy/thinking outputs fail on the six probes.

5. **Possible contributor — Data composition, domain/answer-format coverage, and mixture ratio limits.**
   Only ~500 records per domain across math, python, science, conversation, rust, general, reasoning; final answers heavily short (1,773 ≤10 chars; 921 medium; 801 long >40); 164 multi-turn records. P7 mixture variants B/C (50/50 and 25/75) do not solve correctness (B 4/750, C 1/750; both higher repetition than A), and benchmark-v2 exact is 0/80 for P3/P5. Mixture-ratio-only tuning at this scale is not yielding usable correctness signal.

**Not causal contributors (checked and excluded):** checkpoint/sidecar corruption, optimizer-state damage, tokenizer hash/vocab/special-token mismatch, template/SFT-mask divergence, numerical logits/softmax bug, MoE router collapse/dead experts, loop explosion/collapse, attention/RoPE/KV cache defect, incremental-vs-full or paged-vs-contiguous mismatch, training-log corruption, GPU-log provenance inconsistency, CLI-vs-engine implementation mismatch. Live GPU kernel parity is the only remaining unverified area.

---

## 6. Answers to the 10 final audit questions

1. **Is the P7 Variant A final checkpoint intact, correctly laid out, and free of corruption?**
   **Yes — no issue.** SHA-256 matches `a3c03929...`; 91 f32 tensors; 789,888 parameters; `.opt` sidecar passes magic/version/step/tensor-count/lengths/file-size/finiteness/`v≥0` checks. All Variant A checkpoints pass.

2. **Is the tokenizer frozen and consistent across training, serving, and historical checkpoints?**
   **Yes — no issue.** Frozen tokenizer SHA `043812ed...` matches checkpoint sidecar; vocab 1024, BOS 256, EOS 257, UNK 258; all six prompts tokenize identically across A/P5/P3; thinking prompt is an exact six-token extension; no EOS in prompts.

3. **Is the chat template, normalization, and SFT mask aligned between training and canonical evaluation?**
   **Yes structurally — no issue.** Prompt tokens are exact prefixes of SFT encodings; BOS/EOS and assistant-suffix masks match; no prompt leak; double-space display collapses identically in SFT and serving. There are two documentation inaccuracies (C1, C3), but no train/eval token or masking mismatch.

4. **Is there a logits/softmax/top-10/EOS numerical bug explaining the gibberish?**
   **No numerical bug — strong behavioral failure.** All logits are finite; greedy top-1 equals every generated token; softmax sums ~1. The model genuinely assigns low EOS probability and repeats tokens/characters (median entropy 4.081 non-thinking, 3.412 thinking; EOS top-10 2/347 vs 35/233).

5. **Is MoE routing collapsed, saturated, or leaving dead experts?**
   **No issue.** A router entropy median 1.3431 nats (near ln 4), selected weights median 0.500 max 0.891, all 4 experts active in every layer, dead experts `[]`, no non-finite values. Only modest layer skew.

6. **Are loop/recurrent hidden states exploding, collapsing, or becoming non-finite?**
   **No issue.** A 8 passes; median norm grows smoothly 0.700 → 1.541; max post-MoE norm 4.464; median post-attn/MoE cosine 0.968/0.974; zero non-finite evaluations. P5/P3 similar.

7. **Are attention, RoPE, KV cache, incremental full-prefix, and paged-vs-contiguous paths correct?**
   **Yes — no issue.** Manual-vs-reference logit max diff 0.0 and 0 bit mismatches; incremental-vs-full prefix diff 0.0; paged-vs-contiguous greedy equivalence true for all trajectories; KV store failures 0; layer counts correct; RoPE norm deviations <5e-8.

8. **Are training artifacts/provenance complete and internally consistent, and was the CPU/GPU run handled correctly?**
   **Yes at artifact level; live GPU replay unavailable.** Command, config, mixture, 1,750 steps, 71 logged points, finite losses/grad norms, total 3495 records/2 epochs, final val 1.5869/test 1.4689, canonical eval cross-check 0 mismatches. Aborted CPU run excluded. This aarch64 host has no CUDA, so live GPU kernel parity is unable to verify.

9. **Does the production CLI match the independent engine and canonical evaluation?**
   **CLI matches the engine faithfully; canonical protocol differs.** All 30 CLI probes return 0, are deterministic on repeat, and match engine content/thinking/truncation/generate output. But default chat is non-thinking, sampled, max_new 48 vs canonical target-matched greedy max_new 64; generate uses raw prompt.

10. **Is P7 a new regression versus P3/P5, and what should be fixed next?**
    **No P7-specific runtime regression.** P3/P5/P7 share healthy finite internals and exact cache/attention equivalence, but all have severe repetition/format/termination failure and near-zero exact correctness (P3 3/750, P5 7/750, A 7/750; benchmark-v2 0/80; non-reasoning 0/108). Next steps: fix documented CLI/protocol mismatch (C1/C2), stop mixture-ratio-only tuning at this scale, and run controlled scale/data-coverage experiments with multiple seeds and token/coverage-matched controls. Prioritize building correctness signal before further variants.

---

## 7. Limitations

- **No live CUDA GPU on audit host:** aarch64 CPU-only environment cannot replay the T4 CUDA forward/backward kernels. GPU execution is verified only through logs, binary hash, checkpoint structure/hashes, optimizer sidecar, and canonical evaluations; live GPU parity remains `unable to verify`.
- **Six-prompt diagnostics are not the 750-example v3 test:** the six fixed prompts expose qualitative behavior and internal states; statistical claims use the existing canonical 750-example P7 evaluation and P6.1 historical metrics.
- **P3→P5 comparison is not architecture-isolated:** P3 has 287,136 params and d_model 96 vs P5/P7 789,888 and d_model 128.
- **Mixture variants B/C differ in both target ratio and selected checkpoint/steps; no additional seeds were trained in this read-only audit.**
- **Generated artifacts are local-only:** raw JSONL outputs, CLI probe raw output, logs, build products, and caches are not committed; retained scripts regenerate them from protected inputs, and the compact JSON artifacts preserve findings and summaries. Earlier PR commits (`99b78ad`, `c50126a`) still contain original/compressed raw blobs and logs in Git history because history was not rewritten/force-pushed, so Git-object history is not minimized even though the current PR tree/diff is.
- **Documentation fix deferred:** the confirmed `docs/reasoning.md:80` correction (C1) is recorded here but intentionally not applied in this audit PR; it belongs in a separate documentation-only PR.
- **Token accounting resolved:** 5,828 R + 1,500 N = 7,328 assistant-target-turn draws from 7,000 whole-record sample draws (§3.8.1); no unresolved discrepancy remains.
- All conclusions are diagnostic; no remediation edits were applied to production code or historical artifacts.

---

## 8. Protection and read-only verification

- Audit-only writes: all audit artifacts, script updates, and PR cleanup changes are confined to `checkpoints/experiments/p7-1-variant-a-audit/`.
- Protected checks: pre-analysis, post-analysis, pre-commit, and post-cleanup each reported **1,649/1,649 OK**; the log files are generated transcripts and were removed from Git, while `protected-sha256.txt` is retained for direct re-verification.
- A fresh pre-cleanup SHA-256 baseline was created over 1,680 paths (1,649 protected entries plus tracked audit files, de-duplicated by path) and matched before cleanup; after cleanup all protected entries remain byte-identical (0 failed), and only intended audit files changed.
- Strict cleanup removed 14 generated files from the PR tree (10 log files and 4 raw output files; 19,535,399 bytes) with no loss of retained findings; raw output hashes remain documented in §2.4 and raw outputs are reproducible via §10. Root `.gitignore` was left untouched to preserve the protected baseline and pre-existing unrelated user edit; audit-local `.gitignore` was added for generated local raw/build/log/cache artifacts.
- No source, tokenizer, dataset, checkpoint, optimizer, config, decoding-default, production code, `docs/reasoning.md`, or historical P0–P6.1/P7 artifact was modified. Cleanup updates existing PR branch `audit/p7-1-variant-a` without force-push and does not modify `main`.
- `protected-sha256.txt` itself was created before analysis and preserved unchanged.

---

## 9. Artifact manifest

Required JSON artifacts (all under `checkpoints/experiments/p7-1-variant-a-audit/`):

| File | Size (bytes) | Classification summary |
|---|---:|---|
| `report.md` | this file | Full audit report |
| `checkpoint_integrity.json` | 30,025 | No issue |
| `tokenizer_audit.json` | 40,767 | No issue |
| `prompt_format_audit.json` | 20,946 | No structural template/mask bug; target-mode mismatch; documented doc issues |
| `logit_diagnostics.json` | 1,109,478 | No numerical defect; strong behavioral degeneration |
| `moe_routing_diagnostics.json` | 93,349 | No issue |
| `loop_diagnostics.json` | 335,657 | No issue |
| `attention_diagnostics.json` | 87,540 | No issue |
| `training_artifact_audit.json` | 58,260 | No artifact corruption; live GPU unavailable to verify |
| `inference_path_comparison.json` | 34,194 | Confirmed CLI-vs-canonical protocol mismatch; CLI faithful |
| `historical_comparison.json` | 87,862 | No P7-specific regression; shared scale/data/format limitation |
| `protected-sha256.txt` | 239,240 | 1,649 protected baseline hashes |

Retained supporting files:

- `.gitignore` (audit-local rules ignoring generated `raw/`, `logs/`, `build/`, caches, and temporary files)
- `scripts/audit_diag/Cargo.toml`, `scripts/audit_diag/Cargo.lock`, `scripts/audit_diag/src/main.rs` (isolated Rust diagnostic harness; regenerates raw JSONLs)
- `scripts/run_cli_probes.py` (regenerates local `raw/cli_probes.json`)
- `scripts/analyze_p7_1.py` (builds retained JSON summaries from local generated raw inputs + existing read-only artifacts)
- `scripts/verify_token_accounting.py` (read-only token-accounting reconciliation)

Generated local artifacts intentionally not committed (ignored; see §10 for regeneration):

- `raw/a_step1750_final.jsonl`, `raw/p5_step1500.jsonl`, `raw/p3_step500.jsonl` (raw audit harness outputs; hashes/verification record in §2.4)
- `raw/cli_probes.json` (raw production CLI probe output)
- `logs/*.log` (build/run/protected-check logs; removed from Git)
- `build/audit_diag/`, `__pycache__/`, `scripts/__pycache__/`, temporary/cache files

---

## 10. Reproducibility index

Evidence and analysis can be reproduced read-only with:

```sh
cd /root/0z
AUDIT=checkpoints/experiments/p7-1-variant-a-audit

# Pre/post protected integrity baseline check (read-only)
sha256sum -c "$AUDIT/protected-sha256.txt"

# Verify training sample-draw / assistant-target-turn accounting (read-only)
PYTHONDONTWRITEBYTECODE=1 python3 \
  "$AUDIT/scripts/verify_token_accounting.py"

# 1) Build and run the isolated diagnostic harness to regenerate local raw JSONLs.
#    raw/ is gitignored; generated outputs are not committed.
cargo build --release \
  --manifest-path "$AUDIT/scripts/audit_diag/Cargo.toml" \
  --target-dir "$AUDIT/build/audit_diag"
DIAG="$AUDIT/build/audit_diag/release/p71-audit-diag"
"$DIAG" --model checkpoints/experiments/p7-data-mixture/variant_a/checkpoints/p7-variant-a-final.0z \
  --vocab data/tokenized/0z-original-v2.0ztok --model-key a_step1750_final \
  --out "$AUDIT/raw/a_step1750_final.jsonl"
"$DIAG" --model checkpoints/experiments/p5-small-scale/checkpoints/p5-small-scale-step0001500.0z \
  --vocab data/tokenized/0z-original-v2.0ztok --model-key p5_step1500 \
  --out "$AUDIT/raw/p5_step1500.jsonl"
"$DIAG" --model checkpoints/experiments/p3-fresh-v3/checkpoints/p3-fresh-v3-step0000500.0z \
  --vocab data/tokenized/0z-original-v2.0ztok --model-key p3_step500 \
  --out "$AUDIT/raw/p3_step500.jsonl"

# Optional: verify regenerated raw JSONL bytes match the original audit hashes in §2.4
sha256sum "$AUDIT/raw/a_step1750_final.jsonl" "$AUDIT/raw/p5_step1500.jsonl" "$AUDIT/raw/p3_step500.jsonl"
# expected (order: a, p5, p3):
# f2a622475199fcfec4a277e5656fe0b9c8f31d00eee4bdce91d1df73129d0ca0
# edd5a83b2c006862543b7b335451a1db938adf67beab980adf4795401d0cf0ad
# fe68190ec5ab2a5b1af557ab08c4c0095afe3fff1660c33bc438060fe8f0d3a9

# 2) Build CLI if needed and regenerate local raw CLI probes (18 chat + 12 generate)
cargo build --release -p zero-cli
PYTHONDONTWRITEBYTECODE=1 python3 \
  "$AUDIT/scripts/run_cli_probes.py"

# 3) Rebuild the ten aggregate JSON summaries from local generated raw inputs
#    (writes the ten top-level JSON files under AUDIT; compare with git diff)
PYTHONDONTWRITEBYTECODE=1 python3 \
  "$AUDIT/scripts/analyze_p7_1.py"
```

Raw diagnostics and logs are not committed because they are generated outputs; earlier PR commits still contain the historical raw blobs, while the current PR tree retains the reproducible scripts, summaries, and hash metadata. The audit harness emits plain `.jsonl` outputs; `scripts/analyze_p7_1.py` accepts either local `.jsonl` or `.jsonl.gz` inputs. If compressing local raw outputs for storage outside Git, use `gzip -n -9` and verify the decompressed SHA-256 against §2.4.
