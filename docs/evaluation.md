# Evaluation and benchmarks

`0z evaluate` produces a JSON report with held-out loss/perplexity and
deterministic generation diagnostics. Metric semantics are versioned
(`metric_semantics_version: 2`); metric definitions and legacy notes are also
embedded in each report under `metric_definitions` and `legacy_metric_note`.

## Loss aggregation

- **Canonical `loss` (token-weighted):** each sample's mean masked loss is
  multiplied by its positive supervised-token weight (from the assistant mask;
  all target positions with weight 1 when there is no mask) and divided by the
  total supervised-token weight. Samples with zero supervised tokens are
  skipped safely; if no sample has supervised tokens, `loss` and `perplexity`
  are `null` and `samples_evaluated` is 0.
- **`sample_averaged_loss` (diagnostic):** unweighted mean of per-sample mean
  losses, explicitly labelled in reports and training logs. It is not the
  canonical validation loss.
- `0z train` / `0z train-gpu` validation logs report
  `val_loss=<token-weighted>` plus separately labelled `val_sample_loss`,
  `val_supervised_tokens`, and `val_samples_evaluated`.
- Non-finite per-sample losses are excluded from aggregates and counted in
  `nonfinite_samples`; this does not change the training loss or optimizer.
- The training objective, gradients, and optimizer are unchanged.

## Generation metrics (v2)

All generation rates use the same evaluated sample count as denominator.
`final_text` is the content after separating any reasoning block. Multiple v2
flags can be true for one sample (for example, a token-limit truncation can
also contain repeated tokens or malformed delimiters); they are independent
diagnostics, not mutually exclusive failure buckets.

| Field | Definition |
|---|---|
| `generation_empty_rate` | Fraction of samples with no non-whitespace text in the decoded generation (special tokens already excluded). Reasoning text without a closing delimiter is **not** counted as empty. |
| `reasoning_format_failure_rate` | Fraction of **all** samples whose non-empty generation has missing or malformed reasoning delimiters, or whose final content has replacement/control characters or unbalanced bracket delimiters. With thinking enabled, exactly one closing `think` tag and no extra opening tag is required. Without thinking, a properly opened-and-closed leading reasoning block is allowed, while stray or unbalanced tags fail. Empty generations are excluded from this rate and reported separately. |
| `repetition_rate` | Fraction of generations with at least 8 tokens satisfying the token-level heuristic: distinct-1 < 0.45, a same-token run of length >= 4, or a repeated 4-gram. |
| `token_limit_truncation_rate` | Fraction of generations that reached the effective max-new-token limit without ending in EOS. Missing reasoning close tags alone do not count here. |
| `eos_termination_rate` | Fraction of generations whose final token is EOS. |
| `exact_match_rate` | Fraction of samples whose `final_text` equals the expected answer after v2 normalization: lowercase, collapse whitespace, and strip surrounding sentence/closing punctuation from whitespace tokens; meaningful internal punctuation (decimal points, leading signs, `%`, currency, hyphens, slashes) is preserved. |
| `answer_match_rate` | Fraction of samples where the normalized expected answer equals `final_text` or appears as a contiguous sequence of **whole** answer tokens in it. Numeric tokens are compared by whole numeric value (`3` matches `3.0`, but not `33`, `33.0`, or `3,000`); punctuation inside numbers (decimal points, `,`/`_` grouping separators) and `%`/currency markers stay attached to the token. This is stricter than raw substring matching but still a diagnostic, not a semantic judge. |

Generation uses greedy decoding by default (`--temperature 0`), with fixed
`--max-new` and `--seed`. Repeated runs on the same model, tokenizer, data,
and flags are reproducible.

## Legacy v1 fields

Historical reports are not rewritten. In new v2 reports, legacy rate fields
remain with their original meanings and are documented in
`metric_definitions`; the old exact-match value is stored as
`legacy_exact_match_rate`. `examples[].exact_match` also remains legacy, while
`examples[].normalized_exact_match` is v2.

| Legacy field | Original meaning |
|---|---|
| `empty_rate` | `final_text` was empty after reasoning splitting. This counted missing reasoning close tags as empty even when reasoning tokens were generated. |
| `malformed_rate` | Empty `final_text`, missing reasoning close, replacement/control characters, or unbalanced delimiters. It overlapped `empty_rate`. |
| `truncation_rate` | Missing reasoning close **or** token-limit truncation without terminal EOS. It mixed format failure with token-limit truncation. |
| `legacy_exact_match_rate` | Lowercase + whitespace-collapse exact match only (no punctuation normalization). This was the old top-level `exact_match_rate`. |
| `answer_substring_match_rate` | Lowercase + whitespace-collapsed expected answer was a raw substring of `final_text` (unsafe: expected `3` matched `33.0`). |

The v2 `exact_match_rate` replaces the old top-level field with the
punctuation/whitespace-normalized definition above (including per-domain
`exact_match_rate`); old exact-match values are available as
`legacy_exact_match_rate` at both levels. The legacy CLI summary line is
preserved, and a second `generation_v2` summary line reports the new fields.

Historical generation and `val_loss` figures recorded in `docs/training.md`
before this change used legacy v1 generation fields and sample-averaged
validation loss; they are retained as historical records.

## Parameter accounting

`ModelConfig::param_count()` counts every stored trainable tensor:
embeddings, attention projections, expert projections, router, RMSNorm
weights, loop-index embeddings, and an untied LM head when
`tie_embeddings = false`. There are no persistent non-trainable buffers.
Reports expose `parameters_total`, `parameters_trainable`,
`parameters_non_trainable_buffers` (currently 0), `parameters_active_per_pass`,
and component counts including `parameters_norms`, `parameters_loop_embedding`,
and `parameters_head`.

For `configs/model/0z-chat.toml` the stored count is 287,136 parameters
(231,840 active per pass). Earlier reports recorded 286,464 / 231,168 because
norm weights and loop-index embeddings were omitted; historical result JSON is
left untouched.

## Checked-in benchmark

`data/eval/benchmark-v1.jsonl` is a deterministic 80-prompt benchmark with
four separate `domain` categories, 20 prompts each:

- `arithmetic`: elementary arithmetic with numeric answers.
- `reasoning`: short word problems and simple logical deductions.
- `code`: short Python/Rust/JavaScript output questions.
- `language`: simple language and completion prompts.

Each line is a chat JSONL record with `id`, `domain`, and `messages` ending in
the reference assistant answer. Run it with greedy decoding:

```sh
cargo run --release -p zero-cli -- evaluate \
  --model checkpoints/0z-original-v2/trained.0z \
  --vocab data/tokenized/0z-original-v2.0ztok \
  --data data/eval/benchmark-v1.jsonl --split all \
  --seq-len 256 --gen-split test --gen-samples 80 \
  --max-new 64 --temperature 0 --seed 42 \
  --report /tmp/opencode/benchmark-v1-report.json
```

Inspect per-category results under `generation_eval.by_domain`; each domain
has the v2 rates as well as the legacy rates. The benchmark is intentionally
small and diagnostic: it measures simple capability and failure modes at a
fixed decoding budget, not general reasoning ability. Model checkpoints and
tokenized data remain gitignored; only the benchmark prompts are checked in.
