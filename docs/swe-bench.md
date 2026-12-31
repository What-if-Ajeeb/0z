# 0z SWE benchmark (`0z swe-bench`)

A self-contained, executable SWE-style benchmark built into the `0z` CLI. It
tests whether the model can produce a **working fix**, not just text that passes
a regex. Every task is compiled/run against hidden tests using the local
toolchains.

## What runs

- **56 tasks**: 16 Rust, 16 Python, 16 JavaScript, 8 C
- **Categories**: `bugfix` (46), `algorithm` (7), `edge-case` (2), `feature` (1)
- Each task has an issue/repair prompt, a reference solution (used only for
  `--self-test`), and hidden runtime assertions.
- Flow per task:
  1. `POST /v1/chat/completions` to the live 0z server.
  2. Extract the code block from the reply (supports markdown fences, inline
     fences, and strips stray role labels).
  3. Compile with `rustc` / `gcc` or run with `python3` / `node`.
  4. Append hidden tests + a pass marker. A task passes only if the process
     exits 0 **and** prints `__SWEBENCH_OK__`.
- Self-test runs all 56 reference solutions through the same runner and expects
  `56/56`, guarding against broken tests/harnesses.

## Commands

```sh
cargo build -p zero-cli --release

# validate benchmark harness + tests (no server needed)
target/release/0z swe-bench --self-test

# run against live server
target/release/0z swe-bench --base http://127.0.0.1:8080 \
    --out /tmp/swe_bench_report.json

# machine-readable report on stdout
target/release/0z swe-bench --json --out /tmp/swe_bench_report.json

# subset / debugging
target/release/0z swe-bench --list
target/release/0z swe-bench --language python --category bugfix --verbose
target/release/0z swe-bench --filter div_guard --verbose
```

Options: `--base URL`, `--filter TEXT`, `--language rust|python|javascript|c`,
`--category feature|bugfix|edge-case|algorithm`, `--max-tokens N`,
`--timeout-sec N`, `--json`, `--out FILE`, `--verbose`, `--list`,
`--self-test`.

## Current demo result

Run against the live tiny demo model (`configs/model/0z-chat.toml`, d_model 96,
~287k params, 1024-token vocab, context 256; replay-mixed fine-tuned
`demo-v3` per `docs/training.md`) on 2026-12-31, with HTTP
`"temperature": 0` actually honored:

| Slice | Pass |
| --- | --- |
| **Total** | **3/56 (5.4%)** |
| Rust | 1/16 |
| Python | 1/16 |
| JavaScript | 1/16 |
| C | 0/8 |
| bugfix | 3/46 |
| algorithm | 0/7 |
| edge-case | 0/2 |
| feature | 0/1 |

The three passers were `rust_add_fix`, `py_even_fix`, and `js_max_fix`. An
earlier 5/56 run was produced by the old server that ignored per-request
`"temperature": 0` and sampled with its stochastic base config, so this
deterministic greedy result supersedes it. The tokenizer/chat-template fixes
still make the trained code blocks stream cleanly with preserved indentation,
and the small 11-prompt legacy regex eval (mostly prompts from the synthetic
demo corpus) passes 11/11. The executable 56-task benchmark is much harder and
exposes the tiny model's memorization: most tasks fail compilation/runtime
tests with wrong function names, non-C code on C prompts, garbled syntax, or
generic chat fallbacks on unseen issues.

This is still a tiny synthetic demo model, so the absolute score is expected to
be low. The benchmark is intended to track real progress once pretraining moves
to the 1.5B model.

## Scope

This is a single-file, function-level executable repair benchmark. Full
repo-level SWE-bench with git patches, multi-file repos and containerized test
suites can be layered on the same runner later; the JSON report schema
(`task id`, `language`, `category`, `passed`, `reply`, `code`, `error`,
`duration_ms`, `completion_tokens`) is stable for CI tracking.
