# 0z HTTP Server, Continuous Batching & Prefix Cache

`zero-server` turns the single-engine `zero-infer` stack into a serving
endpoint using only std + own code (the HTTP/1.1 server and JSON layer are
in-repo).

## Components

- **`scheduler.rs`** — `spawn_scheduler(Arc<Model>, SamplerConfig, SchedulerConfig)`
  returns a cloneable `SchedulerHandle`.
  - Every request becomes an `Active` sequence with its own paged KV cache
    (`Engine::from_shared_model_paged`); the model weights are shared via
    `Arc<Model>` (no weight copies per sequence).
  - Up to `max_active` sequences are admitted and advanced round-robin one
    token per scheduler tick (scheduler-level continuous batching; model
    forward calls are sequential on the CPU reference engine, vectorized GPU
    batching is a later kernel optimization).
  - Done/error sequences are replied to immediately; queued requests are
    admitted as slots free up. Stats: `admitted`, `completed`, `failed`,
    `tokens_generated`, `prefix_lookups`, `prefix_hits`, `prefix_tokens_saved`.
  - Limits: `max_new_limit`, prompt/eos token range validation against
    `vocab_size`, and sampler validation. Empty prompts normalize to BOS
    (`256` when `vocab_size > 256`, otherwise `0`) instead of NUL token 0.
  - Per-request `SamplerOverrides` (`submit_with_sampler`,
    `generate_with_sampler`, `generate_stream_with_sampler`) are merged over
    the scheduler's base `SamplerConfig`; each sequence gets a fresh engine
    with RNG reset to the effective `seed`.
- **`prefix.rs`** — `PrefixCache`: block-aligned prompt prefix -> exported
  `KvBlock`s, bounded by entry count and total cached tokens (LRU eviction;
  a lookup refreshes the matched entry's recency).
  - Lookup finds the longest cached prefix that is a multiple of `block_size`.
  - Hit path imports the cached blocks into the sequence cache and prefills
    only the uncached suffix; a fully cached prompt re-runs only its final
    token to produce next-token logits. `prefix_hits` /
    `prefix_tokens_saved` are incremented only after `import_blocks` succeeds.
  - Successful admissions export the prompt's full aligned blocks back into the
    cache (so repeated/shared system prompts skip prefill).
- **`http.rs`** — pure-std HTTP/1.1 server (`Server::start(addr, Arc<Model>,
  Arc<BpeVocab>, SamplerConfig, SchedulerConfig, ServerConfig)`):
  - `GET /` serves the embedded **0z Web** single-page UI (`web/index.html`,
    `web/app.css`, `web/app.js`, compiled in via `include_str!`; no CDN or
    external fonts/assets). Requires a browser with a modern JS engine;
    `/app.css` and `/app.js` serve the assets.
  - `GET /health`, `GET /stats`, `GET /v1/models`
  - `POST /v1/tokenize` (`{"text"}` -> `{"ids"}`),
    `POST /v1/detokenize` (`{"ids"}` -> `{"text"}`)
  - `POST /v1/completions`: `prompt` string or `prompt_ids`, `max_tokens`,
    optional `eos` (null = default EOS, must be `< vocab_size`); returns
    OpenAI-shaped choices with `text`, `token_ids`, `finish_reason`,
    `prefix_cache_hit_tokens`, `usage`. `finish_reason` is `"stop"` when the
    final token equals `eos` (checked before `"length"`), otherwise `"length"`
    including context-window exhaustion. Empty `prompt_ids` / `prompt` starts
    from BOS and counts 1 prompt token.
  - Per-request sampling fields (all optional, validated -> HTTP 400 on bad
    values): `temperature` (finite `>= 0`, `0` = greedy), `top_k`
    (non-negative integer, `0` disables), `top_p` (finite in `(0, 1]`),
    `repetition_penalty` (finite `> 0`), and `seed` (u64). Unspecified fields
    inherit the server/worker base sampler. Fractional, negative, and
    overflowing numeric values are rejected (`as_u64` no longer truncates).
  - `POST /v1/chat/completions`: OpenAI-style `messages` formatted as
    `role: content` lines separated by `\n`, with a trailing `\nassistant:`
    prefill so the model continues directly with the reply. Accepts the same
    sampling fields and optional boolean `thinking` (alias `enable_thinking`).
    When enabled, the prompt prefills `assistant: <think>`; responses split a
    leading `<think>...</think>` block into `message.reasoning_content` and
    final `message.content`. SSE streams emit `delta.reasoning_content` chunks
    while thinking and `delta.content` chunks after the closing tag, including
    when tags or UTF-8 sequences span token boundaries. See
    `docs/reasoning.md`.
  - `"stream": true` on `/v1/completions` and `/v1/chat/completions` returns
    Server-Sent Events (`Content-Type: text/event-stream`, chunked transfer
    encoding): per-token `data: {...}` chunks, a final chunk with
    `finish_reason` + `usage`, then `data: [DONE]`. Token bytes are decoded
    incrementally so multi-byte Bangla/Devanagari sequences split across tokens
    are emitted intact. Non-chat streams emit a `token_ids` chunk for every
    sampled token, including specials / UTF-8-held bytes whose `text` is
    momentarily empty. Error events are delivered as `data: {"error":...}`.
  - HTTP disconnect during an SSE stream drops the event receiver, which
    cancels the scheduler sequence (`canceled` stat).
  - `Content-Length` request framing, `Connection: close`, bounded body size
    (413), request size/header validation, JSON error bodies, 404/405 handling.
  - One thread per connection, one scheduler thread. Remote router backend
    streams tokens from the decode worker via the `0ZDSTM`/`0ZDTKN` RPC and a
    disconnected client cancels the decode worker early (best-effort).
- **`disagg.rs`** — `DisaggRouter` chains `PrefillClient` + `DecodeClient`
  (from `zero-serve`) per request, picks least-loaded replicas from
  prefill/decode pools (round-robin tie-break), supports token streaming with
  early-stop cancellation, and tracks stats; `Server::start_remote` serves the
  same HTTP/JSON API from the router without loading weights.
- **`0z-server` binary** — loads `--random` tiny config or `--model FILE.0z`
  + `--vocab`, exposes `--addr`, sampler flags and scheduler flags. With
  `--prefill-addr A[,B...] --decode-addr C[,D...] --config FILE` it runs as a
  disaggregated router talking to pools of `0z-prefill` / `0z-decode` worker
  services. `0z serve` in the main CLI starts the same local HTTP server plus
  Web UI and supports the same model/sampler/scheduler/limit flags.
- **Authentication (optional)** — `--api-key-env ENV` (preferred) or
  `--api-key KEY` on `0z serve` / `0z-server` requires
  `Authorization: Bearer <key>` for `/v1/*` and `/stats`; `/health`, `/` and
  static UI assets remain public. Missing/wrong keys return HTTP 401 with a
  JSON error and `WWW-Authenticate: Bearer`. If binding a non-loopback address
  without a key, `0z serve` prints a warning. The Web UI Status view has an
  API-key field stored in browser `localStorage`; it is sent as a Bearer token
  by the UI's fetch calls.
- **`0z-harness` binary** (`src/bin/harness.rs`) — pure-std simulated-user
  harness for the HTTP API. Spawns `--users N` concurrent users; each runs
  `/health`, `/v1/models`, `/v1/tokenize`+`/v1/detokenize` round-trip,
  `/v1/chat/completions`, then `--requests N` completions alternating
  non-streaming (`prompt` string) and SSE streaming (`prompt_ids`). Validates
  status codes, JSON shapes, token counts, usage accounting, chunked SSE
  framing, first-token latency, `[DONE]` and `finish_reason`. Global preflight
  checks 404 and 400 error paths. Reports latency p50/p95/max, throughput,
  failures, sample generations; `--json` emits a `0z.harness.v1` report. Exit
  code 0 only if all checks pass.
  ```sh
  0z-harness --base http://127.0.0.1:8080 --users 4 --requests 4 \
             --prompt "0z is a" --max-tokens 12
  0z-harness --base http://127.0.0.1:8080 --users 8 --json
  ```

## 0z Web (browser UI)

Open `http://localhost:8080/` after starting `0z-server`. The UI is a single
static page embedded in the binary:

- **Chat** — sidebar with locally persisted chats (`localStorage`), dark/light
  theme, composer with `max_tokens`, `temperature` (`0` = greedy) and
  streaming over `/v1/chat/completions` (`stream: true`). **Stop** aborts the fetch and the
  server cancels the sequence. History is trimmed against the model
  `context_len` from `/v1/models` using `/v1/tokenize` before sending. A
  **Think** checkbox enables reasoning prefill and displays streamed reasoning
  in a collapsible panel. Copy, regenerate and clear chat are supported.
- **Harness** — browser port of `0z-harness`: configurable users, requests per
  user, prompt and max tokens; runs preflight 404/400 checks, health, models,
  tokenize/detokenize round-trip, chat, then alternating non-streaming and SSE
  completions per simulated user. Shows PASS/FAIL, completion counts, latency
  p50/p95, SSE first-token latency, throughput, per-endpoint check badges,
  failures and samples.
- **Status** — live `/health` + `/v1/models` + `/stats` cards, auto-refreshing
  every 3 seconds.

The server has no CORS headers; the UI calls same-origin endpoints only.

## Tests

- Scheduler: concurrent submissions match single `Engine::generate`
  bit-for-bit, stats accounting, admission errors don't wedge the queue.
- Prefix cache: repeated prompt and longer shared-prefix prompt hit aligned
  blocks, results match single engine, hit counters and savings are correct.
- HTTP end-to-end on an ephemeral port: health/models/tokenize/detokenize,
  completions parity with a single engine, prefix hit on repeat, text prompt +
  EOS stop, chat response shape, stats, 404/405/400/413 error paths.
- Streaming: scheduler event sequence matches blocking generation; dropping a
  stream receiver cancels and counts; SSE completions/chat chunk framing,
  concatenated text parity, `[DONE]`, bad `stream` type; HTTP client disconnect
  cancels the active sequence; remote-router SSE path.
- Harness: unit tests for base URL parsing, chunked decoder and latency
  percentiles; integration test runs the `0z-harness` binary against a local
  server with 2 users and checks the JSON report counts (`0z.harness.v1`).
- Web UI: `web_ui_assets_are_served` checks `GET /`, `/app.css`, `/app.js`
  return 200 with the right content types and expected markers, and that
  non-GET methods on `/` return 405.

## Limitations / next

- Forward passes are sequential per token across sequences; a true batched
  kernel path (GPU) and KV copy-on-write sharing for prefix blocks are next.
- Remote router mode has no health checks/failover, no connection pooling,
  no router-side prefix cache, and no rate limiting. Optional Bearer auth is
  enforced by the HTTP layer for local and remote modes (single static key,
  no users/scopes/rotation). Cancellation of a remote decode is best-effort
  via connection close.
- Remote router mode supports replica pools for prefill and decode with
  least-inflight selection (no health checks/drain, no router-side prefix
  cache, no persistent connection pooling). Local scheduler remains the
  default local backend.
