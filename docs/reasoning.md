# Thinking / Reasoning

0z supports an optional, backward-compatible reasoning format built around
`<think>...</think>` blocks. Models without reasoning data behave exactly as
before; reasoning is opt-in for SFT data, serving requests and the CLI.

## Format

An assistant reply with reasoning is stored and rendered as:

```text
assistant: <think>
{reasoning}
</think>

{content}
```

Normal assistant replies remain `assistant: {content}`.

- The opening tag is part of the prompt in thinking mode: serving prefills
  `assistant: <think>` so the model generates the reasoning body, the closing
  tag and the final answer.
- In SFT, the forced `assistant: <think>` prefix is masked out (loss 0). The
  reasoning body, closing tag and final answer are supervised, followed by EOS.
- `zero-tokenizer::chat` owns the template and masking; `zero-tokenizer::reasoning`
  exports `THINK_OPEN`, `THINK_CLOSE`, `split_reasoning` and the incremental
  `ReasoningStream` splitter shared by blocking and streaming serving.
- A leading `<think>` block is parsed only at the start (or immediately after
  the prefilled opening tag). Tags inside code answers are left as content. An
  unclosed block (for example when `max_tokens` is reached) returns its text as
  `reasoning_content` with empty `content` and sets `reasoning_truncated: true`
  in the API response.

## SFT data

Add a `reasoning`, `reasoning_content` or `thinking` string field to an
assistant message (or to a top-level prompt/response-style example). Untagged
examples keep their previous behavior.

```json
{"messages":[{"role":"user","content":"What is 6 * 7?"},{"role":"assistant","content":"42","reasoning":"6 * 7 = 42"}]}
{"prompt":"What is 6 * 7?","response":"42","reasoning_content":"6 * 7 = 42"}
{"instruction":"Add","input":"1+1","output":"2","thinking":"1 + 1 = 2"}
```

The server accepts the same reasoning fields on prior assistant history
messages. Mixing tagged and untagged examples in one SFT run is supported; the
masking logic only special-cases assistant messages that carry reasoning.

## HTTP API

`POST /v1/chat/completions` accepts an optional boolean `thinking` (alias
`enable_thinking`, default `false`). Non-boolean values and conflicting aliases
return HTTP 400.

- `thinking: true` prefills `assistant: <think>` in the prompt.
- Non-streaming responses always return `message.content`. When reasoning is
  present, `message.reasoning_content` is also included; normal responses do not
  gain an extra field. If a reasoning block never emitted its closing tag,
  `message.reasoning_truncated: true` is added.
- Streaming SSE delta chunks may contain `delta.reasoning_content` while the
  model is inside the block, then `delta.content` after the closing tag. Chunk
  boundaries and UTF-8 splits are handled by `ReasoningStream`. A final
  `finish_reason`/`usage` chunk and `[DONE]` are unchanged, except that the
  final choice carries `reasoning_truncated: true` when the block was left open.
- The embedded **0z Web** chat has a **Think** checkbox that sends
  `thinking: true` and renders reasoning in a collapsible "Thinking" panel.
  Truncated reasoning is labelled in the panel and message metadata.

## CLI

```sh
0z chat --model run/sft.0z --vocab tok.0ztok --thinking
```

With `--thinking`, `0z chat` uses the shared chat template with the opening-tag
prefill, prints the split reasoning as `[thinking] ...`, prints a
`[thinking truncated ...]` warning if the closing tag is missing, then prints
`0z> ...` with only the final content. Without `--thinking`, the existing raw-prompt REPL
behavior is unchanged. `--thinking` is rejected by `0z generate` (raw
completion has no chat role/template context).

## Backward compatibility

- `encode_chat_prompt` / `chat_prompt_text` and `encode_chat_sft` keep their
  existing outputs for examples without reasoning fields.
- `ChatMessage::new(role, content)` is unchanged; reasoning is attached with
  `ChatMessage::with_reasoning(role, content, reasoning)`.
- Existing serving requests without `thinking` use the old prompt and response
  shape.
