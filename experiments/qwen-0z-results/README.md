# Qwen2.5-1.5B-Instruct + 0z replay-mix fine-tune

Base: `Qwen/Qwen2.5-1.5B-Instruct` (fp16, LoRA r=16 alpha=32, 4 epochs,
260 replay-mixed examples, T4 GPU).

Artifacts:
- `merged/` — merged fp16 model (2.9G `model.safetensors`, tokenizer + config)
- `lora/` — LoRA adapter only (`adapter_model.safetensors`, 71M)
- `summary.json`, `eval_base.json`, `eval_tuned.json` — eval results
- `eval_bundle` results include held-out multiply 16 prompts, coding/SWE patterns, general prompts

Verified merged model SHA-256:
`39e9e2949bc6cf975dec5470d5bbeddcf7a9b7341cf2f26f81abb2172d34716a`

Verified LoRA adapter SHA-256:
`ee04a73b476b2fde7cabed577cef8b808b09d58f572d1844ff434c15f6ff07f4`

Base vs tuned:
- held-out multiply exact format: 0/16 -> 16/16 (base semantically 16/16 correct, different wording)
- coding pattern checks: 3/6 -> 6/6
- SWE pattern checks: 4/5 -> 5/5
- general (Paris, 12*12=144, identity): 2/3 -> 3/3
- merged reload recheck: 16/16 exact, identity and 12*12=144 pass.

Local CPU test (downloaded model, aarch64, 5.4 GiB RAM):
- fp16 `merged/` loaded via `transformers` was OOM-killed locally at ~75%,
  so the model was converted to GGUF Q4_K_M (941 MiB) on Colab and transferred.
- GGUF SHA-256: `53ae0420dcc8b0eb001c829d24e652286d3b78222b023fb53d922f10b923ad45`
- `llama.cpp` CPU (`-t 6`, greedy): multiply exact 16/16, coding 6/6,
  SWE 5/5, general 3/3; full eval 151.7 s
- Raw local output: `eval_local_q4.json`
