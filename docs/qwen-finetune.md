# Qwen2.5-1.5B-Instruct fine-tune experiment (external)

This is a separate experiment outside the from-scratch Rust 0z runtime. The 0z
model/tokenizer/trainer/inference stack is unchanged. It fine-tunes an
open-source Qwen base on the same 0z replay-mixed SFT data used for the tiny
`0z-chat` `demo-v3` runs, so the two can be compared on the same held-out set.

## Setup

- Base: `Qwen/Qwen2.5-1.5B-Instruct` (fp16 on a Tesla T4, 15 GiB)
- Method: LoRA (`r=16`, `alpha=32`, dropout 0.05) on all attention/MLP linear
  projections; adapter weights trained in fp32, base frozen
- Data: 260 single-turn chat examples (`195` chat/code + `65` multiply)
- Training: 4 epochs, effective batch 4 (`batch 2 x accum 2`), lr `2e-4`
  with 10% warmup + cosine decay, max length 512, assistant-only masked loss
- Time: 260 optimizer steps in 275.7 s on T4; full script (base eval,
  fine-tune, tuned eval, merge/save) 494.5 s
- Script: `experiments/qwen_finetune.py`
- Recorded eval JSON: `experiments/qwen-0z-results/`

## Results (same prompts as the 0z demo evals)

| Check | Base Qwen | Fine-tuned |
|---|---:|---:|
| Held-out multiply exact 0z format | 0/16 | **16/16** |
| Coding pattern checks (`eval_demo.py`) | 3/6 | **6/6** |
| SWE pattern checks (`eval_demo.py`) | 4/5 | **5/5** |
| General (Paris, 12*12=144, 0z identity) | 2/3 | **3/3** |

Honest nuance: base Qwen solved all 16 held-out multiplication prompts
semantically, but answered in prose (`The product of 6 and 9 is 54.`) instead
of the strict 0z format (`6 * 9 = 54.`). The fine-tune primarily aligned answer
style/tasks to the 0z replay-mix while retaining general math/knowledge and
learning the 0z identity. Merged model was reloaded fresh on T4 and rechecked:
16/16 exact multiply, `Hi -> Hello! I am 0z, a synthetic intelligence built from
scratch in Rust.`, and `12 * 12 = 144.`.

## Artifacts

Not committed to git (the merged model is ~2.9 GiB, above normal repo limits):

- `/tmp/opencode/qwen-0z/merged/` — merged fp16 model + tokenizer/config
  - `model.safetensors` SHA-256
    `39e9e2949bc6cf975dec5470d5bbeddcf7a9b7341cf2f26f81abb2172d34716a`
- `/tmp/opencode/qwen-0z/lora/` — LoRA adapter (71 MiB)
  - SHA-256 `ee04a73b476b2fde7cabed577cef8b808b09d58f572d1844ff434c15f6ff07f4`
- Colab copies live under `/content/qwen-0z/`.
- Local CPU-ready quantized copy in this workspace:
  `/tmp/opencode/qwen-0z/qwen-0z-q4_k_m.gguf` (941 MiB, Q4_K_M)
  - SHA-256 `53ae0420dcc8b0eb001c829d24e652286d3b78222b023fb53d922f10b923ad45`
  - matches the Colab GGUF bit-for-bit after transfer

## Local CPU verification (downloaded model)

Local box has 5.4 GiB RAM (Android/Termux proot, aarch64, no CUDA). Loading
the 2.9 GiB fp16 `merged/` via `transformers` was OOM-killed at ~75% weight
loading, so the model was converted on Colab to GGUF Q4_K_M and run locally
with `llama.cpp` CPU (`-t 6`, greedy decoding, `-no-cnv` with the Qwen2.5 chat
template). Results match the T4 fp16 run:

| Local GGUF Q4_K_M check | Result |
|---|---:|
| Held-out multiply exact 0z format | **16/16** |
| Coding pattern checks | **6/6** |
| SWE pattern checks | **5/5** |
| General (Paris, 12*12=144, 0z identity) | **3/3** |

Per-prompt wall time (including ~2 s model load per process) was ~4 s for
multiplication and ~5–10 s for code; full local eval took 151.7 s. Raw output:
`experiments/qwen-0z-results/eval_local_q4.json`.

To use the merged model locally with a GPU (Python with `transformers` + `torch`):

```python
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch
d = "/tmp/opencode/qwen-0z/merged"
tok = AutoTokenizer.from_pretrained(d)
model = AutoModelForCausalLM.from_pretrained(d, dtype=torch.float16).to("cuda")
msgs = [{"role": "user", "content": "What is 6 * 9?"}]
text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
ids = tok(text, return_tensors="pt", add_special_tokens=False).to(model.device)
out = model.generate(**ids, max_new_tokens=32, do_sample=False,
                     pad_token_id=tok.pad_token_id)
print(tok.decode(out[0][ids.input_ids.shape[1]:], skip_special_tokens=True).strip())
```
