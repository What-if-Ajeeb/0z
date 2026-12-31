"""External experiment: fine-tune Qwen2.5-1.5B-Instruct on the 0z replay-mix.

This is NOT part of the from-scratch Rust 0z runtime. It was run on a Colab
Tesla T4 with fp16 LoRA to compare a modern open-source base model against the
tiny 0z-chat demo checkpoint on the same held-out data.

Default paths are the Colab paths used for the recorded run (2026-12-31).
"""
import json, os, re, time, math, random
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig, get_peft_model

BASE = "Qwen/Qwen2.5-1.5B-Instruct"
TRAIN = "/content/run/train_mix.jsonl"
VAL = "/content/assets/pipeline_demo/multiply/val.jsonl"
OUT = "/content/qwen-0z"
os.makedirs(OUT, exist_ok=True)
torch.manual_seed(42)
random.seed(42)


def log(*a):
    print(*a, flush=True)


t0 = time.time()
tok = AutoTokenizer.from_pretrained(BASE)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
model = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.float16)
model.to("cuda")
model.eval()
log("loaded base in", round(time.time() - t0, 1), "s; params", sum(p.numel() for p in model.parameters()))


def gen(messages, max_new_tokens=64):
    text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    enc = tok(text, return_tensors="pt", add_special_tokens=False).to("cuda")
    with torch.inference_mode():
        out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                             pad_token_id=tok.pad_token_id)
    new = out[0][enc.input_ids.shape[1]:]
    return tok.decode(new, skip_special_tokens=True).strip()


CODING = [
    ("rust add", "Write a Rust function to add two numbers.", [r"\bfn\s+add\b", r"a\s*\+\s*b"]),
    ("python add", "Write a Python function to add two numbers.", [r"\bdef\s+add\b", r"a\s*\+\s*b"]),
    ("python even", "Write a Python function to check if a number is even.", [r"\bdef\s+is_even\b", r"%\s*2\s*==\s*0"]),
    ("js add", "Write a JavaScript function to add two numbers.", [r"\bfunction\s+add\b", r"a\s*\+\s*b"]),
    ("rust factorial", "Write a Rust function to compute factorial.", [r"\bfn\s+factorial\b", r"(product|for|loop|factorial)"]),
    ("python reverse", "Write a Python function to reverse a string.", [r"\bdef\s+reverse\b", r"(\[::\-1\]|reversed|for)"]),
]
SWE = [
    ("swe rust add", "Fix this Rust function: fn add(a: i32, b: i32) -> i32 { a - b }", [r"\bfn\s+add\b", r"a\s*\+\s*b"]),
    ("swe rust sum_to", "Fix the bug: fn sum_to(n: u32) -> u32 { (1..n).sum() }", [r"sum_to", r"1\s*\.\.\s*(?:=\s*n|n\s*\+\s*1)"]),
    ("swe python even", "Fix the bug in Python: def is_even(n): return n % 2 == 1", [r"is_even", r"%\s*2\s*==\s*0"]),
    ("swe js max", "Fix this bug in JavaScript: function max(a, b) { return a < b ? a : b; }", [r"function\s+max\b", r"(a\s*>\s*b\s*\?\s*a\s*:\s*b|Math\.max)"]),
    ("swe python div", "Add a zero-division guard to: def div(a, b): return a / b", [r"def\s+div\b", r"(b\s*==\s*0|b\s*!=\s*0|ZeroDivision|if\s+not\s+b)"]),
]
GENERAL = [
    ("capital", "What is the capital of France?", [r"\bParis\b"]),
    ("math 12x12", "What is 12 * 12?", [r"\b144\b"]),
    ("identity", "Hi", [r"0z"]),
]


def evaluate(tag):
    rows = [json.loads(l) for l in open(VAL) if l.strip()]
    exact = 0
    details = []
    for i, r in enumerate(rows):
        msgs = r["messages"]
        prompt = next(m["content"] for m in msgs if m["role"] == "user")
        want = next(m["content"] for m in msgs if m["role"] == "assistant")
        got = gen([{"role": "user", "content": prompt}], 32)
        ok = got.strip() == want.strip()
        exact += ok
        details.append({"prompt": prompt, "got": got, "want": want, "ok": ok})
    log(f"[{tag}] multiply exact {exact}/{len(rows)}")

    def run_group(items):
        passed = 0
        for label, prompt, pats in items:
            got = gen([{"role": "user", "content": prompt}], 96)
            ok = all(re.search(p, got, re.S | re.I) for p in pats)
            passed += ok
            log(f"[{tag}] {'PASS' if ok else 'FAIL'} {label}: {got[:160]!r}")
        return passed

    coding = run_group(CODING)
    swe = run_group(SWE)
    general = run_group(GENERAL)
    res = {"tag": tag, "multiply_exact": exact, "multiply_total": len(rows),
           "coding": coding, "coding_total": len(CODING),
           "swe": swe, "swe_total": len(SWE),
           "general": general, "general_total": len(GENERAL),
           "multiply_details": details}
    json.dump(res, open(f"{OUT}/eval_{tag}.json", "w"), indent=2)
    return res


base_res = evaluate("base")

# Build SFT dataset from single-turn JSONL.
rows = [json.loads(l) for l in open(TRAIN) if l.strip()]
examples = []
for r in rows:
    msgs = r["messages"]
    prompt_text = tok.apply_chat_template([msgs[0]], tokenize=False, add_generation_prompt=True)
    full_text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
    prompt_ids = tok(prompt_text, add_special_tokens=False).input_ids
    full_ids = tok(full_text, add_special_tokens=False).input_ids
    if full_ids[:len(prompt_ids)] != prompt_ids:
        raise RuntimeError("chat template prefix mismatch")
    labels = list(full_ids)
    for i in range(len(prompt_ids)):
        labels[i] = -100
    full_ids = full_ids[:512]
    labels = labels[:512]
    examples.append((full_ids, labels))
log("examples", len(examples), "avg_tokens", sum(len(x) for x, _ in examples) / len(examples))

lora = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, bias="none",
                  task_type="CAUSAL_LM",
                  target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                  "gate_proj", "up_proj", "down_proj"])
model = get_peft_model(model, lora)
try:
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
except Exception as e:
    log("grad checkpoint kwargs fallback", e)
    model.gradient_checkpointing_enable()
try:
    model.enable_input_require_grads()
except Exception as e:
    log("input_require_grads warn", e)
model.config.use_cache = False
trainable = [p for p in model.parameters() if p.requires_grad]
log("trainable params", sum(p.numel() for p in trainable), "dtype", trainable[0].dtype)

EPOCHS = 4
BATCH = 2
ACCUM = 2
BASE_LR = 2e-4
opt = torch.optim.AdamW(trainable, lr=BASE_LR, weight_decay=0.01)
steps_per_epoch = math.ceil(len(examples) / (BATCH * ACCUM))
total_opt = steps_per_epoch * EPOCHS
warmup = max(1, total_opt // 10)


def collate(batch):
    maxlen = max(len(x) for x, _ in batch)
    ids = torch.full((len(batch), maxlen), tok.pad_token_id, dtype=torch.long)
    labs = torch.full((len(batch), maxlen), -100, dtype=torch.long)
    mask = torch.zeros((len(batch), maxlen), dtype=torch.long)
    for i, (x, y) in enumerate(batch):
        ids[i, :len(x)] = torch.tensor(x, dtype=torch.long)
        labs[i, :len(y)] = torch.tensor(y, dtype=torch.long)
        mask[i, :len(x)] = 1
    return ids.to("cuda"), labs.to("cuda"), mask.to("cuda")


def set_lr(step):
    if step <= warmup:
        lr = BASE_LR * step / warmup
    else:
        prog = min(1.0, (step - warmup) / max(1, total_opt - warmup))
        lr = BASE_LR * (0.1 + 0.5 * 0.9 * (1 + math.cos(math.pi * prog)))
    for g in opt.param_groups:
        g["lr"] = lr
    return lr


model.train()
order = list(range(len(examples)))
step = 0
micro = 0
t1 = time.time()
loss_acc = 0.0
opt.zero_grad(set_to_none=True)
for epoch in range(EPOCHS):
    random.shuffle(order)
    for bstart in range(0, len(order), BATCH):
        batch = [examples[order[i]] for i in range(bstart, min(bstart + BATCH, len(order)))]
        ids, labs, mask = collate(batch)
        with torch.autocast("cuda", dtype=torch.float16):
            out = model(input_ids=ids, attention_mask=mask, labels=labs)
            loss = out.loss / ACCUM
        loss.backward()
        loss_acc += loss.item() * ACCUM
        micro += 1
        if micro % ACCUM == 0:
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            step += 1
            lr = set_lr(step)
            opt.step()
            opt.zero_grad(set_to_none=True)
            if step == 1 or step % 10 == 0 or step == total_opt:
                log(f"step {step}/{total_opt} epoch {epoch + 1} lr {lr:.2e} loss {loss_acc / ACCUM:.4f} elapsed {time.time() - t1:.1f}s")
            loss_acc = 0.0
model.eval()
tuned_res = evaluate("tuned")
log("base vs tuned:", {k: (base_res[k], tuned_res[k]) for k in ["multiply_exact", "coding", "swe", "general"]})

# Save LoRA adapter and merged fp16 model.
adapter_dir = f"{OUT}/lora"
model.save_pretrained(adapter_dir)
tok.save_pretrained(adapter_dir)
log("saved adapter", adapter_dir)
try:
    merged = model.merge_and_unload()
    merged_dir = f"{OUT}/merged"
    merged.save_pretrained(merged_dir, safe_serialization=True)
    tok.save_pretrained(merged_dir)
    log("saved merged", merged_dir)
except Exception as e:
    log("merge/save failed", repr(e))

json.dump({"base": base_res, "tuned": tuned_res}, open(f"{OUT}/summary.json", "w"), indent=2)
log("ALL_DONE elapsed", round(time.time() - t0, 1))
