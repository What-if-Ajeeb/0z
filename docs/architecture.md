# 0z-v0 Architecture

From-scratch decoder-only language model with **weight-shared looped MoE** blocks.

## Dimensions

| Symbol | Value |
|---|---|
| `vocab_size` | 48000 |
| `d_model` | 2048 |
| `n_q_heads` | 16 |
| `n_kv_heads` | 4 (GQA) |
| `head_dim` | 128 |
| `unique_blocks` (U) | 6 |
| `loops` (L) | 2 |
| `effective_depth` | U × L = 12 |
| `expert_dim` | 1024 |
| `shared_experts` | 1 |
| `routed_experts` | 32 |
| `top_k` | 2 |
| `context_len` | 4096 |
| `tie_embeddings` | true |

## Block

One unique block is applied `L` times. Each pass is:

```
x = x + Attention(RMSNorm(x))
x = x + MoE(RMSNorm(x))
```

- **Attention**: RoPE, GQA (16 Q / 4 KV heads), causal mask, no bias.
- **MoE FFN**: router logits = `x @ W_router` (no bias).
  - 1 shared expert always active.
  - top-2 routed experts by logit; combine with softmax over selected logits.
  - Each expert: `down(SwiGLU(gate(x), up(x)))`.
- **Loop order**: the outer loop is over unique blocks (`u = 0..U`) and the
  inner loop is over loop passes (`l = 0..L`), so `U=2, L=2` runs
  `(u0,l0), (u0,l1), (u1,l0), (u1,l1)`. Each `(u, l)` pair uses KV layer
  `u * L + l`.
- **Loop index embedding**: a small learned vector per loop index added to `x`
  before the block pass, so the shared block can distinguish loop 0 from loop 1.
- **Deep supervision is only on the last unique block**: during training, the
  final norm + LM head is applied after each loop pass of block `u = U - 1`
  (weights `1/L` each when `deep_supervision = true`). Earlier unique blocks do
  not add auxiliary CE heads; only the final pass is used when
  `deep_supervision = false`.

## Parameter count

| Part | Formula | Params |
|---|---|---|
| Embedding (tied) | 48000 × 2048 | 98.3M |
| Attention / block | Q 2048² + K 2048·512 + V 2048·512 + O 2048² | 10.5M |
| Experts / block | (1 + 32) × 3 × 2048 × 1024 | 207.6M |
| Router / block | 2048 × 32 | 65.5K |
| **6 unique blocks** | | **1.309B** |
| Norms + loop embeddings | (2·d·U + d) + d·L | 30.7K |
| **Total** | all stored trainable tensors (no persistent buffers) | **~1.41B** |
| Active / pass | embed lookup + attention + 1 shared + 2 routed + norms/loops | ~274M |

Compute for 30B tokens with L=2:
`6 × 274M × 30B × 2 ≈ 9.9e19 FLOPs` → ~20–24h on 8×A100 at 50% MFU.

## Losses

```
L_total = sum_l w_l * CE_l                      # deep supervision, w_l = 1/L
        + alpha_lb * L_load_balance             # Switch-style aux loss
        + alpha_z  * mean(logsumexp(router_logits)^2)   # router z-loss
```

## Initialization

- Embedding / linear weights: normal(0, 0.02); output projection scaled by `1/sqrt(2L)`.
- Looped residual: scale residual branch by `1/sqrt(2)` for stability.
- Router weights: small normal(0, 0.02).
