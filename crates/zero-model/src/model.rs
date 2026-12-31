use zero_core::ModelConfig;
use zero_cpu::{add_scaled, dot, matmul, rmsnorm, rope, softmax, swiglu};

use crate::kvcache::KvStore;
use crate::weights::{BlockWeights, ExpertWeights, Weights};
use crate::ModelError;

/// 0z model (config + weights). Holds no KV cache; pass a `KvCache` per sequence.
#[derive(Debug, Clone)]
pub struct Model {
    pub cfg: ModelConfig,
    pub weights: Weights,
}

/// Top-k indices by logit (descending). Ties break toward the lower expert id.
fn top_k_indices(logits: &[f32], k: usize) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..logits.len()).collect();
    idx.sort_by(|&a, &b| {
        logits[b]
            .partial_cmp(&logits[a])
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.cmp(&b))
    });
    idx.truncate(k.min(logits.len()));
    idx
}

fn expert_forward(x: &[f32], e: &ExpertWeights, d: usize, ff: usize, out: &mut [f32]) {
    let mut gate = vec![0.0f32; ff];
    let mut up = vec![0.0f32; ff];
    let mut h = vec![0.0f32; ff];
    matmul(x, &e.gate, d, ff, &mut gate);
    matmul(x, &e.up, d, ff, &mut up);
    swiglu(&gate, &up, &mut h);
    matmul(&h, &e.down, ff, d, out);
}

/// Causal single-query attention over any `KvStore` (contiguous or paged).
#[allow(clippy::too_many_arguments)]
fn attention_last_store<K: KvStore>(
    q: &[f32],
    cache: &K,
    layer: usize,
    n_q_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    seq_len: usize,
    out: &mut [f32],
) {
    let group = n_q_heads / n_kv_heads;
    let scale = 1.0 / (head_dim as f32).sqrt();
    let mut scores = vec![0.0f32; seq_len];
    for h in 0..n_q_heads {
        let kv_h = h / group;
        let qh = &q[h * head_dim..(h + 1) * head_dim];
        for (t, score) in scores.iter_mut().enumerate() {
            let k = cache.key_at(layer, t);
            let kh = &k[kv_h * head_dim..(kv_h + 1) * head_dim];
            *score = dot(qh, kh) * scale;
        }
        softmax(&mut scores);
        let oh = &mut out[h * head_dim..(h + 1) * head_dim];
        oh.fill(0.0);
        for (t, &p) in scores.iter().enumerate() {
            let v = cache.value_at(layer, t);
            let vh = &v[kv_h * head_dim..(kv_h + 1) * head_dim];
            for d in 0..head_dim {
                oh[d] += p * vh[d];
            }
        }
    }
}

impl Model {
    pub fn new(cfg: ModelConfig, weights: Weights) -> Self {
        Model { cfg, weights }
    }

    /// Run one token through the model at absolute position `pos`.
    ///
    /// Updates the KV cache (for every unique block) and returns next-token
    /// logits of length `vocab_size`. Works with any [`KvStore`] implementation
    /// (contiguous [`crate::KvCache`] or [`crate::PagedKvCache`]).
    pub fn forward_token<K: KvStore>(
        &self,
        token: u32,
        cache: &mut K,
        pos: usize,
    ) -> Result<Vec<f32>, ModelError> {
        let c = &self.cfg;
        if token >= c.vocab_size {
            return Err(ModelError::InvalidToken {
                token,
                vocab_size: c.vocab_size,
            });
        }
        if pos >= cache.max_seq() {
            return Err(ModelError::ContextOverflow {
                pos,
                max_seq: cache.max_seq(),
            });
        }
        let d = c.d_model;
        let q_dim = c.n_q_heads * c.head_dim;
        let kv_dim = c.n_kv_heads * c.head_dim;
        let ff = c.expert_dim;
        let eps = c.rms_norm_eps as f32;
        let res = c.residual_scale;

        // Embedding lookup.
        let start = token as usize * d;
        let mut x = self.weights.embed[start..start + d].to_vec();

        // Scratch buffers.
        let mut h = vec![0.0f32; d];
        let mut q = vec![0.0f32; q_dim];
        let mut k = vec![0.0f32; kv_dim];
        let mut v = vec![0.0f32; kv_dim];
        let mut attn = vec![0.0f32; q_dim];
        let mut proj = vec![0.0f32; d];
        let mut moe_out = vec![0.0f32; d];
        let mut expert_out = vec![0.0f32; d];

        for u in 0..c.unique_blocks {
            let b: &BlockWeights = &self.weights.blocks[u];
            for l in 0..c.loops {
                // Each (unique block, loop) pair has its own KV layer: with
                // loops > 1 the looped block produces different K/V per loop.
                let layer = u * c.loops + l;
                // Loop index embedding.
                let le = &self.weights.loop_embed[l * d..(l + 1) * d];
                add_scaled(&mut x, le, 1.0);

                // --- Attention ---
                rmsnorm(&x, &b.attn_norm, eps, &mut h);
                matmul(&h, &b.wq, d, q_dim, &mut q);
                matmul(&h, &b.wk, d, kv_dim, &mut k);
                matmul(&h, &b.wv, d, kv_dim, &mut v);
                rope(&mut q, c.n_q_heads, c.head_dim, pos, c.rope_theta);
                rope(&mut k, c.n_kv_heads, c.head_dim, pos, c.rope_theta);
                cache.store(layer, pos, &k, &v);

                attention_last_store(
                    &q,
                    cache,
                    layer,
                    c.n_q_heads,
                    c.n_kv_heads,
                    c.head_dim,
                    pos + 1,
                    &mut attn,
                );
                matmul(&attn, &b.wo, q_dim, d, &mut proj);
                add_scaled(&mut x, &proj, res);

                // --- MoE FFN ---
                rmsnorm(&x, &b.ffn_norm, eps, &mut h);
                let mut logits = vec![0.0f32; c.routed_experts];
                matmul(&h, &b.router, d, c.routed_experts, &mut logits);
                let selected = top_k_indices(&logits, c.top_k);
                let mut sel_logits: Vec<f32> = selected.iter().map(|&i| logits[i]).collect();
                zero_cpu::softmax(&mut sel_logits);

                moe_out.fill(0.0);
                // Shared experts always active.
                for shared in &b.shared {
                    expert_forward(&h, shared, d, ff, &mut expert_out);
                    add_scaled(&mut moe_out, &expert_out, 1.0);
                }
                // Routed experts (top-k, weighted).
                for (j, &e) in selected.iter().enumerate() {
                    expert_forward(&h, &b.routed[e], d, ff, &mut expert_out);
                    add_scaled(&mut moe_out, &expert_out, sel_logits[j]);
                }
                add_scaled(&mut x, &moe_out, res);
            }
        }

        // Final norm + LM head.
        rmsnorm(&x, &self.weights.final_norm, eps, &mut h);
        let vocab = c.vocab_size as usize;
        let mut logits = vec![0.0f32; vocab];
        match &self.weights.head {
            Some(head) => matmul(&h, head, d, vocab, &mut logits),
            None => {
                // Tied embeddings: logits[v] = dot(h, embed[v]).
                for (tok, slot) in logits.iter_mut().enumerate() {
                    *slot = dot(&h, &self.weights.embed[tok * d..(tok + 1) * d]);
                }
            }
        }
        Ok(logits)
    }

    /// Number of positions currently cached (convenience).
    pub fn cached_len<K: KvStore>(cache: &K) -> usize {
        cache.cached_len()
    }
}
