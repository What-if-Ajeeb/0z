use zero_core::ModelConfig;
use zero_cpu::{add_scaled, dot, matmul, matmul_batch, rmsnorm, softmax, swiglu, RopeTable};

use crate::kvcache::KvStore;
use crate::weights::{BlockWeights, ExpertWeights, Weights};
use crate::workspace::ModelWorkspace;
use crate::ModelError;

/// 0z model (config + weights). Holds no KV cache; pass a `KvCache` per sequence.
#[derive(Debug, Clone)]
pub struct Model {
    pub cfg: ModelConfig,
    pub weights: Weights,
    rope: RopeTable,
}

/// Top-k indices by logit (descending). Ties break toward the lower expert id.
/// Reuses `idx` storage to avoid per-pass allocations.
fn top_k_indices_into(logits: &[f32], k: usize, idx: &mut Vec<usize>) {
    idx.clear();
    idx.extend(0..logits.len());
    idx.sort_by(|&a, &b| {
        logits[b]
            .partial_cmp(&logits[a])
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.cmp(&b))
    });
    idx.truncate(k.min(logits.len()));
}

/// Allocation-free top-k into a caller-provided slice, preserving the same
/// descending-logit / ascending-index tie order as `top_k_indices_into`.
fn top_k_indices_slice(logits: &[f32], k: usize, out: &mut [usize]) {
    let k = k.min(logits.len()).min(out.len());
    for slot in out.iter_mut().take(k) {
        *slot = usize::MAX;
    }
    for cand in 0..logits.len() {
        let mut insert = k;
        for (i, &cur) in out.iter().take(k).enumerate() {
            if cur == usize::MAX {
                insert = i;
                break;
            }
            let ord = logits[cand]
                .partial_cmp(&logits[cur])
                .unwrap_or(std::cmp::Ordering::Equal);
            if ord == std::cmp::Ordering::Greater
                || (ord == std::cmp::Ordering::Equal && cand < cur)
            {
                insert = i;
                break;
            }
        }
        if insert < k {
            if insert + 1 < k {
                out.copy_within(insert..k - 1, insert + 1);
            }
            out[insert] = cand;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn expert_forward(
    x: &[f32],
    e: &ExpertWeights,
    d: usize,
    ff: usize,
    out: &mut [f32],
    gate: &mut [f32],
    up: &mut [f32],
    h: &mut [f32],
) {
    matmul(x, &e.gate, d, ff, gate);
    matmul(x, &e.up, d, ff, up);
    swiglu(gate, up, h);
    matmul(h, &e.down, ff, d, out);
}

/// Causal single-query attention over any `KvStore` (contiguous or paged).
#[allow(clippy::too_many_arguments)]
fn attention_last_store_into<K: KvStore>(
    q: &[f32],
    cache: &K,
    layer: usize,
    n_q_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    seq_len: usize,
    out: &mut [f32],
    scores: &mut [f32],
) -> Result<(), ModelError> {
    let group = n_q_heads / n_kv_heads;
    let scale = 1.0 / (head_dim as f32).sqrt();

    // Single-position fast path keeps one key/value read per query head,
    // preserving the KV store's per-head access contract.
    if seq_len == 1 {
        debug_assert!(scores.len() >= n_q_heads);
        for h in 0..n_q_heads {
            let kv_h = h / group;
            let qh = &q[h * head_dim..(h + 1) * head_dim];
            let k = cache.try_key_at(layer, 0)?;
            let kh = &k[kv_h * head_dim..(kv_h + 1) * head_dim];
            let mut score = dot(qh, kh) * scale;
            softmax(std::slice::from_mut(&mut score));
            let v = cache.try_value_at(layer, 0)?;
            let vh = &v[kv_h * head_dim..(kv_h + 1) * head_dim];
            let oh = &mut out[h * head_dim..(h + 1) * head_dim];
            oh.fill(0.0);
            add_scaled(oh, vh, score);
        }
        return Ok(());
    }

    debug_assert!(scores.len() >= n_q_heads * seq_len);
    let scores = &mut scores[..n_q_heads * seq_len];
    for kv_h in 0..n_kv_heads {
        // Read each key once and share it across the query heads in this GQA
        // group; store per-head scores in contiguous rows.
        for t in 0..seq_len {
            let k = cache.try_key_at(layer, t)?;
            let kh = &k[kv_h * head_dim..(kv_h + 1) * head_dim];
            for j in 0..group {
                let h = kv_h * group + j;
                let qh = &q[h * head_dim..(h + 1) * head_dim];
                scores[h * seq_len + t] = dot(qh, kh) * scale;
            }
        }
        for j in 0..group {
            let h = kv_h * group + j;
            let head_scores = &mut scores[h * seq_len..(h + 1) * seq_len];
            softmax(head_scores);
            out[h * head_dim..(h + 1) * head_dim].fill(0.0);
        }
        for t in 0..seq_len {
            let v = cache.try_value_at(layer, t)?;
            let vh = &v[kv_h * head_dim..(kv_h + 1) * head_dim];
            for j in 0..group {
                let h = kv_h * group + j;
                let p = scores[h * seq_len + t];
                add_scaled(&mut out[h * head_dim..(h + 1) * head_dim], vh, p);
            }
        }
    }
    Ok(())
}

impl Model {
    pub fn new(cfg: ModelConfig, weights: Weights) -> Self {
        zero_cpu::init_runtime();
        let rope = RopeTable::new(cfg.head_dim, cfg.context_len.max(1), cfg.rope_theta);
        Model { cfg, weights, rope }
    }

    /// Allocate reusable scratch sized for this model.
    pub fn workspace(&self) -> ModelWorkspace {
        ModelWorkspace::new(&self.cfg)
    }

    /// Validate workspace dimensions match this model's config.
    fn check_workspace(&self, ws: &ModelWorkspace) {
        let c = &self.cfg;
        debug_assert_eq!(ws.d, c.d_model);
        debug_assert_eq!(ws.q_dim, c.n_q_heads * c.head_dim);
        debug_assert_eq!(ws.kv_dim, c.n_kv_heads * c.head_dim);
        debug_assert_eq!(ws.ff, c.expert_dim);
        debug_assert_eq!(ws.routed_experts, c.routed_experts);
        debug_assert_eq!(ws.top_k, c.top_k);
        debug_assert_eq!(ws.vocab, c.vocab_size as usize);
    }

    /// Run the transformer blocks for one token into `ws.x`, updating the KV
    /// cache for every loop pass.
    fn forward_hidden_into<K: KvStore>(
        &self,
        token: u32,
        cache: &mut K,
        pos: usize,
        ws: &mut ModelWorkspace,
    ) -> Result<(), ModelError> {
        self.check_workspace(ws);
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
        ws.ensure_scores(pos + 1);
        let d = c.d_model;
        let q_dim = c.n_q_heads * c.head_dim;
        let kv_dim = c.n_kv_heads * c.head_dim;
        let ff = c.expert_dim;
        let eps = c.rms_norm_eps as f32;
        let res = c.residual_scale;

        // Embedding lookup.
        let start = token as usize * d;
        ws.x.copy_from_slice(&self.weights.embed[start..start + d]);

        for u in 0..c.unique_blocks {
            let b: &BlockWeights = &self.weights.blocks[u];
            for l in 0..c.loops {
                // Each (unique block, loop) pair has its own KV layer: with
                // loops > 1 the looped block produces different K/V per loop.
                let layer = u * c.loops + l;
                // Loop index embedding.
                let le = &self.weights.loop_embed[l * d..(l + 1) * d];
                add_scaled(&mut ws.x, le, 1.0);

                // --- Attention ---
                rmsnorm(&ws.x, &b.attn_norm, eps, &mut ws.h);
                matmul(&ws.h, &b.wq, d, q_dim, &mut ws.q);
                matmul(&ws.h, &b.wk, d, kv_dim, &mut ws.k);
                matmul(&ws.h, &b.wv, d, kv_dim, &mut ws.v);
                self.rope.apply(&mut ws.q, c.n_q_heads, pos);
                self.rope.apply(&mut ws.k, c.n_kv_heads, pos);
                cache.try_store(layer, pos, &ws.k, &ws.v)?;

                attention_last_store_into(
                    &ws.q,
                    cache,
                    layer,
                    c.n_q_heads,
                    c.n_kv_heads,
                    c.head_dim,
                    pos + 1,
                    &mut ws.attn,
                    &mut ws.attn_scores,
                )?;
                matmul(&ws.attn, &b.wo, q_dim, d, &mut ws.proj);
                add_scaled(&mut ws.x, &ws.proj, res);

                // --- MoE FFN ---
                rmsnorm(&ws.x, &b.ffn_norm, eps, &mut ws.h);
                matmul(&ws.h, &b.router, d, c.routed_experts, &mut ws.router_logits);
                top_k_indices_into(&ws.router_logits, c.top_k, &mut ws.selected);
                ws.sel_logits.clear();
                ws.sel_logits
                    .extend(ws.selected.iter().map(|&i| ws.router_logits[i]));
                softmax(&mut ws.sel_logits);

                ws.moe_out.fill(0.0);
                // Shared experts always active.
                for shared in &b.shared {
                    expert_forward(
                        &ws.h,
                        shared,
                        d,
                        ff,
                        &mut ws.expert_out,
                        &mut ws.gate,
                        &mut ws.up,
                        &mut ws.expert_h,
                    );
                    add_scaled(&mut ws.moe_out, &ws.expert_out, 1.0);
                }
                // Routed experts (top-k, weighted).
                for j in 0..ws.selected.len() {
                    let e = ws.selected[j];
                    let weight = ws.sel_logits[j];
                    expert_forward(
                        &ws.h,
                        &b.routed[e],
                        d,
                        ff,
                        &mut ws.expert_out,
                        &mut ws.gate,
                        &mut ws.up,
                        &mut ws.expert_h,
                    );
                    add_scaled(&mut ws.moe_out, &ws.expert_out, weight);
                }
                add_scaled(&mut ws.x, &ws.moe_out, res);
            }
        }
        Ok(())
    }

    fn project_normed_into(&self, h: &[f32], logits: &mut [f32]) {
        let c = &self.cfg;
        let d = c.d_model;
        let vocab = c.vocab_size as usize;
        debug_assert_eq!(h.len(), d);
        debug_assert_eq!(logits.len(), vocab);
        match &self.weights.head {
            Some(head) => matmul(h, head, d, vocab, logits),
            None => {
                // Tied embeddings: logits[v] = dot(h, embed[v]).
                for (tok, slot) in logits.iter_mut().enumerate() {
                    *slot = dot(h, &self.weights.embed[tok * d..(tok + 1) * d]);
                }
            }
        }
    }

    fn project_logits_workspace(&self, ws: &mut ModelWorkspace, logits: &mut [f32]) {
        let c = &self.cfg;
        let d = c.d_model;
        let eps = c.rms_norm_eps as f32;
        rmsnorm(&ws.x, &self.weights.final_norm, eps, &mut ws.h);
        self.project_normed_into(&ws.h, logits);
        let _ = d;
    }

    /// Run one token through the model at absolute position `pos`.
    ///
    /// Updates the KV cache (for every unique block) and writes next-token
    /// logits into `logits` using reusable `workspace` scratch. No heap
    /// allocations occur when `workspace` has already been used at this
    /// context length.
    pub fn forward_token_into<K: KvStore>(
        &self,
        token: u32,
        cache: &mut K,
        pos: usize,
        workspace: &mut ModelWorkspace,
        logits: &mut [f32],
    ) -> Result<(), ModelError> {
        self.forward_hidden_into(token, cache, pos, workspace)?;
        self.project_logits_workspace(workspace, logits);
        Ok(())
    }

    /// Convenience wrapper returning a freshly allocated logits vector.
    pub fn forward_token_with_workspace<K: KvStore>(
        &self,
        token: u32,
        cache: &mut K,
        pos: usize,
        workspace: &mut ModelWorkspace,
    ) -> Result<Vec<f32>, ModelError> {
        let mut logits = vec![0.0f32; self.cfg.vocab_size as usize];
        self.forward_token_into(token, cache, pos, workspace, &mut logits)?;
        Ok(logits)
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
        let mut ws = ModelWorkspace::new(&self.cfg);
        self.forward_token_with_workspace(token, cache, pos, &mut ws)
    }

    /// Run one token through the transformer blocks and update the KV cache
    /// without running the final norm / LM head. Used by prefill for prompt
    /// tokens whose logits are discarded.
    pub fn forward_token_no_logits_into<K: KvStore>(
        &self,
        token: u32,
        cache: &mut K,
        pos: usize,
        workspace: &mut ModelWorkspace,
    ) -> Result<(), ModelError> {
        self.forward_hidden_into(token, cache, pos, workspace)
    }

    pub fn forward_token_no_logits<K: KvStore>(
        &self,
        token: u32,
        cache: &mut K,
        pos: usize,
    ) -> Result<(), ModelError> {
        let mut ws = ModelWorkspace::new(&self.cfg);
        self.forward_hidden_into(token, cache, pos, &mut ws)
    }

    /// Process a batch of `1..=workspace.batch_limit()` prompt tokens at
    /// positions `start_pos..start_pos+tokens.len()` using batched GEMM paths
    /// for projections, shared experts and grouped routed experts.
    ///
    /// The caller is responsible for advancing the cache's cached-length
    /// after a successful call. If `logits` is `Some`, it is filled with the
    /// next-token logits for the final token in `tokens`.
    pub fn prefill_batch_into<K: KvStore>(
        &self,
        tokens: &[u32],
        cache: &mut K,
        start_pos: usize,
        workspace: &mut ModelWorkspace,
        logits: Option<&mut [f32]>,
    ) -> Result<(), ModelError> {
        self.check_workspace(workspace);
        if tokens.is_empty() {
            return Ok(());
        }
        assert!(
            tokens.len() <= workspace.max_batch,
            "prefill_batch_into: {} tokens exceed workspace batch limit {}",
            tokens.len(),
            workspace.max_batch
        );
        let c = &self.cfg;
        for (i, &token) in tokens.iter().enumerate() {
            if token >= c.vocab_size {
                return Err(ModelError::InvalidToken {
                    token,
                    vocab_size: c.vocab_size,
                });
            }
            let pos = start_pos + i;
            if pos >= cache.max_seq() {
                return Err(ModelError::ContextOverflow {
                    pos,
                    max_seq: cache.max_seq(),
                });
            }
        }
        if tokens.len() == 1 {
            self.forward_hidden_into(tokens[0], cache, start_pos, workspace)?;
            if let Some(logits) = logits {
                self.project_logits_workspace(workspace, logits);
            }
            return Ok(());
        }

        let t_len = tokens.len();
        let d = c.d_model;
        let q_dim = c.n_q_heads * c.head_dim;
        let kv_dim = c.n_kv_heads * c.head_dim;
        let ff = c.expert_dim;
        let n_exp = c.routed_experts;
        let top_k = c.top_k;
        let eps = c.rms_norm_eps as f32;
        let res = c.residual_scale;
        let max_pos = start_pos + t_len;
        workspace.ensure_scores(max_pos);

        // Split-borrow workspace fields for the duration of the forward pass.
        let ModelWorkspace {
            attn_scores,
            batch_x,
            batch_h,
            batch_q,
            batch_k,
            batch_v,
            batch_attn,
            batch_proj,
            batch_moe,
            batch_router,
            batch_sel_idx,
            batch_sel_w,
            batch_gate,
            batch_up,
            batch_expert_h,
            batch_expert_out,
            batch_gather,
            batch_routed_out,
            expert_tokens,
            expert_slots,
            x: single_x,
            h: single_h,
            ..
        } = workspace;

        let x = &mut batch_x[..t_len * d];
        let h = &mut batch_h[..t_len * d];
        let q = &mut batch_q[..t_len * q_dim];
        let k = &mut batch_k[..t_len * kv_dim];
        let v = &mut batch_v[..t_len * kv_dim];
        let attn = &mut batch_attn[..t_len * q_dim];
        let proj = &mut batch_proj[..t_len * d];
        let moe = &mut batch_moe[..t_len * d];
        let router = &mut batch_router[..t_len * n_exp];
        let sel_idx = &mut batch_sel_idx[..t_len * top_k];
        let sel_w = &mut batch_sel_w[..t_len * top_k];
        let gate = &mut batch_gate[..t_len * ff];
        let up = &mut batch_up[..t_len * ff];
        let exp_h = &mut batch_expert_h[..t_len * ff];
        let exp_out = &mut batch_expert_out[..t_len * d];
        let gather = &mut batch_gather[..t_len * top_k * d];
        let routed_out = &mut batch_routed_out[..t_len * top_k * d];

        // Embedding lookup for all rows.
        for (t, &token) in tokens.iter().enumerate() {
            let src = token as usize * d;
            x[t * d..(t + 1) * d].copy_from_slice(&self.weights.embed[src..src + d]);
        }

        for u in 0..c.unique_blocks {
            let b: &BlockWeights = &self.weights.blocks[u];
            for l in 0..c.loops {
                let layer = u * c.loops + l;
                let le = &self.weights.loop_embed[l * d..(l + 1) * d];
                for t in 0..t_len {
                    add_scaled(&mut x[t * d..(t + 1) * d], le, 1.0);
                }

                // --- Attention (batched Q/K/V projections) ---
                for t in 0..t_len {
                    rmsnorm(
                        &x[t * d..(t + 1) * d],
                        &b.attn_norm,
                        eps,
                        &mut h[t * d..(t + 1) * d],
                    );
                }
                matmul_batch(h, t_len, &b.wq, d, q_dim, q);
                matmul_batch(h, t_len, &b.wk, d, kv_dim, k);
                matmul_batch(h, t_len, &b.wv, d, kv_dim, v);
                for t in 0..t_len {
                    let pos = start_pos + t;
                    self.rope
                        .apply(&mut q[t * q_dim..(t + 1) * q_dim], c.n_q_heads, pos);
                    self.rope
                        .apply(&mut k[t * kv_dim..(t + 1) * kv_dim], c.n_kv_heads, pos);
                    cache.try_store(
                        layer,
                        pos,
                        &k[t * kv_dim..(t + 1) * kv_dim],
                        &v[t * kv_dim..(t + 1) * kv_dim],
                    )?;
                }
                for t in 0..t_len {
                    let pos = start_pos + t;
                    attention_last_store_into(
                        &q[t * q_dim..(t + 1) * q_dim],
                        cache,
                        layer,
                        c.n_q_heads,
                        c.n_kv_heads,
                        c.head_dim,
                        pos + 1,
                        &mut attn[t * q_dim..(t + 1) * q_dim],
                        attn_scores,
                    )?;
                }
                matmul_batch(attn, t_len, &b.wo, q_dim, d, proj);
                for t in 0..t_len {
                    add_scaled(&mut x[t * d..(t + 1) * d], &proj[t * d..(t + 1) * d], res);
                }

                // --- MoE FFN ---
                for t in 0..t_len {
                    rmsnorm(
                        &x[t * d..(t + 1) * d],
                        &b.ffn_norm,
                        eps,
                        &mut h[t * d..(t + 1) * d],
                    );
                }
                matmul_batch(h, t_len, &b.router, d, n_exp, router);
                for t in 0..t_len {
                    let r = &router[t * n_exp..(t + 1) * n_exp];
                    let dst = &mut sel_idx[t * top_k..(t + 1) * top_k];
                    top_k_indices_slice(r, top_k, dst);
                    let weights = &mut sel_w[t * top_k..(t + 1) * top_k];
                    for j in 0..top_k {
                        weights[j] = r[dst[j]];
                    }
                    softmax(weights);
                }

                moe.fill(0.0);
                // Shared experts always active; batch across all tokens.
                for shared in &b.shared {
                    matmul_batch(h, t_len, &shared.gate, d, ff, gate);
                    matmul_batch(h, t_len, &shared.up, d, ff, up);
                    for t in 0..t_len {
                        swiglu(
                            &gate[t * ff..(t + 1) * ff],
                            &up[t * ff..(t + 1) * ff],
                            &mut exp_h[t * ff..(t + 1) * ff],
                        );
                    }
                    matmul_batch(exp_h, t_len, &shared.down, ff, d, exp_out);
                    for t in 0..t_len {
                        add_scaled(
                            &mut moe[t * d..(t + 1) * d],
                            &exp_out[t * d..(t + 1) * d],
                            1.0,
                        );
                    }
                }

                // Routed experts: group assignments by expert, then run one
                // batched GEMM per active expert.
                for e in 0..n_exp {
                    expert_tokens[e].clear();
                    expert_slots[e].clear();
                }
                for t in 0..t_len {
                    for j in 0..top_k {
                        let e = sel_idx[t * top_k + j];
                        expert_tokens[e].push(t);
                        expert_slots[e].push(t * top_k + j);
                    }
                }
                for e in 0..n_exp {
                    let assigned = &expert_tokens[e];
                    let n = assigned.len();
                    if n == 0 {
                        continue;
                    }
                    for (a, &t) in assigned.iter().enumerate() {
                        gather[a * d..(a + 1) * d].copy_from_slice(&h[t * d..(t + 1) * d]);
                    }
                    let expert = &b.routed[e];
                    matmul_batch(
                        &gather[..n * d],
                        n,
                        &expert.gate,
                        d,
                        ff,
                        &mut gate[..n * ff],
                    );
                    matmul_batch(&gather[..n * d], n, &expert.up, d, ff, &mut up[..n * ff]);
                    for a in 0..n {
                        swiglu(
                            &gate[a * ff..(a + 1) * ff],
                            &up[a * ff..(a + 1) * ff],
                            &mut exp_h[a * ff..(a + 1) * ff],
                        );
                    }
                    matmul_batch(
                        &exp_h[..n * ff],
                        n,
                        &expert.down,
                        ff,
                        d,
                        &mut exp_out[..n * d],
                    );
                    for (a, &slot) in expert_slots[e].iter().enumerate() {
                        routed_out[slot * d..(slot + 1) * d]
                            .copy_from_slice(&exp_out[a * d..(a + 1) * d]);
                    }
                }
                // Combine routed experts per token in the same order as the
                // sequential top-k loop, preserving deterministic logits.
                for t in 0..t_len {
                    let out_row = &mut moe[t * d..(t + 1) * d];
                    for j in 0..top_k {
                        let slot = t * top_k + j;
                        add_scaled(out_row, &routed_out[slot * d..(slot + 1) * d], sel_w[slot]);
                    }
                    add_scaled(&mut x[t * d..(t + 1) * d], &moe[t * d..(t + 1) * d], res);
                }
            }
        }

        if let Some(logits_out) = logits {
            let last = t_len - 1;
            rmsnorm(
                &x[last * d..(last + 1) * d],
                &self.weights.final_norm,
                eps,
                single_h,
            );
            let _ = single_x;
            self.project_normed_into(single_h, logits_out);
        }
        Ok(())
    }

    /// Number of positions currently cached (convenience).
    pub fn cached_len<K: KvStore>(cache: &K) -> usize {
        cache.cached_len()
    }
}
