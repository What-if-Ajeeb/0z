//! Reusable per-sequence scratch buffers for the CPU inference path.
//!
//! A [`ModelWorkspace`] owns every temporary buffer used by a decode step and
//! by batched prompt prefill, so steady-state generation performs no heap
//! allocations inside the model forward pass. Create one per `Engine` (or per
//! caller) and pass it to the `*_into` model methods.

use zero_core::ModelConfig;

/// Maximum number of tokens processed by one batched prefill call.
pub const PREFILL_BATCH_MAX: usize = 32;

/// Scratch storage sized from a model configuration.
#[derive(Debug, Clone)]
pub struct ModelWorkspace {
    pub(crate) d: usize,
    pub(crate) q_dim: usize,
    pub(crate) kv_dim: usize,
    pub(crate) ff: usize,
    pub(crate) routed_experts: usize,
    pub(crate) top_k: usize,
    pub(crate) vocab: usize,
    pub(crate) n_q_heads: usize,
    pub(crate) max_batch: usize,

    // Single-token decode scratch.
    pub(crate) x: Vec<f32>,
    pub(crate) h: Vec<f32>,
    pub(crate) q: Vec<f32>,
    pub(crate) k: Vec<f32>,
    pub(crate) v: Vec<f32>,
    pub(crate) attn: Vec<f32>,
    pub(crate) proj: Vec<f32>,
    pub(crate) moe_out: Vec<f32>,
    pub(crate) expert_out: Vec<f32>,
    pub(crate) gate: Vec<f32>,
    pub(crate) up: Vec<f32>,
    pub(crate) expert_h: Vec<f32>,
    pub(crate) router_logits: Vec<f32>,
    pub(crate) selected: Vec<usize>,
    pub(crate) sel_logits: Vec<f32>,
    pub(crate) attn_scores: Vec<f32>,

    // Batched prefill scratch (capacity for `max_batch` tokens).
    pub(crate) batch_x: Vec<f32>,
    pub(crate) batch_h: Vec<f32>,
    pub(crate) batch_q: Vec<f32>,
    pub(crate) batch_k: Vec<f32>,
    pub(crate) batch_v: Vec<f32>,
    pub(crate) batch_attn: Vec<f32>,
    pub(crate) batch_proj: Vec<f32>,
    pub(crate) batch_moe: Vec<f32>,
    pub(crate) batch_router: Vec<f32>,
    pub(crate) batch_sel_idx: Vec<usize>,
    pub(crate) batch_sel_w: Vec<f32>,
    pub(crate) batch_gate: Vec<f32>,
    pub(crate) batch_up: Vec<f32>,
    pub(crate) batch_expert_h: Vec<f32>,
    pub(crate) batch_expert_out: Vec<f32>,
    pub(crate) batch_gather: Vec<f32>,
    pub(crate) batch_routed_out: Vec<f32>,
    pub(crate) expert_tokens: Vec<Vec<usize>>,
    pub(crate) expert_slots: Vec<Vec<usize>>,
}

impl ModelWorkspace {
    pub fn new(cfg: &ModelConfig) -> Self {
        let d = cfg.d_model;
        let q_dim = cfg.n_q_heads * cfg.head_dim;
        let kv_dim = cfg.n_kv_heads * cfg.head_dim;
        let ff = cfg.expert_dim;
        let routed_experts = cfg.routed_experts;
        let top_k = cfg.top_k;
        let vocab = cfg.vocab_size as usize;
        let n_q_heads = cfg.n_q_heads;
        let max_batch = PREFILL_BATCH_MAX.min(cfg.context_len.max(1));
        let top_k_slots = top_k;

        ModelWorkspace {
            d,
            q_dim,
            kv_dim,
            ff,
            routed_experts,
            top_k,
            vocab,
            n_q_heads,
            max_batch,
            x: vec![0.0; d],
            h: vec![0.0; d],
            q: vec![0.0; q_dim],
            k: vec![0.0; kv_dim],
            v: vec![0.0; kv_dim],
            attn: vec![0.0; q_dim],
            proj: vec![0.0; d],
            moe_out: vec![0.0; d],
            expert_out: vec![0.0; d],
            gate: vec![0.0; ff],
            up: vec![0.0; ff],
            expert_h: vec![0.0; ff],
            router_logits: vec![0.0; routed_experts],
            selected: Vec::with_capacity(routed_experts),
            sel_logits: Vec::with_capacity(top_k),
            attn_scores: vec![0.0; n_q_heads * cfg.context_len.max(1)],
            batch_x: vec![0.0; max_batch * d],
            batch_h: vec![0.0; max_batch * d],
            batch_q: vec![0.0; max_batch * q_dim],
            batch_k: vec![0.0; max_batch * kv_dim],
            batch_v: vec![0.0; max_batch * kv_dim],
            batch_attn: vec![0.0; max_batch * q_dim],
            batch_proj: vec![0.0; max_batch * d],
            batch_moe: vec![0.0; max_batch * d],
            batch_router: vec![0.0; max_batch * routed_experts],
            batch_sel_idx: vec![usize::MAX; max_batch * top_k_slots],
            batch_sel_w: vec![0.0; max_batch * top_k_slots],
            batch_gate: vec![0.0; max_batch * ff],
            batch_up: vec![0.0; max_batch * ff],
            batch_expert_h: vec![0.0; max_batch * ff],
            batch_expert_out: vec![0.0; max_batch * d],
            batch_gather: vec![0.0; max_batch * top_k_slots * d],
            batch_routed_out: vec![0.0; max_batch * top_k_slots * d],
            expert_tokens: vec![Vec::with_capacity(max_batch); routed_experts],
            expert_slots: vec![Vec::with_capacity(max_batch * top_k_slots); routed_experts],
        }
    }

    /// Maximum tokens accepted by [`crate::Model::prefill_batch_into`].
    pub fn batch_limit(&self) -> usize {
        self.max_batch
    }

    pub(crate) fn ensure_scores(&mut self, seq_len: usize) {
        let needed = self.n_q_heads * seq_len;
        if self.attn_scores.len() < needed {
            self.attn_scores.resize(needed, 0.0);
        }
    }
}
