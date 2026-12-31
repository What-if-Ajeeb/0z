//! Flattened parameter list + training forward graph for the looped MoE model.

use std::collections::HashMap;

use zero_core::ModelConfig;
use zero_model::Weights;

use crate::autograd::{Id, Tape};

#[derive(Debug, Clone)]
pub struct FlatParam {
    pub name: String,
    pub rows: usize,
    pub cols: usize,
    pub data: Vec<f32>,
}

/// Flatten `Weights` in a deterministic order (same naming as `.0z` tensors).
pub fn flatten_weights(w: &Weights, cfg: &ModelConfig) -> Vec<FlatParam> {
    let d = cfg.d_model;
    let q_dim = cfg.n_q_heads * cfg.head_dim;
    let kv_dim = cfg.n_kv_heads * cfg.head_dim;
    let ff = cfg.expert_dim;
    let vocab = cfg.vocab_size as usize;

    let mut out = Vec::new();
    let mut push = |name: &str, rows: usize, cols: usize, data: &[f32]| {
        debug_assert_eq!(rows * cols, data.len(), "{name} shape");
        out.push(FlatParam {
            name: name.to_string(),
            rows,
            cols,
            data: data.to_vec(),
        });
    };

    push("embed.weight", vocab, d, &w.embed);
    push("loop_embed.weight", cfg.loops, d, &w.loop_embed);
    push("final_norm.weight", 1, d, &w.final_norm);
    if let Some(h) = &w.head {
        push("head.weight", d, vocab, h);
    }
    for (u, b) in w.blocks.iter().enumerate() {
        let p = format!("blocks.{u}");
        push(&format!("{p}.attn_norm.weight"), 1, d, &b.attn_norm);
        push(&format!("{p}.wq.weight"), d, q_dim, &b.wq);
        push(&format!("{p}.wk.weight"), d, kv_dim, &b.wk);
        push(&format!("{p}.wv.weight"), d, kv_dim, &b.wv);
        push(&format!("{p}.wo.weight"), q_dim, d, &b.wo);
        push(&format!("{p}.ffn_norm.weight"), 1, d, &b.ffn_norm);
        push(
            &format!("{p}.router.weight"),
            d,
            cfg.routed_experts,
            &b.router,
        );
        for (s, e) in b.shared.iter().enumerate() {
            let q = format!("{p}.shared.{s}");
            push(&format!("{q}.gate.weight"), d, ff, &e.gate);
            push(&format!("{q}.up.weight"), d, ff, &e.up);
            push(&format!("{q}.down.weight"), ff, d, &e.down);
        }
        for (i, e) in b.routed.iter().enumerate() {
            let q = format!("{p}.experts.{i}");
            push(&format!("{q}.gate.weight"), d, ff, &e.gate);
            push(&format!("{q}.up.weight"), d, ff, &e.up);
            push(&format!("{q}.down.weight"), ff, d, &e.down);
        }
    }
    out
}

/// Write flattened tensors back into `Weights` (same order as `flatten_weights`).
pub fn write_flat(w: &mut Weights, cfg: &ModelConfig, flat: &[Vec<f32>]) {
    let mut idx = 0usize;
    let mut next = || {
        let v = flat[idx].clone();
        idx += 1;
        v
    };
    w.embed = next();
    w.loop_embed = next();
    w.final_norm = next();
    if w.head.is_some() {
        w.head = Some(next());
    }
    for b in w.blocks.iter_mut() {
        b.attn_norm = next();
        b.wq = next();
        b.wk = next();
        b.wv = next();
        b.wo = next();
        b.ffn_norm = next();
        b.router = next();
        for e in b.shared.iter_mut() {
            e.gate = next();
            e.up = next();
            e.down = next();
        }
        for e in b.routed.iter_mut() {
            e.gate = next();
            e.up = next();
            e.down = next();
        }
    }
    let _ = cfg;
    debug_assert_eq!(idx, flat.len());
}

/// Rebuild `Weights` from flattened tensors (same order as `flatten_weights`).
pub fn weights_from_flat(cfg: &ModelConfig, flat: &[Vec<f32>]) -> Weights {
    use zero_model::{BlockWeights, ExpertWeights};
    let mut idx = 0usize;
    let mut next = || {
        let v = flat[idx].clone();
        idx += 1;
        v
    };
    let embed = next();
    let loop_embed = next();
    let final_norm = next();
    let head = if cfg.tie_embeddings {
        None
    } else {
        Some(next())
    };
    let mut blocks = Vec::with_capacity(cfg.unique_blocks);
    for _ in 0..cfg.unique_blocks {
        let attn_norm = next();
        let wq = next();
        let wk = next();
        let wv = next();
        let wo = next();
        let ffn_norm = next();
        let router = next();
        let mut shared = Vec::with_capacity(cfg.shared_experts);
        for _ in 0..cfg.shared_experts {
            shared.push(ExpertWeights {
                gate: next(),
                up: next(),
                down: next(),
            });
        }
        let mut routed = Vec::with_capacity(cfg.routed_experts);
        for _ in 0..cfg.routed_experts {
            routed.push(ExpertWeights {
                gate: next(),
                up: next(),
                down: next(),
            });
        }
        blocks.push(BlockWeights {
            attn_norm,
            wq,
            wk,
            wv,
            wo,
            ffn_norm,
            router,
            shared,
            routed,
        });
    }
    debug_assert_eq!(
        idx,
        flat.len(),
        "weights_from_flat: wrong number of tensors"
    );
    Weights {
        embed,
        blocks,
        loop_embed,
        final_norm,
        head,
    }
}

/// Tape graph for one training forward pass of the looped MoE model.
pub struct TrainGraph {
    pub cfg: ModelConfig,
    pub tape: Tape,
    pub flat: Vec<FlatParam>,
    pub leaf_ids: Vec<Id>,
    index: HashMap<String, Id>,
}

impl TrainGraph {
    pub fn new(cfg: ModelConfig, weights: &Weights) -> Self {
        let flat = flatten_weights(weights, &cfg);
        let mut tape = Tape::new();
        let mut leaf_ids = Vec::with_capacity(flat.len());
        let mut index = HashMap::with_capacity(flat.len());
        for p in &flat {
            let id = tape.leaf(p.rows, p.cols, p.data.clone());
            leaf_ids.push(id);
            index.insert(p.name.clone(), id);
        }
        TrainGraph {
            cfg,
            tape,
            flat,
            leaf_ids,
            index,
        }
    }

    fn leaf(&self, name: &str) -> Id {
        *self
            .index
            .get(name)
            .unwrap_or_else(|| panic!("missing param {name}"))
    }

    /// Build forward graph for one sequence batch; returns total loss node:
    /// deep-supervision CE (weight 1/L per loop of the last block) + router losses.
    pub fn forward_loss(&mut self, input: &[u32], targets: &[u32]) -> Id {
        self.forward_loss_masked(input, targets, None)
    }

    /// Like [`forward_loss`], with optional per-target weights. A weight of 0
    /// masks that position out of the cross-entropy loss (used to train only
    /// on assistant replies while keeping the prompt as context).
    pub fn forward_loss_masked(
        &mut self,
        input: &[u32],
        targets: &[u32],
        mask: Option<&[f32]>,
    ) -> Id {
        assert_eq!(input.len(), targets.len());
        assert!(!input.is_empty());
        if let Some(m) = mask {
            assert_eq!(
                m.len(),
                targets.len(),
                "forward_loss_masked: mask length mismatch"
            );
        }
        let cfg = self.cfg.clone();
        let t = input.len();
        let eps = cfg.rms_norm_eps as f32;
        let res = cfg.residual_scale;
        let pos: Vec<usize> = (0..t).collect();
        let emb = self.leaf("embed.weight");
        let loop_emb = self.leaf("loop_embed.weight");
        let final_norm = self.leaf("final_norm.weight");
        let tie = cfg.tie_embeddings;
        let head_leaf = if tie { 0 } else { self.leaf("head.weight") };

        let mut x = self.tape.embedding(emb, input);
        let mut total: Option<Id> = None;

        for b in 0..cfg.unique_blocks {
            let p = format!("blocks.{b}");
            let attn_norm = self.leaf(&format!("{p}.attn_norm.weight"));
            let wq = self.leaf(&format!("{p}.wq.weight"));
            let wk = self.leaf(&format!("{p}.wk.weight"));
            let wv = self.leaf(&format!("{p}.wv.weight"));
            let wo = self.leaf(&format!("{p}.wo.weight"));
            let ffn_norm = self.leaf(&format!("{p}.ffn_norm.weight"));
            let router = self.leaf(&format!("{p}.router.weight"));
            let shared: Vec<(Id, Id, Id)> = (0..cfg.shared_experts)
                .map(|s| {
                    let q = format!("{p}.shared.{s}");
                    (
                        self.leaf(&format!("{q}.gate.weight")),
                        self.leaf(&format!("{q}.up.weight")),
                        self.leaf(&format!("{q}.down.weight")),
                    )
                })
                .collect();
            let routed: Vec<(Id, Id, Id)> = (0..cfg.routed_experts)
                .map(|e| {
                    let q = format!("{p}.experts.{e}");
                    (
                        self.leaf(&format!("{q}.gate.weight")),
                        self.leaf(&format!("{q}.up.weight")),
                        self.leaf(&format!("{q}.down.weight")),
                    )
                })
                .collect();

            for l in 0..cfg.loops {
                x = self.tape.row_broadcast_add(x, loop_emb, l);
                let h = self.tape.rmsnorm(x, attn_norm, eps);
                let q = self.tape.matmul(h, wq);
                let k = self.tape.matmul(h, wk);
                let v = self.tape.matmul(h, wv);
                let q = self
                    .tape
                    .rope(q, pos.clone(), cfg.n_q_heads, cfg.head_dim, cfg.rope_theta);
                let k =
                    self.tape
                        .rope(k, pos.clone(), cfg.n_kv_heads, cfg.head_dim, cfg.rope_theta);
                let attn =
                    self.tape
                        .attention(q, k, v, cfg.n_q_heads, cfg.n_kv_heads, cfg.head_dim);
                let proj = self.tape.matmul(attn, wo);
                let proj = self.tape.scale(proj, res);
                x = self.tape.add(x, proj);

                let h2 = self.tape.rmsnorm(x, ffn_norm, eps);
                let (moe_out, rloss) = self.tape.moe(
                    h2,
                    router,
                    shared.clone(),
                    routed.clone(),
                    cfg.top_k,
                    cfg.aux_load_balance,
                    cfg.router_z_loss,
                );
                let moe_out = self.tape.scale(moe_out, res);
                x = self.tape.add(x, moe_out);
                total = Some(match total {
                    None => rloss,
                    Some(t0) => self.tape.add(t0, rloss),
                });

                if b == cfg.unique_blocks - 1 {
                    let is_final_loop = l == cfg.loops - 1;
                    if cfg.deep_supervision || is_final_loop {
                        let hf = self.tape.rmsnorm(x, final_norm, eps);
                        let logits = if tie {
                            self.tape.matmul_t(hf, emb)
                        } else {
                            self.tape.matmul(hf, head_leaf)
                        };
                        let ce = self.tape.cross_entropy_masked(logits, targets, mask);
                        let ce_weight = if cfg.deep_supervision {
                            1.0 / cfg.loops as f32
                        } else {
                            1.0
                        };
                        let ce = self.tape.scale(ce, ce_weight);
                        total = Some(match total {
                            None => ce,
                            Some(t0) => self.tape.add(t0, ce),
                        });
                    }
                }
            }
        }
        total.expect("model has at least one block")
    }

    pub fn params(&self) -> Vec<Vec<f32>> {
        self.leaf_ids
            .iter()
            .map(|&id| self.tape.data(id).to_vec())
            .collect()
    }

    pub fn grads(&self) -> Vec<Vec<f32>> {
        self.leaf_ids
            .iter()
            .map(|&id| self.tape.grad(id).to_vec())
            .collect()
    }
}
