//! Buffer-based training graph + trainer for the looped MoE model.
//!
//! The math is identical to the CPU tape graph (`autograd.rs` / `graph.rs`):
//! weight-shared unique blocks looped `loops` times, loop-index embeddings,
//! shared + top-k routed SwiGLU experts, per-loop load-balance + router z-loss,
//! deep-supervision cross-entropy on the last unique block.
//!
//! The graph is generic over [`TrainBackend`], so the exact same code drives
//! the CUDA backend (`GpuBackend`) and the host reference (`CpuBackend`, used
//! in unit tests for parity against `TrainGraph`).
//!
//! Gradient checkpointing: with `checkpoint = true` only the input of every
//! `(block, loop)` segment is kept; the segment forward is recomputed during
//! backward and its caches are dropped right after use.

use std::collections::HashMap;

use zero_core::ModelConfig;
use zero_model::Weights;

use crate::backend::{BResult, TrainBackend};
use crate::graph::{flatten_weights, weights_from_flat};
use crate::optim::AdamWConfig;
use crate::trainer::StepStats;

// ---------------------------------------------------------------------------
// Parameter layout
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct ParamInfo {
    pub name: String,
    pub rows: usize,
    pub cols: usize,
}

/// Deterministic parameter order, matching `flatten_weights`.
#[derive(Debug, Clone)]
pub struct ParamLayout {
    pub params: Vec<ParamInfo>,
    index: HashMap<String, usize>,
}

impl ParamLayout {
    pub fn for_config(cfg: &ModelConfig) -> Self {
        let d = cfg.d_model;
        let q_dim = cfg.n_q_heads * cfg.head_dim;
        let kv_dim = cfg.n_kv_heads * cfg.head_dim;
        let ff = cfg.expert_dim;
        let vocab = cfg.vocab_size as usize;
        let mut params = Vec::new();
        let mut push = |name: String, rows: usize, cols: usize| {
            params.push(ParamInfo { name, rows, cols });
        };
        push("embed.weight".into(), vocab, d);
        push("loop_embed.weight".into(), cfg.loops, d);
        push("final_norm.weight".into(), 1, d);
        if !cfg.tie_embeddings {
            push("head.weight".into(), d, vocab);
        }
        for u in 0..cfg.unique_blocks {
            let p = format!("blocks.{u}");
            push(format!("{p}.attn_norm.weight"), 1, d);
            push(format!("{p}.wq.weight"), d, q_dim);
            push(format!("{p}.wk.weight"), d, kv_dim);
            push(format!("{p}.wv.weight"), d, kv_dim);
            push(format!("{p}.wo.weight"), q_dim, d);
            push(format!("{p}.ffn_norm.weight"), 1, d);
            push(format!("{p}.router.weight"), d, cfg.routed_experts);
            for s in 0..cfg.shared_experts {
                let q = format!("{p}.shared.{s}");
                push(format!("{q}.gate.weight"), d, ff);
                push(format!("{q}.up.weight"), d, ff);
                push(format!("{q}.down.weight"), ff, d);
            }
            for e in 0..cfg.routed_experts {
                let q = format!("{p}.experts.{e}");
                push(format!("{q}.gate.weight"), d, ff);
                push(format!("{q}.up.weight"), d, ff);
                push(format!("{q}.down.weight"), ff, d);
            }
        }
        let mut index = HashMap::with_capacity(params.len());
        for (i, p) in params.iter().enumerate() {
            index.insert(p.name.clone(), i);
        }
        ParamLayout { params, index }
    }

    pub fn index(&self, name: &str) -> usize {
        *self
            .index
            .get(name)
            .unwrap_or_else(|| panic!("unknown param '{name}'"))
    }

    pub fn len(&self) -> usize {
        self.params.len()
    }

    pub fn is_empty(&self) -> bool {
        self.params.is_empty()
    }

    pub fn numel(&self) -> usize {
        self.params.iter().map(|p| p.rows * p.cols).sum()
    }
}

struct BlockIdx {
    attn_norm: usize,
    wq: usize,
    wk: usize,
    wv: usize,
    wo: usize,
    ffn_norm: usize,
    router: usize,
    shared: Vec<(usize, usize, usize)>,
    routed: Vec<(usize, usize, usize)>,
}

// ---------------------------------------------------------------------------
// Host-side MoE routing (identical math to autograd.rs)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct Routing {
    /// Softmax over all experts `[t, e]`.
    pub probs: Vec<f32>,
    /// Log-sum-exp of all expert logits per token `[t]`.
    pub lse: Vec<f32>,
    /// Number of routed assignments per expert `[e]`.
    pub counts: Vec<f32>,
    /// Per token: `(expert, softmax weight over selected experts)`.
    pub selected: Vec<Vec<(usize, f32)>>,
    /// `alpha_lb * load_balance + alpha_z * z_loss`.
    pub loss: f32,
}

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

fn route_logits(
    logits: &[f32],
    r: usize,
    n_exp: usize,
    top_k: usize,
    alpha_lb: f32,
    alpha_z: f32,
) -> Routing {
    let mut probs = vec![0.0f32; r * n_exp];
    let mut counts = vec![0.0f32; n_exp];
    let mut selected = Vec::with_capacity(r);
    let mut lse = vec![0.0f32; r];
    for t in 0..r {
        let row = &logits[t * n_exp..(t + 1) * n_exp];
        probs[t * n_exp..(t + 1) * n_exp].copy_from_slice(row);
        zero_cpu::softmax(&mut probs[t * n_exp..(t + 1) * n_exp]);
        let max_all = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let sum_all: f32 = row.iter().map(|x| (x - max_all).exp()).sum();
        lse[t] = max_all + sum_all.ln();

        let sel = top_k_indices(row, top_k);
        let mut sel_logits: Vec<f32> = sel.iter().map(|&e| row[e]).collect();
        zero_cpu::softmax(&mut sel_logits);
        let mut list = Vec::with_capacity(sel.len());
        for (j, &e) in sel.iter().enumerate() {
            counts[e] += 1.0;
            list.push((e, sel_logits[j]));
        }
        selected.push(list);
    }

    let t_f = r as f32;
    let denom = t_f * top_k as f32;
    let mut lb = 0.0f32;
    for e in 0..n_exp {
        let f_e = counts[e] / denom;
        let p_e: f32 = (0..r).map(|t| probs[t * n_exp + e]).sum::<f32>() / t_f;
        lb += f_e * p_e;
    }
    lb *= n_exp as f32;
    let z: f32 = lse.iter().map(|v| v * v).sum::<f32>() / t_f;
    let loss = alpha_lb * lb + alpha_z * z;
    Routing {
        probs,
        lse,
        counts,
        selected,
        loss,
    }
}

/// Add the router auxiliary-loss gradient (`load-balance + z-loss`) to
/// `dlogits [t, e]`, scaled by `gs` (the upstream gradient of the router loss).
#[allow(clippy::too_many_arguments)]
fn add_router_loss_dlogits(
    routing: &Routing,
    t: usize,
    e: usize,
    top_k: usize,
    alpha_lb: f32,
    alpha_z: f32,
    gs: f32,
    dlogits: &mut [f32],
) {
    let t_f = t as f32;
    let denom = t_f * top_k as f32;
    for tok in 0..t {
        let mut dp = vec![0.0f32; e];
        for j in 0..e {
            let f_j = routing.counts[j] / denom;
            dp[j] = alpha_lb * e as f32 * f_j / t_f;
        }
        let p_row = &routing.probs[tok * e..(tok + 1) * e];
        let sum_p_dp: f32 = (0..e).map(|j| p_row[j] * dp[j]).sum();
        for j in 0..e {
            let mut dl = p_row[j] * (dp[j] - sum_p_dp);
            dl += alpha_z * (2.0 / t_f) * routing.lse[tok] * p_row[j];
            dlogits[tok * e + j] += gs * dl;
        }
    }
}

// ---------------------------------------------------------------------------
// Segment caches
// ---------------------------------------------------------------------------

struct HeadCache<B: TrainBackend> {
    hf: B::Buf,
    logits: B::Buf,
    loss: f32,
}

struct SharedCache<B: TrainBackend> {
    gate: B::Buf,
    up: B::Buf,
    h: B::Buf,
}

struct ExpertCache<B: TrainBackend> {
    tokens: Vec<usize>,
    slots: Vec<usize>,
    weights: Vec<f32>,
    xe: B::Buf,
    gate: B::Buf,
    up: B::Buf,
    h: B::Buf,
}

struct MoeCache<B: TrainBackend> {
    h2: B::Buf,
    routing: Routing,
    shared: Vec<SharedCache<B>>,
    routed: Vec<Option<ExpertCache<B>>>,
}

struct SegmentCache<B: TrainBackend> {
    x1: B::Buf,
    x2: B::Buf,
    h: B::Buf,
    q_rot: B::Buf,
    k_rot: B::Buf,
    v: B::Buf,
    attn: B::Buf,
    moe: MoeCache<B>,
    x_out: B::Buf,
    head: Option<HeadCache<B>>,
    ce_weight: f32,
}

// ---------------------------------------------------------------------------
// Graph runner
// ---------------------------------------------------------------------------

pub struct DeviceGraph<'a, B: TrainBackend> {
    pub be: &'a B,
    pub cfg: &'a ModelConfig,
    pub layout: &'a ParamLayout,
    pub params: &'a [B::Buf],
}

impl<'a, B: TrainBackend> DeviceGraph<'a, B> {
    fn p(&self, idx: usize) -> &B::Buf {
        &self.params[idx]
    }

    fn block_idx(&self, b: usize) -> BlockIdx {
        let prefix = format!("blocks.{b}");
        let g = |suffix: &str| self.layout.index(&format!("{prefix}.{suffix}"));
        let shared = (0..self.cfg.shared_experts)
            .map(|s| {
                let q = format!("{prefix}.shared.{s}");
                (
                    self.layout.index(&format!("{q}.gate.weight")),
                    self.layout.index(&format!("{q}.up.weight")),
                    self.layout.index(&format!("{q}.down.weight")),
                )
            })
            .collect();
        let routed = (0..self.cfg.routed_experts)
            .map(|e| {
                let q = format!("{prefix}.experts.{e}");
                (
                    self.layout.index(&format!("{q}.gate.weight")),
                    self.layout.index(&format!("{q}.up.weight")),
                    self.layout.index(&format!("{q}.down.weight")),
                )
            })
            .collect();
        BlockIdx {
            attn_norm: g("attn_norm.weight"),
            wq: g("wq.weight"),
            wk: g("wk.weight"),
            wv: g("wv.weight"),
            wo: g("wo.weight"),
            ffn_norm: g("ffn_norm.weight"),
            router: g("router.weight"),
            shared,
            routed,
        }
    }

    fn moe_forward(&self, x: B::Buf, bp: &BlockIdx, t: usize) -> BResult<(B::Buf, MoeCache<B>)> {
        let cfg = self.cfg;
        let be = self.be;
        let d = cfg.d_model;
        let ff = cfg.expert_dim;
        let e = cfg.routed_experts;

        let mut router_logits = be.alloc_zeros(t * e)?;
        be.gemm(
            &x,
            self.p(bp.router),
            &mut router_logits,
            t,
            d,
            e,
            false,
            false,
            false,
        )?;
        let logits_host = be.download(&router_logits)?;
        let routing = route_logits(
            &logits_host,
            t,
            e,
            cfg.top_k,
            cfg.aux_load_balance,
            cfg.router_z_loss,
        );

        let mut out = be.alloc_zeros(t * d)?;

        // Shared experts.
        let mut shared_cache = Vec::with_capacity(bp.shared.len());
        for &(wg, wu, wd) in &bp.shared {
            let mut gate = be.alloc_zeros(t * ff)?;
            let mut up = be.alloc_zeros(t * ff)?;
            be.gemm(&x, self.p(wg), &mut gate, t, d, ff, false, false, false)?;
            be.gemm(&x, self.p(wu), &mut up, t, d, ff, false, false, false)?;
            let mut h = be.alloc_zeros(t * ff)?;
            be.swiglu_fwd(&gate, &up, &mut h, t * ff)?;
            be.gemm(&h, self.p(wd), &mut out, t, ff, d, false, false, true)?;
            shared_cache.push(SharedCache { gate, up, h });
        }

        // Routed experts: gather each expert's tokens and run stacked GEMMs.
        let mut tokens_by_e: Vec<Vec<usize>> = vec![Vec::new(); e];
        let mut slots_by_e: Vec<Vec<usize>> = vec![Vec::new(); e];
        let mut weights_by_e: Vec<Vec<f32>> = vec![Vec::new(); e];
        for (tok, choices) in routing.selected.iter().enumerate() {
            for (slot, &(exp, w)) in choices.iter().enumerate() {
                tokens_by_e[exp].push(tok);
                slots_by_e[exp].push(slot);
                weights_by_e[exp].push(w);
            }
        }

        let mut routed_cache: Vec<Option<ExpertCache<B>>> = Vec::with_capacity(e);
        for exp in 0..e {
            let tokens = std::mem::take(&mut tokens_by_e[exp]);
            if tokens.is_empty() {
                routed_cache.push(None);
                continue;
            }
            let slots = std::mem::take(&mut slots_by_e[exp]);
            let weights = std::mem::take(&mut weights_by_e[exp]);
            let n = tokens.len();
            let ids: Vec<u32> = tokens.iter().map(|&v| v as u32).collect();
            let (wg, wu, wd) = bp.routed[exp];

            let mut xe = be.alloc_zeros(n * d)?;
            be.gather_rows(&x, &ids, &mut xe, d)?;
            let mut gate = be.alloc_zeros(n * ff)?;
            let mut up = be.alloc_zeros(n * ff)?;
            be.gemm(&xe, self.p(wg), &mut gate, n, d, ff, false, false, false)?;
            be.gemm(&xe, self.p(wu), &mut up, n, d, ff, false, false, false)?;
            let mut h = be.alloc_zeros(n * ff)?;
            be.swiglu_fwd(&gate, &up, &mut h, n * ff)?;
            let mut o = be.alloc_zeros(n * d)?;
            be.gemm(&h, self.p(wd), &mut o, n, ff, d, false, false, false)?;
            be.scatter_add_weighted_rows(&mut out, &ids, &weights, &o, n, d)?;

            routed_cache.push(Some(ExpertCache {
                tokens,
                slots,
                weights,
                xe,
                gate,
                up,
                h,
            }));
        }

        let cache = MoeCache {
            h2: x,
            routing,
            shared: shared_cache,
            routed: routed_cache,
        };
        Ok((out, cache))
    }

    fn moe_backward(
        &self,
        cache: &MoeCache<B>,
        dy: &B::Buf,
        grads: &mut [B::Buf],
        bp: &BlockIdx,
        t: usize,
        loss_scale: f32,
    ) -> BResult<B::Buf> {
        let cfg = self.cfg;
        let be = self.be;
        let d = cfg.d_model;
        let ff = cfg.expert_dim;
        let e = cfg.routed_experts;
        let mut dx = be.alloc_zeros(t * d)?;

        // Shared experts: out += h @ Wd.
        for (s_idx, sc) in cache.shared.iter().enumerate() {
            let (wg, wu, wd) = bp.shared[s_idx];
            // dWd += h^T @ dy  ([ff,t] @ [t,d] -> [ff,d])
            be.gemm(&sc.h, dy, &mut grads[wd], ff, t, d, true, false, true)?;
            // dh = dy @ Wd^T  ([t,d] @ [d,ff] -> [t,ff], Wd stored [ff,d])
            let mut dh = be.alloc_zeros(t * ff)?;
            be.gemm(dy, self.p(wd), &mut dh, t, d, ff, false, true, false)?;
            let mut dgate = be.alloc_zeros(t * ff)?;
            let mut dup = be.alloc_zeros(t * ff)?;
            be.swiglu_bwd(&sc.gate, &sc.up, &dh, &mut dgate, &mut dup, t * ff)?;
            // dWg += x^T @ dgate  ([d,t] @ [t,ff] -> [d,ff])
            be.gemm(
                &cache.h2,
                &dgate,
                &mut grads[wg],
                d,
                t,
                ff,
                true,
                false,
                true,
            )?;
            be.gemm(&cache.h2, &dup, &mut grads[wu], d, t, ff, true, false, true)?;
            // dx += dgate @ Wg^T + dup @ Wu^T
            be.gemm(&dgate, self.p(wg), &mut dx, t, ff, d, false, true, true)?;
            be.gemm(&dup, self.p(wu), &mut dx, t, ff, d, false, true, true)?;
        }

        // Routed experts.
        let mut dweights: Vec<Vec<f32>> = cache
            .routing
            .selected
            .iter()
            .map(|s| vec![0.0f32; s.len()])
            .collect();

        for exp in 0..e {
            let Some(ec) = &cache.routed[exp] else {
                continue;
            };
            let (wg, wu, wd) = bp.routed[exp];
            let n = ec.tokens.len();
            let ids: Vec<u32> = ec.tokens.iter().map(|&v| v as u32).collect();

            // dy_e = gather(dy, tokens)
            let mut dy_e = be.alloc_zeros(n * d)?;
            be.gather_rows(dy, &ids, &mut dy_e, d)?;
            // dh = dy_e @ Wd^T  ([n,d] @ [d,ff] -> [n,ff])
            let mut dh = be.alloc_zeros(n * ff)?;
            be.gemm(&dy_e, self.p(wd), &mut dh, n, d, ff, false, true, false)?;
            // dweight_j = dot(dy_e[j], o_e[j]) = dot(dh[j], h[j])
            let mut dots = be.alloc_zeros(n)?;
            be.row_dot(&dh, &ec.h, &mut dots, n, ff)?;
            let dots_host = be.download(&dots)?;
            for j in 0..n {
                dweights[ec.tokens[j]][ec.slots[j]] = dots_host[j];
            }

            // dy_e_weighted = w_j * dy_e[j]
            be.scale_rows(&mut dy_e, &ec.weights, n, d)?;
            // dWd += h^T @ dy_e_weighted  ([ff,n] @ [n,d] -> [ff,d])
            be.gemm(&ec.h, &dy_e, &mut grads[wd], ff, n, d, true, false, true)?;
            // dh_w = dy_e_weighted @ Wd^T
            let mut dh_w = be.alloc_zeros(n * ff)?;
            be.gemm(&dy_e, self.p(wd), &mut dh_w, n, d, ff, false, true, false)?;
            let mut dgate = be.alloc_zeros(n * ff)?;
            let mut dup = be.alloc_zeros(n * ff)?;
            be.swiglu_bwd(&ec.gate, &ec.up, &dh_w, &mut dgate, &mut dup, n * ff)?;
            // dWg += xe^T @ dgate  ([d,n] @ [n,ff] -> [d,ff])
            be.gemm(&ec.xe, &dgate, &mut grads[wg], d, n, ff, true, false, true)?;
            be.gemm(&ec.xe, &dup, &mut grads[wu], d, n, ff, true, false, true)?;
            // dx_e = dgate @ Wg^T + dup @ Wu^T
            let mut dx_e = be.alloc_zeros(n * d)?;
            be.gemm(&dgate, self.p(wg), &mut dx_e, n, ff, d, false, true, true)?;
            be.gemm(&dup, self.p(wu), &mut dx_e, n, ff, d, false, true, true)?;
            be.scatter_add_rows(&mut dx, &ids, &dx_e, n, d)?;
        }

        // Routing-weight path: softmax over the selected top-k logits.
        let mut dlogits = vec![0.0f32; t * e];
        for tok in 0..t {
            let sel = &cache.routing.selected[tok];
            let dws = &dweights[tok];
            let sum_w_dw: f32 = sel.iter().enumerate().map(|(j, &(_, w))| w * dws[j]).sum();
            for (j, &(exp, w)) in sel.iter().enumerate() {
                let dl = w * (dws[j] - sum_w_dw);
                dlogits[tok * e + exp] += dl;
            }
        }
        // Router auxiliary-loss path (load-balance + z-loss).
        add_router_loss_dlogits(
            &cache.routing,
            t,
            e,
            cfg.top_k,
            cfg.aux_load_balance,
            cfg.router_z_loss,
            loss_scale,
            &mut dlogits,
        );
        let dlogits_buf = be.upload(&dlogits)?;
        // dW_router += x^T @ dlogits  ([d,t] @ [t,e] -> [d,e])
        be.gemm(
            &cache.h2,
            &dlogits_buf,
            &mut grads[bp.router],
            d,
            t,
            e,
            true,
            false,
            true,
        )?;
        // dx += dlogits @ W_router^T  ([t,e] @ [e,d] -> [t,d], W stored [d,e])
        be.gemm(
            &dlogits_buf,
            self.p(bp.router),
            &mut dx,
            t,
            e,
            d,
            false,
            true,
            true,
        )?;

        Ok(dx)
    }

    fn segment_forward(
        &self,
        x_in: &B::Buf,
        targets: &[u32],
        mask: Option<&[f32]>,
        b: usize,
        l: usize,
        t: usize,
    ) -> BResult<SegmentCache<B>> {
        let cfg = self.cfg;
        let be = self.be;
        let d = cfg.d_model;
        let eps = cfg.rms_norm_eps as f32;
        let res = cfg.residual_scale;
        let q_dim = cfg.n_q_heads * cfg.head_dim;
        let kv_dim = cfg.n_kv_heads * cfg.head_dim;
        let head_dim = cfg.head_dim;
        let bp = self.block_idx(b);

        // x1 = x_in + loop_embed[l]
        let mut x1 = be.alloc_zeros(t * d)?;
        be.row_broadcast_add(
            x_in,
            self.p(self.layout.index("loop_embed.weight")),
            l,
            &mut x1,
            t,
            d,
        )?;

        // Attention block.
        let mut h = be.alloc_zeros(t * d)?;
        be.rmsnorm_fwd(&x1, self.p(bp.attn_norm), &mut h, t, d, eps)?;
        let mut q = be.alloc_zeros(t * q_dim)?;
        let mut k = be.alloc_zeros(t * kv_dim)?;
        let mut v = be.alloc_zeros(t * kv_dim)?;
        be.gemm(&h, self.p(bp.wq), &mut q, t, d, q_dim, false, false, false)?;
        be.gemm(&h, self.p(bp.wk), &mut k, t, d, kv_dim, false, false, false)?;
        be.gemm(&h, self.p(bp.wv), &mut v, t, d, kv_dim, false, false, false)?;
        let mut q_rot = be.alloc_zeros(t * q_dim)?;
        let mut k_rot = be.alloc_zeros(t * kv_dim)?;
        be.rope_fwd(
            &q,
            &mut q_rot,
            t,
            cfg.n_q_heads,
            head_dim,
            0,
            cfg.rope_theta,
        )?;
        be.rope_fwd(
            &k,
            &mut k_rot,
            t,
            cfg.n_kv_heads,
            head_dim,
            0,
            cfg.rope_theta,
        )?;
        let mut attn = be.alloc_zeros(t * q_dim)?;
        be.attention_fwd(
            &q_rot,
            &k_rot,
            &v,
            &mut attn,
            t,
            cfg.n_q_heads,
            cfg.n_kv_heads,
            head_dim,
        )?;
        let mut proj = be.alloc_zeros(t * d)?;
        be.gemm(
            &attn,
            self.p(bp.wo),
            &mut proj,
            t,
            q_dim,
            d,
            false,
            false,
            false,
        )?;

        // x2 = x1 + residual_scale * proj
        let mut x2 = be.alloc_zeros(t * d)?;
        be.copy(&mut x2, &x1)?;
        be.add_scaled(&mut x2, &proj, res)?;

        // MoE FFN block.
        let mut h2 = be.alloc_zeros(t * d)?;
        be.rmsnorm_fwd(&x2, self.p(bp.ffn_norm), &mut h2, t, d, eps)?;
        let (moe_out, moe_cache) = self.moe_forward(h2, &bp, t)?;
        let mut x_out = be.alloc_zeros(t * d)?;
        be.copy(&mut x_out, &x2)?;
        be.add_scaled(&mut x_out, &moe_out, res)?;

        // Deep-supervision cross-entropy head on the last unique block.
        let ce_weight = if b == cfg.unique_blocks - 1 {
            if cfg.deep_supervision {
                1.0 / cfg.loops as f32
            } else if l == cfg.loops - 1 {
                1.0
            } else {
                0.0
            }
        } else {
            0.0
        };
        let head = if ce_weight > 0.0 {
            let mut hf = be.alloc_zeros(t * d)?;
            be.rmsnorm_fwd(
                &x_out,
                self.p(self.layout.index("final_norm.weight")),
                &mut hf,
                t,
                d,
                eps,
            )?;
            let vocab = cfg.vocab_size as usize;
            let mut logits = be.alloc_zeros(t * vocab)?;
            if cfg.tie_embeddings {
                // logits = hf @ embed^T  (embed stored [vocab, d])
                be.gemm(
                    &hf,
                    self.p(self.layout.index("embed.weight")),
                    &mut logits,
                    t,
                    d,
                    vocab,
                    false,
                    true,
                    false,
                )?;
            } else {
                be.gemm(
                    &hf,
                    self.p(self.layout.index("head.weight")),
                    &mut logits,
                    t,
                    d,
                    vocab,
                    false,
                    false,
                    false,
                )?;
            }
            let loss = be.cross_entropy_fwd(&logits, targets, mask, t, vocab)?;
            Some(HeadCache { hf, logits, loss })
        } else {
            None
        };

        Ok(SegmentCache {
            x1,
            x2,
            h,
            q_rot,
            k_rot,
            v,
            attn,
            moe: moe_cache,
            x_out,
            head,
            ce_weight,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn segment_backward(
        &self,
        cache: &SegmentCache<B>,
        dx_out: &B::Buf,
        grads: &mut [B::Buf],
        bp: &BlockIdx,
        l: usize,
        t: usize,
        head_grad: Option<&B::Buf>,
        loss_scale: f32,
    ) -> BResult<B::Buf> {
        let cfg = self.cfg;
        let be = self.be;
        let d = cfg.d_model;
        let eps = cfg.rms_norm_eps as f32;
        let res = cfg.residual_scale;
        let q_dim = cfg.n_q_heads * cfg.head_dim;
        let kv_dim = cfg.n_kv_heads * cfg.head_dim;
        let head_dim = cfg.head_dim;

        // Incoming gradient wrt x_out, plus optional CE-head contribution.
        let mut dx3 = be.alloc_zeros(t * d)?;
        be.copy(&mut dx3, dx_out)?;
        if let Some(dx_ce) = head_grad {
            be.add(&mut dx3, dx_ce)?;
        }

        // x_out = x2 + res * moe_out
        let mut dmoe = be.alloc_zeros(t * d)?;
        be.copy(&mut dmoe, &dx3)?;
        be.scale(&mut dmoe, res)?;
        let dx_moe = self.moe_backward(&cache.moe, &dmoe, grads, bp, t, loss_scale)?;

        // h2 = rmsnorm(x2, ffn_norm): its output gradient is `dx_moe` only
        // (the residual gradient `dx3` bypasses the norm).
        let mut dx2_norm = be.alloc_zeros(t * d)?;
        be.rmsnorm_bwd(
            &cache.x2,
            self.p(bp.ffn_norm),
            &dx_moe,
            &mut dx2_norm,
            &mut grads[bp.ffn_norm],
            t,
            d,
            eps,
        )?;
        let mut dx2 = be.alloc_zeros(t * d)?;
        be.copy(&mut dx2, &dx3)?;
        be.add(&mut dx2, &dx2_norm)?;

        // x2 = x1 + res * proj
        let mut dproj = be.alloc_zeros(t * d)?;
        be.copy(&mut dproj, &dx2)?;
        be.scale(&mut dproj, res)?;
        // dattn = dproj @ wo^T  ([t,d] @ [d,q_dim] -> [t,q_dim], wo [q_dim,d])
        let mut dattn = be.alloc_zeros(t * q_dim)?;
        be.gemm(
            &dproj,
            self.p(bp.wo),
            &mut dattn,
            t,
            d,
            q_dim,
            false,
            true,
            false,
        )?;
        // dwo += attn^T @ dproj  ([q_dim,t] @ [t,d] -> [q_dim,d])
        be.gemm(
            &cache.attn,
            &dproj,
            &mut grads[bp.wo],
            q_dim,
            t,
            d,
            true,
            false,
            true,
        )?;

        // Attention backward.
        let mut dq_rot = be.alloc_zeros(t * q_dim)?;
        let mut dk_rot = be.alloc_zeros(t * kv_dim)?;
        let mut dv = be.alloc_zeros(t * kv_dim)?;
        be.attention_bwd(
            &cache.q_rot,
            &cache.k_rot,
            &cache.v,
            &cache.attn,
            &dattn,
            &mut dq_rot,
            &mut dk_rot,
            &mut dv,
            t,
            cfg.n_q_heads,
            cfg.n_kv_heads,
            head_dim,
        )?;
        let mut dq = be.alloc_zeros(t * q_dim)?;
        let mut dk = be.alloc_zeros(t * kv_dim)?;
        be.rope_bwd(
            &dq_rot,
            &mut dq,
            t,
            cfg.n_q_heads,
            head_dim,
            0,
            cfg.rope_theta,
        )?;
        be.rope_bwd(
            &dk_rot,
            &mut dk,
            t,
            cfg.n_kv_heads,
            head_dim,
            0,
            cfg.rope_theta,
        )?;

        // dWq/dWk/dWv += h^T @ d{q,k,v}  ([d,t] @ [t,out] -> [d,out])
        be.gemm(
            &cache.h,
            &dq,
            &mut grads[bp.wq],
            d,
            t,
            q_dim,
            true,
            false,
            true,
        )?;
        be.gemm(
            &cache.h,
            &dk,
            &mut grads[bp.wk],
            d,
            t,
            kv_dim,
            true,
            false,
            true,
        )?;
        be.gemm(
            &cache.h,
            &dv,
            &mut grads[bp.wv],
            d,
            t,
            kv_dim,
            true,
            false,
            true,
        )?;

        // dh = dq @ wq^T + dk @ wk^T + dv @ wv^T
        let mut dh = be.alloc_zeros(t * d)?;
        be.gemm(&dq, self.p(bp.wq), &mut dh, t, q_dim, d, false, true, true)?;
        be.gemm(&dk, self.p(bp.wk), &mut dh, t, kv_dim, d, false, true, true)?;
        be.gemm(&dv, self.p(bp.wv), &mut dh, t, kv_dim, d, false, true, true)?;

        // h = rmsnorm(x1, attn_norm)
        let mut dx1_norm = be.alloc_zeros(t * d)?;
        be.rmsnorm_bwd(
            &cache.x1,
            self.p(bp.attn_norm),
            &dh,
            &mut dx1_norm,
            &mut grads[bp.attn_norm],
            t,
            d,
            eps,
        )?;
        let mut dx1 = be.alloc_zeros(t * d)?;
        be.copy(&mut dx1, &dx2)?;
        be.add(&mut dx1, &dx1_norm)?;

        // d(loop_embed[l]) += sum over tokens of dx1
        be.row_sum_add(
            &dx1,
            &mut grads[self.layout.index("loop_embed.weight")],
            l,
            t,
            d,
        )?;
        Ok(dx1)
    }

    /// Forward + backward for one batch, accumulating parameter gradients into
    /// `grads` (grads are expected to be zeroed by the caller).
    pub fn forward_backward(
        &self,
        input: &[u32],
        targets: &[u32],
        grads: &mut [B::Buf],
        checkpoint: bool,
    ) -> BResult<StepStats> {
        self.forward_backward_masked(input, targets, None, 1.0, grads, checkpoint)
    }

    /// Masked forward + backward. `mask` weights the cross-entropy targets
    /// (0 = prompt/context tokens) and `loss_scale` scales the whole sample
    /// loss/gradient (used for token-weighted batch accumulation).
    pub fn forward_backward_masked(
        &self,
        input: &[u32],
        targets: &[u32],
        mask: Option<&[f32]>,
        loss_scale: f32,
        grads: &mut [B::Buf],
        checkpoint: bool,
    ) -> BResult<StepStats> {
        let cfg = self.cfg;
        let be = self.be;
        if input.is_empty() || input.len() != targets.len() {
            return Err(
                "forward_backward: input/targets must be non-empty and equal length".into(),
            );
        }
        if let Some(m) = mask {
            if m.len() != targets.len() {
                return Err("forward_backward: mask length mismatch".into());
            }
        }
        if grads.len() != self.params.len() {
            return Err("forward_backward: grads/params length mismatch".into());
        }
        let t = input.len();
        let d = cfg.d_model;
        let vocab = cfg.vocab_size as usize;
        let loops = cfg.loops;
        let n_segments = cfg.unique_blocks * loops;
        let embed_idx = self.layout.index("embed.weight");
        let final_norm_idx = self.layout.index("final_norm.weight");
        let head_idx = if cfg.tie_embeddings {
            None
        } else {
            Some(self.layout.index("head.weight"))
        };

        // Embedding lookup.
        let mut x = be.alloc_zeros(t * d)?;
        be.gather_rows(self.p(embed_idx), input, &mut x, d)?;

        // Forward pass (collect loss; keep caches or just inputs for checkpoint).
        let mut total_loss = 0.0f32;
        let mut saved_inputs: Vec<B::Buf> = Vec::new();
        let mut saved_caches: Vec<Option<SegmentCache<B>>> = Vec::new();
        for seg in 0..n_segments {
            let b = seg / loops;
            let l = seg % loops;
            let cache = self.segment_forward(&x, targets, mask, b, l, t)?;
            total_loss += cache.moe.routing.loss * loss_scale;
            if let Some(h) = &cache.head {
                total_loss += h.loss * cache.ce_weight * loss_scale;
            }
            let next_x = cache.x_out.clone();
            if checkpoint {
                saved_inputs.push(x);
                drop(cache);
            } else {
                saved_caches.push(Some(cache));
            }
            x = next_x;
        }

        // Backward pass in reverse segment order.
        let mut dx_out = be.alloc_zeros(t * d)?;
        for seg in (0..n_segments).rev() {
            let b = seg / loops;
            let l = seg % loops;
            let bp = self.block_idx(b);
            let cache = if checkpoint {
                self.segment_forward(&saved_inputs[seg], targets, mask, b, l, t)?
            } else {
                saved_caches[seg].take().expect("segment cache must exist")
            };

            // Cross-entropy head backward: gives d_x_out from the deep
            // supervision term plus final_norm / head / embed gradients.
            let mut head_grad: Option<B::Buf> = None;
            if let Some(head) = &cache.head {
                let mut dlogits = be.alloc_zeros(t * vocab)?;
                be.cross_entropy_bwd(
                    &head.logits,
                    targets,
                    mask,
                    &mut dlogits,
                    t,
                    vocab,
                    cache.ce_weight * loss_scale,
                )?;
                let mut dhf = be.alloc_zeros(t * d)?;
                if cfg.tie_embeddings {
                    // dhf = dlogits @ embed  ([t,vocab] @ [vocab,d] -> [t,d])
                    be.gemm(
                        &dlogits,
                        self.p(embed_idx),
                        &mut dhf,
                        t,
                        vocab,
                        d,
                        false,
                        false,
                        false,
                    )?;
                    // dembed += dlogits^T @ hf  ([vocab,t] @ [t,d] -> [vocab,d])
                    be.gemm(
                        &dlogits,
                        &head.hf,
                        &mut grads[embed_idx],
                        vocab,
                        t,
                        d,
                        true,
                        false,
                        true,
                    )?;
                } else {
                    let hidx = head_idx.expect("untied head index");
                    // dhf = dlogits @ head^T  (head stored [d,vocab])
                    be.gemm(
                        &dlogits,
                        self.p(hidx),
                        &mut dhf,
                        t,
                        vocab,
                        d,
                        false,
                        true,
                        false,
                    )?;
                    // dhead += hf^T @ dlogits  ([d,t] @ [t,vocab] -> [d,vocab])
                    be.gemm(
                        &head.hf,
                        &dlogits,
                        &mut grads[hidx],
                        d,
                        t,
                        vocab,
                        true,
                        false,
                        true,
                    )?;
                }
                let mut dx_ce = be.alloc_zeros(t * d)?;
                be.rmsnorm_bwd(
                    &cache.x_out,
                    self.p(final_norm_idx),
                    &dhf,
                    &mut dx_ce,
                    &mut grads[final_norm_idx],
                    t,
                    d,
                    cfg.rms_norm_eps as f32,
                )?;
                head_grad = Some(dx_ce);
            }

            dx_out = self.segment_backward(
                &cache,
                &dx_out,
                grads,
                &bp,
                l,
                t,
                head_grad.as_ref(),
                loss_scale,
            )?;
        }

        // Embedding lookup backward: scatter-add into embed gradient.
        be.scatter_add_rows(&mut grads[embed_idx], input, &dx_out, t, d)?;

        Ok(StepStats {
            loss: total_loss,
            grad_norm: 0.0,
            tokens: t,
        })
    }

    /// Forward-only loss (router aux losses + deep-supervision CE).
    pub fn eval_loss(&self, input: &[u32], targets: &[u32]) -> BResult<f32> {
        self.eval_loss_masked(input, targets, None)
    }

    /// Masked forward-only loss (validation SFT loss).
    pub fn eval_loss_masked(
        &self,
        input: &[u32],
        targets: &[u32],
        mask: Option<&[f32]>,
    ) -> BResult<f32> {
        let cfg = self.cfg;
        let be = self.be;
        if input.is_empty() || input.len() != targets.len() {
            return Err("eval_loss: input/targets must be non-empty and equal length".into());
        }
        if let Some(m) = mask {
            if m.len() != targets.len() {
                return Err("eval_loss: mask length mismatch".into());
            }
        }
        let t = input.len();
        let d = cfg.d_model;
        let loops = cfg.loops;
        let n_segments = cfg.unique_blocks * loops;
        let mut x = be.alloc_zeros(t * d)?;
        be.gather_rows(self.p(self.layout.index("embed.weight")), input, &mut x, d)?;
        let mut total_loss = 0.0f32;
        for seg in 0..n_segments {
            let b = seg / loops;
            let l = seg % loops;
            let cache = self.segment_forward(&x, targets, mask, b, l, t)?;
            total_loss += cache.moe.routing.loss;
            if let Some(h) = &cache.head {
                total_loss += h.loss * cache.ce_weight;
            }
            let next_x = cache.x_out.clone();
            drop(cache);
            x = next_x;
        }
        Ok(total_loss)
    }
}

// ---------------------------------------------------------------------------
// DeviceTrainer
// ---------------------------------------------------------------------------

/// Trainer that keeps parameters, optimizer moments and gradients in backend
/// buffers. For `GpuBackend` this runs entirely on the GPU (fp32 master
/// weights + AdamW; bf16 GEMM kernels exist for a later mixed-precision pass).
pub struct DeviceTrainer<B: TrainBackend> {
    pub cfg: ModelConfig,
    pub layout: ParamLayout,
    pub be: B,
    pub params: Vec<B::Buf>,
    pub m: Vec<B::Buf>,
    pub v: Vec<B::Buf>,
    pub opt_cfg: AdamWConfig,
    pub steps: u64,
    pub checkpoint: bool,
}

impl<B: TrainBackend> DeviceTrainer<B> {
    pub fn new(
        be: B,
        cfg: ModelConfig,
        weights: &Weights,
        opt_cfg: AdamWConfig,
        checkpoint: bool,
    ) -> BResult<Self> {
        let layout = ParamLayout::for_config(&cfg);
        let flat = flatten_weights(weights, &cfg);
        if flat.len() != layout.params.len() {
            return Err(format!(
                "weights have {} tensors, layout expects {}",
                flat.len(),
                layout.params.len()
            ));
        }
        let mut params = Vec::with_capacity(flat.len());
        for (p, info) in flat.iter().zip(&layout.params) {
            if p.name != info.name || p.rows != info.rows || p.cols != info.cols {
                return Err(format!(
                    "param mismatch: weights has {} {}x{}, layout expects {} {}x{}",
                    p.name, p.rows, p.cols, info.name, info.rows, info.cols
                ));
            }
            params.push(be.upload(&p.data)?);
        }
        Ok(DeviceTrainer {
            cfg,
            layout,
            be,
            params,
            m: Vec::new(),
            v: Vec::new(),
            opt_cfg,
            steps: 0,
            checkpoint,
        })
    }

    pub fn eval_loss(&self, input: &[u32], targets: &[u32]) -> BResult<f32> {
        self.eval_loss_masked(input, targets, None)
    }

    pub fn eval_loss_masked(
        &self,
        input: &[u32],
        targets: &[u32],
        mask: Option<&[f32]>,
    ) -> BResult<f32> {
        let graph = DeviceGraph {
            be: &self.be,
            cfg: &self.cfg,
            layout: &self.layout,
            params: &self.params,
        };
        graph.eval_loss_masked(input, targets, mask)
    }

    fn apply_optimizer_step(&mut self, grads: &[B::Buf]) -> BResult<f32> {
        let mut sum_sq = 0.0f64;
        for g in grads {
            sum_sq += self.be.sum_sq(g)?;
        }
        let grad_norm = sum_sq.sqrt() as f32;
        let clip = self.opt_cfg.grad_clip;
        let grad_scale = if clip > 0.0 && grad_norm > clip {
            clip / (grad_norm + 1e-12)
        } else {
            1.0
        };

        if self.m.is_empty() {
            for p in &self.params {
                let n = self.be.len(p);
                self.m.push(self.be.alloc_zeros(n)?);
                self.v.push(self.be.alloc_zeros(n)?);
            }
        }
        self.steps += 1;
        let t = self.steps as i32;
        let bc1 = 1.0 - self.opt_cfg.beta1.powi(t);
        let bc2 = 1.0 - self.opt_cfg.beta2.powi(t);
        for i in 0..self.params.len() {
            let n = self.be.len(&self.params[i]);
            self.be.adamw_step(
                &mut self.params[i],
                &grads[i],
                &mut self.m[i],
                &mut self.v[i],
                n,
                self.opt_cfg.lr,
                self.opt_cfg.beta1,
                self.opt_cfg.beta2,
                self.opt_cfg.eps,
                self.opt_cfg.weight_decay,
                bc1,
                bc2,
                grad_scale,
            )?;
        }
        Ok(grad_norm)
    }

    pub fn train_step(&mut self, input: &[u32], targets: &[u32]) -> BResult<StepStats> {
        self.train_step_masked(input, targets, None)
    }

    pub fn train_step_masked(
        &mut self,
        input: &[u32],
        targets: &[u32],
        mask: Option<&[f32]>,
    ) -> BResult<StepStats> {
        let mut grads = Vec::with_capacity(self.params.len());
        for p in &self.params {
            grads.push(self.be.alloc_zeros(self.be.len(p))?);
        }
        let graph = DeviceGraph {
            be: &self.be,
            cfg: &self.cfg,
            layout: &self.layout,
            params: &self.params,
        };
        let mut stats = graph.forward_backward_masked(
            input,
            targets,
            mask,
            1.0,
            &mut grads,
            self.checkpoint,
        )?;
        stats.grad_norm = self.apply_optimizer_step(&grads)?;
        Ok(stats)
    }

    /// One optimizer step over micro-batches, weighted by active target tokens
    /// (matching `Trainer::train_batch_masked` on CPU).
    #[allow(clippy::type_complexity)]
    pub fn train_batch_masked(
        &mut self,
        batch: &[(&[u32], &[u32], Option<&[f32]>)],
    ) -> BResult<StepStats> {
        if batch.is_empty() {
            return Err("train_batch_masked: empty batch".into());
        }
        if batch.len() == 1 {
            let (input, targets, mask) = batch[0];
            return self.train_step_masked(input, targets, mask);
        }
        let active: Vec<f64> = batch
            .iter()
            .map(|&(_, targets, mask)| match mask {
                Some(m) => m.iter().map(|&x| x.max(0.0) as f64).sum(),
                None => targets.len() as f64,
            })
            .collect();
        let total_weight: f64 = active.iter().sum();
        if total_weight <= 0.0 {
            return Ok(StepStats {
                loss: 0.0,
                grad_norm: 0.0,
                tokens: 0,
            });
        }
        let mut grads = Vec::with_capacity(self.params.len());
        for p in &self.params {
            grads.push(self.be.alloc_zeros(self.be.len(p))?);
        }
        let mut total_loss = 0.0f32;
        let mut total_tokens = 0usize;
        for (idx, &(input, targets, mask)) in batch.iter().enumerate() {
            if active[idx] <= 0.0 {
                continue;
            }
            let scale = (active[idx] / total_weight) as f32;
            let graph = DeviceGraph {
                be: &self.be,
                cfg: &self.cfg,
                layout: &self.layout,
                params: &self.params,
            };
            let stats = graph.forward_backward_masked(
                input,
                targets,
                mask,
                scale,
                &mut grads,
                self.checkpoint,
            )?;
            total_loss += stats.loss;
            total_tokens += input.len();
        }
        let grad_norm = self.apply_optimizer_step(&grads)?;
        Ok(StepStats {
            loss: total_loss,
            grad_norm,
            tokens: total_tokens,
        })
    }

    /// Serialize AdamW moments + global step into the `.opt` sidecar format.
    pub fn optimizer_state(&self) -> Result<Vec<u8>, String> {
        let lens: Vec<usize> = self.params.iter().map(|p| self.be.len(p)).collect();
        let (m_host, v_host) = if self.m.is_empty() {
            (
                lens.iter().map(|&n| vec![0.0f32; n]).collect::<Vec<_>>(),
                lens.iter().map(|&n| vec![0.0f32; n]).collect::<Vec<_>>(),
            )
        } else {
            let mut m = Vec::with_capacity(self.m.len());
            let mut v = Vec::with_capacity(self.v.len());
            for (mb, vb) in self.m.iter().zip(&self.v) {
                m.push(self.be.download(mb).map_err(|e| e.to_string())?);
                v.push(self.be.download(vb).map_err(|e| e.to_string())?);
            }
            (m, v)
        };
        Ok(crate::optim::encode_optimizer_state(
            self.steps, &m_host, &v_host,
        ))
    }

    /// Restore optimizer moments and global step from a `.opt` sidecar.
    pub fn load_optimizer_state(&mut self, bytes: &[u8]) -> Result<(), String> {
        let lens: Vec<usize> = self.params.iter().map(|p| self.be.len(p)).collect();
        let (step, m_host, v_host) = crate::optim::decode_optimizer_state(bytes, &lens)?;
        self.m.clear();
        self.v.clear();
        for (mb, vb) in m_host.iter().zip(&v_host) {
            let mbuf = self.be.upload(mb).map_err(|e| e.to_string())?;
            let vbuf = self.be.upload(vb).map_err(|e| e.to_string())?;
            self.m.push(mbuf);
            self.v.push(vbuf);
        }
        self.steps = step;
        Ok(())
    }

    /// Download all parameters in flattened order.
    pub fn download_flat(&self) -> BResult<Vec<Vec<f32>>> {
        let mut out = Vec::with_capacity(self.params.len());
        for p in &self.params {
            out.push(self.be.download(p)?);
        }
        Ok(out)
    }

    /// Download parameters and rebuild a host `Weights` (for `.0z` saving).
    pub fn weights_to_host(&self) -> BResult<Weights> {
        let flat = self.download_flat()?;
        Ok(weights_from_flat(&self.cfg, &flat))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layout_matches_flatten_weights_for_tied_and_untied() {
        for tie in [true, false] {
            let mut cfg =
                ModelConfig::from_toml_str(include_str!("../../../configs/model/0z-tiny.toml"))
                    .unwrap();
            cfg.tie_embeddings = tie;
            let layout = ParamLayout::for_config(&cfg);
            let mut rng = zero_core::Rng::new(7);
            let w = Weights::random(&cfg, &mut rng);
            let flat = flatten_weights(&w, &cfg);
            assert_eq!(layout.len(), flat.len());
            for (a, b) in layout.params.iter().zip(&flat) {
                assert_eq!(a.name, b.name);
                assert_eq!(a.rows, b.rows);
                assert_eq!(a.cols, b.cols);
                assert_eq!(a.rows * a.cols, b.data.len());
            }
            let rebuilt = weights_from_flat(
                &cfg,
                &flat.iter().map(|p| p.data.clone()).collect::<Vec<_>>(),
            );
            assert_eq!(rebuilt.embed, w.embed);
            assert_eq!(rebuilt.blocks.len(), w.blocks.len());
            assert_eq!(rebuilt.head.is_some(), w.head.is_some());
        }
    }

    #[test]
    fn routing_matches_reference_loss() {
        // Compare the standalone routing helper against the Tape's MoE
        // router loss by building a tiny MoE graph is covered in parity tests;
        // here check shape invariants and exact tie-breaking.
        let logits = vec![1.0f32, 2.0, 2.0, 0.0];
        let r = route_logits(&logits, 1, 4, 2, 0.01, 0.001);
        // Descending logits, ties broken by lower expert index: 1 then 2.
        let exps: Vec<usize> = r.selected[0].iter().map(|&(e, _)| e).collect();
        assert_eq!(exps, vec![1, 2]);
        assert!((r.selected[0][0].1 + r.selected[0][1].1 - 1.0).abs() < 1e-6);
    }
}
