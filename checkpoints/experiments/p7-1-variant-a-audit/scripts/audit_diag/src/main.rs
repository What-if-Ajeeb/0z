//! P7.1 isolated read-only diagnostic harness.
//! Loads an existing .0z checkpoint + tokenizer, reproduces CLI/canonical
//! generation paths, and instruments a bit-compatible CPU forward pass for
//! logit, MoE routing, loop hidden-state, attention, RoPE, and KV diagnostics.
//! Writes JSONL under the P7.1 audit directory only.

use std::fs::File;
use std::io::{BufWriter, Write};

use zero_core::ModelConfig;
use zero_econ::json::JsonValue;
use zero_format::ModelFile;
use zero_infer::{Engine, SamplerConfig};
use zero_model::{KvCache, Model, Weights};
use zero_tokenizer::{
    chat_prompt_text_with_thinking, decode, encode_prompt, split_reasoning, BpeVocab,
    ChatMessage, BOS_ID, EOS_ID, THINK_CLOSE, THINK_OPEN,
};

fn jstr(s: impl Into<String>) -> JsonValue { JsonValue::String(s.into()) }
fn jnum(n: f64) -> JsonValue { if n.is_finite() { JsonValue::Number(n) } else { JsonValue::Null } }
fn ju(n: usize) -> JsonValue { JsonValue::Number(n as f64) }
fn jb(b: bool) -> JsonValue { JsonValue::Bool(b) }
fn obj(fields: Vec<(&str, JsonValue)>) -> JsonValue {
    JsonValue::Object(fields.into_iter().map(|(k, v)| (k.to_string(), v)).collect())
}
fn arr_ids(ids: &[u32]) -> JsonValue { JsonValue::Array(ids.iter().map(|&x| ju(x as usize)).collect()) }
fn arr_nums(v: &[f32]) -> JsonValue { JsonValue::Array(v.iter().map(|&x| jnum(x as f64)).collect()) }

#[derive(Clone, Copy, Default)]
struct Stats {
    n: usize, mean: f64, std: f64, rms: f64, min: f64, max: f64, maxabs: f64,
    norm: f64, nonfinite: usize, zeros: usize,
}
fn stats(x: &[f32]) -> Stats {
    let n = x.len();
    if n == 0 { return Stats::default(); }
    let mut sum = 0.0f64; let mut sumsq = 0.0f64; let mut mn = f64::INFINITY; let mut mx = f64::NEG_INFINITY;
    let mut maxabs = 0.0f64; let mut nonfinite = 0usize; let mut zeros = 0usize;
    for &v in x {
        let d = v as f64;
        if !d.is_finite() { nonfinite += 1; }
        if v == 0.0 { zeros += 1; }
        sum += d; sumsq += d * d;
        if d < mn { mn = d; } if d > mx { mx = d; }
        let a = d.abs(); if a > maxabs { maxabs = a; }
    }
    let mean = sum / n as f64;
    let var = (sumsq / n as f64 - mean * mean).max(0.0);
    Stats { n, mean, std: var.sqrt(), rms: (sumsq / n as f64).sqrt(), min: mn, max: mx,
        maxabs, norm: sumsq.sqrt(), nonfinite, zeros }
}
fn jstats(s: Stats) -> JsonValue {
    obj(vec![
        ("n", ju(s.n)), ("mean", jnum(s.mean)), ("std", jnum(s.std)), ("rms", jnum(s.rms)),
        ("min", jnum(s.min)), ("max", jnum(s.max)), ("maxabs", jnum(s.maxabs)),
        ("norm", jnum(s.norm)), ("nonfinite", ju(s.nonfinite)), ("zeros", ju(s.zeros)),
    ])
}
fn dot(a: &[f32], b: &[f32]) -> f64 {
    let mut s = 0.0f64; for i in 0..a.len() { s += a[i] as f64 * b[i] as f64; } s
}
fn cosine(a: &[f32], b: &[f32]) -> f64 {
    let na = dot(a, a).sqrt(); let nb = dot(b, b).sqrt();
    if na == 0.0 || nb == 0.0 { 0.0 } else { dot(a, b) / (na * nb) }
}
fn entropy(p: &[f32]) -> f64 {
    let mut e = 0.0f64;
    for &v in p { if v > 0.0 && v.is_finite() { let q = v as f64; e -= q * q.ln(); } }
    e
}
fn topk_indices(vals: &[f32], k: usize) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..vals.len()).collect();
    idx.sort_by(|&a, &b| vals[b].partial_cmp(&vals[a]).unwrap_or(std::cmp::Ordering::Equal).then_with(|| a.cmp(&b)));
    idx.truncate(k.min(vals.len()));
    idx
}
fn piece(vocab: &BpeVocab, id: u32) -> String {
    if id == BOS_ID { return "<|bos|>".into(); }
    if id == EOS_ID { return "<|eos|>".into(); }
    if id == 258 { return "<|unk|>".into(); }
    vocab.token_bytes(id).map(|b| String::from_utf8_lossy(b).into_owned()).unwrap_or_else(|| format!("<invalid:{id}>"))
}
fn token_pieces(vocab: &BpeVocab, ids: &[u32]) -> JsonValue {
    JsonValue::Array(ids.iter().map(|&id| {
        obj(vec![
            ("id", ju(id as usize)),
            ("piece", jstr(piece(vocab, id))),
            ("bytes", ju(vocab.token_bytes(id).map(|b| b.len()).unwrap_or(0))),
        ])
    }).collect())
}
fn logits_diag(logits: &[f32], vocab: &BpeVocab, topn: usize) -> JsonValue {
    let st = stats(logits);
    let mut probs = logits.to_vec();
    zero_cpu::softmax(&mut probs);
    let ent = entropy(&probs);
    let eos_prob = probs.get(EOS_ID as usize).copied().unwrap_or(0.0) as f64;
    let mut rank_eos = 0usize;
    let mut sorted_all = topk_indices(logits, logits.len());
    for (r, &i) in sorted_all.iter().enumerate() { if i == EOS_ID as usize { rank_eos = r; break; } }
    let top_idx = topk_indices(logits, 2);
    let top1 = top_idx.first().copied().unwrap_or(0);
    let top2 = top_idx.get(1).copied().unwrap_or(top1);
    let top_vec: Vec<JsonValue> = topk_indices(logits, topn).into_iter().enumerate().map(|(rank, i)| obj(vec![
        ("rank", ju(rank + 1)), ("id", ju(i)), ("token", jstr(piece(vocab, i as u32))),
        ("logit", jnum(logits[i] as f64)), ("prob", jnum(probs[i] as f64)),
    ])).collect();
    let top1_prob = probs[top1] as f64;
    let top2_logit = logits[top2] as f64;
    obj(vec![
        ("stats", jstats(st)),
        ("entropy_nats", jnum(ent)),
        ("max_prob", jnum(top1_prob)),
        ("eos_prob", jnum(eos_prob)),
        ("eos_rank_1based", ju(rank_eos + 1)),
        ("eos_in_top10", jb(rank_eos < topn)),
        ("top1_id", ju(top1)), ("top1_token", jstr(piece(vocab, top1 as u32))),
        ("top1_logit", jnum(logits[top1] as f64)),
        ("top2_id", ju(top2)), ("top2_token", jstr(piece(vocab, top2 as u32))),
        ("top1_top2_logit_margin", jnum(logits[top1] as f64 - top2_logit)),
        ("top1_top2_prob_margin", jnum(top1_prob - probs[top2] as f64)),
        ("top10", JsonValue::Array(top_vec)),
        ("sum_all_probs", jnum(probs.iter().map(|&v| v as f64).sum())),
    ])
}

fn expert_forward(x: &[f32], e: &zero_model::ExpertWeights, d: usize, ff: usize,
                  out: &mut [f32], gate: &mut [f32], up: &mut [f32], h: &mut [f32]) {
    zero_cpu::matmul(x, &e.gate, d, ff, gate);
    zero_cpu::matmul(x, &e.up, d, ff, up);
    zero_cpu::swiglu(gate, up, h);
    zero_cpu::matmul(h, &e.down, ff, d, out);
}

struct Trace {
    hidden: Vec<f32>,
    logits: Vec<f32>,
    json: JsonValue,
}

fn trace_forward(model: &Model, cache: &mut KvCache, token: u32, pos: usize, vocab: &BpeVocab, want_logits_diag: bool) -> Result<Trace, String> {
    let c = &model.cfg;
    let d = c.d_model; let q_dim = c.n_q_heads * c.head_dim; let kv_dim = c.n_kv_heads * c.head_dim;
    let ff = c.expert_dim; let eps = c.rms_norm_eps as f32; let res = c.residual_scale;
    let start = token as usize * d;
    let mut x = model.weights.embed[start..start + d].to_vec();
    let x_embed = x.clone();
    let mut h = vec![0.0f32; d]; let mut q = vec![0.0f32; q_dim]; let mut k = vec![0.0f32; kv_dim];
    let mut v = vec![0.0f32; kv_dim]; let mut attn = vec![0.0f32; q_dim]; let mut proj = vec![0.0f32; d];
    let mut moe_out = vec![0.0f32; d]; let mut expert_out = vec![0.0f32; d];
    let mut gate = vec![0.0f32; ff]; let mut up = vec![0.0f32; ff]; let mut expert_h = vec![0.0f32; ff];
    let mut router_logits = vec![0.0f32; c.routed_experts];
    let mut layer_jsons: Vec<JsonValue> = Vec::new();
    let mut any_nonfinite = stats(&x).nonfinite > 0;
    let mut kv_layer_store_ok = true;
    let mut layers_seen: Vec<usize> = Vec::new();

    for u in 0..c.unique_blocks {
        let b = &model.weights.blocks[u];
        for l in 0..c.loops {
            let layer = u * c.loops + l;
            layers_seen.push(layer);
            let x_before_loop = x.clone();
            let le = &model.weights.loop_embed[l * d..(l + 1) * d];
            zero_cpu::add_scaled(&mut x, le, 1.0);
            let x_after_loop = x.clone();

            // attention
            zero_cpu::rmsnorm(&x, &b.attn_norm, eps, &mut h);
            let attn_norm_stats = stats(&h);
            zero_cpu::matmul(&h, &b.wq, d, q_dim, &mut q);
            zero_cpu::matmul(&h, &b.wk, d, kv_dim, &mut k);
            zero_cpu::matmul(&h, &b.wv, d, kv_dim, &mut v);
            let q_pre = q.clone(); let k_pre = k.clone();
            zero_cpu::rope(&mut q, c.n_q_heads, c.head_dim, pos, c.rope_theta);
            zero_cpu::rope(&mut k, c.n_kv_heads, c.head_dim, pos, c.rope_theta);
            let q_post_stats = stats(&q); let k_post_stats = stats(&k); let v_stats = stats(&v);
            let q_rope_norm_ratio = if stats(&q_pre).norm > 0.0 { q_post_stats.norm / stats(&q_pre).norm } else { 1.0 };
            let k_rope_norm_ratio = if stats(&k_pre).norm > 0.0 { k_post_stats.norm / stats(&k_pre).norm } else { 1.0 };
            cache.try_store(layer, pos, &k, &v).map_err(|e| format!("kv store: {e}"))?;
            let stored_k_ok = cache.try_key_at(layer, pos).map(|v| v == k.as_slice()).unwrap_or(false);
            let stored_v_ok = cache.try_value_at(layer, pos).map(|vv| vv == v.as_slice()).unwrap_or(false);
            if !(stored_k_ok && stored_v_ok) { kv_layer_store_ok = false; }

            let group = c.n_q_heads / c.n_kv_heads;
            let scale = 1.0 / (c.head_dim as f32).sqrt();
            let mut scores = vec![0.0f32; pos + 1];
            let mut head_entropies = Vec::with_capacity(c.n_q_heads);
            let mut head_max_scores = Vec::with_capacity(c.n_q_heads);
            let mut head_max_probs = Vec::with_capacity(c.n_q_heads);
            let mut head_first_mass = Vec::with_capacity(c.n_q_heads);
            for hh in 0..c.n_q_heads {
                let kv_h = hh / group;
                let qh = &q[hh * c.head_dim..(hh + 1) * c.head_dim];
                for (t, score) in scores.iter_mut().enumerate() {
                    let kk = cache.try_key_at(layer, t).map_err(|e| format!("kv key: {e}"))?;
                    let kh = &kk[kv_h * c.head_dim..(kv_h + 1) * c.head_dim];
                    *score = zero_cpu::dot(qh, kh) * scale;
                }
                let mut maxs = f32::NEG_INFINITY;
                for &s in &scores { if s > maxs { maxs = s; } }
                let logits_pre = scores.clone();
                let pre_max = logits_pre.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let pre_min = logits_pre.iter().cloned().fold(f32::INFINITY, f32::min);
                zero_cpu::softmax(&mut scores);
                let e = entropy(&scores);
                head_entropies.push(e);
                head_max_scores.push(obj(vec![("max_score", jnum(pre_max as f64)), ("min_score", jnum(pre_min as f64))]));
                head_max_probs.push(scores.iter().cloned().fold(0.0f32, f32::max) as f64);
                head_first_mass.push(scores[0] as f64);
                let oh = &mut attn[hh * c.head_dim..(hh + 1) * c.head_dim];
                oh.fill(0.0);
                for (t, &p) in scores.iter().enumerate() {
                    let vv = cache.try_value_at(layer, t).map_err(|e| format!("kv value: {e}"))?;
                    let vh = &vv[kv_h * c.head_dim..(kv_h + 1) * c.head_dim];
                    for j in 0..c.head_dim { oh[j] += p * vh[j]; }
                }
            }
            let attn_stats = stats(&attn);
            zero_cpu::matmul(&attn, &b.wo, q_dim, d, &mut proj);
            let proj_stats = stats(&proj);
            zero_cpu::add_scaled(&mut x, &proj, res);
            let x_after_attn = x.clone();
            let attn_delta: Vec<f32> = x_after_attn.iter().zip(x_before_loop.iter()).map(|(a, b)| a - b).collect();
            let x_after_attn_stats = stats(&x_after_attn);
            let cos_after_attn = cosine(&x_before_loop, &x_after_attn);
            let attn_delta_norm = stats(&attn_delta).norm;

            // MoE
            zero_cpu::rmsnorm(&x, &b.ffn_norm, eps, &mut h);
            let ffn_norm_stats = stats(&h);
            zero_cpu::matmul(&h, &b.router, d, c.routed_experts, &mut router_logits);
            let router_logits_stats = stats(&router_logits);
            let mut router_probs = router_logits.clone();
            zero_cpu::softmax(&mut router_probs);
            let selected = topk_indices(&router_logits, c.top_k);
            let sel_raw: Vec<f32> = selected.iter().map(|&i| router_logits[i]).collect();
            let mut sel_logits = sel_raw.clone();
            zero_cpu::softmax(&mut sel_logits);
            moe_out.fill(0.0);
            let mut shared_norm_sum = 0.0f64;
            for shared in &b.shared {
                expert_forward(&h, shared, d, ff, &mut expert_out, &mut gate, &mut up, &mut expert_h);
                shared_norm_sum += stats(&expert_out).norm;
                zero_cpu::add_scaled(&mut moe_out, &expert_out, 1.0);
            }
            let shared_out_norm = stats(&moe_out).norm;
            let mut selected_jsons = Vec::new();
            let mut routed_out = vec![0.0f32; d];
            for (j, &e) in selected.iter().enumerate() {
                expert_forward(&h, &b.routed[e], d, ff, &mut expert_out, &mut gate, &mut up, &mut expert_h);
                let routed_norm = stats(&expert_out).norm;
                zero_cpu::add_scaled(&mut routed_out, &expert_out, sel_logits[j]);
                zero_cpu::add_scaled(&mut moe_out, &expert_out, sel_logits[j]);
                selected_jsons.push(obj(vec![
                    ("expert", ju(e)), ("raw_logit", jnum(router_logits[e] as f64)),
                    ("full_softmax_prob", jnum(router_probs[e] as f64)),
                    ("selected_weight", jnum(sel_logits[j] as f64)),
                    ("expert_output_norm", jnum(routed_norm)),
                ]));
            }
            let moe_stats = stats(&moe_out);
            let routed_weighted_norm = stats(&routed_out).norm;
            zero_cpu::add_scaled(&mut x, &moe_out, res);
            let x_after_moe = x.clone();
            let moe_delta: Vec<f32> = x_after_moe.iter().zip(x_after_attn.iter()).map(|(a, b)| a - b).collect();
            let x_after_moe_stats = stats(&x_after_moe);
            let cos_after_moe = cosine(&x_after_attn, &x_after_moe);
            let moe_delta_norm = stats(&moe_delta).norm;

            let router_entropy = entropy(&router_probs);
            let max_router_prob = router_probs.iter().cloned().fold(0.0f32, f32::max) as f64;
            let margin = if selected.len() >= 2 { router_logits[selected[0]] as f64 - router_logits[selected[1]] as f64 } else { 0.0 };
            let head_ent_mean = head_entropies.iter().sum::<f64>() / head_entropies.len().max(1) as f64;
            let head_ent_min = head_entropies.iter().cloned().fold(f64::INFINITY, f64::min);
            let head_ent_max = head_entropies.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            let first_mass_mean = head_first_mass.iter().sum::<f64>() / head_first_mass.len().max(1) as f64;
            let max_prob_mean = head_max_probs.iter().sum::<f64>() / head_max_probs.len().max(1) as f64;
            let max_score_max = head_max_scores.iter().filter_map(|v| v.get("max_score").and_then(JsonValue::as_f64)).fold(f64::NEG_INFINITY, f64::max);
            let min_score_min = head_max_scores.iter().filter_map(|v| v.get("min_score").and_then(JsonValue::as_f64)).fold(f64::INFINITY, f64::min);
            any_nonfinite = any_nonfinite || attn_norm_stats.nonfinite > 0 || q_post_stats.nonfinite > 0 || k_post_stats.nonfinite > 0
                || v_stats.nonfinite > 0 || attn_stats.nonfinite > 0 || proj_stats.nonfinite > 0 || x_after_attn_stats.nonfinite > 0
                || ffn_norm_stats.nonfinite > 0 || router_logits_stats.nonfinite > 0 || moe_stats.nonfinite > 0 || x_after_moe_stats.nonfinite > 0;

            layer_jsons.push(obj(vec![
                ("block", ju(u)), ("loop", ju(l)), ("kv_layer", ju(layer)),
                ("x_before_loop", jstats(stats(&x_before_loop))),
                ("x_after_loop_embed", jstats(stats(&x_after_loop))),
                ("attn_norm", jstats(attn_norm_stats)),
                ("q_pre_rope", jstats(stats(&q_pre))),
                ("q_post_rope", jstats(q_post_stats)),
                ("k_pre_rope", jstats(stats(&k_pre))),
                ("k_post_rope", jstats(k_post_stats)),
                ("v", jstats(v_stats)),
                ("q_rope_norm_ratio", jnum(q_rope_norm_ratio)), ("k_rope_norm_ratio", jnum(k_rope_norm_ratio)),
                ("kv_store_k_ok", jb(stored_k_ok)), ("kv_store_v_ok", jb(stored_v_ok)),
                ("attn_head_entropy_mean", jnum(head_ent_mean)), ("attn_head_entropy_min", jnum(head_ent_min)), ("attn_head_entropy_max", jnum(head_ent_max)),
                ("attn_head_entropy_per_head", JsonValue::Array(head_entropies.iter().map(|&x| jnum(x)).collect())),
                ("attn_first_token_mass_mean", jnum(first_mass_mean)), ("attn_max_prob_mean", jnum(max_prob_mean)),
                ("attn_max_score", jnum(max_score_max)), ("attn_min_score", jnum(min_score_min)),
                ("attn_out", jstats(attn_stats)),
                ("attn_wo_proj", jstats(proj_stats)),
                ("attn_resid_delta_norm", jnum(attn_delta_norm)), ("cos_after_attn", jnum(cos_after_attn)),
                ("x_after_attn", jstats(x_after_attn_stats)),
                ("ffn_norm", jstats(ffn_norm_stats)),
                ("router_logits", arr_nums(&router_logits)),
                ("router_probs_full_softmax", arr_nums(&router_probs)),
                ("router_stats", jstats(router_logits_stats)),
                ("router_entropy_nats", jnum(router_entropy)), ("router_max_prob", jnum(max_router_prob)),
                ("router_top1_top2_logit_margin", jnum(margin)),
                ("selected_experts", JsonValue::Array(selected.iter().map(|&e| ju(e)).collect())),
                ("selected_routed", JsonValue::Array(selected_jsons)),
                ("shared_out_norm_sum_diagnostic", jnum(shared_norm_sum)),
                ("shared_out_norm", jnum(shared_out_norm)), ("routed_weighted_out_norm", jnum(routed_weighted_norm)),
                ("moe_out", jstats(moe_stats)),
                ("moe_resid_delta_norm", jnum(moe_delta_norm)), ("cos_after_moe", jnum(cos_after_moe)),
                ("x_after_moe", jstats(x_after_moe_stats)),
                ("commit_after_attn_cos_to_embed", jnum(cosine(&x_embed, &x_after_attn))),
                ("commit_after_loop_cos_to_embed", jnum(cosine(&x_embed, &x_after_moe))),
            ]));
        }
    }
    let hidden_stats = stats(&x);
    any_nonfinite = any_nonfinite || hidden_stats.nonfinite > 0;
    let mut hfinal = vec![0.0f32; d];
    zero_cpu::rmsnorm(&x, &model.weights.final_norm, eps, &mut hfinal);
    let final_norm_stats = stats(&hfinal);
    let vocab_n = c.vocab_size as usize;
    let mut logits = vec![0.0f32; vocab_n];
    match &model.weights.head {
        Some(head) => zero_cpu::matmul(&hfinal, head, d, vocab_n, &mut logits),
        None => {
            for (tok, slot) in logits.iter_mut().enumerate() {
                *slot = zero_cpu::dot(&hfinal, &model.weights.embed[tok * d..(tok + 1) * d]);
            }
        }
    }
    let final_h_stats = stats(&x);
    let mut fields = vec![
        ("pos", ju(pos)), ("token_id", ju(token as usize)), ("token_piece", jstr(piece(vocab, token))),
        ("embed_stats", jstats(stats(&x_embed))),
        ("hidden", jstats(hidden_stats)),
        ("final_norm", jstats(final_norm_stats)),
        ("logits_stats", jstats(stats(&logits))),
        ("layers", JsonValue::Array(layer_jsons)),
        ("kv_layers_seen", JsonValue::Array(layers_seen.iter().map(|&l| ju(l)).collect())),
        ("kv_layer_store_ok", jb(kv_layer_store_ok)),
        ("any_nonfinite", jb(any_nonfinite)),
        ("final_hidden_equals_embed_check", jnum(cosine(&x, &x_embed))),
        ("final_hidden_cos_to_embed", jnum(cosine(&x, &x_embed))),
    ];
    if want_logits_diag {
        fields.push(("logits_diag", logits_diag(&logits, vocab, 10)));
    }
    let _ = final_h_stats;
    Ok(Trace { hidden: x, logits, json: obj(fields) })
}

struct GenResult {
    ids: Vec<u32>, raw_text: String, reasoning: Option<String>, content: String,
    reasoning_truncated: bool, eos: bool, termination: String,
}
fn run_engine(model: &Model, prompt: &[u32], vocab: &BpeVocab, sampler: SamplerConfig, max_new: usize, prefill_open: bool) -> Result<GenResult, String> {
    let mut engine = Engine::new(model.clone(), sampler);
    let max_new_eff = max_new.min(model.cfg.context_len.saturating_sub(prompt.len()));
    let ids = engine.generate(prompt, max_new_eff, Some(EOS_ID), |_| {}).map_err(|e| format!("generate: {e}"))?;
    let raw_text = decode(&ids, vocab);
    let split = split_reasoning(&raw_text, prefill_open);
    let reasoning = split.reasoning.map(|s| s.to_string());
    let content = split.content.to_string();
    let reasoning_truncated = split.truncated;
    let eos = ids.last().copied() == Some(EOS_ID);
    let termination = if eos { "eos".into() } else if ids.len() >= max_new_eff && max_new_eff > 0 { "token_limit".into() } else { "context_limit".into() };
    Ok(GenResult { ids, raw_text, reasoning, content,
        reasoning_truncated, eos, termination })
}
fn jgen(g: &GenResult, vocab: &BpeVocab) -> JsonValue {
    obj(vec![
        ("generated_ids", arr_ids(&g.ids)),
        ("generation_length", ju(g.ids.len())),
        ("raw_text", jstr(g.raw_text.clone())),
        ("reasoning_text", match &g.reasoning { Some(r) => jstr(r.clone()), None => JsonValue::Null }),
        ("content_text", jstr(g.content.clone())),
        ("reasoning_truncated", jb(g.reasoning_truncated)),
        ("eos_emitted", jb(g.eos)),
        ("termination_reason", jstr(g.termination.clone())),
        ("generated_token_pieces", token_pieces(vocab, &g.ids)),
    ])
}

fn instrument_trajectory(model: &Model, vocab: &BpeVocab, prompt: &[u32], generated: &[u32], model_key: &str,
                         prompt_text: &str, prompt_label: &str, mode: &str) -> Result<JsonValue, String> {
    let cfg = &model.cfg;
    let seq: Vec<u32> = prompt.iter().chain(generated.iter()).copied().collect();
    let p_len = prompt.len();
    let g_len = generated.len();
    let mut man_cache = KvCache::new(cfg);
    let mut ref_cache = KvCache::new(cfg);
    let mut max_abs_diff = 0.0f64;
    let mut mismatches = 0usize;
    let mut positions = Vec::new();
    let mut inc_logits: Vec<Vec<f32>> = Vec::new();
    for (pos, &tok) in seq.iter().enumerate() {
        let need_diag = pos + 1 >= p_len && pos + 1 <= p_len + g_len.saturating_sub(1);
        let tr = trace_forward(model, &mut man_cache, tok, pos, vocab, need_diag)?;
        man_cache.try_set_cached_len(pos + 1).map_err(|e| format!("cache len: {e}"))?;
        let ref_logits = model.forward_token(tok, &mut ref_cache, pos).map_err(|e| format!("ref forward: {e}"))?;
        ref_cache.try_set_cached_len(pos + 1).map_err(|e| format!("ref cache len: {e}"))?;
        for (a, b) in tr.logits.iter().zip(ref_logits.iter()) {
            let d = (*a as f64 - *b as f64).abs();
            if d > max_abs_diff { max_abs_diff = d; }
            if *a != *b { mismatches += 1; }
        }
        if need_diag {
            inc_logits.push(tr.logits.clone());
        }
        positions.push(tr.json);
    }
    // Incremental-vs-full-prefix recompute equivalence for positions predicting
    // generated tokens (plus final prompt position).
    let mut full_vs_inc_max = 0.0f64;
    let mut full_vs_inc_checked = 0usize;
    for (k, inc) in inc_logits.iter().enumerate() {
        let target_pos = p_len - 1 + k; // position whose logits predict token target_pos+1
        let prefix = &seq[..=target_pos];
        let mut fresh = KvCache::new(cfg);
        let mut last = Vec::new();
        for (pos, &tok) in prefix.iter().enumerate() {
            last = model.forward_token(tok, &mut fresh, pos).map_err(|e| format!("full recompute: {e}"))?;
            fresh.try_set_cached_len(pos + 1).map_err(|e| format!("full cache len: {e}"))?;
        }
        for (a, b) in inc.iter().zip(last.iter()) {
            let d = (*a as f64 - *b as f64).abs();
            if d > full_vs_inc_max { full_vs_inc_max = d; }
        }
        full_vs_inc_checked += 1;
    }
    // Paged KV cache greedy equivalence (first 16 tokens max to bound work).
    let mut paged_engine = Engine::new_paged(model.clone(), SamplerConfig { temperature: 0.0, top_k: 0, top_p: 1.0, repetition_penalty: 1.0, seed: 42 }, 16);
    let max_check = (g_len.max(1)).min(cfg.context_len.saturating_sub(p_len));
    let paged_ids = paged_engine.generate(prompt, max_check, Some(EOS_ID), |_| {}).map_err(|e| format!("paged generate: {e}"))?;
    let paged_match = paged_ids == generated[..paged_ids.len().min(generated.len())] && paged_ids.len() == generated[..max_check.min(generated.len())].len();
    let paged_full_match = paged_ids == generated[..max_check.min(generated.len())];

    Ok(obj(vec![
        ("record_type", jstr("trajectory")),
        ("model_key", jstr(model_key)),
        ("prompt_label", jstr(prompt_label)),
        ("prompt_text", jstr(prompt_text)),
        ("mode", jstr(mode)),
        ("prompt_ids", arr_ids(prompt)),
        ("prompt_length", ju(p_len)),
        ("prompt_token_pieces", token_pieces(vocab, prompt)),
        ("generated_ids", arr_ids(generated)),
        ("generated_length", ju(g_len)),
        ("sequence_length", ju(seq.len())),
        ("manual_vs_model_reference_max_abs_logit_diff", jnum(max_abs_diff)),
        ("manual_vs_model_reference_bit_mismatch_count", ju(mismatches)),
        ("manual_vs_model_reference_checked_positions", ju(seq.len())),
        ("kv_incremental_vs_full_prefix_max_abs_diff", jnum(full_vs_inc_max)),
        ("kv_incremental_vs_full_prefix_positions_checked", ju(full_vs_inc_checked)),
        ("paged_kv_greedy_ids_checked", ju(paged_ids.len())),
        ("paged_kv_greedy_match_contiguous", jb(paged_match && paged_full_match)),
        ("paged_kv_greedy_ids", arr_ids(&paged_ids)),
        ("kv_cache_max_seq", ju(cfg.context_len)),
        ("kv_layer_count_expected", ju(cfg.unique_blocks * cfg.loops)),
        ("kv_layer_count_observed", ju(model.cfg.unique_blocks * model.cfg.loops)),
        ("positions", JsonValue::Array(positions)),
    ]))
}

fn parse_args() -> Result<(String, String, String, String), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut model = String::new(); let mut vocab = String::new(); let mut key = String::new(); let mut out = String::new();
    let mut i = 0;
    while i < args.len() {
        let flag = args[i].clone();
        let val = args.get(i + 1).ok_or_else(|| format!("missing value for {flag}"))?.clone();
        match flag.as_str() {
            "--model" => model = val, "--vocab" => vocab = val, "--model-key" => key = val, "--out" => out = val,
            other => return Err(format!("unknown arg {other}")),
        }
        i += 2;
    }
    if model.is_empty() || vocab.is_empty() || key.is_empty() || out.is_empty() {
        return Err("usage: --model PATH --vocab PATH --model-key KEY --out PATH".into());
    }
    Ok((model, vocab, key, out))
}

fn main() {
    if let Err(e) = run() { eprintln!("audit_diag error: {e}"); std::process::exit(1); }
}
fn run() -> Result<(), String> {
    let (model_path, vocab_path, model_key, out_path) = parse_args()?;
    let file = ModelFile::open(&model_path).map_err(|e| format!("open model: {e}"))?;
    let cfg = ModelConfig::from_toml_str(&file.config).map_err(|e| format!("config: {e}"))?;
    let weights = Weights::from_model_file_with_config(&file, &cfg).map_err(|e| format!("weights: {e}"))?;
    let model = Model::new(cfg.clone(), weights);
    let vocab = BpeVocab::load(&vocab_path).map_err(|e| format!("vocab: {e}"))?;
    let prompts = ["hi", "Hello", "2+8-5", "What is red?", "Who are you?", "tum kon ho"];
    let greedy = SamplerConfig { temperature: 0.0, top_k: 0, top_p: 1.0, repetition_penalty: 1.0, seed: 42 };
    let cli_default = SamplerConfig { temperature: 0.8, top_k: 40, top_p: 0.9, repetition_penalty: 1.0, seed: 42 };
    let out_file = File::create(&out_path).map_err(|e| format!("create out: {e}"))?;
    let mut w = BufWriter::new(out_file);
    let mut summary_jsons = Vec::new();
    for label in prompts {
        let msgs = [ChatMessage::new("user", label)];
        let text_nt = chat_prompt_text_with_thinking(&msgs, false);
        let text_th = chat_prompt_text_with_thinking(&msgs, true);
        let ids_nt = encode_prompt(&text_nt, &vocab);
        let ids_th = encode_prompt(&text_th, &vocab);
        let raw_text_prompt = label.to_string();
        let ids_raw = encode_prompt(&raw_text_prompt, &vocab);

        // CLI/canonical-equivalent chat non-thinking greedy
        let g_nt = run_engine(&model, &ids_nt, &vocab, greedy.clone(), 64, false)?;
        let tr_nt = instrument_trajectory(&model, &vocab, &ids_nt, &g_nt.ids, &model_key, &text_nt, label, "chat_non_thinking_greedy")?;
        // thinking greedy
        let g_th = run_engine(&model, &ids_th, &vocab, greedy.clone(), 64, true)?;
        let tr_th = instrument_trajectory(&model, &vocab, &ids_th, &g_th.ids, &model_key, &text_th, label, "chat_thinking_greedy")?;
        // CLI default sampling nonthinking 48
        let s_nt = run_engine(&model, &ids_nt, &vocab, cli_default.clone(), 48, false)?;
        let s_th = run_engine(&model, &ids_th, &vocab, cli_default.clone(), 48, true)?;
        // raw prompt default sampling 64 and raw greedy 64
        let raw_s = run_engine(&model, &ids_raw, &vocab, cli_default.clone(), 64, false)?;
        let raw_g = run_engine(&model, &ids_raw, &vocab, greedy.clone(), 64, false)?;

        let rec = obj(vec![
            ("record_type", jstr("prompt_generations")),
            ("model_key", jstr(model_key.clone())),
            ("prompt_label", jstr(label)),
            ("chat_non_thinking_prompt_text", jstr(text_nt.clone())),
            ("chat_thinking_prompt_text", jstr(text_th.clone())),
            ("chat_non_thinking_prompt_ids", arr_ids(&ids_nt)),
            ("chat_thinking_prompt_ids", arr_ids(&ids_th)),
            ("chat_non_thinking_prompt_pieces", token_pieces(&vocab, &ids_nt)),
            ("chat_thinking_prompt_pieces", token_pieces(&vocab, &ids_th)),
            ("raw_prompt_text", jstr(raw_text_prompt.clone())),
            ("raw_prompt_ids", arr_ids(&ids_raw)),
            ("raw_prompt_pieces", token_pieces(&vocab, &ids_raw)),
            ("chat_prompt_thinking_is_extension_of_non_thinking",
                jb(ids_th.len() >= ids_nt.len() && ids_th[..ids_nt.len()] == ids_nt[..])),
            ("breathe", JsonValue::Null),
            ("chat_non_thinking_greedy", jgen(&g_nt, &vocab)),
            ("chat_thinking_greedy", jgen(&g_th, &vocab)),
            ("chat_non_thinking_cli_default_sampling", jgen(&s_nt, &vocab)),
            ("chat_thinking_cli_default_sampling", jgen(&s_th, &vocab)),
            ("raw_generate_cli_default_sampling", jgen(&raw_s, &vocab)),
            ("raw_generate_greedy", jgen(&raw_g, &vocab)),
            ("sampler_greedy", obj(vec![("temperature", JsonValue::Number(0.0)), ("top_k", ju(0)), ("top_p", JsonValue::Number(1.0)), ("repetition_penalty", JsonValue::Number(1.0)), ("seed", ju(42))])),
            ("sampler_cli_default", obj(vec![("temperature", JsonValue::Number(0.8)), ("top_k", ju(40)), ("top_p", JsonValue::Number(0.9)), ("repetition_penalty", JsonValue::Number(1.0)), ("seed", ju(42))])),
        ]);
        writeln!(w, "{}", rec.to_json_compact()).map_err(|e| format!("write: {e}"))?;
        let tr_rec_nt = tr_nt;
        let tr_rec_th = tr_th;
        writeln!(w, "{}", tr_rec_nt.to_json_compact()).map_err(|e| format!("write: {e}"))?;
        writeln!(w, "{}", tr_rec_th.to_json_compact()).map_err(|e| format!("write: {e}"))?;
        summary_jsons.push(obj(vec![
            ("prompt", jstr(label)),
            ("prompt_len_nt", ju(ids_nt.len())), ("prompt_len_th", ju(ids_th.len())),
            ("greedy_nt_len", ju(g_nt.ids.len())), ("greedy_th_len", ju(g_th.ids.len())),
        ]));
    }
    // Emit separate tokenizer summary record once per run for audit provenance.
    let tok_rec = obj(vec![
        ("record_type", jstr("tokenizer_summary")),
        ("model_key", jstr(model_key.clone())),
        ("vocab_size", ju(vocab.len() as usize)),
        ("bos_id", ju(BOS_ID as usize)), ("eos_id", ju(EOS_ID as usize)), ("unk_id", ju(258)),
        ("think_open", jstr(THINK_OPEN)), ("think_close", jstr(THINK_CLOSE)),
        ("prompts", JsonValue::Array(summary_jsons)),
    ]);
    writeln!(w, "{}", tok_rec.to_json_compact()).map_err(|e| format!("write: {e}"))?;
    w.flush().map_err(|e| format!("flush: {e}"))?;
    let meta = obj(vec![
        ("model_key", jstr(model_key.clone())),
        ("model_path", jstr(model_path)),
        ("vocab_path", jstr(vocab_path)),
        ("vocab_size", ju(vocab.len() as usize)),
        ("tensor_count", ju(file.tensors.len())),
        ("out_path", jstr(out_path)),
    ]);
    println!("{}", meta.to_json_compact());
    let _ = (cfg, THINK_CLOSE);
    Ok(())
}
