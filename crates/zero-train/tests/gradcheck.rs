//! Numerical (finite-difference) gradient checks for the P2 CPU autograd graph.

use zero_core::{ModelConfig, Rng};
use zero_model::{KvCache, Model, Weights};
use zero_train::{AdamWConfig, TrainGraph, Trainer};

fn cfg_str(unique_blocks: usize, loops: usize, aux: bool, tie: bool) -> String {
    let (lb, z) = if aux { (0.01, 0.001) } else { (0.0, 0.0) };
    format!(
        "[model]\n\
vocab_size = 10\n\
d_model = 8\n\
n_q_heads = 2\n\
n_kv_heads = 1\n\
head_dim = 4\n\
unique_blocks = {unique_blocks}\n\
loops = {loops}\n\
expert_dim = 4\n\
shared_experts = 1\n\
routed_experts = 3\n\
top_k = 2\n\
context_len = 16\n\
tie_embeddings = {tie}\n\
rms_norm_eps = 1e-5\n\
rope_theta = 10000.0\n\
\n\
[training]\n\
aux_load_balance = {lb}\n\
router_z_loss = {z}\n\
deep_supervision = true\n\
residual_scale = 0.7071067811865476\n\
init_std = 0.05\n"
    )
}

/// Make router logits well separated so finite differences do not cross a
/// top-k expert selection boundary (the discrete routing decision itself is
/// intentionally non-differentiable).
fn stabilize_routing(weights: &mut Weights) {
    for b in &mut weights.blocks {
        for v in &mut b.router {
            *v *= 20.0;
        }
    }
}

fn small_model(seed: u64) -> (ModelConfig, Weights) {
    let cfg = ModelConfig::from_toml_str(&cfg_str(1, 2, true, true)).unwrap();
    let mut rng = Rng::new(seed);
    let mut weights = Weights::random(&cfg, &mut rng);
    stabilize_routing(&mut weights);
    (cfg, weights)
}

fn eval_loss(cfg: &ModelConfig, weights: &Weights, input: &[u32], targets: &[u32]) -> f32 {
    let mut g = TrainGraph::new(cfg.clone(), weights);
    let id = g.forward_loss(input, targets);
    g.tape.data(id)[0]
}

#[test]
fn gradcheck_all_parameters() {
    let (cfg, weights) = small_model(1234);
    let input = [1u32, 4, 2, 7, 0];
    let targets = [4u32, 2, 7, 0, 5];

    let mut graph = TrainGraph::new(cfg.clone(), &weights);
    let loss_id = graph.forward_loss(&input, &targets);
    graph.tape.backward(loss_id);
    let analytic = graph.grads();
    let flat = zero_train::flatten_weights(&weights, &cfg);
    assert_eq!(analytic.len(), flat.len());

    let eps = 1e-3f32;
    let mut checked = 0usize;
    let mut worst = 0.0f32;
    let mut worst_name = String::new();

    for (pi, p) in flat.iter().enumerate() {
        for j in 0..p.data.len() {
            let mut w_plus = weights.clone();
            let mut w_minus = weights.clone();
            let perturb = |w: &mut Weights, delta: f32| {
                // Re-perturb via flattened order to keep indexing simple.
                let mut flat_w = zero_train::flatten_weights(w, &cfg);
                flat_w[pi].data[j] += delta;
                let data: Vec<Vec<f32>> = flat_w.iter().map(|q| q.data.clone()).collect();
                zero_train::write_flat(w, &cfg, &data);
            };
            perturb(&mut w_plus, eps);
            perturb(&mut w_minus, -eps);
            let lp = eval_loss(&cfg, &w_plus, &input, &targets);
            let lm = eval_loss(&cfg, &w_minus, &input, &targets);
            let numeric = (lp - lm) / (2.0 * eps);
            let got = analytic[pi][j];
            let diff = (numeric - got).abs();
            let scale = 1.0f32.max(numeric.abs()).max(got.abs());
            let rel = diff / scale;
            if rel > worst {
                worst = rel;
                worst_name = format!("{}[{j}] numeric={numeric:.6} analytic={got:.6}", p.name);
            }
            assert!(
                diff <= 2e-2 * scale,
                "grad mismatch at {}[{j}]: numeric={numeric:.6} analytic={got:.6} diff={diff:.6}",
                p.name
            );
            checked += 1;
        }
    }
    assert!(
        checked > 400,
        "expected to check full small model, checked {checked}"
    );
    eprintln!("gradcheck: {checked} params ok, worst rel={worst:.3e} ({worst_name})");
}

#[test]
fn gradcheck_two_blocks_and_untied_head() {
    let cfg = ModelConfig::from_toml_str(&cfg_str(2, 2, true, false)).unwrap();
    let mut rng = Rng::new(99);
    let mut weights = Weights::random(&cfg, &mut rng);
    stabilize_routing(&mut weights);
    let input = [2u32, 8, 1, 3];
    let targets = [8u32, 1, 3, 6];

    let mut graph = TrainGraph::new(cfg.clone(), &weights);
    let loss_id = graph.forward_loss(&input, &targets);
    graph.tape.backward(loss_id);
    let analytic = graph.grads();
    let flat = zero_train::flatten_weights(&weights, &cfg);

    // Check a deterministic sample across every kind of tensor (including
    // head.weight and second block) plus all loop/norm/embedding tensors.
    let eps = 1e-3f32;
    let mut checked = 0usize;
    for (pi, p) in flat.iter().enumerate() {
        let interesting = p.name == "embed.weight"
            || p.name == "loop_embed.weight"
            || p.name == "final_norm.weight"
            || p.name == "head.weight"
            || p.name.starts_with("blocks.1.")
            || p.name.ends_with("attn_norm.weight")
            || p.name.ends_with("ffn_norm.weight")
            || p.name.ends_with("router.weight");
        if !interesting {
            continue;
        }
        for j in 0..p.data.len().min(3) {
            let mut w_plus = weights.clone();
            let mut w_minus = weights.clone();
            let mut flat_p = zero_train::flatten_weights(&w_plus, &cfg);
            flat_p[pi].data[j] += eps;
            let data: Vec<Vec<f32>> = flat_p.iter().map(|q| q.data.clone()).collect();
            zero_train::write_flat(&mut w_plus, &cfg, &data);
            let mut flat_m = zero_train::flatten_weights(&w_minus, &cfg);
            flat_m[pi].data[j] -= eps;
            let data: Vec<Vec<f32>> = flat_m.iter().map(|q| q.data.clone()).collect();
            zero_train::write_flat(&mut w_minus, &cfg, &data);

            let lp = eval_loss(&cfg, &w_plus, &input, &targets);
            let lm = eval_loss(&cfg, &w_minus, &input, &targets);
            let numeric = (lp - lm) / (2.0 * eps);
            let got = analytic[pi][j];
            let diff = (numeric - got).abs();
            let scale = 1.0f32.max(numeric.abs()).max(got.abs());
            assert!(
                diff <= 2e-2 * scale,
                "grad mismatch at {}[{j}]: numeric={numeric:.6} analytic={got:.6} diff={diff:.6}",
                p.name
            );
            checked += 1;
        }
    }
    assert!(checked > 50);
}

/// With aux losses disabled and deep supervision off, training CE must equal
/// the inference forward pass token by token, including for looped and
/// multi-block models (each loop needs its own KV cache layer).
#[test]
fn training_ce_matches_inference_forward() {
    let input = [1u32, 4, 2, 7, 0];
    let targets = [4u32, 2, 7, 0, 5];
    for (blocks, loops, deep) in [(1, 1, true), (1, 2, false), (2, 1, true), (2, 2, false)] {
        let mut src = cfg_str(blocks, loops, false, true);
        if !deep {
            src = src.replace("deep_supervision = true", "deep_supervision = false");
        }
        let cfg = ModelConfig::from_toml_str(&src).unwrap();
        let mut rng = Rng::new(77);
        let weights = Weights::random(&cfg, &mut rng);

        let graph_loss = eval_loss(&cfg, &weights, &input, &targets);

        let model = Model::new(cfg.clone(), weights.clone());
        let mut cache = KvCache::with_capacity(&cfg, 16);
        let v = cfg.vocab_size as usize;
        let mut ce = 0.0f32;
        for (pos, (&tok, &tgt)) in input.iter().zip(&targets).enumerate() {
            let logits = model.forward_token(tok, &mut cache, pos).unwrap();
            cache.try_set_cached_len(pos + 1).unwrap();
            let max = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let sum: f32 = logits.iter().map(|x| (x - max).exp()).sum();
            ce -= ((logits[tgt as usize] - max) - sum.ln()) / input.len() as f32;
            assert_eq!(logits.len(), v);
        }
        assert!(
            (graph_loss - ce).abs() < 2e-4,
            "blocks={blocks} loops={loops} deep={deep}: graph CE {graph_loss} != inference CE {ce}"
        );
    }
}

#[test]
fn trainer_updates_weights_and_reports_loss() {
    let (cfg, weights) = small_model(5);
    let mut trainer = Trainer::new(
        cfg,
        weights,
        AdamWConfig {
            lr: 1e-2,
            weight_decay: 0.0,
            ..AdamWConfig::default()
        },
    );
    let input = [1u32, 2, 3, 4];
    let targets = [2u32, 3, 4, 5];
    let before = trainer.eval_loss(&input, &targets);
    let stats = trainer.train_step(&input, &targets);
    assert_eq!(stats.tokens, 4);
    assert!(stats.loss.is_finite());
    assert!(stats.grad_norm.is_finite() && stats.grad_norm >= 0.0);
    assert_eq!(trainer.steps, 1);
    let after = trainer.eval_loss(&input, &targets);
    assert_ne!(
        before, after,
        "optimizer step should change the weights/loss"
    );
    assert!(after.is_finite());
}
