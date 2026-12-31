//! Parity tests: the backend-generic device graph (run on the CPU reference
//! backend) must match the P2 tape autograd graph on loss, all gradients,
//! gradient checkpointing and optimizer steps.

use zero_core::{ModelConfig, Rng};
use zero_model::Weights;
use zero_train::backend::{CpuBackend, TrainBackend};
use zero_train::device::{DeviceGraph, DeviceTrainer, ParamLayout};
use zero_train::graph::{flatten_weights, TrainGraph};
use zero_train::optim::AdamWConfig;
use zero_train::{StepStats, Trainer};

fn tiny_cfg() -> ModelConfig {
    ModelConfig::from_toml_str(include_str!("../../../configs/model/0z-tiny.toml")).unwrap()
}

fn batch(cfg: &ModelConfig, t: usize, seed: u64) -> (Vec<u32>, Vec<u32>) {
    let mut rng = Rng::new(seed);
    let vocab = cfg.vocab_size;
    let input: Vec<u32> = (0..t)
        .map(|_| (rng.next_u64() % vocab as u64) as u32)
        .collect();
    let targets: Vec<u32> = (0..t)
        .map(|_| (rng.next_u64() % vocab as u64) as u32)
        .collect();
    (input, targets)
}

fn assert_close(got: &[f32], want: &[f32], what: &str, tol: f32) {
    assert_eq!(got.len(), want.len(), "{what}: length mismatch");
    let mut worst = 0.0f32;
    let mut worst_i = 0usize;
    for (i, (a, b)) in got.iter().zip(want).enumerate() {
        let d = (a - b).abs();
        let scale = 1.0 + a.abs().max(b.abs());
        if d / scale > worst {
            worst = d / scale;
            worst_i = i;
        }
        assert!(
            d <= tol * scale,
            "{what}[{i}]: got {a}, want {b} (diff {d}, tol {})",
            tol * scale
        );
    }
    let _ = (worst, worst_i);
}

fn run_parity(checkpoint: bool, deep_supervision: bool, tie: bool, t: usize) {
    let mut cfg = tiny_cfg();
    cfg.deep_supervision = deep_supervision;
    cfg.tie_embeddings = tie;
    let mut rng = Rng::new(1234);
    let w = Weights::random(&cfg, &mut rng);
    let (input, targets) = batch(&cfg, t, 999);

    // Reference tape graph.
    let mut ref_graph = TrainGraph::new(cfg.clone(), &w);
    let loss_id = ref_graph.forward_loss(&input, &targets);
    let ref_loss = ref_graph.tape.data(loss_id)[0];
    ref_graph.tape.backward(loss_id);
    let ref_grads = ref_graph.grads();

    // Device graph on CPU backend.
    let be = CpuBackend;
    let layout = ParamLayout::for_config(&cfg);
    let flat = flatten_weights(&w, &cfg);
    let params: Vec<_> = flat.iter().map(|p| be.upload(&p.data).unwrap()).collect();
    let mut grads: Vec<_> = layout
        .params
        .iter()
        .map(|p| be.alloc_zeros(p.rows * p.cols).unwrap())
        .collect();
    let graph = DeviceGraph {
        be: &be,
        cfg: &cfg,
        layout: &layout,
        params: &params,
    };
    let stats = graph
        .forward_backward(&input, &targets, &mut grads, checkpoint)
        .unwrap();

    assert!(
        (stats.loss - ref_loss).abs() < 2e-4 * (1.0 + ref_loss.abs()),
        "loss mismatch (checkpoint={checkpoint}, deep={deep_supervision}, tie={tie}): device {} vs ref {}",
        stats.loss,
        ref_loss
    );
    for (i, (info, ref_g)) in layout.params.iter().zip(&ref_grads).enumerate() {
        let got = be.download(&grads[i]).unwrap();
        assert_close(
            &got,
            ref_g,
            &format!(
                "grad {} (checkpoint={checkpoint}, deep={deep_supervision}, tie={tie})",
                info.name
            ),
            2e-4,
        );
    }

    // eval_loss parity.
    let eval = graph.eval_loss(&input, &targets).unwrap();
    assert!(
        (eval - ref_loss).abs() < 2e-4 * (1.0 + ref_loss.abs()),
        "eval_loss mismatch: device {eval} vs ref {ref_loss}"
    );
}

#[test]
fn device_graph_matches_tape_gradients_all_variants() {
    // Tied + deep supervision, both non-checkpointed and checkpointed.
    run_parity(false, true, true, 6);
    run_parity(true, true, true, 6);
    // Single-supervision variant (CE only on final loop).
    run_parity(true, false, true, 5);
    // Untied head.
    run_parity(true, true, false, 5);
    // Longer sequence to exercise causal attention more.
    run_parity(true, true, true, 12);
}

#[test]
fn device_trainer_matches_reference_trainer() {
    let cfg = tiny_cfg();
    let mut rng = Rng::new(77);
    let w = Weights::random(&cfg, &mut rng);
    let opt = AdamWConfig {
        lr: 2e-3,
        beta1: 0.9,
        beta2: 0.95,
        eps: 1e-8,
        weight_decay: 0.01,
        grad_clip: 0.5,
    };

    let mut reference = Trainer::new(cfg.clone(), w.clone(), opt.clone());
    let mut device = DeviceTrainer::new(CpuBackend, cfg.clone(), &w, opt.clone(), true).unwrap();

    let batches = [batch(&cfg, 6, 1), batch(&cfg, 6, 2), batch(&cfg, 6, 3)];
    for (step, (input, targets)) in batches.iter().enumerate() {
        let r: StepStats = reference.train_step(input, targets);
        let d = device.train_step(input, targets).unwrap();
        assert!(
            (r.loss - d.loss).abs() < 5e-4 * (1.0 + r.loss.abs()),
            "step {step} loss: ref {} vs device {}",
            r.loss,
            d.loss
        );
        assert!(
            (r.grad_norm - d.grad_norm).abs() < 2e-3 * (1.0 + r.grad_norm),
            "step {step} grad_norm: ref {} vs device {}",
            r.grad_norm,
            d.grad_norm
        );
        assert_eq!(r.tokens, d.tokens);
    }

    // Parameters must match after 3 AdamW steps.
    let ref_flat = flatten_weights(&reference.weights, &cfg);
    let dev_flat = device.download_flat().unwrap();
    assert_eq!(ref_flat.len(), dev_flat.len());
    for (p, d) in ref_flat.iter().zip(&dev_flat) {
        assert_close(d, &p.data, &format!("param {} after steps", p.name), 5e-4);
    }

    // weights_to_host must reproduce the device parameters.
    let host = device.weights_to_host().unwrap();
    let host_flat = flatten_weights(&host, &cfg);
    for (a, b) in host_flat.iter().zip(&dev_flat) {
        assert_eq!(&a.data, b);
    }

    // eval_loss matches the reference trainer's eval_loss.
    let (input, targets) = &batches[0];
    let r_eval = reference.eval_loss(input, targets);
    let d_eval = device.eval_loss(input, targets).unwrap();
    assert!(
        (r_eval - d_eval).abs() < 5e-4 * (1.0 + r_eval.abs()),
        "eval_loss {r_eval} vs {d_eval}"
    );
}
