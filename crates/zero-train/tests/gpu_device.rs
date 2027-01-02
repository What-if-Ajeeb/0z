//! End-to-end CUDA training-graph test: runs the backend-generic device graph
//! on `GpuBackend` and checks loss + every gradient against the P2 tape graph.
//!
//! Skips cleanly when no CUDA device / no `cuda` feature is available, so the
//! test is safe in CPU-only CI and becomes a real validation on GPU machines
//! (e.g. Colab with `--features zero-gpu/cuda`).

use zero_core::{ModelConfig, Rng};
use zero_model::Weights;
use zero_train::backend::TrainBackend;
use zero_train::device::{DeviceGraph, DeviceTrainer, ParamLayout};
use zero_train::graph::{flatten_weights, TrainGraph};
use zero_train::optim::AdamWConfig;
use zero_train::{GpuBackend, Trainer};

fn tiny_cfg() -> ModelConfig {
    ModelConfig::from_toml_str(include_str!("../../../configs/model/0z-demo.toml")).unwrap()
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
    for (i, (a, b)) in got.iter().zip(want).enumerate() {
        let scale = 1.0 + a.abs().max(b.abs());
        assert!(
            (a - b).abs() <= tol * scale,
            "{what}[{i}]: got {a}, want {b} (tol {tol})"
        );
    }
}

#[test]
fn gpu_graph_matches_tape_reference() {
    let be = match GpuBackend::open(0) {
        Ok(be) => be,
        Err(e) => {
            eprintln!("skipping GPU training-graph test: {e}");
            return;
        }
    };
    let cfg = tiny_cfg();
    let mut rng = Rng::new(2024);
    let w = Weights::random(&cfg, &mut rng);
    let (input, targets) = batch(&cfg, 6, 77);

    let mut ref_graph = TrainGraph::new(cfg.clone(), &w);
    let loss_id = ref_graph.forward_loss(&input, &targets);
    let ref_loss = ref_graph.tape.data(loss_id)[0];
    ref_graph.tape.backward(loss_id);
    let ref_grads = ref_graph.grads();

    let layout = ParamLayout::for_config(&cfg);
    let flat = flatten_weights(&w, &cfg);
    let params: Vec<_> = flat.iter().map(|p| be.upload(&p.data).unwrap()).collect();
    for &checkpoint in &[true, false] {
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
            (stats.loss - ref_loss).abs() < 5e-4 * (1.0 + ref_loss.abs()),
            "loss mismatch (checkpoint={checkpoint}): gpu {} vs ref {}",
            stats.loss,
            ref_loss
        );
        for (i, (info, ref_g)) in layout.params.iter().zip(&ref_grads).enumerate() {
            let got = be.download(&grads[i]).unwrap();
            assert_close(
                &got,
                ref_g,
                &format!("grad {} (gpu checkpoint={checkpoint})", info.name),
                3e-3,
            );
        }
        let eval = graph.eval_loss(&input, &targets).unwrap();
        assert!(
            (eval - ref_loss).abs() < 5e-4 * (1.0 + ref_loss.abs()),
            "eval_loss mismatch: gpu {eval} vs ref {ref_loss}"
        );
    }

    // Masked SFT loss/grad parity (0.0 mask = prompt/context tokens).
    let graph = DeviceGraph {
        be: &be,
        cfg: &cfg,
        layout: &layout,
        params: &params,
    };
    let mask: Vec<f32> = (0..input.len())
        .map(|i| if i < 2 { 0.0 } else { 1.0 })
        .collect();
    let mut ref_graph = TrainGraph::new(cfg.clone(), &w);
    let loss_id = ref_graph.forward_loss_masked(&input, &targets, Some(&mask));
    let ref_loss = ref_graph.tape.data(loss_id)[0];
    ref_graph.tape.backward(loss_id);
    let ref_grads = ref_graph.grads();
    let mut grads: Vec<_> = layout
        .params
        .iter()
        .map(|p| be.alloc_zeros(p.rows * p.cols).unwrap())
        .collect();
    let stats = graph
        .forward_backward_masked(&input, &targets, Some(&mask), 1.0, &mut grads, true)
        .unwrap();
    assert!(
        (stats.loss - ref_loss).abs() < 5e-4 * (1.0 + ref_loss.abs()),
        "masked loss mismatch: gpu {} vs ref {}",
        stats.loss,
        ref_loss
    );
    for (i, (info, ref_g)) in layout.params.iter().zip(&ref_grads).enumerate() {
        let got = be.download(&grads[i]).unwrap();
        assert_close(&got, ref_g, &format!("masked grad {}", info.name), 3e-3);
    }
    let eval = graph
        .eval_loss_masked(&input, &targets, Some(&mask))
        .unwrap();
    assert!(
        (eval - ref_loss).abs() < 5e-4 * (1.0 + ref_loss.abs()),
        "masked eval_loss mismatch: gpu {eval} vs ref {ref_loss}"
    );
}

#[test]
fn gpu_trainer_step_matches_cpu_trainer() {
    let be = match GpuBackend::open(0) {
        Ok(be) => be,
        Err(e) => {
            eprintln!("skipping GPU trainer test: {e}");
            return;
        }
    };
    let cfg = tiny_cfg();
    let mut rng = Rng::new(5150);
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
    let mut gpu = DeviceTrainer::new(be, cfg.clone(), &w, opt.clone(), true).unwrap();
    let batches = [batch(&cfg, 5, 1), batch(&cfg, 5, 2)];
    for (step, (input, targets)) in batches.iter().enumerate() {
        let r = reference.train_step(input, targets);
        let g = gpu.train_step(input, targets).unwrap();
        assert!(
            (r.loss - g.loss).abs() < 5e-4 * (1.0 + r.loss.abs()),
            "step {step} loss: ref {} vs gpu {}",
            r.loss,
            g.loss
        );
        assert!(
            (r.grad_norm - g.grad_norm).abs() < 5e-3 * (1.0 + r.grad_norm),
            "step {step} grad_norm: ref {} vs gpu {}",
            r.grad_norm,
            g.grad_norm
        );
    }
    let ref_flat = flatten_weights(&reference.weights, &cfg);
    let gpu_flat = gpu.download_flat().unwrap();
    for (p, d) in ref_flat.iter().zip(&gpu_flat) {
        assert_close(d, &p.data, &format!("param {} after steps", p.name), 5e-3);
    }
    let host = gpu.weights_to_host().unwrap();
    let host_flat = flatten_weights(&host, &cfg);
    for (a, b) in host_flat.iter().zip(&gpu_flat) {
        assert_eq!(&a.data, b);
    }

    // Optimizer sidecar roundtrip: a fresh trainer restored from weights + .opt
    // must continue with the same step counter and identical next update.
    let opt_bytes = gpu.optimizer_state().unwrap();
    let be2 = GpuBackend::open(0).unwrap();
    let mut resumed = DeviceTrainer::new(be2, cfg.clone(), &host, opt.clone(), true).unwrap();
    resumed.load_optimizer_state(&opt_bytes).unwrap();
    assert_eq!(resumed.steps, 2);
    let next = batch(&cfg, 5, 3);
    let r3 = reference.train_step(&next.0, &next.1);
    let g3 = resumed.train_step(&next.0, &next.1).unwrap();
    assert!((r3.loss - g3.loss).abs() < 5e-4 * (1.0 + r3.loss.abs()));
    let ref_flat = flatten_weights(&reference.weights, &cfg);
    let resumed_flat = resumed.download_flat().unwrap();
    for (p, d) in ref_flat.iter().zip(&resumed_flat) {
        assert_close(
            d,
            &p.data,
            &format!("resumed param {} after step", p.name),
            5e-3,
        );
    }
}
