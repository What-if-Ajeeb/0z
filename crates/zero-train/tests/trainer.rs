use zero_train::{AdamW, AdamWConfig};

#[test]
fn adamw_minimizes_quadratic() {
    // f(x) = sum_i (x_i - target_i)^2, grad = 2 (x - target).
    let target = vec![1.5f32, -0.75, 3.0];
    let mut params = vec![vec![0.0f32; 3]];
    let mut opt = AdamW::new(AdamWConfig {
        lr: 0.1,
        weight_decay: 0.0,
        grad_clip: 0.0,
        ..AdamWConfig::default()
    });
    let mut first_norm = 0.0;
    for step in 0..400 {
        let grads = vec![params[0]
            .iter()
            .zip(&target)
            .map(|(x, t)| 2.0 * (x - t))
            .collect::<Vec<f32>>()];
        let gn = opt.step(&mut params, &grads);
        if step == 0 {
            first_norm = gn;
        }
    }
    let expected_norm = 2.0 * (1.5f32.powi(2) + 0.75f32.powi(2) + 3.0f32.powi(2)).sqrt();
    assert!((first_norm - expected_norm).abs() < 0.1);
    for (x, t) in params[0].iter().zip(&target) {
        assert!((x - t).abs() < 1e-2, "x={x} target={t}");
    }
}

#[test]
fn adamw_clips_global_grad_norm() {
    let mut params = vec![vec![0.0f32; 2]];
    // grad norm = 5.0, clip to 1.0.
    let grads = vec![vec![3.0f32, 4.0]];
    let mut cfg = AdamWConfig {
        lr: 0.0,
        weight_decay: 0.0,
        grad_clip: 1.0,
        ..AdamWConfig::default()
    };
    cfg.lr = 0.0;
    let mut opt = AdamW::new(cfg);
    let norm = opt.step(&mut params, &grads);
    assert!((norm - 5.0).abs() < 1e-5);
    assert_eq!(
        params[0],
        vec![0.0, 0.0],
        "lr=0 must leave params unchanged"
    );
}

#[test]
fn batch_masked_step_matches_single_step_and_restores_global_step() {
    use zero_core::{ModelConfig, Rng};
    use zero_model::Weights;
    use zero_train::{flatten_weights, Trainer};

    let cfg =
        ModelConfig::from_toml_str(include_str!("../../../configs/model/0z-tiny.toml")).unwrap();
    let mut rng = Rng::new(11);
    let w = Weights::random(&cfg, &mut rng);
    let opt_cfg = AdamWConfig {
        lr: 0.01,
        weight_decay: 0.0,
        ..AdamWConfig::default()
    };
    let mut single = Trainer::new(cfg.clone(), w.clone(), opt_cfg.clone());
    let mut batched = Trainer::new(cfg.clone(), w, opt_cfg);

    let input = [1u32, 2, 3, 4, 5, 6, 7, 8];
    let targets = [2u32, 3, 4, 5, 6, 7, 8, 9];
    let mask = [0.0f32, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0];
    let s1 = single.train_step_masked(&input, &targets, Some(&mask));
    // Same sample twice: token-weighted mean gradient equals the single-sample
    // gradient, so the update must match.
    let s2 = batched.train_batch_masked(&[
        (&input, &targets, Some(&mask)),
        (&input, &targets, Some(&mask)),
    ]);
    assert!(
        (s1.loss - s2.loss).abs() < 1e-5,
        "{} vs {}",
        s1.loss,
        s2.loss
    );
    assert!(
        (s1.grad_norm - s2.grad_norm).abs() < 1e-4,
        "{} vs {}",
        s1.grad_norm,
        s2.grad_norm
    );
    assert_eq!(s1.tokens * 2, s2.tokens);
    assert_eq!(single.steps, 1);
    assert_eq!(batched.steps, 1);
    let p1 = flatten_weights(&single.weights, &cfg);
    let p2 = flatten_weights(&batched.weights, &cfg);
    for (a, b) in p1.iter().zip(&p2) {
        for (x, y) in a.data.iter().zip(&b.data) {
            assert!((x - y).abs() < 1e-5, "param {} mismatch", a.name);
        }
    }

    // Optimizer sidecar resume restores the trainer's global step so LR
    // schedules continue instead of rewinding.
    let state = single.optimizer_state();
    let fresh_cfg =
        ModelConfig::from_toml_str(include_str!("../../../configs/model/0z-tiny.toml")).unwrap();
    let mut fresh = Trainer::new(fresh_cfg, single.weights.clone(), AdamWConfig::default());
    fresh.load_optimizer_state(&state).unwrap();
    assert_eq!(fresh.steps, 1);
}
