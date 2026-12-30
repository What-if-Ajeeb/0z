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
    let mut cfg = AdamWConfig { lr: 0.0, weight_decay: 0.0, grad_clip: 1.0, ..AdamWConfig::default() };
    cfg.lr = 0.0;
    let mut opt = AdamW::new(cfg);
    let norm = opt.step(&mut params, &grads);
    assert!((norm - 5.0).abs() < 1e-5);
    assert_eq!(params[0], vec![0.0, 0.0], "lr=0 must leave params unchanged");
}
