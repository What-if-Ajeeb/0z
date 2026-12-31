use super::*;

#[test]
fn optimizer_state_roundtrip_restores_moments_and_step() {
    let cfg = AdamWConfig {
        lr: 0.01,
        weight_decay: 0.0,
        ..AdamWConfig::default()
    };
    let mut opt = AdamW::new(cfg.clone());
    let mut p1 = vec![vec![1.0, 2.0], vec![0.5]];
    let g1 = vec![vec![0.1, -0.2], vec![0.3]];
    opt.step(&mut p1, &g1);
    assert_eq!(opt.step_count, 1);

    let bytes = opt.state_bytes();
    let mut restored = AdamW::new(cfg);
    restored.load_state_bytes(&bytes, &[2, 1]).unwrap();
    assert_eq!(restored.step_count, 1);

    let mut p2 = p1.clone();
    let g2 = vec![vec![-0.05, 0.15], vec![0.2]];
    opt.step(&mut p1, &g2);
    restored.step(&mut p2, &g2);
    assert_eq!(opt.step_count, 2);
    assert_eq!(restored.step_count, 2);
    for (v1, v2) in p1.iter().zip(p2.iter()) {
        for (a, b) in v1.iter().zip(v2.iter()) {
            assert!((a - b).abs() < 1e-7);
        }
    }
    assert!(restored.load_state_bytes(&bytes, &[2, 2]).is_err());
}
