use std::path::PathBuf;

use zero_core::{ModelConfig, Rng};
use zero_infer::{Engine, SamplerConfig};
use zero_model::{Model, Weights};

fn tiny_model(seed: u64) -> Model {
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../configs/model/0z-tiny.toml");
    let cfg = ModelConfig::from_toml_str(&std::fs::read_to_string(p).unwrap()).unwrap();
    let mut rng = Rng::new(seed);
    let weights = Weights::random(&cfg, &mut rng);
    Model::new(cfg, weights)
}

#[test]
fn paged_engine_generation_matches_contiguous() {
    let greedy = SamplerConfig {
        temperature: 0.0,
        top_k: 0,
        top_p: 1.0,
        repetition_penalty: 1.0,
        seed: 7,
    };
    let mut e1 = Engine::new(tiny_model(31), greedy.clone());
    let mut e2 = Engine::new_paged(tiny_model(31), greedy, 4);
    let out1 = e1.generate(&[1, 2, 3, 4, 5], 12, None, |_| {}).unwrap();
    let out2 = e2.generate(&[1, 2, 3, 4, 5], 12, None, |_| {}).unwrap();
    assert_eq!(out1, out2);
}

#[test]
fn paged_engine_respects_context_limit() {
    let greedy = SamplerConfig {
        temperature: 0.0,
        top_k: 0,
        top_p: 1.0,
        repetition_penalty: 1.0,
        seed: 7,
    };
    let mut e = Engine::new_paged(tiny_model(3), greedy, 16);
    let max_seq = e.model.cfg.context_len;
    let out = e.generate(&[1], max_seq + 20, None, |_| {}).unwrap();
    assert_eq!(out.len(), max_seq - 1);
}
