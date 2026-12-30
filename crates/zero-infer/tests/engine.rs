use std::path::PathBuf;

use zero_core::{ModelConfig, Rng};
use zero_infer::{sample, Engine, SamplerConfig};
use zero_model::{Model, Weights};

fn tiny_engine(sampler: SamplerConfig) -> Engine {
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../configs/model/0z-tiny.toml");
    let cfg = ModelConfig::from_toml_str(&std::fs::read_to_string(p).unwrap()).unwrap();
    let mut rng = Rng::new(11);
    let weights = Weights::random(&cfg, &mut rng);
    Engine::new(Model::new(cfg, weights), sampler)
}

fn greedy() -> SamplerConfig {
    SamplerConfig { temperature: 0.0, top_k: 0, top_p: 1.0, repetition_penalty: 1.0, seed: 42 }
}

#[test]
fn sampler_greedy_and_topk() {
    let logits = [0.1, 5.0, 0.2, 3.0];
    let mut rng = Rng::new(1);
    let cfg = greedy();
    assert_eq!(sample(&logits, &[], &cfg, &mut rng), 1);

    let cfg = SamplerConfig { temperature: 1.0, top_k: 1, top_p: 1.0, repetition_penalty: 1.0, seed: 42 };
    for _ in 0..20 {
        assert_eq!(sample(&logits, &[], &cfg, &mut rng), 1);
    }
}

#[test]
fn sampler_repetition_penalty_changes_choice() {
    let logits = [0.0, 8.0, 7.0];
    let mut rng = Rng::new(1);
    let cfg = SamplerConfig { temperature: 0.0, top_k: 0, top_p: 1.0, repetition_penalty: 2.0, seed: 42 };
    // Token 1 is penalized: 8 / 2 = 4 < 7, so token 2 wins.
    assert_eq!(sample(&logits, &[1], &cfg, &mut rng), 2);
    assert_eq!(sample(&logits, &[], &cfg, &mut rng), 1);
}

#[test]
fn generate_is_deterministic_for_seed() {
    let s = SamplerConfig { temperature: 0.8, top_k: 10, top_p: 0.9, repetition_penalty: 1.1, seed: 123 };
    let mut e1 = tiny_engine(s.clone());
    let mut e2 = tiny_engine(s);
    let out1 = e1.generate(&[1, 2, 3], 8, None, |_| {}).unwrap();
    let out2 = e2.generate(&[1, 2, 3], 8, None, |_| {}).unwrap();
    assert_eq!(out1, out2);
    assert_eq!(out1.len(), 8);
}

#[test]
fn generate_respects_max_new_and_eos() {
    let mut e = tiny_engine(greedy());
    let out = e.generate(&[4, 5], 5, None, |_| {}).unwrap();
    assert_eq!(out.len(), 5);

    // Greedy generation is deterministic: find first token, then force EOS.
    let first = out[0];
    let out_eos = e.generate(&[4, 5], 10, Some(first), |_| {}).unwrap();
    assert_eq!(out_eos, vec![first]);
}

#[test]
fn generate_stops_at_context_limit() {
    let mut e = tiny_engine(greedy());
    let max_seq = e.model.cfg.context_len;
    let out = e.generate(&[1], max_seq + 50, None, |_| {}).unwrap();
    assert_eq!(out.len(), max_seq - 1);
}

#[test]
fn streaming_callback_matches_output() {
    let mut e = tiny_engine(greedy());
    let mut streamed = Vec::new();
    let out = e.generate(&[2, 3], 6, None, |t| streamed.push(t)).unwrap();
    assert_eq!(streamed, out);
}
