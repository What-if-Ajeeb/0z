use std::path::PathBuf;

use zero_core::{ModelConfig, Rng};
use zero_infer::{sample, Engine, SamplerConfig};
use zero_model::{KvStore, Model, Weights};

fn tiny_engine(sampler: SamplerConfig) -> Engine {
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../configs/model/0z-tiny.toml");
    let cfg = ModelConfig::from_toml_str(&std::fs::read_to_string(p).unwrap()).unwrap();
    let mut rng = Rng::new(11);
    let weights = Weights::random(&cfg, &mut rng);
    Engine::new(Model::new(cfg, weights), sampler)
}

fn greedy() -> SamplerConfig {
    SamplerConfig {
        temperature: 0.0,
        top_k: 0,
        top_p: 1.0,
        repetition_penalty: 1.0,
        seed: 42,
    }
}

#[test]
fn sampler_greedy_and_topk() {
    let logits = [0.1, 5.0, 0.2, 3.0];
    let mut rng = Rng::new(1);
    let cfg = greedy();
    assert_eq!(sample(&logits, &[], &cfg, &mut rng), 1);

    let cfg = SamplerConfig {
        temperature: 1.0,
        top_k: 1,
        top_p: 1.0,
        repetition_penalty: 1.0,
        seed: 42,
    };
    for _ in 0..20 {
        assert_eq!(sample(&logits, &[], &cfg, &mut rng), 1);
    }
}

#[test]
fn sampler_repetition_penalty_changes_choice() {
    let logits = [0.0, 8.0, 7.0];
    let mut rng = Rng::new(1);
    let cfg = SamplerConfig {
        temperature: 0.0,
        top_k: 0,
        top_p: 1.0,
        repetition_penalty: 2.0,
        seed: 42,
    };
    // Token 1 is penalized: 8 / 2 = 4 < 7, so token 2 wins.
    assert_eq!(sample(&logits, &[1], &cfg, &mut rng), 2);
    assert_eq!(sample(&logits, &[], &cfg, &mut rng), 1);
}

#[test]
fn generate_is_deterministic_for_seed() {
    let s = SamplerConfig {
        temperature: 0.8,
        top_k: 10,
        top_p: 0.9,
        repetition_penalty: 1.1,
        seed: 123,
    };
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

#[test]
fn sampler_repetition_penalty_dedups_duplicate_recent_tokens() {
    let logits = [0.0, 8.0, 2.0];
    let mut rng = Rng::new(1);
    let cfg = SamplerConfig {
        temperature: 0.0,
        top_k: 0,
        top_p: 1.0,
        repetition_penalty: 2.0,
        seed: 42,
    };
    // Penalizing token 1 once gives 4.0 > 2.0 -> token 1; penalizing once per
    // duplicate occurrence would give 0.5 < 2.0 -> token 2.
    assert_eq!(sample(&logits, &[1, 1, 1, 1], &cfg, &mut rng), 1);
}

#[test]
fn generate_max_new_zero_returns_empty_without_prefill() {
    let mut e = tiny_engine(greedy());
    let out = e.generate(&[4, 5], 0, None, |_| {}).unwrap();
    assert!(out.is_empty());
    assert_eq!(e.cache.cached_len(), 0);
}

#[test]
fn empty_prompt_generates_from_bos_not_nul() {
    let mut a = tiny_engine(greedy());
    let mut b = tiny_engine(greedy());
    let from_empty = a.generate(&[], 6, None, |_| {}).unwrap();
    let from_bos = b.generate(&[256], 6, None, |_| {}).unwrap();
    assert_eq!(from_empty, from_bos);
}

#[test]
fn sampler_config_validation_rejects_bad_values() {
    assert!(greedy().validate().is_ok());
    let base = greedy();
    assert!(SamplerConfig {
        temperature: -0.1,
        ..base.clone()
    }
    .validate()
    .is_err());
    assert!(SamplerConfig {
        temperature: f32::NAN,
        ..base.clone()
    }
    .validate()
    .is_err());
    assert!(SamplerConfig {
        top_p: 0.0,
        ..base.clone()
    }
    .validate()
    .is_err());
    assert!(SamplerConfig {
        top_p: 1.5,
        ..base.clone()
    }
    .validate()
    .is_err());
    assert!(SamplerConfig {
        repetition_penalty: 0.0,
        ..base.clone()
    }
    .validate()
    .is_err());
    assert!(SamplerConfig {
        repetition_penalty: f32::INFINITY,
        ..base
    }
    .validate()
    .is_err());
}

#[test]
fn sampler_overrides_merge_with_base_config() {
    use zero_infer::SamplerOverrides;
    let base = SamplerConfig {
        temperature: 0.7,
        top_k: 40,
        top_p: 0.9,
        repetition_penalty: 1.1,
        seed: 7,
    };
    let ov = SamplerOverrides {
        temperature: Some(0.0),
        top_k: None,
        top_p: Some(1.0),
        repetition_penalty: None,
        seed: Some(99),
    };
    let merged = ov.apply(&base);
    assert_eq!(merged.temperature, 0.0);
    assert_eq!(merged.top_k, 40);
    assert_eq!(merged.top_p, 1.0);
    assert_eq!(merged.repetition_penalty, 1.1);
    assert_eq!(merged.seed, 99);
    assert!(ov == ov);
    assert!(!ov.is_empty());
    assert!(SamplerOverrides::default().is_empty());
}
