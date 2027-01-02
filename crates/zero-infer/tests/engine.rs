use std::cell::Cell;
use std::path::PathBuf;

use zero_core::{ModelConfig, Rng};
use zero_infer::{sample, Engine, SamplerConfig};
use zero_model::{KvCache, KvError, KvStore, Model, ModelError, Weights};

fn tiny_model() -> Model {
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../configs/model/0z-demo.toml");
    let cfg = ModelConfig::from_toml_str(&std::fs::read_to_string(p).unwrap()).unwrap();
    let mut rng = Rng::new(11);
    let weights = Weights::random(&cfg, &mut rng);
    Model::new(cfg, weights)
}

fn tiny_engine(sampler: SamplerConfig) -> Engine {
    Engine::new(tiny_model(), sampler)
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

enum FailMode {
    Store(usize),
    SetLen(usize),
    KeyRead(usize),
    ValueRead(usize),
}

struct FailingKvStore {
    inner: KvCache,
    fail: FailMode,
    store_calls: usize,
    set_len_calls: usize,
    key_read_calls: Cell<usize>,
    value_read_calls: Cell<usize>,
}

impl FailingKvStore {
    fn new(inner: KvCache, fail: FailMode) -> Self {
        Self {
            inner,
            fail,
            store_calls: 0,
            set_len_calls: 0,
            key_read_calls: Cell::new(0),
            value_read_calls: Cell::new(0),
        }
    }
}

impl KvStore for FailingKvStore {
    fn max_seq(&self) -> usize {
        self.inner.max_seq()
    }

    fn cached_len(&self) -> usize {
        self.inner.cached_len()
    }

    fn written_len(&self) -> usize {
        self.inner.written_len()
    }

    fn try_set_cached_len(&mut self, len: usize) -> Result<(), KvError> {
        let call = self.set_len_calls;
        self.set_len_calls += 1;
        if matches!(self.fail, FailMode::SetLen(i) if i == call) {
            return Err(KvError::CapacityExceeded {
                requested: len,
                max: self.inner.max_seq(),
            });
        }
        self.inner.try_set_cached_len(len)
    }

    fn kv_dim(&self) -> usize {
        self.inner.kv_dim()
    }

    fn try_store(&mut self, layer: usize, pos: usize, k: &[f32], v: &[f32]) -> Result<(), KvError> {
        let call = self.store_calls;
        self.store_calls += 1;
        if matches!(self.fail, FailMode::Store(i) if i == call) {
            return Err(KvError::AllocationFailed);
        }
        self.inner.try_store(layer, pos, k, v)
    }

    fn try_key_at(&self, layer: usize, pos: usize) -> Result<&[f32], KvError> {
        let call = self.key_read_calls.get();
        self.key_read_calls.set(call + 1);
        if matches!(self.fail, FailMode::KeyRead(i) if i == call) {
            return Err(KvError::Unwritten { layer, pos });
        }
        KvStore::try_key_at(&self.inner, layer, pos)
    }

    fn try_value_at(&self, layer: usize, pos: usize) -> Result<&[f32], KvError> {
        let call = self.value_read_calls.get();
        self.value_read_calls.set(call + 1);
        if matches!(self.fail, FailMode::ValueRead(i) if i == call) {
            return Err(KvError::Unwritten { layer, pos });
        }
        KvStore::try_value_at(&self.inner, layer, pos)
    }

    fn reset(&mut self) {
        self.inner.reset();
    }
}

#[test]
fn engine_generation_propagates_store_failure_before_callback() {
    let model = tiny_model();
    let cache = KvCache::with_capacity(&model.cfg, 16);
    let store = FailingKvStore::new(cache, FailMode::Store(0));
    let mut engine = Engine::with_cache(model, greedy(), store);
    let mut streamed = Vec::new();
    let err = engine
        .generate(&[1, 2], 4, None, |tok| streamed.push(tok))
        .unwrap_err();
    assert!(matches!(err, ModelError::Kv(KvError::AllocationFailed)));
    assert!(
        streamed.is_empty(),
        "no token may be emitted after prefill failure"
    );
}

#[test]
fn engine_generation_stops_callbacks_after_step_store_failure() {
    let model = tiny_model();
    let depth = model.cfg.effective_depth();
    let cache = KvCache::with_capacity(&model.cfg, 16);
    // Prefill of one prompt token performs `depth` successful stores; the
    // next store is the first decode step after token 0 is emitted.
    let store = FailingKvStore::new(cache, FailMode::Store(depth));
    let mut engine = Engine::with_cache(model, greedy(), store);
    let mut streamed = Vec::new();
    let err = engine
        .generate(&[4], 3, None, |tok| streamed.push(tok))
        .unwrap_err();
    assert!(matches!(err, ModelError::Kv(KvError::AllocationFailed)));
    assert_eq!(
        streamed.len(),
        1,
        "only the token produced before the failed step may be emitted"
    );
}

#[test]
fn engine_generation_propagates_set_cached_len_failure() {
    // Failure during prefill: no callback.
    let model = tiny_model();
    let cache = KvCache::with_capacity(&model.cfg, 16);
    let store = FailingKvStore::new(cache, FailMode::SetLen(0));
    let mut engine = Engine::with_cache(model, greedy(), store);
    let mut streamed = Vec::new();
    let err = engine
        .generate(&[1], 3, None, |tok| streamed.push(tok))
        .unwrap_err();
    assert!(matches!(
        err,
        ModelError::Kv(KvError::CapacityExceeded { .. })
    ));
    assert!(streamed.is_empty());

    // Failure during the decode step's cached-length advance: token 0 was
    // emitted, token 1 must not be emitted.
    let model = tiny_model();
    let cache = KvCache::with_capacity(&model.cfg, 16);
    let store = FailingKvStore::new(cache, FailMode::SetLen(1));
    let mut engine = Engine::with_cache(model, greedy(), store);
    let mut streamed = Vec::new();
    let err = engine
        .generate(&[4], 3, None, |tok| streamed.push(tok))
        .unwrap_err();
    assert!(matches!(
        err,
        ModelError::Kv(KvError::CapacityExceeded { .. })
    ));
    assert_eq!(streamed.len(), 1);
}

#[test]
fn engine_generation_propagates_key_read_failure_before_callback() {
    let model = tiny_model();
    let cache = KvCache::with_capacity(&model.cfg, 16);
    let store = FailingKvStore::new(cache, FailMode::KeyRead(0));
    let mut engine = Engine::with_cache(model, greedy(), store);
    let mut streamed = Vec::new();
    let err = engine
        .generate(&[1], 3, None, |tok| streamed.push(tok))
        .unwrap_err();
    assert!(matches!(
        err,
        ModelError::Kv(KvError::Unwritten { layer: 0, pos: 0 })
    ));
    assert!(streamed.is_empty());
}

#[test]
fn engine_generation_propagates_value_read_failure_before_callback() {
    let model = tiny_model();
    let cache = KvCache::with_capacity(&model.cfg, 16);
    let store = FailingKvStore::new(cache, FailMode::ValueRead(0));
    let mut engine = Engine::with_cache(model, greedy(), store);
    let mut streamed = Vec::new();
    let err = engine
        .generate(&[1], 3, None, |tok| streamed.push(tok))
        .unwrap_err();
    assert!(matches!(
        err,
        ModelError::Kv(KvError::Unwritten { layer: 0, pos: 0 })
    ));
    assert!(streamed.is_empty());
}

#[test]
fn engine_generation_stops_callbacks_after_step_key_read_failure() {
    let model = tiny_model();
    let reads_per_token = model.cfg.effective_depth() * model.cfg.n_q_heads;
    let cache = KvCache::with_capacity(&model.cfg, 16);
    // Prefill of one prompt token reads `reads_per_token` keys; the next key
    // read is the first decode step after token 0 was emitted.
    let store = FailingKvStore::new(cache, FailMode::KeyRead(reads_per_token));
    let mut engine = Engine::with_cache(model, greedy(), store);
    let mut streamed = Vec::new();
    let err = engine
        .generate(&[4], 3, None, |tok| streamed.push(tok))
        .unwrap_err();
    assert!(matches!(
        err,
        ModelError::Kv(KvError::Unwritten { layer: 0, pos: 0 })
    ));
    assert_eq!(
        streamed.len(),
        1,
        "only the token produced before the failed step may be emitted"
    );
}

#[test]
fn sample_with_scratch_matches_sample_for_many_configs() {
    use zero_core::Rng;
    use zero_infer::{sample_with_scratch, SampleScratch};

    let vocab = 64usize;
    let mut logits_rng = Rng::new(0x1234_5678);
    let logits: Vec<f32> = (0..vocab)
        .map(|i| {
            if i % 9 == 0 {
                0.0
            } else {
                logits_rng.next_f32() * 4.0 - 2.0
            }
        })
        .collect();
    let configs = [
        SamplerConfig {
            temperature: 0.0,
            top_k: 0,
            top_p: 1.0,
            repetition_penalty: 1.0,
            seed: 1,
        },
        SamplerConfig {
            temperature: 0.0,
            top_k: 0,
            top_p: 1.0,
            repetition_penalty: 1.5,
            seed: 2,
        },
        SamplerConfig {
            temperature: 0.8,
            top_k: 10,
            top_p: 0.9,
            repetition_penalty: 1.2,
            seed: 3,
        },
        SamplerConfig {
            temperature: 1.1,
            top_k: 0,
            top_p: 0.75,
            repetition_penalty: 1.0,
            seed: 4,
        },
        SamplerConfig {
            temperature: 0.6,
            top_k: 5,
            top_p: 1.0,
            repetition_penalty: 1.0,
            seed: 5,
        },
    ];
    for cfg in configs {
        let mut r1 = Rng::new(cfg.seed);
        let mut r2 = Rng::new(cfg.seed);
        let mut scratch = SampleScratch::new(vocab);
        for step in 0..24usize {
            let recent: Vec<u32> = (0..(step % 9))
                .map(|i| ((i * 13 + step * 7) % vocab) as u32)
                .collect();
            let expected = sample(&logits, &recent, &cfg, &mut r1);
            let actual = sample_with_scratch(&logits, &recent, &cfg, &mut r2, &mut scratch);
            assert_eq!(
                actual, expected,
                "step {step} mismatch for seed {} temp {} top_k {} top_p {} rep {}",
                cfg.seed, cfg.temperature, cfg.top_k, cfg.top_p, cfg.repetition_penalty
            );
        }
        assert_eq!(r1.next_u64(), r2.next_u64());
    }
}
