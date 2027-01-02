use std::path::PathBuf;

use zero_core::{ModelConfig, Rng};
use zero_format::{ModelFile, ModelWriter};
use zero_model::{KvCache, KvError, KvStore, Model, ModelError, Weights};

fn load_tiny() -> ModelConfig {
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../configs/model/0z-demo.toml");
    ModelConfig::from_toml_str(&std::fs::read_to_string(p).unwrap()).unwrap()
}

fn tiny_model(seed: u64) -> (Model, Weights) {
    let cfg = load_tiny();
    let mut rng = Rng::new(seed);
    let weights = Weights::random(&cfg, &mut rng);
    (Model::new(cfg, weights.clone()), weights)
}

#[test]
fn forward_shapes_and_finite() {
    let (model, _) = tiny_model(1);
    let mut cache = KvCache::with_capacity(&model.cfg, 16);
    let logits = model.forward_token(3, &mut cache, 0).unwrap();
    assert_eq!(logits.len(), model.cfg.vocab_size as usize);
    assert!(logits.iter().all(|v| v.is_finite()));
    // KV cache was written for every unique block.
    for layer in 0..model.cfg.effective_depth() {
        assert!(cache
            .keys(layer)
            .iter()
            .take(cache.kv_dim())
            .any(|&v| v != 0.0));
    }
}

#[test]
fn forward_is_deterministic() {
    let (m1, _) = tiny_model(7);
    let (m2, _) = tiny_model(7);
    let mut c1 = KvCache::with_capacity(&m1.cfg, 16);
    let mut c2 = KvCache::with_capacity(&m2.cfg, 16);
    for (pos, tok) in [5u32, 9, 11].iter().enumerate() {
        let l1 = m1.forward_token(*tok, &mut c1, pos).unwrap();
        let l2 = m2.forward_token(*tok, &mut c2, pos).unwrap();
        assert_eq!(l1, l2);
    }
}

#[test]
fn context_overflow_is_reported() {
    let (model, _) = tiny_model(1);
    let mut cache = KvCache::with_capacity(&model.cfg, 2);
    assert!(model.forward_token(1, &mut cache, 0).is_ok());
    assert!(model.forward_token(1, &mut cache, 1).is_ok());
    let err = model.forward_token(1, &mut cache, 2).unwrap_err();
    assert!(matches!(
        err,
        ModelError::ContextOverflow { pos: 2, max_seq: 2 }
    ));
    assert!(matches!(
        model.forward_token(9999, &mut cache, 0),
        Err(ModelError::InvalidToken { .. })
    ));
}

#[test]
fn weights_0z_roundtrip_preserves_logits() {
    let (model, weights) = tiny_model(3);
    let cfg = model.cfg.clone();
    let writer: ModelWriter = weights.to_model_writer(&cfg, &cfg.to_toml());
    let bytes = writer.finish().unwrap();
    let file = ModelFile::parse(&bytes).unwrap();
    let cfg2 = ModelConfig::from_toml_str(&file.config).unwrap();
    let loaded = Weights::from_model_file_with_config(&file, &cfg2).unwrap();
    let m2 = Model::new(cfg2, loaded);

    let mut c1 = KvCache::with_capacity(&model.cfg, 8);
    let mut c2 = KvCache::with_capacity(&m2.cfg, 8);
    for (pos, tok) in [1u32, 2, 3].iter().enumerate() {
        let l1 = model.forward_token(*tok, &mut c1, pos).unwrap();
        let l2 = m2.forward_token(*tok, &mut c2, pos).unwrap();
        assert_eq!(l1, l2);
    }
}

#[test]
fn forward_token_logits_match_pre_scratch_reuse_golden() {
    let (model, _) = tiny_model(11);
    let mut cache = KvCache::with_capacity(&model.cfg, 16);
    let mut hash: u64 = 0xcbf29ce484222325;
    let mut first: Vec<u32> = Vec::new();
    for (pos, tok) in [5u32, 9, 11].iter().enumerate() {
        let logits = model.forward_token(*tok, &mut cache, pos).unwrap();
        if pos == 0 {
            first = logits.iter().take(8).map(|x| x.to_bits()).collect();
        }
        for v in &logits {
            hash ^= v.to_bits() as u64;
            hash = hash.wrapping_mul(0x100000001b3);
        }
    }
    // Captured from the pre-scratch-reuse implementation for demo_model(11).
    assert_eq!(hash, 0x5ac2d019e82fa3b8);
    assert_eq!(
        first,
        vec![
            3191791026, 1038054193, 3186620735, 1038525566, 1000619300, 1067641636, 3188184575,
            3175859996
        ]
    );
}

#[test]
fn weight_count_matches_param_formula() {
    let cfg = load_tiny();
    let mut rng = Rng::new(5);
    let weights = Weights::random(&cfg, &mut rng);
    let p = cfg.param_count();
    // param_count includes embed + attn + experts + router + norms +
    // loop embeddings; the actual stored tensor element count must match.
    assert_eq!(weights.numel() as u64, p.total);
    assert_eq!(
        p.norms + p.loop_embedding,
        cfg.d_model as u64 * (2 * cfg.unique_blocks as u64 + 1 + cfg.loops as u64)
    );
    assert_eq!(p.head, 0, "tiny config ties embeddings");

    // Untied LM heads are separate stored tensors and must also be counted.
    let mut untied = cfg.clone();
    untied.tie_embeddings = false;
    let mut rng = Rng::new(6);
    let untied_weights = Weights::random(&untied, &mut rng);
    let untied_p = untied.param_count();
    assert_eq!(untied_weights.numel() as u64, untied_p.total);
    assert_eq!(
        untied_p.total - p.total,
        cfg.vocab_size as u64 * cfg.d_model as u64
    );
    assert_eq!(untied_p.head, cfg.vocab_size as u64 * cfg.d_model as u64);
}

#[test]
fn missing_tensor_is_reported() {
    let cfg = load_tiny();
    let writer = ModelWriter::new(cfg.to_toml());
    let file = ModelFile::parse(&writer.finish().unwrap()).unwrap();
    assert!(matches!(
        Weights::from_model_file_with_config(&file, &cfg),
        Err(ModelError::MissingTensor(_))
    ));
}

#[test]
fn try_to_model_writer_reports_missing_untied_head() {
    let mut cfg = load_tiny();
    cfg.tie_embeddings = true;
    let mut rng = Rng::new(42);
    let weights = Weights::random(&cfg, &mut rng);
    assert!(weights.head.is_none());
    let mut untied = cfg.clone();
    untied.tie_embeddings = false;
    assert!(matches!(
        weights.try_to_model_writer(&untied, &untied.to_toml()),
        Err(ModelError::MissingTensor(_))
    ));
}

struct FailingStoreCache {
    inner: KvCache,
    fail_at_call: usize,
    store_calls: usize,
    fail_key_layer: Option<usize>,
    fail_value_layer: Option<usize>,
}

impl FailingStoreCache {
    fn new(inner: KvCache, fail_at_call: usize) -> Self {
        Self {
            inner,
            fail_at_call,
            store_calls: 0,
            fail_key_layer: None,
            fail_value_layer: None,
        }
    }

    fn with_key_read_failure(inner: KvCache, layer: usize) -> Self {
        Self {
            inner,
            fail_at_call: usize::MAX,
            store_calls: 0,
            fail_key_layer: Some(layer),
            fail_value_layer: None,
        }
    }

    fn with_value_read_failure(inner: KvCache, layer: usize) -> Self {
        Self {
            inner,
            fail_at_call: usize::MAX,
            store_calls: 0,
            fail_key_layer: None,
            fail_value_layer: Some(layer),
        }
    }
}

impl KvStore for FailingStoreCache {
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
        self.inner.try_set_cached_len(len)
    }

    fn kv_dim(&self) -> usize {
        self.inner.kv_dim()
    }

    fn try_store(&mut self, layer: usize, pos: usize, k: &[f32], v: &[f32]) -> Result<(), KvError> {
        let call = self.store_calls;
        self.store_calls += 1;
        if call == self.fail_at_call {
            return Err(KvError::AllocationFailed);
        }
        self.inner.try_store(layer, pos, k, v)
    }

    fn try_key_at(&self, layer: usize, pos: usize) -> Result<&[f32], KvError> {
        if self.fail_key_layer == Some(layer) {
            return Err(KvError::Unwritten { layer, pos });
        }
        KvStore::try_key_at(&self.inner, layer, pos)
    }

    fn try_value_at(&self, layer: usize, pos: usize) -> Result<&[f32], KvError> {
        if self.fail_value_layer == Some(layer) {
            return Err(KvError::Unwritten { layer, pos });
        }
        KvStore::try_value_at(&self.inner, layer, pos)
    }

    fn reset(&mut self) {
        self.inner.reset();
    }
}

#[test]
fn forward_token_propagates_kv_store_failure() {
    let (model, _) = tiny_model(31);
    let inner = KvCache::with_capacity(&model.cfg, 16);
    let mut cache = FailingStoreCache::new(inner, 0);
    let err = model.forward_token(3, &mut cache, 0).unwrap_err();
    assert!(matches!(err, ModelError::Kv(KvError::AllocationFailed)));
    assert!(err.to_string().contains("allocation"));
    assert_eq!(cache.written_len(), 0);
    assert_eq!(cache.cached_len(), 0);
}

#[test]
fn forward_token_no_logits_propagates_kv_store_failure() {
    let (model, _) = tiny_model(32);
    let inner = KvCache::with_capacity(&model.cfg, 16);
    let mut cache = FailingStoreCache::new(inner, 0);
    let err = model.forward_token_no_logits(3, &mut cache, 0).unwrap_err();
    assert!(matches!(err, ModelError::Kv(KvError::AllocationFailed)));
    assert_eq!(cache.written_len(), 0);
    assert_eq!(cache.cached_len(), 0);
}

#[test]
fn forward_token_propagates_kv_key_read_failure() {
    let (model, _) = tiny_model(33);
    let inner = KvCache::with_capacity(&model.cfg, 16);
    let mut cache = FailingStoreCache::with_key_read_failure(inner, 0);
    let err = model.forward_token(3, &mut cache, 0).unwrap_err();
    assert!(matches!(
        err,
        ModelError::Kv(KvError::Unwritten { layer: 0, pos: 0 })
    ));
}

#[test]
fn forward_token_no_logits_propagates_kv_value_read_failure() {
    let (model, _) = tiny_model(34);
    let inner = KvCache::with_capacity(&model.cfg, 16);
    let mut cache = FailingStoreCache::with_value_read_failure(inner, 0);
    let err = model.forward_token_no_logits(3, &mut cache, 0).unwrap_err();
    assert!(matches!(
        err,
        ModelError::Kv(KvError::Unwritten { layer: 0, pos: 0 })
    ));
}
