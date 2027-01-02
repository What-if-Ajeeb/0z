use super::*;

const TINY: &str = include_str!("../../../configs/model/0z-demo.toml");

#[test]
fn rejects_zero_and_overflowing_dimensions() {
    let base = ModelConfig::from_toml_str(TINY).unwrap();
    for mutate in [
        |c: &mut ModelConfig| c.vocab_size = 0,
        |c: &mut ModelConfig| c.n_kv_heads = 0,
        |c: &mut ModelConfig| c.head_dim = 0,
        |c: &mut ModelConfig| c.context_len = 0,
        |c: &mut ModelConfig| c.expert_dim = 0,
    ] {
        let mut c = base.clone();
        mutate(&mut c);
        assert!(c.validate().is_err());
    }
    let err = ModelConfig::from_toml_str(
        "[model]\nvocab_size = 99999999999\nd_model = 64\nn_q_heads = 4\nn_kv_heads = 2\nhead_dim=16\nunique_blocks=2\nloops=2\nexpert_dim=32\nshared_experts=1\nrouted_experts=4\ntop_k=2\ncontext_len=128\ntie_embeddings=true\n",
    )
    .unwrap_err();
    assert!(err.to_string().contains("vocab_size"));
    let mut c = base;
    c.init_std = f32::NAN;
    assert!(c.validate().is_err());
}
