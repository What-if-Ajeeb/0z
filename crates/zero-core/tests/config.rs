use std::path::PathBuf;

use zero_core::{ModelConfig, Rng};

fn config_path(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../configs/model")
        .join(name)
}

fn load(name: &str) -> ModelConfig {
    let src = std::fs::read_to_string(config_path(name)).unwrap();
    ModelConfig::from_toml_str(&src).unwrap()
}

#[test]
fn parses_0z_v0_1_5b() {
    let c = load("0z-v0-1.5b.toml");
    assert_eq!(c.d_model, 2048);
    assert_eq!(c.n_q_heads, 16);
    assert_eq!(c.n_kv_heads, 4);
    assert_eq!(c.head_dim, 128);
    assert_eq!(c.unique_blocks, 6);
    assert_eq!(c.loops, 2);
    assert_eq!(c.effective_depth(), 12);
    assert_eq!(c.shared_experts, 1);
    assert_eq!(c.routed_experts, 32);
    assert_eq!(c.top_k, 2);
    assert_eq!(c.expert_dim, 1024);
    assert!(c.tie_embeddings);

    let p = c.param_count();
    assert_eq!(
        p.total,
        p.embedding + p.attention + p.experts + p.router + p.norms + p.loop_embedding + p.head
    );
    assert_eq!(
        p.norms,
        (2 * c.d_model * c.unique_blocks + c.d_model) as u64
    );
    assert_eq!(p.loop_embedding, (c.d_model * c.loops) as u64);
    assert_eq!(p.head, 0, "0z-v0 ties embeddings");
    // Documented: ~1.41B total, ~274M active per pass.
    assert!(
        (1.38e9..1.46e9).contains(&(p.total as f64)),
        "total = {}",
        p.total
    );
    assert!(
        (260e6..290e6).contains(&(p.active_per_pass as f64)),
        "active = {}",
        p.active_per_pass
    );
    assert!(
        (1.24e9..1.26e9).contains(&(p.experts as f64)),
        "experts = {}",
        p.experts
    );
}

#[test]
fn parses_tiny_and_3b() {
    let tiny = load("0z-tiny.toml");
    assert_eq!(tiny.effective_depth(), 8);
    let tiny_params = tiny.param_count();
    assert_eq!(tiny_params.total, 100_290_816);
    assert!((100_000_000..=101_000_000).contains(&tiny_params.total));
    assert_eq!(tiny_params.active_per_pass, 62_542_080);

    let fixture = load("0z-demo.toml");
    assert_eq!(fixture.effective_depth(), 4);
    assert!(fixture.param_count().total < 1_000_000);

    let big = load("0z-v0-3b.toml");
    assert!(big.param_count().total > 2_000_000_000);
}

#[test]
fn rejects_bad_dimensions() {
    let mut c = load("0z-tiny.toml");
    c.d_model = 65;
    assert!(c.validate().is_err());
    let mut c = load("0z-tiny.toml");
    c.top_k = 99;
    assert!(c.validate().is_err());
}

#[test]
fn rejects_zero_shared_experts() {
    let mut c = load("0z-tiny.toml");
    c.shared_experts = 0;
    assert!(matches!(
        c.validate(),
        Err(zero_core::ConfigError::Invalid(_))
    ));
}

#[test]
fn rng_is_deterministic() {
    let mut a = Rng::new(42);
    let mut b = Rng::new(42);
    for _ in 0..100 {
        assert_eq!(a.next_u64(), b.next_u64());
    }
    let x = a.next_gaussian();
    let y = a.next_gaussian();
    assert!(x.is_finite() && y.is_finite());
    assert!((x * x + y * y).sqrt() < 10.0);
}
