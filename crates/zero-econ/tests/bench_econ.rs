//! Tiny model end-to-end: bench an engine, serialize the report, parse it
//! back, then run the economics calculator on it.

use zero_core::{ModelConfig, Rng};
use zero_econ::{parse_json, BenchReport, Cluster, EconReport, Slo, Workload};
use zero_infer::{Engine, SamplerConfig};
use zero_model::{Model, Weights};

fn tiny_engine() -> Engine {
    let src = include_str!("../../../configs/model/0z-demo.toml");
    let cfg = ModelConfig::from_toml_str(src).unwrap();
    let mut rng = Rng::new(7);
    let weights = Weights::random(&cfg, &mut rng);
    Engine::new(Model::new(cfg, weights), SamplerConfig::default())
}

#[test]
fn bench_roundtrip_and_econ_on_tiny_model() {
    let mut engine = tiny_engine();
    let bench = BenchReport::run(&mut engine, 8, 4).unwrap();
    assert_eq!(bench.prompt_tokens, 8);
    assert_eq!(bench.decode_tokens, 4);
    assert!(bench.prefill_tokens_per_sec > 0.0);
    assert!(bench.decode_tokens_per_sec > 0.0);
    assert_eq!(bench.unique_blocks, 2);
    assert_eq!(bench.kv_bytes_per_token, 2.0 * 4.0 * 2.0 * 16.0 * 4.0);

    let json = bench.to_json().to_json_string();
    let parsed = parse_json(&json).unwrap();
    let back = BenchReport::from_json(&parsed).unwrap();
    assert_eq!(back.prompt_tokens, 8);
    assert!((back.prefill_tokens_per_sec - bench.prefill_tokens_per_sec).abs() < 1e-6);

    let econ = EconReport::analyze(
        &back,
        &Workload {
            prompt_tokens: 8,
            output_tokens: 4,
        },
        &Slo {
            ttft_ms: 1000.0,
            tpot_ms: 1000.0,
        },
        &Cluster {
            gpu_usd_per_hour: 2.0,
            gpus: 4,
            kv_bandwidth_gbps: 25.0,
            kv_latency_ms: 0.1,
        },
    )
    .unwrap();
    assert!(econ.cost_per_1m_output_tokens_usd.is_finite());
    assert!((econ.prefill_gpu_share + econ.decode_gpu_share - 1.0).abs() < 1e-9);
    assert_eq!(econ.disagg_raw_cost_ratio, 1.0);
    let text = econ.render_text();
    assert!(text.contains("cost:"));
    let econ_json = parse_json(&econ.to_json().to_json_string()).unwrap();
    assert_eq!(econ_json.get("kind").unwrap().as_str(), Some("0z.econ.v1"));
}

#[test]
fn bench_rejects_overflow_and_zero() {
    let mut engine = tiny_engine();
    assert!(BenchReport::run(&mut engine, 0, 4).is_err());
    assert!(BenchReport::run(&mut engine, 8, 0).is_err());
    // context_len is 256 for the demo config.
    assert!(BenchReport::run(&mut engine, 200, 100).is_err());
}
