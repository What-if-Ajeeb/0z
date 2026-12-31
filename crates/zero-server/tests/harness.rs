use std::path::PathBuf;
use std::process::Command;
use std::sync::Arc;

use zero_core::{ModelConfig, Rng};
use zero_econ::json::parse_json;
use zero_infer::SamplerConfig;
use zero_model::{Model, Weights};
use zero_server::http::{Server, ServerConfig};
use zero_server::scheduler::SchedulerConfig;
use zero_tokenizer::BpeVocab;

fn tiny_model(seed: u64) -> Model {
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../configs/model/0z-tiny.toml");
    let cfg = ModelConfig::from_toml_str(&std::fs::read_to_string(p).unwrap()).unwrap();
    let mut rng = Rng::new(seed);
    let weights = Weights::random(&cfg, &mut rng);
    Model::new(cfg, weights)
}

fn greedy(seed: u64) -> SamplerConfig {
    SamplerConfig {
        temperature: 0.0,
        top_k: 0,
        top_p: 1.0,
        repetition_penalty: 1.0,
        seed,
    }
}

#[test]
fn user_simulating_harness_binary_passes_against_server() {
    let handle = Server::start(
        "127.0.0.1:0",
        Arc::new(tiny_model(101)),
        Arc::new(BpeVocab::base()),
        greedy(101),
        SchedulerConfig {
            block_size: 4,
            max_active: 8,
            prefix_cache_entries: 16,
            prefix_cache_max_tokens: 4096,
            max_new_limit: 64,
        },
        ServerConfig::default(),
    )
    .unwrap();
    let base = format!("http://{}", handle.addr());
    let output = Command::new(env!("CARGO_BIN_EXE_0z-harness"))
        .args([
            "--base",
            &base,
            "--users",
            "2",
            "--requests",
            "2",
            "--prompt",
            "0z is a",
            "--max-tokens",
            "4",
            "--json",
        ])
        .output()
        .expect("run 0z-harness binary");
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        output.status.success(),
        "harness failed\nstdout:\n{stdout}\nstderr:\n{stderr}"
    );
    let report = parse_json(&stdout).expect("harness JSON report");
    assert_eq!(
        report.get("object").unwrap().as_str(),
        Some("0z.harness.v1")
    );
    assert_eq!(report.get("status").unwrap().as_str(), Some("pass"));
    assert_eq!(report.get("failed").unwrap().as_u64(), Some(0));
    assert_eq!(report.get("users").unwrap().as_u64(), Some(2));
    assert_eq!(report.get("completions").unwrap().as_u64(), Some(4));
    assert_eq!(report.get("stream_completions").unwrap().as_u64(), Some(2));
    assert_eq!(
        report
            .get("checks")
            .unwrap()
            .get("preflight_ok")
            .unwrap()
            .as_u64(),
        Some(3)
    );
    assert_eq!(
        report
            .get("checks")
            .unwrap()
            .get("health_ok")
            .unwrap()
            .as_u64(),
        Some(2)
    );
    assert_eq!(
        report
            .get("checks")
            .unwrap()
            .get("models_ok")
            .unwrap()
            .as_u64(),
        Some(2)
    );
    assert_eq!(
        report
            .get("checks")
            .unwrap()
            .get("tokenize_ok")
            .unwrap()
            .as_u64(),
        Some(2)
    );
    assert_eq!(
        report
            .get("checks")
            .unwrap()
            .get("chat_ok")
            .unwrap()
            .as_u64(),
        Some(2)
    );
    assert_eq!(report.get("tokens_generated").unwrap().as_u64(), Some(16));
    handle.shutdown();
}
