use std::io::{Read, Write};
use std::net::TcpStream;
use std::path::PathBuf;
use std::sync::Arc;

use zero_core::{ModelConfig, Rng};
use zero_econ::json::{parse_json, JsonValue};
use zero_infer::{Engine, SamplerConfig};
use zero_model::{Model, Weights};
use zero_server::http::{Server, ServerConfig};
use zero_server::DisaggRouter;
use zero_serve::{spawn_decode_service, spawn_prefill_service};
use zero_tokenizer::BpeVocab;

fn tiny_cfg() -> ModelConfig {
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../configs/model/0z-tiny.toml");
    ModelConfig::from_toml_str(&std::fs::read_to_string(p).unwrap()).unwrap()
}

fn tiny_model(seed: u64) -> Arc<Model> {
    let cfg = tiny_cfg();
    let mut rng = Rng::new(seed);
    let weights = Weights::random(&cfg, &mut rng);
    Arc::new(Model::new(cfg, weights))
}

fn greedy(seed: u64) -> SamplerConfig {
    SamplerConfig { temperature: 0.0, top_k: 0, top_p: 1.0, repetition_penalty: 1.0, seed }
}

fn http_json(
    addr: std::net::SocketAddr,
    method: &str,
    path: &str,
    body: Option<&str>,
) -> (u16, JsonValue) {
    let mut stream = TcpStream::connect(addr).unwrap();
    let body = body.unwrap_or("");
    let req = format!(
        "{method} {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
        body.len()
    );
    stream.write_all(req.as_bytes()).unwrap();
    let mut resp = String::new();
    stream.read_to_string(&mut resp).unwrap();
    let (head, body) = resp.split_once("\r\n\r\n").unwrap();
    let status = head.split_whitespace().nth(1).unwrap().parse::<u16>().unwrap();
    (status, parse_json(body).unwrap())
}

#[test]
fn http_router_dispatches_to_remote_prefill_and_decode_services() {
    let block_size = 4;
    let pre_svc =
        spawn_prefill_service("127.0.0.1:0", tiny_model(81), greedy(81), block_size).unwrap();
    let dec_svc =
        spawn_decode_service("127.0.0.1:0", tiny_model(81), greedy(81), block_size).unwrap();
    let router = Arc::new(DisaggRouter::new(pre_svc.addr(), dec_svc.addr()));
    let vocab = Arc::new(BpeVocab::base());
    let handle = Server::start_remote(
        "127.0.0.1:0",
        tiny_cfg(),
        vocab.clone(),
        Arc::clone(&router),
        block_size,
        ServerConfig::default(),
    )
    .unwrap();
    let addr = handle.addr();

    // Metadata comes from config even though the HTTP server holds no weights.
    let (status, models) = http_json(addr, "GET", "/v1/models", None);
    assert_eq!(status, 200);
    let data = models.get("data").unwrap().as_array().unwrap();
    assert_eq!(data[0].get("block_size").unwrap().as_u64(), Some(4));

    let prompt: Vec<u32> = vec![3, 1, 4, 1, 5, 9, 2, 6, 5, 3];
    let req = JsonValue::Object(vec![
        (
            "prompt_ids".into(),
            JsonValue::Array(prompt.iter().map(|&i| JsonValue::Number(i as f64)).collect()),
        ),
        ("max_tokens".into(), JsonValue::Number(10.0)),
        ("eos".into(), JsonValue::Null),
    ])
    .to_json_string();
    let (status, resp) = http_json(addr, "POST", "/v1/completions", Some(&req));
    assert_eq!(status, 200, "{resp:?}");
    let choice = &resp.get("choices").unwrap().as_array().unwrap()[0];
    let ids: Vec<u32> = choice
        .get("token_ids")
        .unwrap()
        .as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_u64().unwrap() as u32)
        .collect();
    let mut engine = Engine::new((*tiny_model(81)).clone(), greedy(81));
    let expected = engine.generate(&prompt, 10, None, |_| {}).unwrap();
    assert_eq!(ids, expected);

    // Stats reflect remote router accounting; prefix cache is not used in
    // router mode yet.
    let (status, stats) = http_json(addr, "GET", "/stats", None);
    assert_eq!(status, 200);
    assert_eq!(stats.get("admitted").unwrap().as_u64(), Some(1));
    assert_eq!(stats.get("completed").unwrap().as_u64(), Some(1));
    assert_eq!(stats.get("tokens_generated").unwrap().as_u64(), Some(10));
    assert_eq!(stats.get("prefix_hits").unwrap().as_u64(), Some(0));

    // Chat endpoint also works over remote workers.
    let chat_req = JsonValue::Object(vec![
        (
            "messages".into(),
            JsonValue::Array(vec![JsonValue::Object(vec![
                ("role".into(), JsonValue::String("user".into())),
                ("content".into(), JsonValue::String("hi".into())),
            ])]),
        ),
        ("max_tokens".into(), JsonValue::Number(4.0)),
        ("eos".into(), JsonValue::Null),
    ])
    .to_json_string();
    let (status, resp) = http_json(addr, "POST", "/v1/chat/completions", Some(&chat_req));
    assert_eq!(status, 200, "{resp:?}");
    assert_eq!(resp.get("object").unwrap().as_str(), Some("chat.completion"));
    let ids: Vec<u32> = resp.get("choices").unwrap().as_array().unwrap()[0]
        .get("token_ids")
        .unwrap()
        .as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_u64().unwrap() as u32)
        .collect();
    let prompt_ids = zero_tokenizer::encode("user: hi", &vocab);
    let mut engine = Engine::new((*tiny_model(81)).clone(), greedy(81));
    let expected = engine.generate(&prompt_ids, 4, None, |_| {}).unwrap();
    assert_eq!(ids, expected);

    // Out-of-vocab tokens are rejected at the HTTP layer (400) before RPC.
    let bad = r#"{"prompt_ids":[512],"max_tokens":2,"eos":null}"#;
    let (status, resp) = http_json(addr, "POST", "/v1/completions", Some(bad));
    assert_eq!(status, 400);
    assert!(resp.get("error").is_some());
    // A valid request still succeeds; empty prompt defaults to token 0.
    let empty = r#"{"prompt_ids":[],"max_tokens":2,"eos":null}"#;
    let (status, _) = http_json(addr, "POST", "/v1/completions", Some(empty));
    assert_eq!(status, 200);

    // Remote-side failure is counted by the router and returned as an error.
    assert!(router.generate(vec![512], 2, None).is_err());
    let stats = router.stats();
    assert_eq!(stats.completed, 3);
    assert_eq!(stats.failed, 1);

    // SSE on the remote router backend (tokens are buffered by decode RPC and
    // then streamed as events).
    let sse_req = r#"{"prompt_ids":[1,2,3,4,5],"max_tokens":4,"eos":null,"stream":true}"#;
    let mut stream = TcpStream::connect(addr).unwrap();
    let request = format!(
        "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: {}\r\n\r\n{}",
        sse_req.len(),
        sse_req
    );
    stream.write_all(request.as_bytes()).unwrap();
    let mut raw = String::new();
    stream.read_to_string(&mut raw).unwrap();
    assert!(raw.contains("text/event-stream"), "{raw}");
    assert!(raw.contains("data: [DONE]"), "{raw}");
    assert!(raw.contains("transfer-encoding: chunked") || raw.contains("Transfer-Encoding: chunked"));
    let scheduler_stats = router.stats();
    assert_eq!(scheduler_stats.completed, 4);
    assert_eq!(scheduler_stats.tokens_generated, 20);

    handle.shutdown();
    pre_svc.shutdown();
    dec_svc.shutdown();
}
