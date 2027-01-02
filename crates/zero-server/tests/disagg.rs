use std::io::{Read, Write};
use std::net::TcpStream;
use std::path::PathBuf;
use std::sync::Arc;

use zero_core::{ModelConfig, Rng};
use zero_econ::json::{parse_json, JsonValue};
use zero_infer::{Engine, SamplerConfig};
use zero_model::{Model, Weights};
use zero_serve::{spawn_decode_service, spawn_prefill_service};
use zero_server::http::{Server, ServerConfig};
use zero_server::DisaggRouter;
use zero_tokenizer::BpeVocab;

fn tiny_cfg() -> ModelConfig {
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../configs/model/0z-demo.toml");
    ModelConfig::from_toml_str(&std::fs::read_to_string(p).unwrap()).unwrap()
}

fn tiny_model(seed: u64) -> Arc<Model> {
    let cfg = tiny_cfg();
    let mut rng = Rng::new(seed);
    let weights = Weights::random(&cfg, &mut rng);
    Arc::new(Model::new(cfg, weights))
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

fn tiny_model_with_context(seed: u64, context_len: usize) -> Arc<Model> {
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../configs/model/0z-demo.toml");
    let src = std::fs::read_to_string(p)
        .unwrap()
        .replace("context_len = 256", &format!("context_len = {context_len}"));
    let cfg = ModelConfig::from_toml_str(&src).unwrap();
    let mut rng = Rng::new(seed);
    let weights = Weights::random(&cfg, &mut rng);
    Arc::new(Model::new(cfg, weights))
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
    let status = head
        .split_whitespace()
        .nth(1)
        .unwrap()
        .parse::<u16>()
        .unwrap();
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
            JsonValue::Array(
                prompt
                    .iter()
                    .map(|&i| JsonValue::Number(i as f64))
                    .collect(),
            ),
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
    assert_eq!(
        resp.get("object").unwrap().as_str(),
        Some("chat.completion")
    );
    let ids: Vec<u32> = resp.get("choices").unwrap().as_array().unwrap()[0]
        .get("token_ids")
        .unwrap()
        .as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_u64().unwrap() as u32)
        .collect();
    let prompt_ids = zero_tokenizer::encode_prompt("user: hi\nassistant:", &vocab);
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

    // SSE on the remote router backend, now token-level streamed from the
    // decode worker over the `0ZDSTM`/`0ZDTKN` RPC.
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
    assert!(
        raw.contains("transfer-encoding: chunked") || raw.contains("Transfer-Encoding: chunked")
    );
    let scheduler_stats = router.stats();
    assert_eq!(scheduler_stats.completed, 4);
    assert_eq!(scheduler_stats.tokens_generated, 20);

    handle.shutdown();
    pre_svc.shutdown();
    dec_svc.shutdown();
}

#[test]
fn remote_sampling_overrides_parity_and_router_limits() {
    use zero_infer::SamplerOverrides;
    let block_size = 4;
    let model = tiny_model_with_context(89, 512);
    let stochastic_base = SamplerConfig {
        temperature: 0.9,
        top_k: 10,
        top_p: 0.95,
        repetition_penalty: 1.0,
        seed: 3,
    };
    let pre_svc = spawn_prefill_service(
        "127.0.0.1:0",
        Arc::clone(&model),
        stochastic_base.clone(),
        block_size,
    )
    .unwrap();
    let dec_svc = spawn_decode_service(
        "127.0.0.1:0",
        Arc::clone(&model),
        stochastic_base,
        block_size,
    )
    .unwrap();
    let router = DisaggRouter::with_replicas(vec![pre_svc.addr()], vec![dec_svc.addr()])
        .unwrap()
        .with_max_new_limit(32);
    assert_eq!(router.max_new_limit(), 32);

    // Overriding only temperature=0 + filters yields exact greedy parity even
    // though the workers' base sampler is stochastic.
    let greedy_prompt: Vec<u32> = vec![3, 1, 4, 1, 5, 9, 2, 6, 5, 3];
    let greedy_ov = SamplerOverrides {
        temperature: Some(0.0),
        top_k: Some(0),
        top_p: Some(1.0),
        repetition_penalty: None,
        seed: None,
    };
    let got = router
        .generate_with_sampler(greedy_prompt.clone(), 10, None, &greedy_ov)
        .unwrap();
    let expected = Engine::new((*model).clone(), greedy(3))
        .generate(&greedy_prompt, 10, None, |_| {})
        .unwrap();
    assert_eq!(got.tokens, expected);

    // Long prompt (>128 tokens) exercises context_tail trimming for the
    // repetition penalty; stochastic RNG parity must hold across workers.
    let long_prompt: Vec<u32> = (0..140).map(|i| ((i * 7 + 3) % 512) as u32).collect();
    let ov = SamplerOverrides {
        temperature: Some(0.8),
        top_k: Some(5),
        top_p: Some(0.9),
        repetition_penalty: Some(1.4),
        seed: Some(123),
    };
    let merged = SamplerConfig {
        temperature: 0.8,
        top_k: 5,
        top_p: 0.9,
        repetition_penalty: 1.4,
        seed: 123,
    };
    let expected_long = Engine::new((*model).clone(), merged.clone())
        .generate(&long_prompt, 12, None, |_| {})
        .unwrap();
    let first = router
        .generate_with_sampler(long_prompt.clone(), 12, None, &ov)
        .unwrap();
    let second = router
        .generate_with_sampler(long_prompt.clone(), 12, None, &ov)
        .unwrap();
    assert_eq!(first.tokens, expected_long);
    assert_eq!(second.tokens, expected_long);

    // Streaming with overrides matches blocking decode as well.
    let mut streamed = Vec::new();
    let got_stream = router
        .generate_stream_with_sampler(long_prompt.clone(), 8, None, &ov, |t| {
            streamed.push(t);
            true
        })
        .unwrap();
    let expected_stream = Engine::new((*model).clone(), merged)
        .generate(&long_prompt, 8, None, |_| {})
        .unwrap();
    assert_eq!(streamed, expected_stream);
    assert_eq!(got_stream.tokens, expected_stream);

    // max_new == 0 short-circuits without hitting either worker.
    let pre_before = pre_svc.requests();
    let dec_before = dec_svc.requests();
    let zero = router.generate(vec![1, 2, 3], 0, None).unwrap();
    assert!(zero.tokens.is_empty());
    assert_eq!(pre_svc.requests(), pre_before);
    assert_eq!(dec_svc.requests(), dec_before);

    // Router max_new limit and RPC u32 overflow are rejected before workers.
    let err = router.generate(vec![1, 2, 3], 33, None).unwrap_err();
    assert!(err.contains("exceeds limit"), "{err}");
    let big_router =
        DisaggRouter::new(pre_svc.addr(), dec_svc.addr()).with_max_new_limit(usize::MAX);
    let err = big_router
        .generate(vec![1, 2, 3], u32::MAX as usize + 1, None)
        .unwrap_err();
    assert!(err.contains("does not fit"), "{err}");
    assert_eq!(pre_svc.requests(), pre_before);
    assert_eq!(dec_svc.requests(), dec_before);

    // HTTP layer maps remote max_tokens limit failures to 400.
    let http = Server::start_remote(
        "127.0.0.1:0",
        tiny_cfg(),
        Arc::new(BpeVocab::base()),
        Arc::new(router),
        block_size,
        ServerConfig::default(),
    )
    .unwrap();
    let (status, _) = http_json(
        http.addr(),
        "POST",
        "/v1/completions",
        Some(r#"{"prompt_ids":[1,2,3],"max_tokens":33,"eos":null}"#),
    );
    assert_eq!(status, 400);
    http.shutdown();
    pre_svc.shutdown();
    dec_svc.shutdown();
}

#[test]
fn router_pools_balance_replicas_and_stream_cancel() {
    use zero_serve::{DecodeClient, DecodeRequest, PrefillClient};
    let block_size = 4;
    let model = || tiny_model(83);
    let pre_a = spawn_prefill_service("127.0.0.1:0", model(), greedy(83), block_size).unwrap();
    let pre_b = spawn_prefill_service("127.0.0.1:0", model(), greedy(83), block_size).unwrap();
    let dec_a = spawn_decode_service("127.0.0.1:0", model(), greedy(83), block_size).unwrap();
    let dec_b = spawn_decode_service("127.0.0.1:0", model(), greedy(83), block_size).unwrap();
    let router = DisaggRouter::with_replicas(
        vec![pre_a.addr(), pre_b.addr()],
        vec![dec_a.addr(), dec_b.addr()],
    )
    .unwrap();
    assert_eq!(router.prefill_replicas(), 2);
    assert_eq!(router.decode_replicas(), 2);
    assert!(DisaggRouter::with_replicas(vec![], vec![dec_a.addr()]).is_err());
    assert!(DisaggRouter::with_replicas(vec![pre_a.addr()], vec![]).is_err());
    assert_eq!(router.replica_loads(), (vec![0, 0], vec![0, 0]));

    // Four sequential requests rotate across both prefill and decode pools.
    for i in 0..4u32 {
        let prompt = vec![1 + i, 2, 3, 4, 5];
        let gen = router.generate(prompt.clone(), 6, None).unwrap();
        let mut engine = Engine::new((*model()).clone(), greedy(83));
        let expected = engine.generate(&prompt, 6, None, |_| {}).unwrap();
        assert_eq!(gen.tokens, expected);
    }
    assert_eq!(pre_a.requests() + pre_b.requests(), 4);
    assert!(
        pre_a.requests() >= 1 && pre_b.requests() >= 1,
        "prefill pool not balanced"
    );
    assert_eq!(dec_a.requests() + dec_b.requests(), 4);
    assert!(
        dec_a.requests() >= 1 && dec_b.requests() >= 1,
        "decode pool not balanced"
    );

    // Streaming through the router yields the same tokens and can abort early.
    let prompt = vec![5u32, 3, 8, 1, 9, 2];
    let mut engine = Engine::new((*model()).clone(), greedy(83));
    let expected = engine.generate(&prompt, 12, None, |_| {}).unwrap();
    let mut seen = Vec::new();
    let gen = router
        .generate_stream(prompt.clone(), 12, None, |t| {
            seen.push(t);
            seen.len() < 4
        })
        .unwrap();
    assert_eq!(seen.len(), 4);
    assert_eq!(gen.tokens, expected[..4]);
    assert_eq!(router.stats().canceled, 1);

    // Early-canceled decode worker remains usable.
    let (pr, blocks) = PrefillClient::new(pre_a.addr())
        .prefill(99, &prompt)
        .unwrap();
    let req = DecodeRequest {
        handle: pr.handle,
        first_token: pr.first_token,
        max_new: 6,
        eos: None,
        context_tail: pr.context_tail,
    };
    let res = DecodeClient::new(dec_a.addr())
        .decode(&req, &blocks)
        .unwrap();
    let mut engine = Engine::new((*model()).clone(), greedy(83));
    let expected6 = engine.generate(&prompt, 6, None, |_| {}).unwrap();
    assert_eq!(res.tokens, expected6);

    pre_a.shutdown();
    pre_b.shutdown();
    dec_a.shutdown();
    dec_b.shutdown();
}

#[test]
fn http_remote_sse_disconnect_cancels_decode_worker() {
    use std::time::{Duration, Instant};
    let block_size = 4;
    let pre_svc =
        spawn_prefill_service("127.0.0.1:0", tiny_model(87), greedy(87), block_size).unwrap();
    let dec_svc =
        spawn_decode_service("127.0.0.1:0", tiny_model(87), greedy(87), block_size).unwrap();
    let router = Arc::new(DisaggRouter::new(pre_svc.addr(), dec_svc.addr()));
    let handle = Server::start_remote(
        "127.0.0.1:0",
        tiny_cfg(),
        Arc::new(BpeVocab::base()),
        Arc::clone(&router),
        block_size,
        ServerConfig::default(),
    )
    .unwrap();
    let addr = handle.addr();
    let req = r#"{"prompt_ids":[1,2,3],"max_tokens":500,"eos":null,"stream":true}"#;
    let mut stream = TcpStream::connect(addr).unwrap();
    let request = format!(
        "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: {}\r\n\r\n{}",
        req.len(),
        req
    );
    stream.write_all(request.as_bytes()).unwrap();
    let mut buf = [0u8; 256];
    let mut seen = Vec::new();
    while !seen.windows(4).any(|w| w == b"\r\n\r\n") {
        let n = stream.read(&mut buf).unwrap();
        if n == 0 {
            break;
        }
        seen.extend_from_slice(&buf[..n]);
    }
    assert!(seen.windows(4).any(|w| w == b"\r\n\r\n"), "no headers");
    drop(stream);
    let deadline = Instant::now() + Duration::from_secs(10);
    loop {
        let s = router.stats();
        if s.canceled >= 1 {
            assert_eq!(s.completed, 0);
            assert!(s.tokens_generated < 500, "decode kept running: {s:?}");
            break;
        }
        assert!(
            Instant::now() < deadline,
            "remote stream not canceled: {s:?}"
        );
        std::thread::sleep(Duration::from_millis(10));
    }
    handle.shutdown();
    pre_svc.shutdown();
    dec_svc.shutdown();
}
