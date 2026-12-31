use std::io::{Read, Write};
use std::net::TcpStream;
use std::path::PathBuf;
use std::sync::Arc;
use std::thread;

use zero_core::{ModelConfig, Rng};
use zero_econ::json::{parse_json, JsonValue};
use zero_infer::{Engine, SamplerConfig};
use zero_model::{Model, Weights};
use zero_server::http::{Server, ServerConfig};
use zero_server::scheduler::{spawn_scheduler, SchedulerConfig};
use zero_server::PrefixCache;
use zero_tokenizer::{
    decode, encode, encode_chat_prompt_with_thinking, encode_prompt, BpeVocab, ChatMessage, EOS_ID,
    THINK_CLOSE, THINK_OPEN,
};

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

fn sched_cfg() -> SchedulerConfig {
    SchedulerConfig {
        block_size: 4,
        max_active: 4,
        prefix_cache_entries: 16,
        prefix_cache_max_tokens: 4096,
        max_new_limit: 128,
    }
}

fn http_request(
    addr: std::net::SocketAddr,
    method: &str,
    path: &str,
    body: Option<&str>,
) -> (u16, String) {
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
    (status, body.to_string())
}

#[test]
fn scheduler_matches_single_engine_and_interleaves() {
    let model = Arc::new(tiny_model(17));
    let cfg = sched_cfg();
    let handle = spawn_scheduler(Arc::clone(&model), greedy(17), cfg.clone());
    let requests: Vec<Vec<u32>> = vec![
        vec![1, 2, 3, 4, 5],
        vec![5, 4, 3, 2, 1, 9, 8],
        vec![7, 7, 7, 7, 7, 7, 7, 7],
        vec![2, 4, 6, 8, 10, 12, 14, 16, 18],
    ];
    let mut threads = Vec::new();
    for prompt in requests.clone() {
        let h = handle.clone();
        let p = prompt.clone();
        threads.push(thread::spawn(move || {
            (p, h.generate(prompt, 12, None).unwrap())
        }));
    }
    for t in threads {
        let (prompt, gen) = t.join().unwrap();
        let mut engine = Engine::new(tiny_model(17), greedy(17));
        let expected = engine.generate(&prompt, 12, None, |_| {}).unwrap();
        assert_eq!(gen.tokens, expected);
    }
    let stats = handle.stats();
    assert_eq!(stats.completed, 4);
    assert_eq!(stats.failed, 0);
    assert_eq!(stats.admitted, 4);
    assert_eq!(stats.tokens_generated, 48);

    // Invalid token and max_new limit return errors (and don't wedge the scheduler).
    let err = handle.generate(vec![512], 4, None).unwrap_err();
    assert!(err.contains("vocab_size"));
    let err = handle.generate(vec![1], 1000, None).unwrap_err();
    assert!(err.contains("exceeds limit"));
    // Still works afterwards.
    let ok = handle.generate(vec![1, 2, 3], 4, None).unwrap();
    assert_eq!(ok.tokens.len(), 4);
}

#[test]
fn scheduler_prefix_cache_reuses_aligned_blocks() {
    let model = Arc::new(tiny_model(23));
    let cfg = sched_cfg();
    let handle = spawn_scheduler(Arc::clone(&model), greedy(23), cfg.clone());
    let prompt = vec![3u32, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5, 8, 9];
    let r1 = handle.generate(prompt.clone(), 8, None).unwrap();
    assert_eq!(r1.prefix_cache_hit_tokens, 0);
    let mut engine = Engine::new(tiny_model(23), greedy(23));
    let expected = engine.generate(&prompt, 8, None, |_| {}).unwrap();
    assert_eq!(r1.tokens, expected);

    // Same prompt: 12 cached tokens (3 full blocks of 4), final token recomputed.
    let r2 = handle.generate(prompt.clone(), 8, None).unwrap();
    assert_eq!(r2.prefix_cache_hit_tokens, 12);
    assert_eq!(r2.tokens, expected);

    // Longer prompt sharing the same prefix: hits 12 tokens and prefills remainder.
    let mut longer = prompt.clone();
    longer.extend_from_slice(&[7, 1, 2]);
    let r3 = handle.generate(longer.clone(), 6, None).unwrap();
    assert_eq!(r3.prefix_cache_hit_tokens, 12);
    let mut engine = Engine::new(tiny_model(23), greedy(23));
    let expected3 = engine.generate(&longer, 6, None, |_| {}).unwrap();
    assert_eq!(r3.tokens, expected3);

    let stats = handle.stats();
    assert_eq!(stats.prefix_hits, 2);
    assert_eq!(stats.prefix_tokens_saved, 24);

    // EOS stop works through the scheduler.
    let eos = expected[2];
    let r_eos = handle.generate(prompt.clone(), 8, Some(eos)).unwrap();
    assert_eq!(r_eos.tokens.last().copied(), Some(eos));
    assert_eq!(
        r_eos.tokens,
        engine.generate(&prompt, 8, Some(eos), |_| {}).unwrap()
    );
}

#[test]
fn prefix_cache_basic() {
    let mut c = PrefixCache::new(2, 8);
    let b = zero_model::KvBlock::new(1, 1, 1, 4);
    assert!(c.insert(&[1, 2, 3, 4], vec![b.clone()]));
    assert!(c.lookup(&[1, 2, 3, 4, 5], 4).is_some());
    assert!(c.lookup(&[1, 2, 3, 5], 4).is_none());
    assert!(!c.insert(&[], vec![b]));
}

#[test]
fn http_server_endpoints_and_errors() {
    let vocab = Arc::new(BpeVocab::base());
    let handle = Server::start(
        "127.0.0.1:0",
        Arc::new(tiny_model(31)),
        vocab.clone(),
        greedy(31),
        sched_cfg(),
        ServerConfig {
            max_body_bytes: 64 * 1024,
            ..ServerConfig::default()
        },
    )
    .unwrap();
    let addr = handle.addr();

    let (status, body) = http_request(addr, "GET", "/health", None);
    assert_eq!(status, 200);
    assert_eq!(
        parse_json(&body).unwrap().get("status").unwrap().as_str(),
        Some("ok")
    );

    let (status, body) = http_request(addr, "GET", "/v1/models", None);
    assert_eq!(status, 200);
    let model = parse_json(&body).unwrap();
    let data = model.get("data").unwrap().as_array().unwrap();
    assert_eq!(data[0].get("context_len").unwrap().as_u64(), Some(128));

    // Tokenize / detokenize roundtrip.
    let text = "hello 0z";
    let body =
        JsonValue::Object(vec![("text".into(), JsonValue::String(text.into()))]).to_json_string();
    let (status, resp) = http_request(addr, "POST", "/v1/tokenize", Some(&body));
    assert_eq!(status, 200);
    let ids: Vec<u32> = parse_json(&resp)
        .unwrap()
        .get("ids")
        .unwrap()
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_u64().unwrap() as u32)
        .collect();
    let expected_ids = encode(text, &vocab);
    assert_eq!(ids, expected_ids);
    let db = JsonValue::Object(vec![(
        "ids".into(),
        JsonValue::Array(ids.iter().map(|&i| JsonValue::Number(i as f64)).collect()),
    )])
    .to_json_string();
    let (status, resp) = http_request(addr, "POST", "/v1/detokenize", Some(&db));
    assert_eq!(status, 200);
    assert_eq!(
        parse_json(&resp).unwrap().get("text").unwrap().as_str(),
        Some(decode(&ids, &vocab).as_str())
    );

    // Completions with prompt_ids matches a single engine.
    let prompt: Vec<u32> = vec![1, 2, 3, 4, 5, 6, 7, 8, 9];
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
    let (status, resp) = http_request(addr, "POST", "/v1/completions", Some(&req));
    assert_eq!(status, 200, "{resp}");
    let v = parse_json(&resp).unwrap();
    let choice = &v.get("choices").unwrap().as_array().unwrap()[0];
    let ids: Vec<u32> = choice
        .get("token_ids")
        .unwrap()
        .as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_u64().unwrap() as u32)
        .collect();
    let mut engine = Engine::new(tiny_model(31), greedy(31));
    let expected = engine.generate(&prompt, 10, None, |_| {}).unwrap();
    assert_eq!(ids, expected);
    assert_eq!(
        choice.get("text").unwrap().as_str(),
        Some(decode(&ids, &vocab).as_str())
    );
    assert_eq!(
        v.get("usage")
            .unwrap()
            .get("completion_tokens")
            .unwrap()
            .as_u64(),
        Some(10)
    );

    // Same prompt again hits the prefix cache (8 cached tokens).
    let (status, resp) = http_request(addr, "POST", "/v1/completions", Some(&req));
    assert_eq!(status, 200);
    let v = parse_json(&resp).unwrap();
    let choice = &v.get("choices").unwrap().as_array().unwrap()[0];
    assert_eq!(
        choice.get("prefix_cache_hit_tokens").unwrap().as_u64(),
        Some(8)
    );
    assert_eq!(
        choice.get("finish_reason").unwrap().as_str(),
        Some("length")
    );

    // Text prompt + EOS handling via base vocab.
    let eos_req = JsonValue::Object(vec![
        ("prompt".into(), JsonValue::String("hi".into())),
        ("max_tokens".into(), JsonValue::Number(4.0)),
        ("eos".into(), JsonValue::Number((EOS_ID) as f64)),
    ])
    .to_json_string();
    let (status, resp) = http_request(addr, "POST", "/v1/completions", Some(&eos_req));
    assert_eq!(status, 200, "{resp}");
    let v = parse_json(&resp).unwrap();
    let choice = &v.get("choices").unwrap().as_array().unwrap()[0];
    let ids: Vec<u32> = choice
        .get("token_ids")
        .unwrap()
        .as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_u64().unwrap() as u32)
        .collect();
    let mut engine = Engine::new(tiny_model(31), greedy(31));
    let prompt_ids = encode_prompt("hi", &vocab);
    let expected = engine
        .generate(&prompt_ids, 4, Some(EOS_ID), |_| {})
        .unwrap();
    assert_eq!(ids, expected);

    // Chat completions shape.
    let chat_req = JsonValue::Object(vec![
        (
            "messages".into(),
            JsonValue::Array(vec![JsonValue::Object(vec![
                ("role".into(), JsonValue::String("user".into())),
                ("content".into(), JsonValue::String("hi".into())),
            ])]),
        ),
        ("max_tokens".into(), JsonValue::Number(3.0)),
    ])
    .to_json_string();
    let (status, resp) = http_request(addr, "POST", "/v1/chat/completions", Some(&chat_req));
    assert_eq!(status, 200, "{resp}");
    let v = parse_json(&resp).unwrap();
    assert_eq!(v.get("object").unwrap().as_str(), Some("chat.completion"));
    assert_eq!(
        v.get("choices").unwrap().as_array().unwrap()[0]
            .get("message")
            .unwrap()
            .get("role")
            .unwrap()
            .as_str(),
        Some("assistant")
    );

    // Stats endpoint reflects work.
    let (status, resp) = http_request(addr, "GET", "/stats", None);
    assert_eq!(status, 200);
    let stats = parse_json(&resp).unwrap();
    assert!(stats.get("completed").unwrap().as_u64().unwrap() >= 4);
    assert!(stats.get("prefix_hits").unwrap().as_u64().unwrap() >= 1);

    // Error paths.
    assert_eq!(http_request(addr, "GET", "/nope", None).0, 404);
    assert_eq!(http_request(addr, "GET", "/v1/completions", None).0, 405);
    assert_eq!(
        http_request(addr, "POST", "/v1/completions", Some("not json")).0,
        400
    );
    assert_eq!(
        http_request(addr, "POST", "/v1/completions", Some("{}")).0,
        400
    );
    let bad_tok = r#"{"prompt_ids":[512],"max_tokens":2}"#;
    assert_eq!(
        http_request(addr, "POST", "/v1/completions", Some(bad_tok)).0,
        400
    );
    let big = format!(r#"{{"prompt":"{}"}}"#, "a".repeat(70 * 1024));
    assert_eq!(
        http_request(addr, "POST", "/v1/completions", Some(&big)).0,
        413
    );

    // Pending requests never hang: server stays healthy.
    let (status, _) = http_request(addr, "GET", "/health", None);
    assert_eq!(status, 200);
    handle.shutdown();
}

#[test]
fn http_sampling_overrides_validation_and_finish_reason() {
    let vocab = Arc::new(BpeVocab::base());
    let base_sampler = SamplerConfig {
        temperature: 0.8,
        top_k: 20,
        top_p: 0.9,
        repetition_penalty: 1.0,
        seed: 5,
    };
    let handle = Server::start(
        "127.0.0.1:0",
        Arc::new(tiny_model(31)),
        vocab.clone(),
        base_sampler,
        sched_cfg(),
        ServerConfig::default(),
    )
    .unwrap();
    let addr = handle.addr();
    let prompt: Vec<u32> = vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 10];
    let prompt_json = JsonValue::Array(
        prompt
            .iter()
            .map(|&i| JsonValue::Number(i as f64))
            .collect(),
    );

    let post = |body: JsonValue| {
        let (status, text) = http_request(
            addr,
            "POST",
            "/v1/completions",
            Some(&body.to_json_string()),
        );
        let parsed = parse_json(&text).unwrap_or(JsonValue::Null);
        (status, parsed, text)
    };
    let response_ids = |v: &JsonValue| -> Vec<u32> {
        v.get("choices").unwrap().as_array().unwrap()[0]
            .get("token_ids")
            .unwrap()
            .as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_u64().unwrap() as u32)
            .collect()
    };

    // temperature: 0 overrides the server's stochastic base and matches a
    // greedy single engine exactly.
    let req = JsonValue::Object(vec![
        ("prompt_ids".into(), prompt_json.clone()),
        ("max_tokens".into(), JsonValue::Number(12.0)),
        ("eos".into(), JsonValue::Null),
        ("temperature".into(), JsonValue::Number(0.0)),
    ]);
    let (status, resp, raw) = post(req);
    assert_eq!(status, 200, "{raw}");
    let mut engine = Engine::new(tiny_model(31), greedy(31));
    let expected_greedy = engine.generate(&prompt, 12, None, |_| {}).unwrap();
    assert_eq!(response_ids(&resp), expected_greedy);

    // Full stochastic override is reproducible via seed and matches the
    // equivalent single-engine configuration.
    let req = JsonValue::Object(vec![
        ("prompt_ids".into(), prompt_json.clone()),
        ("max_tokens".into(), JsonValue::Number(12.0)),
        ("eos".into(), JsonValue::Null),
        ("temperature".into(), JsonValue::Number(0.8)),
        ("top_k".into(), JsonValue::Number(0.0)),
        ("top_p".into(), JsonValue::Number(1.0)),
        ("repetition_penalty".into(), JsonValue::Number(1.2)),
        ("seed".into(), JsonValue::Number(99.0)),
    ]);
    let (status, r1, raw) = post(req.clone());
    assert_eq!(status, 200, "{raw}");
    let (status, r2, raw) = post(req);
    assert_eq!(status, 200, "{raw}");
    let ids1 = response_ids(&r1);
    assert_eq!(ids1, response_ids(&r2));
    let sampler = SamplerConfig {
        temperature: 0.8,
        top_k: 0,
        top_p: 1.0,
        repetition_penalty: 1.2,
        seed: 99,
    };
    let mut engine = Engine::new(tiny_model(31), sampler);
    let expected_stochastic = engine.generate(&prompt, 12, None, |_| {}).unwrap();
    assert_eq!(ids1, expected_stochastic);

    // Invalid sampling parameters are rejected with 400.
    for extra in [
        ("temperature", r#"-0.5"#),
        ("temperature", r#""hot""#),
        ("top_k", "1.5"),
        ("top_k", "-1"),
        ("top_p", "0"),
        ("top_p", "1.1"),
        ("repetition_penalty", "0"),
        ("repetition_penalty", "-1"),
        ("seed", "-3"),
        ("seed", "1.5"),
        ("eos", "512"),
    ] {
        let body = format!(
            r#"{{"prompt_ids":[1,2],"max_tokens":2,"{}":{}}}"#,
            extra.0, extra.1
        );
        let (status, _) = http_request(addr, "POST", "/v1/completions", Some(&body));
        assert_eq!(status, 400, "expected 400 for {}: {}", extra.0, extra.1);
    }

    // max_new == 0 returns immediately with no tokens.
    let req = JsonValue::Object(vec![
        ("prompt_ids".into(), prompt_json.clone()),
        ("max_tokens".into(), JsonValue::Number(0.0)),
        ("eos".into(), JsonValue::Null),
    ]);
    let (status, resp, raw) = post(req);
    assert_eq!(status, 200, "{raw}");
    assert!(response_ids(&resp).is_empty());
    assert_eq!(
        resp.get("choices").unwrap().as_array().unwrap()[0]
            .get("finish_reason")
            .unwrap()
            .as_str(),
        Some("length")
    );

    // EOS reached on the final allowed token reports "stop", not "length".
    let (status, resp, raw) = post(JsonValue::Object(vec![
        ("prompt_ids".into(), prompt_json.clone()),
        ("max_tokens".into(), JsonValue::Number(3.0)),
        ("eos".into(), JsonValue::Null),
        ("temperature".into(), JsonValue::Number(0.0)),
    ]));
    assert_eq!(status, 200, "{raw}");
    let three = response_ids(&resp);
    let eos = *three.last().unwrap();
    let mut engine = Engine::new(tiny_model(31), greedy(31));
    let expected_eos = engine.generate(&prompt, 8, Some(eos), |_| {}).unwrap();
    let req = JsonValue::Object(vec![
        ("prompt_ids".into(), prompt_json.clone()),
        ("max_tokens".into(), JsonValue::Number(8.0)),
        ("eos".into(), JsonValue::Number(eos as f64)),
        ("temperature".into(), JsonValue::Number(0.0)),
    ]);
    let (status, resp, raw) = post(req);
    assert_eq!(status, 200, "{raw}");
    assert_eq!(response_ids(&resp), expected_eos);
    assert_eq!(
        resp.get("choices").unwrap().as_array().unwrap()[0]
            .get("finish_reason")
            .unwrap()
            .as_str(),
        Some("stop")
    );

    // Empty prompt_ids normalizes to BOS (256) and matches a single engine.
    let (status, resp, raw) = post(JsonValue::Object(vec![
        ("prompt_ids".into(), JsonValue::Array(vec![])),
        ("max_tokens".into(), JsonValue::Number(4.0)),
        ("eos".into(), JsonValue::Null),
        ("temperature".into(), JsonValue::Number(0.0)),
    ]));
    assert_eq!(status, 200, "{raw}");
    assert_eq!(
        resp.get("usage")
            .unwrap()
            .get("prompt_tokens")
            .unwrap()
            .as_u64(),
        Some(1)
    );
    let mut engine = Engine::new(tiny_model(31), greedy(31));
    let expected_bos = engine.generate(&[256], 4, None, |_| {}).unwrap();
    assert_eq!(response_ids(&resp), expected_bos);

    // Exceeding the scheduler max_new_limit maps to HTTP 400.
    let (status, _, raw) = post(JsonValue::Object(vec![
        ("prompt_ids".into(), prompt_json),
        ("max_tokens".into(), JsonValue::Number(1000.0)),
    ]));
    assert_eq!(status, 400, "{raw}");

    handle.shutdown();
}

#[test]
fn web_ui_assets_are_served() {
    let handle = Server::start(
        "127.0.0.1:0",
        Arc::new(tiny_model(37)),
        Arc::new(BpeVocab::base()),
        greedy(37),
        sched_cfg(),
        ServerConfig::default(),
    )
    .unwrap();
    let addr = handle.addr();

    fn raw_get(addr: std::net::SocketAddr, path: &str) -> (u16, String, String) {
        let mut stream = TcpStream::connect(addr).unwrap();
        let req = format!("GET {path} HTTP/1.1\r\nHost: localhost\r\n\r\n");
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
        (status, head.to_string(), body.to_string())
    }

    let (status, head, body) = raw_get(addr, "/");
    assert_eq!(status, 200);
    assert!(head
        .to_ascii_lowercase()
        .contains("content-type: text/html"));
    assert!(body.contains("<title>0z"));
    assert!(body.contains("/app.css"));
    assert!(body.contains("/app.js"));
    assert!(body.contains("id=\"modelNote\""));
    assert!(!body.contains("demo weights"));

    let (status, head, body) = raw_get(addr, "/app.css");
    assert_eq!(status, 200);
    assert!(head.to_ascii_lowercase().contains("content-type: text/css"));
    assert!(body.contains("--accent"));

    let (status, head, body) = raw_get(addr, "/app.js");
    assert_eq!(status, 200);
    assert!(head
        .to_ascii_lowercase()
        .contains("content-type: application/javascript"));
    assert!(body.contains("/v1/chat/completions"));
    assert!(body.contains("/v1/completions"));

    // Non-GET on UI routes is rejected with 405.
    let mut stream = TcpStream::connect(addr).unwrap();
    stream
        .write_all(b"POST / HTTP/1.1\r\nHost: localhost\r\nContent-Length: 0\r\n\r\n")
        .unwrap();
    let mut resp = String::new();
    stream.read_to_string(&mut resp).unwrap();
    assert!(resp.starts_with("HTTP/1.1 405"));
    handle.shutdown();
}

#[test]
fn http_chat_thinking_prefills_think_tag_and_validates_flag() {
    let vocab = Arc::new(BpeVocab::base());
    let handle = Server::start(
        "127.0.0.1:0",
        Arc::new(tiny_model(41)),
        vocab.clone(),
        greedy(41),
        sched_cfg(),
        ServerConfig::default(),
    )
    .unwrap();
    let addr = handle.addr();
    let make_req = |thinking: &str| {
        format!(
            r#"{{"messages":[{{"role":"user","content":"6*7?"}}],"max_tokens":5,"eos":null,{thinking}}}"#
        )
    };
    let response_ids = |resp: &str| -> Vec<u32> {
        let v = parse_json(resp).unwrap();
        let choice = &v.get("choices").unwrap().as_array().unwrap()[0];
        choice
            .get("token_ids")
            .unwrap()
            .as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_u64().unwrap() as u32)
            .collect()
    };

    let (status, resp) = http_request(
        addr,
        "POST",
        "/v1/chat/completions",
        Some(&make_req("\"thinking\":true")),
    );
    assert_eq!(status, 200, "{resp}");
    let ids = response_ids(&resp);
    let msgs = [ChatMessage::new("user", "6*7?")];
    let prompt = encode_chat_prompt_with_thinking(&msgs, &vocab, true);
    assert!(decode(&prompt, &vocab).ends_with(&format!("assistant: {THINK_OPEN}")));
    let mut engine = Engine::new(tiny_model(41), greedy(41));
    let expected = engine.generate(&prompt, 5, None, |_| {}).unwrap();
    assert_eq!(ids, expected);

    // The alias produces the same prefill, and the response separates an
    // unfinished reasoning block instead of leaking it into `content`.
    let (status, resp_alias) = http_request(
        addr,
        "POST",
        "/v1/chat/completions",
        Some(&make_req("\"enable_thinking\":true")),
    );
    assert_eq!(status, 200, "{resp_alias}");
    assert_eq!(response_ids(&resp_alias), expected);
    let v = parse_json(&resp_alias).unwrap();
    let msg = v.get("choices").unwrap().as_array().unwrap()[0]
        .get("message")
        .unwrap();
    let raw = decode(&expected, &vocab);
    assert_eq!(msg.get("content").unwrap().as_str(), Some(""));
    if raw.trim().is_empty() {
        assert!(msg.get("reasoning_content").is_none());
    } else {
        assert_eq!(
            msg.get("reasoning_content").unwrap().as_str(),
            Some(raw.trim())
        );
    }
    if raw.contains(THINK_CLOSE) {
        assert!(msg.get("reasoning_truncated").is_none());
    } else {
        assert_eq!(
            msg.get("reasoning_truncated").and_then(|x| x.as_bool()),
            Some(true)
        );
    }

    // Bad/conflicting thinking flags -> 400.
    for body in [
        r#"{"messages":[{"role":"user","content":"hi"}],"thinking":"yes"}"#,
        r#"{"messages":[{"role":"user","content":"hi"}],"thinking":true,"enable_thinking":false}"#,
    ] {
        let (status, _) = http_request(addr, "POST", "/v1/chat/completions", Some(body));
        assert_eq!(status, 400, "{body}");
    }
    handle.shutdown();
}
