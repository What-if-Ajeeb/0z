use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::path::PathBuf;
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

use zero_core::{ModelConfig, Rng};
use zero_econ::json::{parse_json, JsonValue};
use zero_infer::{Engine, SamplerConfig};
use zero_model::{Model, Weights};
use zero_server::http::{Server, ServerConfig};
use zero_server::scheduler::{spawn_scheduler, SchedulerConfig, StreamEvent};
use zero_tokenizer::{decode, encode_prompt, BpeVocab};

fn tiny_model(seed: u64) -> Model {
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../configs/model/0z-demo.toml");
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

fn raw_http(addr: SocketAddr, path: &str, body: &str) -> String {
    let mut stream = TcpStream::connect(addr).unwrap();
    let req = format!(
        "POST {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
        body.len()
    );
    stream.write_all(req.as_bytes()).unwrap();
    let mut resp = String::new();
    stream.read_to_string(&mut resp).unwrap();
    resp
}

/// Decode an HTTP/1.1 chunked body from a raw response string.
fn decode_chunked(raw: &str) -> (String, String) {
    let (head, body) = raw.split_once("\r\n\r\n").expect("headers/body split");
    let mut rest = body;
    let mut out = String::new();
    loop {
        let (size_hex, after) = rest.split_once("\r\n").expect("chunk size line");
        let size = usize::from_str_radix(size_hex.trim(), 16).expect("hex chunk size");
        rest = after;
        if size == 0 {
            break;
        }
        out.push_str(&rest[..size]);
        rest = &rest[size + 2..];
    }
    (head.to_string(), out)
}

fn sse_events(body: &str) -> Vec<JsonValue> {
    body.lines()
        .filter_map(|line| line.strip_prefix("data: "))
        .filter(|data| *data != "[DONE]")
        .map(|data| parse_json(data).expect("SSE JSON event"))
        .collect()
}

#[test]
fn scheduler_stream_events_match_blocking_generation() {
    let model = Arc::new(tiny_model(91));
    let handle = spawn_scheduler(Arc::clone(&model), greedy(91), sched_cfg());
    let prompt = vec![3u32, 1, 4, 1, 5, 9, 2, 6];
    let expected = handle.generate(prompt.clone(), 12, None).unwrap();

    // Event-level test.
    let rx = handle.submit(prompt.clone(), 12, None).unwrap();
    let mut events = Vec::new();
    let gen = loop {
        match rx.recv().unwrap() {
            StreamEvent::Token(t) => events.push(t),
            StreamEvent::Done(g) => break g,
            StreamEvent::Error(e) => panic!("unexpected error: {e}"),
        }
    };
    assert_eq!(events, expected.tokens);
    assert_eq!(gen.tokens, expected.tokens);
    assert_eq!(gen.prefix_cache_hit_tokens, 8);

    // Callback helper (also hits the populated prefix cache).
    let mut streamed = Vec::new();
    let gen2 = handle
        .generate_stream(prompt.clone(), 12, None, |t| streamed.push(t))
        .unwrap();
    assert_eq!(streamed, expected.tokens);
    assert_eq!(gen2.tokens, expected.tokens);
    assert_eq!(gen2.prefix_cache_hit_tokens, 8);

    let stats = handle.stats();
    assert_eq!(stats.completed, 3);
    assert_eq!(stats.canceled, 0);
    assert_eq!(stats.tokens_generated, 36);
}

#[test]
fn scheduler_cancels_when_stream_receiver_is_dropped() {
    let model = Arc::new(tiny_model(93));
    let handle = spawn_scheduler(Arc::clone(&model), greedy(93), sched_cfg());
    let rx = handle.submit(vec![1, 2, 3], 100, None).unwrap();
    // Wait for the first token then hang up.
    match rx.recv().unwrap() {
        StreamEvent::Token(_) => {}
        other => panic!("expected first token, got {other:?}"),
    }
    drop(rx);
    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        let s = handle.stats();
        if s.canceled >= 1 {
            assert!(s.tokens_generated < 20, "scheduler kept generating: {s:?}");
            assert_eq!(s.completed, 0);
            break;
        }
        assert!(Instant::now() < deadline, "scheduler did not cancel: {s:?}");
        thread::sleep(Duration::from_millis(5));
    }
    // Scheduler stays healthy after cancellation.
    let gen = handle.generate(vec![2, 4, 6], 6, None).unwrap();
    let mut engine = Engine::new(tiny_model(93), greedy(93));
    let expected = engine.generate(&[2, 4, 6], 6, None, |_| {}).unwrap();
    assert_eq!(gen.tokens, expected);
    assert_eq!(handle.stats().completed, 1);
}

#[test]
fn http_sse_completions_and_chat() {
    let vocab = Arc::new(BpeVocab::base());
    let handle = Server::start(
        "127.0.0.1:0",
        Arc::new(tiny_model(95)),
        vocab.clone(),
        greedy(95),
        sched_cfg(),
        ServerConfig::default(),
    )
    .unwrap();
    let addr = handle.addr();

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
        ("stream".into(), JsonValue::Bool(true)),
    ])
    .to_json_string();
    let raw = raw_http(addr, "/v1/completions", &req);
    let (head, body) = decode_chunked(&raw);
    assert!(head.starts_with("HTTP/1.1 200 OK"), "{head}");
    assert!(head.contains("Content-Type: text/event-stream"), "{head}");
    assert!(head.contains("Transfer-Encoding: chunked"), "{head}");
    assert!(body.ends_with("data: [DONE]\n\n"), "{body}");
    let events = sse_events(&body);
    assert!(events.len() >= 2, "expected token chunks + final: {body}");
    let last = events.last().unwrap();
    let choice = &last.get("choices").unwrap().as_array().unwrap()[0];
    assert_eq!(
        choice.get("finish_reason").unwrap().as_str(),
        Some("length")
    );
    assert_eq!(
        last.get("usage")
            .unwrap()
            .get("completion_tokens")
            .unwrap()
            .as_u64(),
        Some(10)
    );
    assert_eq!(
        last.get("usage")
            .unwrap()
            .get("prompt_tokens")
            .unwrap()
            .as_u64(),
        Some(9)
    );
    let text: String = events
        .iter()
        .filter_map(|e| {
            let c = &e.get("choices")?.as_array()?[0];
            let finish = c.get("finish_reason")?;
            if finish.as_str().is_some() {
                return None;
            }
            c.get("text")?.as_str().map(|s| s.to_string())
        })
        .collect();
    let streamed_ids: Vec<u32> = events
        .iter()
        .flat_map(|e| {
            e.get("choices")
                .and_then(|c| c.as_array())
                .and_then(|c| c[0].get("token_ids"))
                .and_then(|ids| ids.as_array())
                .map(|ids| {
                    ids.iter()
                        .filter_map(|x| x.as_u64().map(|v| v as u32))
                        .collect::<Vec<_>>()
                })
                .unwrap_or_default()
        })
        .collect();
    let mut engine = Engine::new(tiny_model(95), greedy(95));
    let expected = engine.generate(&prompt, 10, None, |_| {}).unwrap();
    assert_eq!(text, decode(&expected, &vocab));
    // Every sampled token must be accounted for in token_ids even when its
    // byte piece produces empty text (special / split UTF-8 tokens).
    assert_eq!(streamed_ids, expected);

    // EOS reached on the last allowed token reports finish_reason "stop".
    let eos = expected[9];
    let mut engine = Engine::new(tiny_model(95), greedy(95));
    let expected_eos = engine.generate(&prompt, 10, Some(eos), |_| {}).unwrap();
    let req_eos = JsonValue::Object(vec![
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
        ("eos".into(), JsonValue::Number(eos as f64)),
        ("stream".into(), JsonValue::Bool(true)),
    ])
    .to_json_string();
    let raw = raw_http(addr, "/v1/completions", &req_eos);
    let (_, body) = decode_chunked(&raw);
    let events = sse_events(&body);
    let last = events.last().unwrap();
    let choice = &last.get("choices").unwrap().as_array().unwrap()[0];
    assert_eq!(choice.get("finish_reason").unwrap().as_str(), Some("stop"));
    let ids: Vec<u32> = events
        .iter()
        .flat_map(|e| {
            e.get("choices")
                .and_then(|c| c.as_array())
                .and_then(|c| c[0].get("token_ids"))
                .and_then(|ids| ids.as_array())
                .map(|ids| {
                    ids.iter()
                        .filter_map(|x| x.as_u64().map(|v| v as u32))
                        .collect::<Vec<_>>()
                })
                .unwrap_or_default()
        })
        .collect();
    assert_eq!(ids, expected_eos);

    // Non-stream still works and matches.
    let req_non = req.replace("\"stream\": true", "\"stream\": false");
    let raw = raw_http(addr, "/v1/completions", &req_non);
    let (_, body) = raw.split_once("\r\n\r\n").unwrap();
    let v = parse_json(body).unwrap();
    let ids: Vec<u32> = v.get("choices").unwrap().as_array().unwrap()[0]
        .get("token_ids")
        .unwrap()
        .as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_u64().unwrap() as u32)
        .collect();
    assert_eq!(ids, expected);

    // Chat SSE.
    let chat_req = JsonValue::Object(vec![
        (
            "messages".into(),
            JsonValue::Array(vec![JsonValue::Object(vec![
                ("role".into(), JsonValue::String("user".into())),
                ("content".into(), JsonValue::String("hi".into())),
            ])]),
        ),
        ("max_tokens".into(), JsonValue::Number(6.0)),
        ("eos".into(), JsonValue::Null),
        ("stream".into(), JsonValue::Bool(true)),
    ])
    .to_json_string();
    let raw = raw_http(addr, "/v1/chat/completions", &chat_req);
    let (head, body) = decode_chunked(&raw);
    assert!(head.contains("text/event-stream"));
    let events = sse_events(&body);
    assert!(events
        .iter()
        .all(|e| e.get("object").unwrap().as_str() == Some("chat.completion.chunk")));
    let content: String = events
        .iter()
        .filter_map(|e| {
            let c = &e.get("choices")?.as_array()?[0];
            c.get("delta")?
                .get("content")?
                .as_str()
                .map(|s| s.to_string())
        })
        .collect();
    let mut engine = Engine::new(tiny_model(95), greedy(95));
    let prompt_ids = encode_prompt("user: hi\nassistant:", &vocab);
    let expected_chat = engine.generate(&prompt_ids, 6, None, |_| {}).unwrap();
    assert_eq!(content, decode(&expected_chat, &vocab));

    // Bad stream flag type.
    let bad = r#"{"prompt":"hi","stream":"yes"}"#;
    let raw = raw_http(addr, "/v1/completions", bad);
    assert!(raw.starts_with("HTTP/1.1 400"), "{raw}");

    // Stats include canceled field (0 here) and completed counts.
    let mut stream = TcpStream::connect(addr).unwrap();
    stream
        .write_all(b"GET /stats HTTP/1.1\r\nHost: localhost\r\nContent-Length: 0\r\n\r\n")
        .unwrap();
    let mut stats_raw = String::new();
    stream.read_to_string(&mut stats_raw).unwrap();
    let (_, stats_body) = stats_raw.split_once("\r\n\r\n").unwrap();
    let stats = parse_json(stats_body).unwrap();
    assert_eq!(stats.get("canceled").unwrap().as_u64(), Some(0));
    assert!(stats.get("completed").unwrap().as_u64().unwrap() >= 3);
    handle.shutdown();
}

#[test]
fn http_sse_disconnect_cancels_generation() {
    let vocab = Arc::new(BpeVocab::base());
    let handle = Server::start(
        "127.0.0.1:0",
        Arc::new(tiny_model(97)),
        vocab,
        greedy(97),
        sched_cfg(),
        ServerConfig::default(),
    )
    .unwrap();
    let addr = handle.addr();
    let req = r#"{"prompt_ids":[1,2,3],"max_tokens":100,"eos":null,"stream":true}"#;
    let mut stream = TcpStream::connect(addr).unwrap();
    let request = format!(
        "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: {}\r\n\r\n{}",
        req.len(),
        req
    );
    stream.write_all(request.as_bytes()).unwrap();
    // Read only until the response headers are complete, then disconnect.
    let mut buf = [0u8; 256];
    let mut seen = Vec::new();
    while !seen.windows(4).any(|w| w == b"\r\n\r\n") {
        let n = stream.read(&mut buf).unwrap();
        if n == 0 {
            break;
        }
        seen.extend_from_slice(&buf[..n]);
    }
    assert!(
        seen.windows(4).any(|w| w == b"\r\n\r\n"),
        "no headers received"
    );
    drop(stream);
    let scheduler = handle.scheduler().unwrap().clone();
    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        let s = scheduler.stats();
        if s.canceled >= 1 {
            break;
        }
        assert!(
            Instant::now() < deadline,
            "expected cancellation, stats: {s:?}"
        );
        thread::sleep(Duration::from_millis(5));
    }
    handle.shutdown();
}
