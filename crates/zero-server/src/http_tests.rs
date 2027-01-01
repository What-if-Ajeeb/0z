use super::*;
use std::io::Cursor;
use std::net::{TcpListener, TcpStream};
use std::time::{Duration, Instant};
use zero_tokenizer::{THINK_CLOSE, THINK_OPEN};

#[test]
fn thinking_flag_validation_accepts_alias_and_rejects_conflicts() {
    let v = parse_json(r#"{"thinking":true}"#).unwrap();
    assert!(parse_thinking_flag(&v).unwrap());
    let v = parse_json(r#"{"enable_thinking":true}"#).unwrap();
    assert!(parse_thinking_flag(&v).unwrap());
    let v = parse_json(r#"{"thinking":null}"#).unwrap();
    assert!(!parse_thinking_flag(&v).unwrap());
    let v = parse_json(r#"{"thinking":"yes"}"#).unwrap();
    assert!(parse_thinking_flag(&v).is_err());
    let v = parse_json(r#"{"thinking":true,"enable_thinking":false}"#).unwrap();
    assert!(parse_thinking_flag(&v).is_err());
}

#[test]
fn chat_output_splits_reasoning_and_final_content() {
    let tagged = format!("{THINK_OPEN}plan\n{THINK_CLOSE}\nanswer");
    let (content, reasoning, truncated) = split_chat_output(&tagged, false);
    assert_eq!(reasoning.as_deref(), Some("plan"));
    assert_eq!(content, "answer");
    assert!(!truncated);

    let prefilled = format!("\nplan\n{THINK_CLOSE}\nanswer");
    let (content, reasoning, truncated) = split_chat_output(&prefilled, true);
    assert_eq!(reasoning.as_deref(), Some("plan"));
    assert_eq!(content, "answer");
    assert!(!truncated);

    let (content, reasoning, truncated) = split_chat_output("\nstill thinking", true);
    assert_eq!(reasoning.as_deref(), Some("still thinking"));
    assert_eq!(content, "");
    assert!(truncated);

    let (content, reasoning, truncated) = split_chat_output("plain answer", false);
    assert_eq!(content, "plain answer");
    assert!(reasoning.is_none());
    assert!(!truncated);
}

#[test]
fn sse_chat_splits_reasoning_into_delta_field() {
    let vocab = BpeVocab::base();
    let raw = format!("{THINK_OPEN}plan\n{THINK_CLOSE}\nanswer");
    let ids = encode(&raw, &vocab);
    let (tx, rx) = mpsc::channel();
    for &id in &ids {
        tx.send(StreamEvent::Token(id)).unwrap();
    }
    tx.send(StreamEvent::Done(Generation {
        tokens: ids.clone(),
        prefix_cache_hit_tokens: 0,
    }))
    .unwrap();
    let stream = SseStream {
        chat: true,
        thinking: false,
        prompt_tokens: 1,
        max_tokens: 64,
        eos: None,
        model_id: "0z".into(),
        rx,
    };
    let mut bytes = Vec::new();
    write_sse(&mut bytes, stream, &vocab).unwrap();
    let out = String::from_utf8(bytes).unwrap();
    let mut reasoning = String::new();
    let mut content = String::new();
    for line in out.lines() {
        let Some(payload) = line.strip_prefix("data: ") else {
            continue;
        };
        if payload == "[DONE]" {
            continue;
        }
        let v = parse_json(payload).unwrap();
        let delta = v.get("choices").unwrap().as_array().unwrap()[0]
            .get("delta")
            .unwrap();
        if let Some(r) = delta.get("reasoning_content").and_then(|x| x.as_str()) {
            reasoning.push_str(r);
        }
        if let Some(c) = delta.get("content").and_then(|x| x.as_str()) {
            content.push_str(c);
        }
    }
    assert_eq!(reasoning, "plan");
    assert_eq!(content, "answer");
    assert!(out.contains("data: [DONE]"));
    assert!(!out.contains("reasoning_truncated"));
}

fn req_status(raw: &[u8]) -> u16 {
    let mut cursor = Cursor::new(raw);
    match read_request(&mut cursor, 1024) {
        Ok(_) => 200,
        Err(resp) => resp.status,
    }
}

fn req_status_with_limit(raw: &[u8], max_header_bytes: usize, max_error_drain: usize) -> u16 {
    let mut cursor = Cursor::new(raw);
    match read_request_with_limits(&mut cursor, 1024, max_header_bytes, max_error_drain) {
        Ok(_) => 200,
        Err(resp) => resp.status,
    }
}

#[test]
fn http_reader_enforces_framing_and_header_limits() {
    // Oversized header line without newline is rejected without unbounded growth.
    let mut huge = b"GET / HTTP/1.1\r\nX: ".to_vec();
    huge.extend(std::iter::repeat_n(b'a', MAX_HEADER_BYTES + 1024));
    assert_eq!(req_status(&huge), 413);

    // Bare LF is not accepted.
    assert_eq!(req_status(b"GET / HTTP/1.1\nHost: x\n\n"), 400);
    // Malformed request line/version and invalid header names.
    assert_eq!(req_status(b"GET / HTTP/2.0\r\n\r\n"), 400);
    assert_eq!(req_status(b"GET / HTTP/1.1\r\nBad Name: x\r\n\r\n"), 400);
    assert_eq!(req_status(b"GET / HTTP/1.1\r\nBad\x01Name: x\r\n\r\n"), 400);
    // Conflicting/duplicate lengths and request smuggling attempts.
    assert_eq!(
        req_status(b"POST / HTTP/1.1\r\nContent-Length: 1\r\nContent-Length: 2\r\n\r\nab"),
        400
    );
    assert_eq!(
        req_status(
            b"POST / HTTP/1.1\r\nContent-Length: 1\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n\r\n"
        ),
        400
    );
    assert_eq!(
        req_status(b"POST / HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n\r\n"),
        411
    );
    assert_eq!(
        req_status(b"POST / HTTP/1.1\r\nTransfer-Encoding: gzip\r\n\r\n"),
        400
    );
    // Valid request still parses with expected body.
    let raw = b"POST /v1/tokenize?x=1 HTTP/1.1\r\nHost: localhost\r\nContent-Length: 2\r\n\r\nhi";
    let mut cursor = Cursor::new(&raw[..]);
    let req = read_request(&mut cursor, 1024).unwrap();
    assert_eq!(req.method, "POST");
    assert_eq!(req.path, "/v1/tokenize");
    assert_eq!(req.body, b"hi");
    // Declined body drains at most a bounded amount and returns 413.
    let raw = b"POST / HTTP/1.1\r\nContent-Length: 4096\r\n\r\n";
    let mut cursor = Cursor::new(&raw[..]);
    let resp = read_request(&mut cursor, 10).unwrap_err();
    assert_eq!(resp.status, 413);
}

#[test]
fn request_read_deadline_bounds_trickled_request() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let writer = std::thread::spawn(move || {
        let mut sock = TcpStream::connect(addr).unwrap();
        for _ in 0..30 {
            if sock.write_all(b"G").is_err() {
                break;
            }
            std::thread::sleep(Duration::from_millis(15));
        }
    });
    let (server, _) = listener.accept().unwrap();
    let mut reader = BufReader::new(DeadlineReader::new(server, Duration::from_millis(100)));
    let start = Instant::now();
    let resp = read_request(&mut reader, 1024).unwrap_err();
    assert_eq!(resp.status, 408);
    assert!(
        start.elapsed() < Duration::from_millis(800),
        "trickled request was not bounded: {:?}",
        start.elapsed()
    );
    drop(reader);
    writer.join().unwrap();
}

#[test]
fn sse_chat_flags_unclosed_reasoning_block() {
    let vocab = BpeVocab::base();
    let raw = "unfinished thinking";
    let ids = encode(raw, &vocab);
    let (tx, rx) = mpsc::channel();
    for &id in &ids {
        tx.send(StreamEvent::Token(id)).unwrap();
    }
    tx.send(StreamEvent::Done(Generation {
        tokens: ids.clone(),
        prefix_cache_hit_tokens: 0,
    }))
    .unwrap();
    let stream = SseStream {
        chat: true,
        thinking: true,
        prompt_tokens: 1,
        max_tokens: 64,
        eos: None,
        model_id: "0z".into(),
        rx,
    };
    let mut bytes = Vec::new();
    write_sse(&mut bytes, stream, &vocab).unwrap();
    let out = String::from_utf8(bytes).unwrap();
    let mut truncated = false;
    for line in out.lines() {
        let Some(payload) = line.strip_prefix("data: ") else {
            continue;
        };
        if payload == "[DONE]" {
            continue;
        }
        let v = parse_json(payload).unwrap();
        let choice = &v.get("choices").unwrap().as_array().unwrap()[0];
        if choice.get("reasoning_truncated").and_then(|x| x.as_bool()) == Some(true) {
            truncated = true;
        }
    }
    assert!(truncated, "{out}");
}

#[test]
fn configured_header_and_drain_limits_are_enforced() {
    assert_eq!(
        req_status_with_limit(b"GET / HTTP/1.1\r\nHost: x\r\n\r\n", 16, 0),
        413
    );
    assert_eq!(
        req_status_with_limit(b"GET / HTTP/1.1\r\nX: y\r\n\r\n", 32, 0),
        200
    );
    let oversized = b"POST / HTTP/1.1\r\nContent-Length: 2048\r\n\r\n";
    assert_eq!(req_status_with_limit(oversized, 1024, 8), 413);
}

#[test]
fn api_key_auth_protects_v1_and_stats_only() {
    let make = |path: &str, auth: Option<&str>| HttpRequest {
        method: "GET".into(),
        path: path.into(),
        headers: auth
            .map(|v| vec![("authorization".to_string(), v.to_string())])
            .unwrap_or_default(),
        body: Vec::new(),
    };
    assert!(auth_error_if_needed(&make("/health", None), Some("k")).is_none());
    assert!(auth_error_if_needed(&make("/", None), Some("k")).is_none());
    assert_eq!(
        auth_error_if_needed(&make("/v1/models", None), Some("k"))
            .unwrap()
            .status,
        401
    );
    assert_eq!(
        auth_error_if_needed(&make("/stats", None), Some("k"))
            .unwrap()
            .status,
        401
    );
    assert_eq!(
        auth_error_if_needed(&make("/v1/models", Some("Bearer wrong")), Some("k"))
            .unwrap()
            .status,
        401
    );
    assert!(auth_error_if_needed(&make("/v1/models", Some("Bearer k")), Some("k")).is_none());
    assert!(auth_error_if_needed(&make("/v1/models", Some("bearer k")), Some("k")).is_none());
    assert!(auth_error_if_needed(&make("/v1/models", None), None).is_none());
}
