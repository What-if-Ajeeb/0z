//! `0z-harness` — pure-std simulated-user harness for the 0z HTTP server.
//!
//! Spawns N concurrent simulated users. Each user exercises the public HTTP
//! API like a real client:
//!   `/health`, `/v1/models`, `/v1/tokenize` + `/v1/detokenize` round-trip,
//!   `/v1/chat/completions`, then a mix of non-streaming and SSE-streaming
//!   `/v1/completions` requests. Latency percentiles, first-token latency for
//!   SSE, token counts and failures are aggregated in a final report.
//!
//! Also runs global preflight checks for 404 and validation-error (400) paths.
//! Exit code is 0 only if every check passed.

use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpStream;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use zero_econ::json::{parse_json, JsonValue};

const USAGE: &str = "\
usage: 0z-harness [--base URL] [--users N] [--requests N]
                  [--prompt TEXT] [--max-tokens N]
                  [--timeout-sec N] [--json]";

#[derive(Clone)]
struct Config {
    addr: String,
    users: usize,
    requests: usize,
    prompt: String,
    max_tokens: usize,
    timeout: Duration,
    json: bool,
}

#[derive(Default)]
struct Metrics {
    ok: u64,
    failed: u64,
    completions: u64,
    streams: u64,
    tokens: u64,
    health_ok: u64,
    models_ok: u64,
    tokenize_ok: u64,
    chat_ok: u64,
    preflight_ok: u64,
    latencies_ms: Vec<f64>,
    first_token_ms: Vec<f64>,
    failures: Vec<String>,
    samples: Vec<String>,
}

fn jstr(s: &str) -> JsonValue {
    JsonValue::String(s.to_string())
}

fn jnum(n: f64) -> JsonValue {
    JsonValue::Number(n)
}

fn jobj(fields: Vec<(&str, JsonValue)>) -> JsonValue {
    JsonValue::Object(
        fields
            .into_iter()
            .map(|(k, v)| (k.to_string(), v))
            .collect(),
    )
}

fn jarr_ids(ids: &[u32]) -> JsonValue {
    JsonValue::Array(ids.iter().map(|&i| jnum(i as f64)).collect())
}

fn elapsed_ms(start: Instant) -> f64 {
    start.elapsed().as_secs_f64() * 1000.0
}

fn normalize_ws(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

// ---- HTTP client (pure std) ----

struct HttpReply {
    status: u16,
    #[allow(dead_code)]
    headers: Vec<(String, String)>,
    body: Vec<u8>,
}

fn build_request(host: &str, method: &str, path: &str, body: Option<&str>) -> Vec<u8> {
    let body = body.unwrap_or("");
    format!(
        "{method} {path} HTTP/1.1\r\nHost: {host}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    )
    .into_bytes()
}

fn connect(addr: &str, timeout: Duration) -> Result<TcpStream, String> {
    let stream = TcpStream::connect(addr).map_err(|e| format!("connect {addr}: {e}"))?;
    stream
        .set_read_timeout(Some(timeout))
        .map_err(|e| format!("set read timeout: {e}"))?;
    stream
        .set_write_timeout(Some(timeout))
        .map_err(|e| format!("set write timeout: {e}"))?;
    Ok(stream)
}

fn decode_chunked(mut rest: &[u8]) -> Result<Vec<u8>, String> {
    let mut out = Vec::new();
    loop {
        let pos = rest
            .windows(2)
            .position(|w| w == b"\r\n")
            .ok_or_else(|| "missing chunk-size line".to_string())?;
        let line = std::str::from_utf8(&rest[..pos]).map_err(|e| e.to_string())?;
        let size_hex = line.split(';').next().unwrap_or(line).trim();
        let size = usize::from_str_radix(size_hex, 16)
            .map_err(|_| format!("invalid chunk size {size_hex:?}"))?;
        rest = &rest[pos + 2..];
        if size == 0 {
            break;
        }
        if rest.len() < size + 2 {
            return Err("truncated chunked body".into());
        }
        out.extend_from_slice(&rest[..size]);
        if &rest[size..size + 2] != b"\r\n" {
            return Err("missing CRLF after chunk".into());
        }
        rest = &rest[size + 2..];
    }
    Ok(out)
}

fn parse_http_reply(raw: &[u8]) -> Result<HttpReply, String> {
    let split = raw
        .windows(4)
        .position(|w| w == b"\r\n\r\n")
        .ok_or_else(|| "malformed HTTP response (no header terminator)".to_string())?;
    let head = String::from_utf8_lossy(&raw[..split]);
    let body_raw = &raw[split + 4..];
    let mut lines = head.split("\r\n");
    let status_line = lines
        .next()
        .ok_or_else(|| "empty HTTP response".to_string())?;
    let status = status_line
        .split_whitespace()
        .nth(1)
        .ok_or_else(|| format!("bad status line: {status_line}"))?
        .parse::<u16>()
        .map_err(|_| format!("bad status code in: {status_line}"))?;
    let mut headers = Vec::new();
    for line in lines {
        if let Some((k, v)) = line.split_once(':') {
            headers.push((k.trim().to_ascii_lowercase(), v.trim().to_string()));
        }
    }
    let chunked = headers
        .iter()
        .any(|(k, v)| k == "transfer-encoding" && v.to_ascii_lowercase().contains("chunked"));
    let body = if chunked {
        decode_chunked(body_raw)?
    } else {
        body_raw.to_vec()
    };
    Ok(HttpReply {
        status,
        headers,
        body,
    })
}

fn http_request(
    addr: &str,
    method: &str,
    path: &str,
    body: Option<&str>,
    timeout: Duration,
) -> Result<HttpReply, String> {
    let mut stream = connect(addr, timeout)?;
    let req = build_request(addr, method, path, body);
    stream
        .write_all(&req)
        .map_err(|e| format!("write {path}: {e}"))?;
    let mut raw = Vec::new();
    stream
        .read_to_end(&mut raw)
        .map_err(|e| format!("read {path}: {e}"))?;
    parse_http_reply(&raw)
}

fn json_request(
    addr: &str,
    method: &str,
    path: &str,
    body: Option<&JsonValue>,
    timeout: Duration,
) -> Result<(u16, JsonValue), String> {
    let body_str = body.map(|b| b.to_json_string());
    let reply = http_request(addr, method, path, body_str.as_deref(), timeout)?;
    let text = String::from_utf8_lossy(&reply.body);
    let value = parse_json(&text)
        .map_err(|e| format!("{method} {path}: invalid JSON response: {e}: {text:.120}"))?;
    Ok((reply.status, value))
}

struct SseOutcome {
    first_chunk_ms: Option<f64>,
    total_ms: f64,
    token_chunks: usize,
    text: String,
    finish_reason: Option<String>,
    usage_completion: Option<u64>,
}

fn sse_completion(cfg: &Config, prompt_ids: &[u32]) -> Result<SseOutcome, String> {
    let start = Instant::now();
    let mut stream = connect(&cfg.addr, cfg.timeout)?;
    let req_body = jobj(vec![
        ("prompt_ids", jarr_ids(prompt_ids)),
        ("max_tokens", jnum(cfg.max_tokens as f64)),
        ("eos", JsonValue::Null),
        ("stream", JsonValue::Bool(true)),
    ])
    .to_json_string();
    let req = build_request(&cfg.addr, "POST", "/v1/completions", Some(&req_body));
    stream
        .write_all(&req)
        .map_err(|e| format!("write SSE request: {e}"))?;
    let mut reader = BufReader::new(stream);

    let mut line = String::new();
    reader
        .read_line(&mut line)
        .map_err(|e| format!("read SSE status: {e}"))?;
    let status: u16 = line
        .split_whitespace()
        .nth(1)
        .ok_or_else(|| format!("bad SSE status line: {line:?}"))?
        .parse()
        .map_err(|_| format!("bad SSE status code: {line:?}"))?;
    if status != 200 {
        return Err(format!("SSE completions returned HTTP {status}"));
    }
    let mut headers = Vec::new();
    loop {
        line.clear();
        let n = reader
            .read_line(&mut line)
            .map_err(|e| format!("read SSE header: {e}"))?;
        if n == 0 || line.trim().is_empty() {
            break;
        }
        if let Some((k, v)) = line.split_once(':') {
            headers.push((k.trim().to_ascii_lowercase(), v.trim().to_string()));
        }
    }
    let content_type = headers
        .iter()
        .find(|(k, _)| k == "content-type")
        .map(|(_, v)| v.as_str())
        .unwrap_or("");
    if !content_type.contains("text/event-stream") {
        return Err(format!("expected text/event-stream, got {content_type:?}"));
    }
    let chunked = headers
        .iter()
        .any(|(k, v)| k == "transfer-encoding" && v.to_ascii_lowercase().contains("chunked"));
    if !chunked {
        return Err("SSE response is not chunked".into());
    }

    let mut sse_buf = String::new();
    let mut first_chunk_ms = None;
    let mut token_chunks = 0usize;
    let mut text = String::new();
    let mut finish_reason = None;
    let mut usage_completion = None;
    let mut done = false;

    loop {
        line.clear();
        let n = reader
            .read_line(&mut line)
            .map_err(|e| format!("read SSE chunk size: {e}"))?;
        if n == 0 {
            break;
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let size_hex = trimmed.split(';').next().unwrap_or(trimmed);
        let size = usize::from_str_radix(size_hex, 16)
            .map_err(|_| format!("invalid SSE chunk size {trimmed:?}"))?;
        if size == 0 {
            let mut tail = [0u8; 2];
            let _ = reader.read_exact(&mut tail);
            break;
        }
        let mut buf = vec![0u8; size];
        reader
            .read_exact(&mut buf)
            .map_err(|e| format!("read SSE chunk: {e}"))?;
        let mut crlf = [0u8; 2];
        reader
            .read_exact(&mut crlf)
            .map_err(|e| format!("read SSE chunk terminator: {e}"))?;
        sse_buf.push_str(&String::from_utf8_lossy(&buf));
        while let Some(pos) = sse_buf.find("\n\n") {
            let event = sse_buf[..pos].to_string();
            sse_buf.drain(..pos + 2);
            for ev_line in event.lines() {
                let ev_line = ev_line.trim_end_matches('\r');
                let Some(data) = ev_line.strip_prefix("data:") else {
                    continue;
                };
                let data = data.trim();
                if data == "[DONE]" {
                    done = true;
                    continue;
                }
                let value = parse_json(data)
                    .map_err(|e| format!("invalid SSE JSON event: {e}: {data:.120}"))?;
                if let Some(err) = value.get("error") {
                    return Err(format!("SSE error event: {}", err.to_json_string()));
                }
                if let Some(usage) = value.get("usage") {
                    usage_completion = usage.get("completion_tokens").and_then(|v| v.as_u64());
                }
                if let Some(choice) = value
                    .get("choices")
                    .and_then(|c| c.as_array())
                    .and_then(|a| a.first())
                {
                    if let Some(reason) = choice.get("finish_reason").and_then(|v| v.as_str()) {
                        finish_reason = Some(reason.to_string());
                    }
                    if let Some(piece) = choice.get("text").and_then(|v| v.as_str()) {
                        if !piece.is_empty() {
                            token_chunks += 1;
                            text.push_str(piece);
                            if first_chunk_ms.is_none() {
                                first_chunk_ms = Some(elapsed_ms(start));
                            }
                        }
                    }
                }
            }
        }
    }
    if !done {
        return Err("SSE stream ended without [DONE]".into());
    }
    Ok(SseOutcome {
        first_chunk_ms,
        total_ms: elapsed_ms(start),
        token_chunks,
        text,
        finish_reason,
        usage_completion,
    })
}

// ---- simulated user operations ----

fn record_failure(metrics: &Arc<Mutex<Metrics>>, msg: String) {
    let mut m = metrics.lock().unwrap();
    m.failed += 1;
    m.failures.push(msg);
}

fn check_health(cfg: &Config, metrics: &Arc<Mutex<Metrics>>) -> Result<(), String> {
    let (status, v) = json_request(&cfg.addr, "GET", "/health", None, cfg.timeout)?;
    if status != 200 || v.get("status").and_then(|x| x.as_str()) != Some("ok") {
        return Err(format!("health check failed: HTTP {status} {v:?}"));
    }
    {
        let mut m = metrics.lock().unwrap();
        m.ok += 1;
        m.health_ok += 1;
    }
    Ok(())
}

fn check_models(cfg: &Config, metrics: &Arc<Mutex<Metrics>>) -> Result<(), String> {
    let (status, v) = json_request(&cfg.addr, "GET", "/v1/models", None, cfg.timeout)?;
    if status != 200 {
        return Err(format!("models returned HTTP {status}"));
    }
    let data = v
        .get("data")
        .and_then(|x| x.as_array())
        .ok_or_else(|| "models response missing data array".to_string())?;
    if data.is_empty() || data[0].get("id").and_then(|x| x.as_str()).is_none() {
        return Err("models response has no model entry".into());
    }
    {
        let mut m = metrics.lock().unwrap();
        m.ok += 1;
        m.models_ok += 1;
    }
    Ok(())
}

fn check_tokenizer(cfg: &Config, metrics: &Arc<Mutex<Metrics>>) -> Result<Vec<u32>, String> {
    let body = jobj(vec![("text", jstr(&cfg.prompt))]);
    let (status, v) = json_request(&cfg.addr, "POST", "/v1/tokenize", Some(&body), cfg.timeout)?;
    if status != 200 {
        return Err(format!("tokenize returned HTTP {status}"));
    }
    let ids: Vec<u32> = v
        .get("ids")
        .and_then(|x| x.as_array())
        .ok_or_else(|| "tokenize response missing ids".to_string())?
        .iter()
        .map(|x| {
            x.as_u64()
                .map(|v| v as u32)
                .ok_or_else(|| "non-integer token id".to_string())
        })
        .collect::<Result<_, _>>()?;
    if ids.is_empty() {
        return Err("tokenize returned no ids".into());
    }
    let detok_body = jobj(vec![("ids", jarr_ids(&ids))]);
    let (status, v) = json_request(
        &cfg.addr,
        "POST",
        "/v1/detokenize",
        Some(&detok_body),
        cfg.timeout,
    )?;
    if status != 200 {
        return Err(format!("detokenize returned HTTP {status}"));
    }
    let text = v
        .get("text")
        .and_then(|x| x.as_str())
        .ok_or_else(|| "detokenize response missing text".to_string())?;
    if normalize_ws(text) != normalize_ws(&cfg.prompt) {
        return Err(format!(
            "tokenize/detokenize round-trip mismatch: {:?} vs {:?}",
            normalize_ws(text),
            normalize_ws(&cfg.prompt)
        ));
    }
    {
        let mut m = metrics.lock().unwrap();
        m.ok += 1;
        m.tokenize_ok += 1;
    }
    Ok(ids)
}

fn check_chat(cfg: &Config, metrics: &Arc<Mutex<Metrics>>) -> Result<(), String> {
    let max_tokens = cfg.max_tokens.clamp(1, 4);
    let body = jobj(vec![
        (
            "messages",
            JsonValue::Array(vec![jobj(vec![
                ("role", jstr("user")),
                ("content", jstr(&cfg.prompt)),
            ])]),
        ),
        ("max_tokens", jnum(max_tokens as f64)),
        ("eos", JsonValue::Null),
    ]);
    let (status, v) = json_request(
        &cfg.addr,
        "POST",
        "/v1/chat/completions",
        Some(&body),
        cfg.timeout,
    )?;
    if status != 200 {
        return Err(format!("chat completions returned HTTP {status}"));
    }
    if v.get("object").and_then(|x| x.as_str()) != Some("chat.completion") {
        return Err("chat completions bad object field".into());
    }
    let content = v
        .get("choices")
        .and_then(|x| x.as_array())
        .and_then(|a| a.first())
        .and_then(|c| c.get("message"))
        .and_then(|m| m.get("content"))
        .and_then(|x| x.as_str())
        .ok_or_else(|| "chat response missing message content".to_string())?;
    let _ = content;
    {
        let mut m = metrics.lock().unwrap();
        m.ok += 1;
        m.chat_ok += 1;
    }
    Ok(())
}

fn run_nonstream_completion(
    cfg: &Config,
    user: usize,
    metrics: &Arc<Mutex<Metrics>>,
) -> Result<(), String> {
    let body = jobj(vec![
        ("prompt", jstr(&cfg.prompt)),
        ("max_tokens", jnum(cfg.max_tokens as f64)),
        ("eos", JsonValue::Null),
    ]);
    let start = Instant::now();
    let (status, v) = json_request(
        &cfg.addr,
        "POST",
        "/v1/completions",
        Some(&body),
        cfg.timeout,
    )?;
    let elapsed = elapsed_ms(start);
    if status != 200 {
        return Err(format!("user {user}: completions returned HTTP {status}"));
    }
    let choice = v
        .get("choices")
        .and_then(|x| x.as_array())
        .and_then(|a| a.first())
        .ok_or_else(|| format!("user {user}: completions missing choices"))?;
    let ids: Vec<u32> = choice
        .get("token_ids")
        .and_then(|x| x.as_array())
        .ok_or_else(|| format!("user {user}: completions missing token_ids"))?
        .iter()
        .map(|x| {
            x.as_u64()
                .map(|v| v as u32)
                .ok_or_else(|| format!("user {user}: non-integer token id"))
        })
        .collect::<Result<_, _>>()?;
    if ids.is_empty() || ids.len() > cfg.max_tokens {
        return Err(format!(
            "user {user}: bad token count {} (max {})",
            ids.len(),
            cfg.max_tokens
        ));
    }
    let text = choice
        .get("text")
        .and_then(|x| x.as_str())
        .ok_or_else(|| format!("user {user}: completions missing text"))?;
    if choice
        .get("finish_reason")
        .and_then(|x| x.as_str())
        .is_none()
    {
        return Err(format!("user {user}: completions missing finish_reason"));
    }
    let completion_tokens = v
        .get("usage")
        .and_then(|u| u.get("completion_tokens"))
        .and_then(|x| x.as_u64())
        .ok_or_else(|| format!("user {user}: completions missing usage.completion_tokens"))?;
    if completion_tokens != ids.len() as u64 {
        return Err(format!(
            "user {user}: usage.completion_tokens={completion_tokens} != token_ids={}",
            ids.len()
        ));
    }

    let mut m = metrics.lock().unwrap();
    m.ok += 1;
    m.completions += 1;
    m.tokens += completion_tokens;
    m.latencies_ms.push(elapsed);
    if m.samples.len() < 2 {
        m.samples.push(format!(
            "user {user} (non-stream, {elapsed:.1} ms): {}",
            text.trim()
        ));
    }
    Ok(())
}

fn run_stream_completion(
    cfg: &Config,
    user: usize,
    prompt_ids: &[u32],
    metrics: &Arc<Mutex<Metrics>>,
) -> Result<(), String> {
    let out = sse_completion(cfg, prompt_ids)?;
    if out.finish_reason.is_none() {
        return Err(format!("user {user}: SSE missing finish_reason"));
    }
    let usage = out
        .usage_completion
        .ok_or_else(|| format!("user {user}: SSE missing final usage"))?;
    if usage == 0 || usage > cfg.max_tokens as u64 {
        return Err(format!(
            "user {user}: SSE bad completion token count {usage} (max {})",
            cfg.max_tokens
        ));
    }
    if out.token_chunks == 0 {
        return Err(format!("user {user}: SSE produced no text chunks"));
    }

    let first = out.first_chunk_ms.unwrap_or(out.total_ms);
    let mut m = metrics.lock().unwrap();
    m.ok += 1;
    m.completions += 1;
    m.streams += 1;
    m.tokens += usage;
    m.latencies_ms.push(out.total_ms);
    m.first_token_ms.push(first);
    if m.samples.len() < 2 {
        m.samples.push(format!(
            "user {user} (stream, first-token {first:.1} ms, total {:.1} ms): {}",
            out.total_ms,
            out.text.trim()
        ));
    }
    Ok(())
}

fn run_user(cfg: Arc<Config>, user: usize, metrics: Arc<Mutex<Metrics>>) {
    if let Err(e) = check_health(&cfg, &metrics) {
        record_failure(&metrics, format!("user {user}: {e}"));
        return;
    }
    if let Err(e) = check_models(&cfg, &metrics) {
        record_failure(&metrics, format!("user {user}: {e}"));
        return;
    }
    let prompt_ids = match check_tokenizer(&cfg, &metrics) {
        Ok(ids) => ids,
        Err(e) => {
            record_failure(&metrics, format!("user {user}: {e}"));
            return;
        }
    };
    if let Err(e) = check_chat(&cfg, &metrics) {
        record_failure(&metrics, format!("user {user}: {e}"));
        return;
    }
    for i in 0..cfg.requests {
        let res = if i % 2 == 0 {
            run_nonstream_completion(&cfg, user, &metrics)
        } else {
            run_stream_completion(&cfg, user, &prompt_ids, &metrics)
        };
        if let Err(e) = res {
            record_failure(&metrics, format!("user {user}: {e}"));
        }
    }
}

fn preflight(cfg: &Config, metrics: &Arc<Mutex<Metrics>>) {
    let checks: Vec<(&str, Result<bool, String>)> = vec![
        (
            "404 unknown route",
            http_request(&cfg.addr, "GET", "/nope", None, cfg.timeout).map(|r| r.status == 404),
        ),
        (
            "400 invalid prompt token",
            json_request(
                &cfg.addr,
                "POST",
                "/v1/completions",
                Some(&jobj(vec![
                    ("prompt_ids", JsonValue::Array(vec![jnum(999_999.0)])),
                    ("max_tokens", jnum(1.0)),
                    ("eos", JsonValue::Null),
                ])),
                cfg.timeout,
            )
            .map(|(status, _)| status == 400),
        ),
        (
            "400 malformed JSON",
            http_request(&cfg.addr, "POST", "/v1/completions", Some("{"), cfg.timeout)
                .map(|r| r.status == 400),
        ),
    ];
    for (name, res) in checks {
        match res {
            Ok(true) => {
                let mut m = metrics.lock().unwrap();
                m.ok += 1;
                m.preflight_ok += 1;
            }
            Ok(false) => record_failure(metrics, format!("preflight {name}: wrong status")),
            Err(e) => record_failure(metrics, format!("preflight {name}: {e}")),
        }
    }
}

// ---- reporting ----

fn percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((p / 100.0) * (sorted.len() as f64 - 1.0)).ceil() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

fn latency_stats(values: &[f64]) -> (f64, f64, f64, f64) {
    if values.is_empty() {
        return (0.0, 0.0, 0.0, 0.0);
    }
    let mut sorted = values.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let avg = sorted.iter().sum::<f64>() / sorted.len() as f64;
    (
        avg,
        percentile(&sorted, 50.0),
        percentile(&sorted, 95.0),
        *sorted.last().unwrap(),
    )
}

fn json_report(cfg: &Config, metrics: &Metrics, wall_secs: f64) -> JsonValue {
    let (lat_avg, lat_p50, lat_p95, lat_max) = latency_stats(&metrics.latencies_ms);
    let (ft_avg, ft_p50, ft_p95, ft_max) = latency_stats(&metrics.first_token_ms);
    let passed = metrics.failed == 0;
    jobj(vec![
        ("object", jstr("0z.harness.v1")),
        ("status", jstr(if passed { "pass" } else { "fail" })),
        ("base", jstr(&cfg.addr)),
        ("users", jnum(cfg.users as f64)),
        ("requests_per_user", jnum(cfg.requests as f64)),
        ("prompt", jstr(&cfg.prompt)),
        ("max_tokens", jnum(cfg.max_tokens as f64)),
        ("wall_secs", jnum(wall_secs)),
        ("ok", jnum(metrics.ok as f64)),
        ("failed", jnum(metrics.failed as f64)),
        ("completions", jnum(metrics.completions as f64)),
        ("stream_completions", jnum(metrics.streams as f64)),
        ("tokens_generated", jnum(metrics.tokens as f64)),
        (
            "checks",
            jobj(vec![
                ("preflight_ok", jnum(metrics.preflight_ok as f64)),
                ("health_ok", jnum(metrics.health_ok as f64)),
                ("models_ok", jnum(metrics.models_ok as f64)),
                ("tokenize_ok", jnum(metrics.tokenize_ok as f64)),
                ("chat_ok", jnum(metrics.chat_ok as f64)),
            ]),
        ),
        (
            "latency_ms",
            jobj(vec![
                ("avg", jnum(lat_avg)),
                ("p50", jnum(lat_p50)),
                ("p95", jnum(lat_p95)),
                ("max", jnum(lat_max)),
            ]),
        ),
        (
            "first_token_ms",
            jobj(vec![
                ("avg", jnum(ft_avg)),
                ("p50", jnum(ft_p50)),
                ("p95", jnum(ft_p95)),
                ("max", jnum(ft_max)),
            ]),
        ),
        (
            "failures",
            JsonValue::Array(metrics.failures.iter().map(|s| jstr(s)).collect()),
        ),
        (
            "samples",
            JsonValue::Array(metrics.samples.iter().map(|s| jstr(s)).collect()),
        ),
        (
            "throughput",
            jobj(vec![
                (
                    "completions_per_sec",
                    jnum(if wall_secs > 0.0 {
                        metrics.completions as f64 / wall_secs
                    } else {
                        0.0
                    }),
                ),
                (
                    "tokens_per_sec",
                    jnum(if wall_secs > 0.0 {
                        metrics.tokens as f64 / wall_secs
                    } else {
                        0.0
                    }),
                ),
            ]),
        ),
    ])
}

fn print_human(cfg: &Config, metrics: &Metrics, wall_secs: f64) {
    let (lat_avg, lat_p50, lat_p95, lat_max) = latency_stats(&metrics.latencies_ms);
    let (ft_avg, ft_p50, ft_p95, ft_max) = latency_stats(&metrics.first_token_ms);
    let passed = metrics.failed == 0;
    println!(
        "0z-harness: {}  (base={}, users={}, requests/user={}, prompt={:?}, max_tokens={})",
        if passed { "PASS" } else { "FAIL" },
        cfg.addr,
        cfg.users,
        cfg.requests,
        cfg.prompt,
        cfg.max_tokens
    );
    println!(
        "  checks: preflight={} health={} models={} tokenize/detok={} chat={}",
        metrics.preflight_ok,
        metrics.health_ok,
        metrics.models_ok,
        metrics.tokenize_ok,
        metrics.chat_ok
    );
    println!(
        "  completions: ok={} stream={} failed={} tokens={} wall={:.2}s ({:.1} req/s, {:.1} tok/s)",
        metrics.completions,
        metrics.streams,
        metrics.failed,
        metrics.tokens,
        wall_secs,
        if wall_secs > 0.0 {
            metrics.completions as f64 / wall_secs
        } else {
            0.0
        },
        if wall_secs > 0.0 {
            metrics.tokens as f64 / wall_secs
        } else {
            0.0
        }
    );
    println!("  latency (ms): avg={lat_avg:.1} p50={lat_p50:.1} p95={lat_p95:.1} max={lat_max:.1}");
    println!(
        "  first token SSE (ms): avg={ft_avg:.1} p50={ft_p50:.1} p95={ft_p95:.1} max={ft_max:.1}"
    );
    for sample in &metrics.samples {
        println!("  sample: {sample}");
    }
    if !metrics.failures.is_empty() {
        for f in &metrics.failures {
            println!("  FAILURE: {f}");
        }
    }
}

fn parse_base(base: &str) -> Result<String, String> {
    let rest = if let Some(r) = base.strip_prefix("http://") {
        r
    } else if base.starts_with("https://") {
        return Err("only http:// is supported (server is plain HTTP)".into());
    } else {
        base
    };
    let addr = rest.trim_end_matches('/');
    if addr.is_empty() || addr.contains('/') {
        return Err(format!("invalid base URL: {base}"));
    }
    if addr.contains(':') {
        Ok(addr.to_string())
    } else {
        Ok(format!("{addr}:8080"))
    }
}

fn parse_args() -> Result<Config, String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut base = "http://127.0.0.1:8080".to_string();
    let mut users = 4usize;
    let mut requests = 3usize;
    let mut prompt = "0z is a".to_string();
    let mut max_tokens = 12usize;
    let mut timeout_secs = 30u64;
    let mut json = false;
    let mut i = 0;
    while i < args.len() {
        let flag = args[i].as_str();
        let next = |i: &mut usize| -> Result<String, String> {
            let v = args
                .get(*i + 1)
                .ok_or_else(|| format!("missing value for {flag}"))?
                .clone();
            *i += 2;
            Ok(v)
        };
        match flag {
            "--base" | "--url" => base = next(&mut i)?,
            "--users" => {
                users = next(&mut i)?
                    .parse()
                    .map_err(|_| "invalid --users".to_string())?
            }
            "--requests" => {
                requests = next(&mut i)?
                    .parse()
                    .map_err(|_| "invalid --requests".to_string())?
            }
            "--prompt" => prompt = next(&mut i)?,
            "--max-tokens" => {
                max_tokens = next(&mut i)?
                    .parse()
                    .map_err(|_| "invalid --max-tokens".to_string())?
            }
            "--timeout-sec" => {
                timeout_secs = next(&mut i)?
                    .parse()
                    .map_err(|_| "invalid --timeout-sec".to_string())?
            }
            "--json" => {
                json = true;
                i += 1;
            }
            "-h" | "--help" => {
                println!("{USAGE}");
                std::process::exit(0);
            }
            other => return Err(format!("unknown argument: {other}")),
        }
    }
    if users == 0 {
        return Err("--users must be >= 1".into());
    }
    if prompt.trim().is_empty() {
        return Err("--prompt must not be empty".into());
    }
    if max_tokens == 0 {
        return Err("--max-tokens must be >= 1".into());
    }
    if timeout_secs == 0 {
        return Err("--timeout-sec must be >= 1".into());
    }
    let addr = parse_base(&base)?;
    Ok(Config {
        addr,
        users,
        requests,
        prompt,
        max_tokens,
        timeout: Duration::from_secs(timeout_secs),
        json,
    })
}

fn main() {
    let cfg = match parse_args() {
        Ok(c) => Arc::new(c),
        Err(e) => {
            eprintln!("{e}\n{USAGE}");
            std::process::exit(2);
        }
    };
    let metrics = Arc::new(Mutex::new(Metrics::default()));
    let start = Instant::now();

    preflight(&cfg, &metrics);

    let mut handles = Vec::new();
    for user in 0..cfg.users {
        let cfg = Arc::clone(&cfg);
        let metrics = Arc::clone(&metrics);
        handles.push(
            std::thread::Builder::new()
                .name(format!("0z-user-{user}"))
                .spawn(move || run_user(cfg, user, metrics))
                .expect("failed to spawn simulated user"),
        );
    }
    for h in handles {
        let _ = h.join();
    }
    let wall_secs = start.elapsed().as_secs_f64();
    let m = metrics.lock().unwrap();
    if cfg.json {
        println!("{}", json_report(&cfg, &m, wall_secs).to_json_string());
    } else {
        print_human(&cfg, &m, wall_secs);
    }
    if m.failed > 0 {
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_base_handles_urls() {
        assert_eq!(
            parse_base("http://localhost:8080").unwrap(),
            "localhost:8080"
        );
        assert_eq!(
            parse_base("http://127.0.0.1:8080/").unwrap(),
            "127.0.0.1:8080"
        );
        assert_eq!(parse_base("localhost").unwrap(), "localhost:8080");
        assert!(parse_base("https://example.com").is_err());
        assert!(parse_base("http://host:1/path").is_err());
    }

    #[test]
    fn chunked_decoder_reads_multiple_chunks() {
        let raw = b"5\r\nhello\r\n6\r\n world\r\n0\r\n\r\n";
        assert_eq!(decode_chunked(raw).unwrap(), b"hello world");
        assert!(decode_chunked(b"5\r\nhello").is_err());
    }

    #[test]
    fn percentile_and_latency_stats_work() {
        let (avg, p50, p95, max) = latency_stats(&[10.0, 20.0, 30.0, 40.0]);
        assert!((avg - 25.0).abs() < 1e-9);
        assert_eq!(p50, 30.0);
        assert_eq!(p95, 40.0);
        assert_eq!(max, 40.0);
        assert_eq!(latency_stats(&[]), (0.0, 0.0, 0.0, 0.0));
    }
}
