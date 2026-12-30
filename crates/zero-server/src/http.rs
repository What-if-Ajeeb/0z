//! Minimal pure-std HTTP/1.1 server exposing the 0z generation scheduler.
//!
//! Routes:
//! - `GET  /health`            -> `{"status":"ok"}`
//! - `GET  /stats`             -> scheduler counters
//! - `GET  /v1/models`         -> model dimensions + paged KV info
//! - `POST /v1/tokenize`       -> `{"text": "..."} => {"ids": [...]}`
//! - `POST /v1/detokenize`     -> `{"ids": [...]} => {"text": "..."}`
//! - `POST /v1/completions`    -> `prompt` (string) or `prompt_ids` ([u32])
//! - `POST /v1/chat/completions` -> OpenAI-style `messages` (naive concat)
//!
//! One request per connection (`Connection: close`); `Content-Length` framing
//! only (chunked transfer-encoding is rejected).

use std::io::{BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::Duration;

use zero_core::ModelConfig;
use zero_econ::json::{parse_json, JsonValue};
use zero_infer::SamplerConfig;
use zero_model::Model;
use zero_tokenizer::{decode, encode, BpeVocab, EOS_ID};

use crate::disagg::DisaggRouter;
use crate::scheduler::{
    spawn_scheduler, Generation, SchedulerConfig, SchedulerHandle, SchedulerStats,
};

const MAX_HEADER_BYTES: usize = 64 * 1024;

#[derive(Debug, Clone)]
pub struct ServerConfig {
    pub max_body_bytes: usize,
}

impl Default for ServerConfig {
    fn default() -> Self {
        ServerConfig {
            max_body_bytes: 4 * 1024 * 1024,
        }
    }
}

#[derive(Debug, Clone)]
pub struct HttpRequest {
    pub method: String,
    pub path: String,
    pub headers: Vec<(String, String)>,
    pub body: Vec<u8>,
}

impl HttpRequest {
    pub fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(name))
            .map(|(_, v)| v.as_str())
    }
}

#[derive(Debug, Clone)]
pub struct HttpResponse {
    pub status: u16,
    pub headers: Vec<(String, String)>,
    pub body: Vec<u8>,
}

impl HttpResponse {
    pub fn new(status: u16, content_type: &str, body: Vec<u8>) -> Self {
        HttpResponse {
            status,
            headers: vec![("Content-Type".into(), content_type.into())],
            body,
        }
    }

    pub fn json(status: u16, value: &JsonValue) -> Self {
        Self::new(status, "application/json", value.to_json_string().into_bytes())
    }

    pub fn text(status: u16, text: impl Into<String>) -> Self {
        Self::new(status, "text/plain; charset=utf-8", text.into().into_bytes())
    }

    pub fn error(status: u16, message: &str) -> Self {
        let obj = JsonValue::Object(vec![(
            "error".into(),
            JsonValue::Object(vec![
                ("message".into(), JsonValue::String(message.into())),
                ("status".into(), JsonValue::Number(status as f64)),
            ]),
        )]);
        Self::json(status, &obj)
    }

    fn reason(status: u16) -> &'static str {
        match status {
            200 => "OK",
            400 => "Bad Request",
            404 => "Not Found",
            405 => "Method Not Allowed",
            408 => "Request Timeout",
            411 => "Length Required",
            413 => "Payload Too Large",
            500 => "Internal Server Error",
            503 => "Service Unavailable",
            _ => "Unknown",
        }
    }

    pub fn write_to<W: Write>(&self, w: &mut W) -> std::io::Result<()> {
        write!(
            w,
            "HTTP/1.1 {} {}\r\n",
            self.status,
            Self::reason(self.status)
        )?;
        write!(w, "Content-Length: {}\r\n", self.body.len())?;
        write!(w, "Connection: close\r\n")?;
        for (k, v) in &self.headers {
            write!(w, "{k}: {v}\r\n")?;
        }
        write!(w, "\r\n")?;
        w.write_all(&self.body)?;
        w.flush()
    }
}

enum Backend {
    Local(SchedulerHandle),
    Remote(Arc<DisaggRouter>),
}

impl Backend {
    fn generate(
        &self,
        prompt: Vec<u32>,
        max_new: usize,
        eos: Option<u32>,
    ) -> Result<Generation, String> {
        match self {
            Backend::Local(scheduler) => scheduler.generate(prompt, max_new, eos),
            Backend::Remote(router) => router.generate(prompt, max_new, eos),
        }
    }

    fn stats(&self) -> SchedulerStats {
        match self {
            Backend::Local(scheduler) => scheduler.stats(),
            Backend::Remote(router) => router.stats(),
        }
    }
}

/// Shared state used by connection threads to answer requests.
struct AppState {
    cfg: ModelConfig,
    vocab: Arc<BpeVocab>,
    backend: Backend,
    block_size: usize,
    max_body_bytes: usize,
}

pub struct ServerHandle {
    addr: SocketAddr,
    scheduler: Option<SchedulerHandle>,
    stop: Arc<AtomicBool>,
}

impl ServerHandle {
    pub fn addr(&self) -> SocketAddr {
        self.addr
    }

    /// Present when the server runs the local scheduler backend.
    pub fn scheduler(&self) -> Option<&SchedulerHandle> {
        self.scheduler.as_ref()
    }

    pub fn shutdown(&self) {
        self.stop.store(true, Ordering::SeqCst);
    }
}

pub struct Server;

impl Server {
    /// Bind and start the local scheduler + HTTP accept loop on `addr` (use
    /// `127.0.0.1:0` for an ephemeral port).
    pub fn start(
        addr: &str,
        model: Arc<Model>,
        vocab: Arc<BpeVocab>,
        sampler: SamplerConfig,
        sched_cfg: SchedulerConfig,
        server_cfg: ServerConfig,
    ) -> std::io::Result<ServerHandle> {
        if vocab.len() > model.cfg.vocab_size {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                format!(
                    "tokenizer vocab ({}) larger than model vocab_size ({})",
                    vocab.len(),
                    model.cfg.vocab_size
                ),
            ));
        }
        let cfg = model.cfg.clone();
        let block_size = sched_cfg.block_size.max(1);
        let scheduler = spawn_scheduler(Arc::clone(&model), sampler, sched_cfg);
        let handle = Self::start_with_backend(
            addr,
            cfg,
            vocab,
            Backend::Local(scheduler.clone()),
            block_size,
            server_cfg,
        )?;
        Ok(ServerHandle { scheduler: Some(scheduler), ..handle })
    }

    /// Bind and start the HTTP accept loop backed by remote prefill/decode
    /// worker services (no local model weights needed; only `cfg` for
    /// `/v1/models` metadata).
    pub fn start_remote(
        addr: &str,
        cfg: ModelConfig,
        vocab: Arc<BpeVocab>,
        router: Arc<DisaggRouter>,
        block_size: usize,
        server_cfg: ServerConfig,
    ) -> std::io::Result<ServerHandle> {
        if vocab.len() > cfg.vocab_size {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                format!(
                    "tokenizer vocab ({}) larger than model vocab_size ({})",
                    vocab.len(),
                    cfg.vocab_size
                ),
            ));
        }
        Self::start_with_backend(
            addr,
            cfg,
            vocab,
            Backend::Remote(router),
            block_size.max(1),
            server_cfg,
        )
    }

    fn start_with_backend(
        addr: &str,
        cfg: ModelConfig,
        vocab: Arc<BpeVocab>,
        backend: Backend,
        block_size: usize,
        server_cfg: ServerConfig,
    ) -> std::io::Result<ServerHandle> {
        let listener = TcpListener::bind(addr)?;
        let local_addr = listener.local_addr()?;
        listener.set_nonblocking(true)?;
        let stop = Arc::new(AtomicBool::new(false));
        let state = Arc::new(AppState {
            cfg,
            vocab,
            backend,
            block_size,
            max_body_bytes: server_cfg.max_body_bytes,
        });
        let stop_thread = Arc::clone(&stop);
        thread::Builder::new()
            .name("0z-http".into())
            .spawn(move || accept_loop(listener, state, stop_thread))?;
        Ok(ServerHandle {
            addr: local_addr,
            scheduler: None,
            stop,
        })
    }
}

fn accept_loop(listener: TcpListener, state: Arc<AppState>, stop: Arc<AtomicBool>) {
    while !stop.load(Ordering::SeqCst) {
        match listener.accept() {
            Ok((stream, _peer)) => {
                let state = Arc::clone(&state);
                let _ = thread::Builder::new()
                    .name("0z-http-conn".into())
                    .spawn(move || handle_connection(stream, state));
            }
            Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                thread::sleep(Duration::from_millis(5));
            }
            Err(_) => {
                thread::sleep(Duration::from_millis(20));
            }
        }
    }
}

fn handle_connection(stream: TcpStream, state: Arc<AppState>) {
    let _ = stream.set_read_timeout(Some(Duration::from_secs(30)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(30)));
    let _ = stream.set_nodelay(true);
    let mut reader = BufReader::new(match stream.try_clone() {
        Ok(s) => s,
        Err(_) => return,
    });
    let mut writer = stream;
    let response = match read_request(&mut reader, state.max_body_bytes) {
        Ok(req) => route(req, &state),
        Err(resp) => resp,
    };
    let _ = response.write_to(&mut writer);
}

fn read_request<R: BufRead>(reader: &mut R, max_body: usize) -> Result<HttpRequest, HttpResponse> {
    let mut header_bytes = Vec::new();
    loop {
        let mut line = Vec::new();
        let n = match reader.read_until(b'\n', &mut line) {
            Ok(n) => n,
            Err(_) => return Err(HttpResponse::error(400, "failed to read request")),
        };
        if n == 0 {
            return Err(HttpResponse::error(400, "empty request"));
        }
        header_bytes.extend_from_slice(&line);
        if header_bytes.len() > MAX_HEADER_BYTES {
            return Err(HttpResponse::error(413, "request headers too large"));
        }
        if line == b"\r\n" || line == b"\n" {
            break;
        }
    }
    let text = String::from_utf8_lossy(&header_bytes);
    let mut lines = text.split('\n').map(|l| l.trim_end_matches('\r'));
    let request_line = lines.next().unwrap_or("");
    let mut parts = request_line.split_whitespace();
    let method = parts.next().unwrap_or("").to_uppercase();
    let target = parts.next().unwrap_or("");
    let version = parts.next().unwrap_or("");
    if method.is_empty() || target.is_empty() || !version.starts_with("HTTP/1.") {
        return Err(HttpResponse::error(400, "malformed request line"));
    }
    let path = target.split('?').next().unwrap_or(target).to_string();
    let mut headers = Vec::new();
    for line in lines {
        if line.is_empty() {
            continue;
        }
        let Some((k, v)) = line.split_once(':') else {
            return Err(HttpResponse::error(400, "malformed header"));
        };
        headers.push((k.trim().to_string(), v.trim().to_string()));
    }
    let content_length: usize = headers
        .iter()
        .find(|(k, _)| k.eq_ignore_ascii_case("content-length"))
        .map(|(_, v)| {
            v.parse::<usize>()
                .map_err(|_| HttpResponse::error(400, "invalid Content-Length"))
        })
        .transpose()?
        .unwrap_or(0);
    if content_length > max_body {
        // Drain a bounded amount of the declined body so the client can finish
        // writing and read the 413 response instead of seeing a TCP reset.
        let drain = content_length.min(max_body.saturating_mul(4).saturating_add(1024));
        let mut sink = std::io::sink();
        let _ = std::io::copy(&mut reader.take(drain as u64), &mut sink);
        return Err(HttpResponse::error(413, "request body too large"));
    }
    if headers
        .iter()
        .any(|(k, v)| k.eq_ignore_ascii_case("transfer-encoding") && v.to_lowercase().contains("chunked"))
    {
        return Err(HttpResponse::error(411, "chunked transfer encoding is not supported"));
    }
    let mut body = vec![0u8; content_length];
    if content_length > 0 {
        reader
            .read_exact(&mut body)
            .map_err(|_| HttpResponse::error(400, "truncated request body"))?;
    }
    Ok(HttpRequest { method, path, headers, body })
}

fn route(req: HttpRequest, state: &AppState) -> HttpResponse {
    match (req.method.as_str(), req.path.as_str()) {
        ("GET", "/health") => {
            HttpResponse::json(200, &JsonValue::Object(vec![("status".into(), JsonValue::String("ok".into()))]))
        }
        ("GET", "/stats") => stats_response(&state.backend.stats()),
        ("GET", "/v1/models") => {
            let cfg = &state.cfg;
            let kv_bytes_per_token =
                2 * cfg.unique_blocks * cfg.n_kv_heads * cfg.head_dim * 4;
            HttpResponse::json(
                200,
                &JsonValue::Object(vec![
                    ("object".into(), JsonValue::String("list".into())),
                    (
                        "data".into(),
                        JsonValue::Array(vec![JsonValue::Object(vec![
                            ("id".into(), JsonValue::String("0z".into())),
                            ("object".into(), JsonValue::String("model".into())),
                            ("vocab_size".into(), JsonValue::Number(cfg.vocab_size as f64)),
                            ("context_len".into(), JsonValue::Number(cfg.context_len as f64)),
                            ("unique_blocks".into(), JsonValue::Number(cfg.unique_blocks as f64)),
                            ("loops".into(), JsonValue::Number(cfg.loops as f64)),
                            ("block_size".into(), JsonValue::Number(state.block_size as f64)),
                            ("kv_bytes_per_token".into(), JsonValue::Number(kv_bytes_per_token as f64)),
                        ])]),
                    ),
                ]),
            )
        }
        ("POST", "/v1/tokenize") => match parse_body(&req) {
            Ok(v) => match v.get("text").and_then(|t| t.as_str()) {
                Some(text) => {
                    let ids = encode(text, &state.vocab);
                    HttpResponse::json(200, &JsonValue::Object(vec![(
                        "ids".into(),
                        JsonValue::Array(ids.iter().map(|&i| JsonValue::Number(i as f64)).collect()),
                    )]))
                }
                None => HttpResponse::error(400, "missing string field `text`"),
            },
            Err(resp) => resp,
        },
        ("POST", "/v1/detokenize") => match parse_body(&req) {
            Ok(v) => match parse_id_array(&v, "ids") {
                Ok(ids) => {
                    let text = decode(&ids, &state.vocab);
                    HttpResponse::json(200, &JsonValue::Object(vec![(
                        "text".into(),
                        JsonValue::String(text),
                    )]))
                }
                Err(e) => HttpResponse::error(400, &e),
            },
            Err(resp) => resp,
        },
        ("POST", "/v1/completions") => completions(req, state, false),
        ("POST", "/v1/chat/completions") => completions(req, state, true),
        (_, "/health")
        | (_, "/stats")
        | (_, "/v1/models")
        | (_, "/v1/tokenize")
        | (_, "/v1/detokenize")
        | (_, "/v1/completions")
        | (_, "/v1/chat/completions") => HttpResponse::error(405, "method not allowed"),
        _ => HttpResponse::error(404, "not found"),
    }
}

fn parse_body(req: &HttpRequest) -> Result<JsonValue, HttpResponse> {
    let text = std::str::from_utf8(&req.body)
        .map_err(|_| HttpResponse::error(400, "request body is not valid UTF-8"))?;
    parse_json(text).map_err(|e| HttpResponse::error(400, &format!("invalid JSON: {e}")))
}

fn parse_id_array(v: &JsonValue, key: &str) -> Result<Vec<u32>, String> {
    let arr = v
        .get(key)
        .and_then(|x| x.as_array())
        .ok_or_else(|| format!("missing array field `{key}`"))?;
    let mut ids = Vec::with_capacity(arr.len());
    for (i, item) in arr.iter().enumerate() {
        let n = item
            .as_u64()
            .ok_or_else(|| format!("`{key}[{i}]` is not an integer"))?;
        if n > u32::MAX as u64 {
            return Err(format!("`{key}[{i}]` out of range"));
        }
        ids.push(n as u32);
    }
    Ok(ids)
}

fn stats_response(stats: &SchedulerStats) -> HttpResponse {
    HttpResponse::json(
        200,
        &JsonValue::Object(vec![
            ("admitted".into(), JsonValue::Number(stats.admitted as f64)),
            ("completed".into(), JsonValue::Number(stats.completed as f64)),
            ("failed".into(), JsonValue::Number(stats.failed as f64)),
            ("tokens_generated".into(), JsonValue::Number(stats.tokens_generated as f64)),
            ("prefix_lookups".into(), JsonValue::Number(stats.prefix_lookups as f64)),
            ("prefix_hits".into(), JsonValue::Number(stats.prefix_hits as f64)),
            ("prefix_tokens_saved".into(), JsonValue::Number(stats.prefix_tokens_saved as f64)),
        ]),
    )
}

fn completions(req: HttpRequest, state: &AppState, chat: bool) -> HttpResponse {
    let v = match parse_body(&req) {
        Ok(v) => v,
        Err(resp) => return resp,
    };
    let prompt: Vec<u32> = if chat {
        let Some(msgs) = v.get("messages").and_then(|m| m.as_array()) else {
            return HttpResponse::error(400, "missing array field `messages`");
        };
        let mut text = String::new();
        for (i, m) in msgs.iter().enumerate() {
            let content = m.get("content").and_then(|c| c.as_str()).unwrap_or("");
            let role = m.get("role").and_then(|r| r.as_str()).unwrap_or("user");
            if i > 0 {
                text.push('\n');
            }
            text.push_str(role);
            text.push_str(": ");
            text.push_str(content);
        }
        encode(&text, &state.vocab)
    } else if v.get("prompt_ids").is_some() {
        match parse_id_array(&v, "prompt_ids") {
            Ok(ids) => ids,
            Err(e) => return HttpResponse::error(400, &e),
        }
    } else if let Some(text) = v.get("prompt").and_then(|p| p.as_str()) {
        encode(text, &state.vocab)
    } else {
        return HttpResponse::error(400, "provide string `prompt` or array `prompt_ids`");
    };
    let max_tokens = match v.get("max_tokens") {
        Some(JsonValue::Null) | None => 16,
        Some(x) => match x.as_u64() {
            Some(n) => n as usize,
            None => return HttpResponse::error(400, "`max_tokens` must be a non-negative integer"),
        },
    };
    let eos = match v.get("eos") {
        None | Some(JsonValue::Null) => (state.vocab.len() > EOS_ID).then_some(EOS_ID),
        Some(x) => match x.as_u64() {
            Some(n) if n <= u32::MAX as u64 => Some(n as u32),
            _ => return HttpResponse::error(400, "`eos` must be a token id"),
        },
    };
    let cfg = &state.cfg;
    let prompt_tokens = prompt.len();
    if let Some(&bad) = prompt.iter().find(|&&t| t >= cfg.vocab_size) {
        return HttpResponse::error(400, &format!("prompt token {bad} >= vocab_size {}", cfg.vocab_size));
    }
    let gen = match state.backend.generate(prompt, max_tokens, eos) {
        Ok(g) => g,
        Err(e) => return HttpResponse::error(500, &e),
    };
    let text = decode(&gen.tokens, &state.vocab);
    let finish = if gen.tokens.len() >= max_tokens {
        "length"
    } else if gen.tokens.last().copied() == eos {
        "stop"
    } else {
        "length"
    };
    let ids = JsonValue::Array(gen.tokens.iter().map(|&t| JsonValue::Number(t as f64)).collect());
    let total = (prompt_tokens + gen.tokens.len()) as f64;
    let usage = JsonValue::Object(vec![
        ("prompt_tokens".into(), JsonValue::Number(prompt_tokens as f64)),
        ("completion_tokens".into(), JsonValue::Number(gen.tokens.len() as f64)),
        ("total_tokens".into(), JsonValue::Number(total)),
    ]);
    let body = if chat {
        JsonValue::Object(vec![
            ("id".into(), JsonValue::String("cmpl-0z".into())),
            ("object".into(), JsonValue::String("chat.completion".into())),
            ("model".into(), JsonValue::String("0z".into())),
            (
                "choices".into(),
                JsonValue::Array(vec![JsonValue::Object(vec![
                    ("index".into(), JsonValue::Number(0.0)),
                    (
                        "message".into(),
                        JsonValue::Object(vec![
                            ("role".into(), JsonValue::String("assistant".into())),
                            ("content".into(), JsonValue::String(text)),
                        ]),
                    ),
                    ("token_ids".into(), ids),
                    ("finish_reason".into(), JsonValue::String(finish.into())),
                    (
                        "prefix_cache_hit_tokens".into(),
                        JsonValue::Number(gen.prefix_cache_hit_tokens as f64),
                    ),
                ])]),
            ),
            ("usage".into(), usage),
        ])
    } else {
        JsonValue::Object(vec![
            ("id".into(), JsonValue::String("cmpl-0z".into())),
            ("object".into(), JsonValue::String("text_completion".into())),
            ("model".into(), JsonValue::String("0z".into())),
            (
                "choices".into(),
                JsonValue::Array(vec![JsonValue::Object(vec![
                    ("index".into(), JsonValue::Number(0.0)),
                    ("text".into(), JsonValue::String(text)),
                    ("token_ids".into(), ids),
                    ("finish_reason".into(), JsonValue::String(finish.into())),
                    (
                        "prefix_cache_hit_tokens".into(),
                        JsonValue::Number(gen.prefix_cache_hit_tokens as f64),
                    ),
                ])]),
            ),
            ("usage".into(), usage),
        ])
    };
    HttpResponse::json(200, &body)
}
