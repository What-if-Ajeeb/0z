//! Minimal pure-std HTTP/1.1 server exposing the 0z generation scheduler.
//!
//! Routes:
//! - `GET  /`                  -> embedded 0z Web UI (chat + browser harness + status)
//! - `GET  /app.css`, `/app.js` -> embedded UI assets
//! - `GET  /health`            -> `{"status":"ok"}`
//! - `GET  /stats`             -> scheduler counters
//! - `GET  /v1/models`         -> model dimensions + paged KV info
//! - `POST /v1/tokenize`       -> `{"text": "..."} => {"ids": [...]}`
//! - `POST /v1/detokenize`     -> `{"ids": [...]} => {"text": "..."}`
//! - `POST /v1/completions`    -> `prompt` (string) or `prompt_ids` ([u32])
//! - `POST /v1/chat/completions` -> OpenAI-style `messages` (naive concat)
//!
//! One request per connection (`Connection: close`); `Content-Length` request
//! framing only (chunked request bodies are rejected). Responses use
//! `Content-Length`, except `"stream": true` completions which return
//! `text/event-stream` with chunked transfer encoding (SSE).

use std::io::{BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc};
use std::thread;
use std::time::Duration;

use zero_core::ModelConfig;
use zero_econ::json::{parse_json, JsonValue};
use zero_infer::{SamplerConfig, SamplerOverrides};
use zero_model::Model;
use zero_tokenizer::{
    decode, encode, encode_chat_prompt_with_thinking, encode_prompt, split_reasoning, BpeVocab,
    ReasoningStream, BOS_ID, EOS_ID, UNK_ID,
};

use crate::disagg::DisaggRouter;
use crate::scheduler::{
    spawn_scheduler, Generation, SchedulerConfig, SchedulerHandle, SchedulerStats, StreamEvent,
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

/// State for a Server-Sent Events completion stream.
pub struct SseStream {
    chat: bool,
    thinking: bool,
    prompt_tokens: usize,
    max_tokens: usize,
    eos: Option<u32>,
    rx: mpsc::Receiver<StreamEvent>,
}

pub struct HttpResponse {
    pub status: u16,
    pub headers: Vec<(String, String)>,
    pub body: Vec<u8>,
    stream: Option<SseStream>,
}

impl HttpResponse {
    pub fn new(status: u16, content_type: &str, body: Vec<u8>) -> Self {
        HttpResponse {
            status,
            headers: vec![("Content-Type".into(), content_type.into())],
            body,
            stream: None,
        }
    }

    fn sse(stream: SseStream) -> Self {
        HttpResponse {
            status: 200,
            headers: vec![
                (
                    "Content-Type".into(),
                    "text/event-stream; charset=utf-8".into(),
                ),
                ("Cache-Control".into(), "no-cache".into()),
            ],
            body: Vec::new(),
            stream: Some(stream),
        }
    }

    pub fn json(status: u16, value: &JsonValue) -> Self {
        Self::new(
            status,
            "application/json",
            value.to_json_string().into_bytes(),
        )
    }

    pub fn text(status: u16, text: impl Into<String>) -> Self {
        Self::new(
            status,
            "text/plain; charset=utf-8",
            text.into().into_bytes(),
        )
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
        sampler: SamplerOverrides,
    ) -> Result<Generation, String> {
        match self {
            Backend::Local(scheduler) => {
                scheduler.generate_with_sampler(prompt, max_new, eos, sampler)
            }
            Backend::Remote(router) => router.generate_with_sampler(prompt, max_new, eos, &sampler),
        }
    }

    fn stream(
        &self,
        prompt: Vec<u32>,
        max_new: usize,
        eos: Option<u32>,
        sampler: SamplerOverrides,
    ) -> Result<mpsc::Receiver<StreamEvent>, String> {
        match self {
            Backend::Local(scheduler) => {
                scheduler.submit_with_sampler(prompt, max_new, eos, sampler)
            }
            Backend::Remote(router) => {
                let (tx, rx) = mpsc::channel();
                let router = Arc::clone(router);
                thread::Builder::new()
                    .name("0z-remote-stream".into())
                    .spawn(move || {
                        let tx_tokens = tx.clone();
                        match router.generate_stream_with_sampler(
                            prompt,
                            max_new,
                            eos,
                            &sampler,
                            |tok| tx_tokens.send(StreamEvent::Token(tok)).is_ok(),
                        ) {
                            Ok(gen) => {
                                let _ = tx.send(StreamEvent::Done(gen));
                            }
                            Err(e) => {
                                let _ = tx.send(StreamEvent::Error(e));
                            }
                        }
                    })
                    .map_err(|e| format!("failed to spawn stream thread: {e}"))?;
                Ok(rx)
            }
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
        if let Err(msg) = sampler.validate() {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                format!("invalid sampler config: {msg}"),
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
        Ok(ServerHandle {
            scheduler: Some(scheduler),
            ..handle
        })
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
    if let Some(stream) = response.stream {
        let _ = write_sse(&mut writer, stream, &state.vocab);
    } else {
        let _ = response.write_to(&mut writer);
    }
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
    if headers.iter().any(|(k, v)| {
        k.eq_ignore_ascii_case("transfer-encoding") && v.to_lowercase().contains("chunked")
    }) {
        return Err(HttpResponse::error(
            411,
            "chunked transfer encoding is not supported",
        ));
    }
    let mut body = vec![0u8; content_length];
    if content_length > 0 {
        reader
            .read_exact(&mut body)
            .map_err(|_| HttpResponse::error(400, "truncated request body"))?;
    }
    Ok(HttpRequest {
        method,
        path,
        headers,
        body,
    })
}

const WEB_INDEX_HTML: &str = include_str!("../web/index.html");
const WEB_APP_CSS: &str = include_str!("../web/app.css");
const WEB_APP_JS: &str = include_str!("../web/app.js");

fn route(req: HttpRequest, state: &AppState) -> HttpResponse {
    match (req.method.as_str(), req.path.as_str()) {
        ("GET", "/") | ("GET", "/index.html") => HttpResponse::new(
            200,
            "text/html; charset=utf-8",
            WEB_INDEX_HTML.as_bytes().to_vec(),
        ),
        ("GET", "/app.css") => HttpResponse::new(
            200,
            "text/css; charset=utf-8",
            WEB_APP_CSS.as_bytes().to_vec(),
        ),
        ("GET", "/app.js") => HttpResponse::new(
            200,
            "application/javascript; charset=utf-8",
            WEB_APP_JS.as_bytes().to_vec(),
        ),
        ("GET", "/health") => HttpResponse::json(
            200,
            &JsonValue::Object(vec![("status".into(), JsonValue::String("ok".into()))]),
        ),
        ("GET", "/stats") => stats_response(&state.backend.stats()),
        ("GET", "/v1/models") => {
            let cfg = &state.cfg;
            let kv_bytes_per_token = 2 * cfg.effective_depth() * cfg.n_kv_heads * cfg.head_dim * 4;
            HttpResponse::json(
                200,
                &JsonValue::Object(vec![
                    ("object".into(), JsonValue::String("list".into())),
                    (
                        "data".into(),
                        JsonValue::Array(vec![JsonValue::Object(vec![
                            ("id".into(), JsonValue::String("0z".into())),
                            ("object".into(), JsonValue::String("model".into())),
                            (
                                "vocab_size".into(),
                                JsonValue::Number(cfg.vocab_size as f64),
                            ),
                            (
                                "context_len".into(),
                                JsonValue::Number(cfg.context_len as f64),
                            ),
                            (
                                "unique_blocks".into(),
                                JsonValue::Number(cfg.unique_blocks as f64),
                            ),
                            ("loops".into(), JsonValue::Number(cfg.loops as f64)),
                            (
                                "block_size".into(),
                                JsonValue::Number(state.block_size as f64),
                            ),
                            (
                                "kv_bytes_per_token".into(),
                                JsonValue::Number(kv_bytes_per_token as f64),
                            ),
                        ])]),
                    ),
                ]),
            )
        }
        ("POST", "/v1/tokenize") => match parse_body(&req) {
            Ok(v) => match v.get("text").and_then(|t| t.as_str()) {
                Some(text) => {
                    let ids = encode(text, &state.vocab);
                    HttpResponse::json(
                        200,
                        &JsonValue::Object(vec![(
                            "ids".into(),
                            JsonValue::Array(
                                ids.iter().map(|&i| JsonValue::Number(i as f64)).collect(),
                            ),
                        )]),
                    )
                }
                None => HttpResponse::error(400, "missing string field `text`"),
            },
            Err(resp) => resp,
        },
        ("POST", "/v1/detokenize") => match parse_body(&req) {
            Ok(v) => match parse_id_array(&v, "ids") {
                Ok(ids) => {
                    let text = decode(&ids, &state.vocab);
                    HttpResponse::json(
                        200,
                        &JsonValue::Object(vec![("text".into(), JsonValue::String(text))]),
                    )
                }
                Err(e) => HttpResponse::error(400, &e),
            },
            Err(resp) => resp,
        },
        ("POST", "/v1/completions") => completions(req, state, false),
        ("POST", "/v1/chat/completions") => completions(req, state, true),
        (_, "/")
        | (_, "/index.html")
        | (_, "/app.css")
        | (_, "/app.js")
        | (_, "/health")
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

fn parse_sampler_overrides(v: &JsonValue) -> Result<SamplerOverrides, String> {
    let mut out = SamplerOverrides::default();
    let finite_f32 = |x: &JsonValue, name: &str| -> Result<f32, String> {
        let f = x
            .as_f64()
            .ok_or_else(|| format!("`{name}` must be a number"))?;
        let f32v = f as f32;
        if !f.is_finite() || !f32v.is_finite() {
            return Err(format!("`{name}` must be finite"));
        }
        Ok(f32v)
    };
    if let Some(x) = v.get("temperature") {
        if !matches!(x, JsonValue::Null) {
            let t = finite_f32(x, "temperature")?;
            if t < 0.0 {
                return Err("`temperature` must be >= 0".into());
            }
            out.temperature = Some(t);
        }
    }
    if let Some(x) = v.get("top_k") {
        if !matches!(x, JsonValue::Null) {
            let n = x
                .as_u64()
                .ok_or_else(|| "`top_k` must be a non-negative integer".to_string())?;
            let k = usize::try_from(n).map_err(|_| "`top_k` out of range".to_string())?;
            out.top_k = Some(k);
        }
    }
    if let Some(x) = v.get("top_p") {
        if !matches!(x, JsonValue::Null) {
            let p = finite_f32(x, "top_p")?;
            if p <= 0.0 || p > 1.0 {
                return Err("`top_p` must be in (0, 1]".into());
            }
            out.top_p = Some(p);
        }
    }
    if let Some(x) = v.get("repetition_penalty") {
        if !matches!(x, JsonValue::Null) {
            let p = finite_f32(x, "repetition_penalty")?;
            if p <= 0.0 {
                return Err("`repetition_penalty` must be > 0".into());
            }
            out.repetition_penalty = Some(p);
        }
    }
    if let Some(x) = v.get("seed") {
        if !matches!(x, JsonValue::Null) {
            let s = x
                .as_u64()
                .ok_or_else(|| "`seed` must be a non-negative integer".to_string())?;
            out.seed = Some(s);
        }
    }
    Ok(out)
}

fn parse_thinking_flag(v: &JsonValue) -> Result<bool, String> {
    let mut enabled: Option<bool> = None;
    for key in ["thinking", "enable_thinking"] {
        let Some(x) = v.get(key) else { continue };
        if matches!(x, JsonValue::Null) {
            continue;
        }
        let b = x
            .as_bool()
            .ok_or_else(|| format!("`{key}` must be a boolean"))?;
        if let Some(prev) = enabled {
            if prev != b {
                return Err("`thinking` and `enable_thinking` disagree".into());
            }
        } else {
            enabled = Some(b);
        }
    }
    Ok(enabled.unwrap_or(false))
}

fn split_chat_output(text: &str, thinking: bool) -> (String, Option<String>) {
    let parsed = split_reasoning(text, thinking);
    (
        parsed.content.to_string(),
        parsed.reasoning.map(ToOwned::to_owned),
    )
}

fn finish_reason(tokens: &[u32], eos: Option<u32>, _max_tokens: usize) -> &'static str {
    if eos.is_some() && tokens.last().copied() == eos {
        "stop"
    } else {
        // Includes both max_tokens exhaustion and context-window truncation.
        "length"
    }
}

/// Map backend validation failures (max_tokens limits etc.) to 400 instead of
/// treating them as internal server errors.
fn backend_error(e: String) -> HttpResponse {
    if e.contains("exceeds limit") || e.contains("does not fit in RPC") {
        HttpResponse::error(400, &e)
    } else {
        HttpResponse::error(500, &e)
    }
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
            (
                "completed".into(),
                JsonValue::Number(stats.completed as f64),
            ),
            ("failed".into(), JsonValue::Number(stats.failed as f64)),
            ("canceled".into(), JsonValue::Number(stats.canceled as f64)),
            (
                "tokens_generated".into(),
                JsonValue::Number(stats.tokens_generated as f64),
            ),
            (
                "prefix_lookups".into(),
                JsonValue::Number(stats.prefix_lookups as f64),
            ),
            (
                "prefix_hits".into(),
                JsonValue::Number(stats.prefix_hits as f64),
            ),
            (
                "prefix_tokens_saved".into(),
                JsonValue::Number(stats.prefix_tokens_saved as f64),
            ),
        ]),
    )
}

fn completions(req: HttpRequest, state: &AppState, chat: bool) -> HttpResponse {
    let v = match parse_body(&req) {
        Ok(v) => v,
        Err(resp) => return resp,
    };
    let cfg = &state.cfg;
    let thinking = if chat {
        match parse_thinking_flag(&v) {
            Ok(b) => b,
            Err(e) => return HttpResponse::error(400, &e),
        }
    } else {
        false
    };
    let mut prompt: Vec<u32> = if chat {
        let Some(msgs) = v.get("messages").and_then(|m| m.as_array()) else {
            return HttpResponse::error(400, "missing array field `messages`");
        };
        let mut chat_msgs = Vec::with_capacity(msgs.len());
        for m in msgs {
            let content = m.get("content").and_then(|c| c.as_str()).unwrap_or("");
            let role = m.get("role").and_then(|r| r.as_str()).unwrap_or("user");
            let reasoning = ["reasoning", "reasoning_content", "thinking"]
                .iter()
                .find_map(|key| {
                    m.get(key)
                        .and_then(|r| r.as_str())
                        .filter(|s| !s.trim().is_empty())
                });
            let msg = match reasoning {
                Some(reasoning) => {
                    zero_tokenizer::ChatMessage::with_reasoning(role, content, reasoning)
                }
                None => zero_tokenizer::ChatMessage::new(role, content),
            };
            chat_msgs.push(msg);
        }
        // Shared template with SFT data prep: roles joined by newlines, and
        // the assistant role marker prefilled (no trailing space) so the
        // model starts directly at the reply. Thinking mode prefills
        // `<think>` so the model generates the reasoning body and closing tag.
        encode_chat_prompt_with_thinking(&chat_msgs, &state.vocab, thinking)
    } else if v.get("prompt_ids").is_some() {
        match parse_id_array(&v, "prompt_ids") {
            Ok(ids) => ids,
            Err(e) => return HttpResponse::error(400, &e),
        }
    } else if let Some(text) = v.get("prompt").and_then(|p| p.as_str()) {
        encode_prompt(text, &state.vocab)
    } else {
        return HttpResponse::error(400, "provide string `prompt` or array `prompt_ids`");
    };
    if prompt.is_empty() {
        // Explicit empty prompt_ids behaves like empty text: start from BOS.
        prompt.push(if cfg.vocab_size > BOS_ID { BOS_ID } else { 0 });
    }
    let max_tokens = match v.get("max_tokens") {
        Some(JsonValue::Null) | None => 16,
        Some(x) => match x.as_u64() {
            Some(n) => match usize::try_from(n) {
                Ok(v) => v,
                Err(_) => return HttpResponse::error(400, "`max_tokens` out of range"),
            },
            None => return HttpResponse::error(400, "`max_tokens` must be a non-negative integer"),
        },
    };
    let eos = match v.get("eos") {
        None | Some(JsonValue::Null) => {
            (state.vocab.len() > EOS_ID && cfg.vocab_size > EOS_ID).then_some(EOS_ID)
        }
        Some(x) => match x.as_u64() {
            Some(n) if n <= u32::MAX as u64 => {
                if n >= cfg.vocab_size as u64 {
                    return HttpResponse::error(
                        400,
                        &format!("`eos` token {n} >= vocab_size {}", cfg.vocab_size),
                    );
                }
                Some(n as u32)
            }
            _ => return HttpResponse::error(400, "`eos` must be a token id"),
        },
    };
    let sampler = match parse_sampler_overrides(&v) {
        Ok(s) => s,
        Err(e) => return HttpResponse::error(400, &e),
    };
    let stream = match v.get("stream") {
        None | Some(JsonValue::Null) => false,
        Some(x) => match x.as_bool() {
            Some(b) => b,
            None => return HttpResponse::error(400, "`stream` must be a boolean"),
        },
    };
    let prompt_tokens = prompt.len();
    if let Some(&bad) = prompt.iter().find(|&&t| t >= cfg.vocab_size) {
        return HttpResponse::error(
            400,
            &format!("prompt token {bad} >= vocab_size {}", cfg.vocab_size),
        );
    }
    if stream {
        let rx = match state.backend.stream(prompt, max_tokens, eos, sampler) {
            Ok(rx) => rx,
            Err(e) => return backend_error(e),
        };
        return HttpResponse::sse(SseStream {
            chat,
            thinking,
            prompt_tokens,
            max_tokens,
            eos,
            rx,
        });
    }
    let gen = match state.backend.generate(prompt, max_tokens, eos, sampler) {
        Ok(g) => g,
        Err(e) => return backend_error(e),
    };
    let raw_text = decode(&gen.tokens, &state.vocab);
    let (text, reasoning_content) = if chat {
        split_chat_output(&raw_text, thinking)
    } else {
        (raw_text, None)
    };
    let finish = finish_reason(&gen.tokens, eos, max_tokens);
    let ids = JsonValue::Array(
        gen.tokens
            .iter()
            .map(|&t| JsonValue::Number(t as f64))
            .collect(),
    );
    let total = (prompt_tokens + gen.tokens.len()) as f64;
    let usage = JsonValue::Object(vec![
        (
            "prompt_tokens".into(),
            JsonValue::Number(prompt_tokens as f64),
        ),
        (
            "completion_tokens".into(),
            JsonValue::Number(gen.tokens.len() as f64),
        ),
        ("total_tokens".into(), JsonValue::Number(total)),
    ]);
    let body = if chat {
        let mut message = vec![
            ("role".into(), JsonValue::String("assistant".into())),
            ("content".into(), JsonValue::String(text)),
        ];
        if let Some(reasoning) = reasoning_content {
            message.push(("reasoning_content".into(), JsonValue::String(reasoning)));
        }
        JsonValue::Object(vec![
            ("id".into(), JsonValue::String("cmpl-0z".into())),
            ("object".into(), JsonValue::String("chat.completion".into())),
            ("model".into(), JsonValue::String("0z".into())),
            (
                "choices".into(),
                JsonValue::Array(vec![JsonValue::Object(vec![
                    ("index".into(), JsonValue::Number(0.0)),
                    ("message".into(), JsonValue::Object(message)),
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

/// Best-effort incremental UTF-8 decoder over token byte pieces. Holds back
/// incomplete multi-byte sequences (e.g. Bangla/Devanagari bytes split across
/// tokens) until the remaining bytes arrive.
struct IncrementalText {
    pending: Vec<u8>,
}

impl IncrementalText {
    fn new() -> Self {
        IncrementalText {
            pending: Vec::new(),
        }
    }

    fn push(&mut self, token: u32, vocab: &BpeVocab) -> String {
        if token == BOS_ID || token == EOS_ID || token == UNK_ID {
            return String::new();
        }
        match vocab.token_bytes(token) {
            Some(bytes) => self.pending.extend_from_slice(bytes),
            None => return "\u{FFFD}".to_string(),
        }
        let mut out = String::new();
        loop {
            match std::str::from_utf8(&self.pending) {
                Ok(text) => {
                    out.push_str(text);
                    self.pending.clear();
                    break;
                }
                Err(err) => {
                    let valid = err.valid_up_to();
                    if valid > 0 {
                        out.push_str(
                            std::str::from_utf8(&self.pending[..valid]).expect("valid utf8 prefix"),
                        );
                        self.pending.drain(..valid);
                        continue;
                    }
                    match err.error_len() {
                        Some(_) => {
                            out.push('\u{FFFD}');
                            self.pending.drain(..1);
                        }
                        None => break,
                    }
                }
            }
        }
        out
    }

    fn finish(&mut self) -> String {
        if self.pending.is_empty() {
            return String::new();
        }
        let text = String::from_utf8_lossy(&self.pending).into_owned();
        self.pending.clear();
        text
    }
}

fn json_compact(v: &JsonValue) -> String {
    let mut out = String::new();
    fn write(v: &JsonValue, out: &mut String) {
        match v {
            JsonValue::Null => out.push_str("null"),
            JsonValue::Bool(true) => out.push_str("true"),
            JsonValue::Bool(false) => out.push_str("false"),
            JsonValue::Number(n) => {
                if !n.is_finite() {
                    out.push_str("null");
                } else if *n == n.trunc() && n.abs() < 1e15 {
                    out.push_str(&format!("{}", *n as i64));
                } else {
                    out.push_str(&format!("{n}"));
                }
            }
            JsonValue::String(s) => out.push_str(&JsonValue::String(s.clone()).to_json_string()),
            JsonValue::Array(items) => {
                out.push('[');
                for (i, item) in items.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    write(item, out);
                }
                out.push(']');
            }
            JsonValue::Object(fields) => {
                out.push('{');
                for (i, (k, val)) in fields.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    out.push_str(&JsonValue::String(k.clone()).to_json_string());
                    out.push(':');
                    write(val, out);
                }
                out.push('}');
            }
        }
    }
    write(v, &mut out);
    out
}

fn sse_chunk<W: Write>(w: &mut W, data: &str) -> std::io::Result<()> {
    let payload = format!("data: {data}\n\n");
    write!(w, "{:x}\r\n", payload.len())?;
    w.write_all(payload.as_bytes())?;
    w.write_all(b"\r\n")?;
    w.flush()
}

fn write_sse<W: Write>(w: &mut W, stream: SseStream, vocab: &BpeVocab) -> std::io::Result<()> {
    write!(
        w,
        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream; charset=utf-8\r\nCache-Control: no-cache\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n"
    )?;
    w.flush()?;
    let chat = stream.chat;
    let thinking = stream.thinking;
    let prompt_tokens = stream.prompt_tokens;
    let max_tokens = stream.max_tokens;
    let eos = stream.eos;
    let mut decoder = IncrementalText::new();
    let mut reasoning = if chat {
        Some(ReasoningStream::new(thinking))
    } else {
        None
    };
    let mut count = 0usize;

    let make_chunk = |content: Option<&str>,
                      reasoning: Option<&str>,
                      token: Option<u32>,
                      finish: Option<&str>|
     -> JsonValue {
        let choice = if let Some(reason) = finish {
            if chat {
                JsonValue::Object(vec![
                    ("index".into(), JsonValue::Number(0.0)),
                    ("delta".into(), JsonValue::Object(vec![])),
                    ("finish_reason".into(), JsonValue::String(reason.into())),
                ])
            } else {
                JsonValue::Object(vec![
                    ("index".into(), JsonValue::Number(0.0)),
                    ("text".into(), JsonValue::String(String::new())),
                    ("token_ids".into(), JsonValue::Array(vec![])),
                    ("finish_reason".into(), JsonValue::String(reason.into())),
                ])
            }
        } else if chat {
            let mut delta = Vec::new();
            if let Some(r) = reasoning.filter(|s| !s.is_empty()) {
                delta.push(("reasoning_content".into(), JsonValue::String(r.to_string())));
            }
            if let Some(c) = content.filter(|s| !s.is_empty()) {
                delta.push(("content".into(), JsonValue::String(c.to_string())));
            }
            JsonValue::Object(vec![
                ("index".into(), JsonValue::Number(0.0)),
                ("delta".into(), JsonValue::Object(delta)),
                ("finish_reason".into(), JsonValue::Null),
            ])
        } else {
            JsonValue::Object(vec![
                ("index".into(), JsonValue::Number(0.0)),
                (
                    "text".into(),
                    JsonValue::String(content.unwrap_or("").to_string()),
                ),
                (
                    "token_ids".into(),
                    JsonValue::Array(
                        token
                            .into_iter()
                            .map(|t| JsonValue::Number(t as f64))
                            .collect(),
                    ),
                ),
                ("finish_reason".into(), JsonValue::Null),
            ])
        };
        JsonValue::Object(vec![
            ("id".into(), JsonValue::String("cmpl-0z".into())),
            (
                "object".into(),
                JsonValue::String(
                    if chat {
                        "chat.completion.chunk"
                    } else {
                        "text_completion"
                    }
                    .into(),
                ),
            ),
            ("model".into(), JsonValue::String("0z".into())),
            ("choices".into(), JsonValue::Array(vec![choice])),
        ])
    };

    let mut error_msg: Option<String> = None;
    let mut finished: Option<Generation> = None;
    loop {
        match stream.rx.recv() {
            Ok(StreamEvent::Token(tok)) => {
                count += 1;
                let text = decoder.push(tok, vocab);
                if let Some(splitter) = reasoning.as_mut() {
                    if !text.is_empty() {
                        let (r, c) = splitter.push(&text);
                        if !r.is_empty() || !c.is_empty() {
                            let chunk = make_chunk(Some(&c), Some(&r), Some(tok), None);
                            sse_chunk(w, &json_compact(&chunk))?;
                        }
                    }
                } else {
                    // Non-chat streaming must account for every sampled token
                    // id (including specials / held UTF-8 bytes with empty text).
                    let chunk = make_chunk(Some(&text), None, Some(tok), None);
                    sse_chunk(w, &json_compact(&chunk))?;
                }
            }
            Ok(StreamEvent::Done(gen)) => {
                finished = Some(gen);
                break;
            }
            Ok(StreamEvent::Error(e)) => {
                error_msg = Some(e);
                break;
            }
            Err(_) => {
                error_msg = Some("scheduler dropped the stream".into());
                break;
            }
        }
    }

    if let Some(msg) = error_msg {
        let err = JsonValue::Object(vec![(
            "error".into(),
            JsonValue::Object(vec![("message".into(), JsonValue::String(msg))]),
        )]);
        sse_chunk(w, &json_compact(&err))?;
    } else if let Some(gen) = finished {
        let tail = decoder.finish();
        if let Some(splitter) = reasoning.as_mut() {
            let mut r_tail = String::new();
            let mut c_tail = String::new();
            if !tail.is_empty() {
                let (r, c) = splitter.push(&tail);
                r_tail.push_str(&r);
                c_tail.push_str(&c);
            }
            let (r, c) = splitter.finish();
            r_tail.push_str(&r);
            c_tail.push_str(&c);
            if !r_tail.is_empty() || !c_tail.is_empty() {
                let chunk = make_chunk(Some(&c_tail), Some(&r_tail), None, None);
                sse_chunk(w, &json_compact(&chunk))?;
            }
        } else if !tail.is_empty() {
            let chunk = make_chunk(Some(&tail), None, None, None);
            sse_chunk(w, &json_compact(&chunk))?;
        }
        let reason = finish_reason(&gen.tokens, eos, max_tokens);
        let mut final_chunk = make_chunk(None, None, None, Some(reason));
        if let JsonValue::Object(fields) = &mut final_chunk {
            fields.push((
                "usage".into(),
                JsonValue::Object(vec![
                    (
                        "prompt_tokens".into(),
                        JsonValue::Number(prompt_tokens as f64),
                    ),
                    (
                        "completion_tokens".into(),
                        JsonValue::Number(gen.tokens.len() as f64),
                    ),
                    (
                        "total_tokens".into(),
                        JsonValue::Number((prompt_tokens + gen.tokens.len()) as f64),
                    ),
                ]),
            ));
        }
        sse_chunk(w, &json_compact(&final_chunk))?;
    }
    sse_chunk(w, "[DONE]")?;
    let _ = count;
    w.write_all(b"0\r\n\r\n")?;
    w.flush()
}

#[cfg(test)]
mod reasoning_tests {
    use super::*;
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
        let (content, reasoning) = split_chat_output(&tagged, false);
        assert_eq!(reasoning.as_deref(), Some("plan"));
        assert_eq!(content, "answer");

        let prefilled = format!("\nplan\n{THINK_CLOSE}\nanswer");
        let (content, reasoning) = split_chat_output(&prefilled, true);
        assert_eq!(reasoning.as_deref(), Some("plan"));
        assert_eq!(content, "answer");

        let (content, reasoning) = split_chat_output("\nstill thinking", true);
        assert_eq!(reasoning.as_deref(), Some("still thinking"));
        assert_eq!(content, "");

        let (content, reasoning) = split_chat_output("plain answer", false);
        assert_eq!(content, "plain answer");
        assert!(reasoning.is_none());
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
    }
}
