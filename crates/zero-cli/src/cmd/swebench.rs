//! `0z swe-bench` — executable, self-contained SWE-style benchmark.
//!
//! Sends each task issue to a live 0z HTTP server, extracts the proposed code
//! from the model reply, then actually compiles/runs it against hidden tests
//! using the local `rustc`, `python3`, `node` and `gcc` toolchains. A task
//! passes only when the executed test program exits cleanly and prints the
//! pass marker.

use std::collections::BTreeMap;
use std::io::{Read, Write};
use std::net::TcpStream;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Output, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use zero_econ::json::{parse_json, JsonValue};

use super::swebench_tasks::TASKS;
use super::train::atomic_write;

const USAGE: &str = "\
usage: 0z swe-bench [--base URL] [--filter TEXT] [--language LANG]
                    [--category CAT] [--max-tokens N] [--timeout-sec N]
                    [--json] [--out FILE] [--verbose] [--list] [--self-test]

Runs the built-in executable SWE benchmark against a live 0z server.
  --base URL       server base URL (default http://127.0.0.1:8080)
  --filter TEXT    only tasks whose id/prompt contains TEXT (case-insensitive)
  --language LANG  rust | python | javascript | c
  --category CAT   feature | bugfix | edge-case | algorithm
  --max-tokens N   completion budget per task (default 64)
  --timeout-sec N  HTTP timeout in seconds (default 30)
  --json           emit JSON report on stdout
  --out FILE       also write JSON report to FILE
  --verbose        print prompt/reply/code/test failure details
  --list           list selected tasks and exit
  --self-test      validate the benchmark by running reference solutions
                   (does not need a server)";

const MARKER: &str = "__SWEBENCH_OK__";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Lang {
    Rust,
    Python,
    JavaScript,
    C,
}

impl Lang {
    pub fn name(self) -> &'static str {
        match self {
            Lang::Rust => "rust",
            Lang::Python => "python",
            Lang::JavaScript => "javascript",
            Lang::C => "c",
        }
    }
}

pub struct Task {
    pub id: &'static str,
    pub lang: Lang,
    pub category: &'static str,
    pub prompt: &'static str,
    pub solution: &'static str,
    pub test: &'static str,
}

struct Opts {
    base: String,
    filter: Option<String>,
    language: Option<String>,
    category: Option<String>,
    max_tokens: usize,
    timeout: Duration,
    json: bool,
    out: Option<String>,
    verbose: bool,
    list: bool,
    self_test: bool,
}

impl Default for Opts {
    fn default() -> Self {
        Opts {
            base: "http://127.0.0.1:8080".into(),
            filter: None,
            language: None,
            category: None,
            max_tokens: 64,
            timeout: Duration::from_secs(30),
            json: false,
            out: None,
            verbose: false,
            list: false,
            self_test: false,
        }
    }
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

fn parse_base(base: &str) -> Result<String, String> {
    if base
        .bytes()
        .any(|b| b.is_ascii_control() || b.is_ascii_whitespace())
    {
        return Err(format!("invalid base URL: {base}"));
    }
    let rest = base
        .strip_prefix("http://")
        .ok_or_else(|| format!("only http:// URLs are supported, got {base}"))?;
    let host = rest.split(['/', '?', '#']).next().unwrap_or("");
    if host.is_empty() || host.contains('@') {
        return Err(format!("invalid base URL: {base}"));
    }
    if let Some(bracketed) = host.strip_prefix('[') {
        let Some(close) = bracketed.find(']') else {
            return Err(format!("invalid IPv6 host in base URL: {base}"));
        };
        let addr = &bracketed[..close];
        let tail = &bracketed[close + 1..];
        if addr.is_empty()
            || !addr
                .bytes()
                .all(|b| b.is_ascii_hexdigit() || b == b':' || b == b'.')
        {
            return Err(format!("invalid IPv6 host in base URL: {base}"));
        }
        if !tail.is_empty() {
            let port = tail
                .strip_prefix(':')
                .ok_or_else(|| format!("invalid IPv6 host in base URL: {base}"))?;
            validate_port(port, base)?;
        }
    } else {
        if host.contains('[') || host.contains(']') || host.contains('\\') {
            return Err(format!("invalid base URL host: {base}"));
        }
        let mut parts = host.split(':');
        let hostname = parts.next().unwrap_or("");
        if hostname.is_empty()
            || !hostname
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'-' | b'_'))
        {
            return Err(format!("invalid base URL host: {base}"));
        }
        match (parts.next(), parts.next()) {
            (None, _) => {}
            (Some(port), None) => validate_port(port, base)?,
            _ => return Err(format!("invalid base URL host: {base}")),
        }
    }
    Ok(host.to_string())
}

fn validate_port(port: &str, base: &str) -> Result<(), String> {
    if port.is_empty() || !port.bytes().all(|b| b.is_ascii_digit()) {
        return Err(format!("invalid port in base URL: {base}"));
    }
    let port = port
        .parse::<u16>()
        .map_err(|_| format!("invalid port in base URL: {base}"))?;
    if port == 0 {
        return Err(format!("invalid port in base URL: {base}"));
    }
    Ok(())
}

fn build_http_request(
    host: &str,
    method: &str,
    path: &str,
    body: Option<&str>,
) -> Result<Vec<u8>, String> {
    let invalid_header = |s: &str| s.bytes().any(|b| b == b'\r' || b == b'\n' || b == 0);
    if host.is_empty() || invalid_header(host) || host.bytes().any(|b| b.is_ascii_control()) {
        return Err("invalid Host header".into());
    }
    if method.is_empty()
        || invalid_header(method)
        || !method.bytes().all(|b| b.is_ascii_uppercase())
    {
        return Err("invalid HTTP method".into());
    }
    if !path.starts_with('/') || invalid_header(path) || path.bytes().any(|b| b < 0x20 || b == 0x7f)
    {
        return Err("invalid request path".into());
    }
    let body = body.unwrap_or("");
    Ok(format!(
        "{method} {path} HTTP/1.1\r\nHost: {host}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    )
    .into_bytes())
}

fn http_request(
    host: &str,
    method: &str,
    path: &str,
    body: Option<&str>,
    timeout: Duration,
) -> Result<(u16, Vec<u8>), String> {
    let mut stream = TcpStream::connect(host).map_err(|e| format!("connect {host}: {e}"))?;
    stream
        .set_read_timeout(Some(timeout))
        .map_err(|e| format!("set read timeout: {e}"))?;
    stream
        .set_write_timeout(Some(timeout))
        .map_err(|e| format!("set write timeout: {e}"))?;
    let req = build_http_request(host, method, path, body)?;
    stream
        .write_all(&req)
        .map_err(|e| format!("write {path}: {e}"))?;
    let mut raw = Vec::new();
    (&mut stream)
        .take((MAX_HTTP_RESPONSE_BYTES + 1) as u64)
        .read_to_end(&mut raw)
        .map_err(|e| format!("read {path}: {e}"))?;
    if raw.len() > MAX_HTTP_RESPONSE_BYTES {
        return Err(format!(
            "HTTP response exceeds {MAX_HTTP_RESPONSE_BYTES} byte limit"
        ));
    }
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
    let mut status_parts = status_line.split_whitespace();
    let version = status_parts
        .next()
        .ok_or_else(|| format!("bad status line: {status_line}"))?;
    let code = status_parts
        .next()
        .ok_or_else(|| format!("bad status line: {status_line}"))?;
    if !matches!(version, "HTTP/1.1" | "HTTP/1.0")
        || code.len() != 3
        || !code.bytes().all(|b| b.is_ascii_digit())
    {
        return Err(format!("bad status line: {status_line}"));
    }
    let status = code
        .parse::<u16>()
        .map_err(|_| format!("bad status code in: {status_line}"))?;
    let mut chunked = false;
    for line in lines {
        if let Some((k, v)) = line.split_once(':') {
            if k.eq_ignore_ascii_case("transfer-encoding")
                && v.to_ascii_lowercase().contains("chunked")
            {
                chunked = true;
            }
        }
    }
    let body_bytes = if chunked {
        decode_chunked(body_raw)?
    } else {
        body_raw.to_vec()
    };
    Ok((status, body_bytes))
}

const MAX_HTTP_RESPONSE_BYTES: usize = 64 * 1024 * 1024;

fn decode_chunked(mut rest: &[u8]) -> Result<Vec<u8>, String> {
    let mut out = Vec::new();
    loop {
        let pos = rest
            .windows(2)
            .position(|w| w == b"\r\n")
            .ok_or_else(|| "missing chunk-size line".to_string())?;
        let line = std::str::from_utf8(&rest[..pos]).map_err(|e| e.to_string())?;
        let size_hex = line.split(';').next().unwrap_or(line).trim();
        if size_hex.is_empty() || !size_hex.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(format!("invalid chunk size {size_hex:?}"));
        }
        let size = usize::from_str_radix(size_hex, 16)
            .map_err(|_| format!("invalid chunk size {size_hex:?}"))?;
        rest = &rest[pos + 2..];
        if size == 0 {
            if rest.starts_with(b"\r\n") {
                if rest.len() != 2 {
                    return Err("trailing bytes after chunked body".into());
                }
            } else {
                let Some(trailer_end) = rest.windows(4).position(|w| w == b"\r\n\r\n") else {
                    return Err("truncated chunked trailer".into());
                };
                if trailer_end + 4 != rest.len() {
                    return Err("trailing bytes after chunked body".into());
                }
            }
            break;
        }
        if size > MAX_HTTP_RESPONSE_BYTES
            || out
                .len()
                .checked_add(size)
                .map(|n| n > MAX_HTTP_RESPONSE_BYTES)
                .unwrap_or(true)
        {
            return Err(format!(
                "chunked response exceeds {MAX_HTTP_RESPONSE_BYTES} byte limit"
            ));
        }
        let need = size
            .checked_add(2)
            .ok_or_else(|| "chunk size overflow".to_string())?;
        if rest.len() < need {
            return Err("truncated chunked body".into());
        }
        if &rest[size..need] != b"\r\n" {
            return Err("missing CRLF after chunk data".into());
        }
        out.extend_from_slice(&rest[..size]);
        rest = &rest[need..];
    }
    Ok(out)
}

fn health_ok(host: &str, timeout: Duration) -> bool {
    matches!(
        http_request(host, "GET", "/health", None, timeout),
        Ok((200, _))
    )
}

fn chat_request(
    host: &str,
    prompt: &str,
    max_tokens: usize,
    timeout: Duration,
) -> Result<(String, Option<u64>), String> {
    let body = jobj(vec![
        (
            "messages",
            JsonValue::Array(vec![jobj(vec![
                ("role", jstr("user")),
                ("content", jstr(prompt)),
            ])]),
        ),
        ("max_tokens", jnum(max_tokens as f64)),
        ("stream", JsonValue::Bool(false)),
    ])
    .to_json_string();
    let (status, bytes) = http_request(host, "POST", "/v1/chat/completions", Some(&body), timeout)?;
    let text = String::from_utf8_lossy(&bytes);
    let parsed = parse_json(&text).map_err(|e| {
        format!(
            "invalid JSON response: {e}; body={:?}",
            &text[..text.len().min(200)]
        )
    })?;
    if status != 200 {
        return Err(format!(
            "HTTP {status}: {}",
            text.chars().take(240).collect::<String>()
        ));
    }
    let content = parsed
        .get("choices")
        .and_then(|c| c.as_array())
        .and_then(|a| a.first())
        .and_then(|c| c.get("message"))
        .and_then(|m| m.get("content"))
        .and_then(|c| c.as_str())
        .ok_or_else(|| "response missing choices[0].message.content".to_string())?
        .to_string();
    let tokens = parsed
        .get("usage")
        .and_then(|u| u.get("completion_tokens"))
        .and_then(|t| t.as_u64());
    Ok((content, tokens))
}

fn strip_role(text: &str) -> String {
    let t =
        text.trim_start_matches(|c: char| c.is_whitespace() || matches!(c, '?' | '!' | '.' | ','));
    if t.get(..10)
        .map(|p| p.eq_ignore_ascii_case("assistant:"))
        .unwrap_or(false)
    {
        t[10..].trim_start().to_string()
    } else {
        t.to_string()
    }
}

fn is_lang_label(s: &str) -> bool {
    matches!(
        s.to_ascii_lowercase().as_str(),
        "rust" | "rs" | "python" | "py" | "javascript" | "js" | "node" | "c" | "h"
    )
}

fn lang_matches(lang: Lang, label: &str) -> bool {
    matches!(
        (lang, label),
        (Lang::Rust, "rust" | "rs")
            | (Lang::Python, "python" | "py")
            | (Lang::JavaScript, "javascript" | "js" | "node")
            | (Lang::C, "c" | "h")
    )
}

/// Extract a code block from a model reply, supporting both normal fenced
/// blocks and single-line fences produced by tokenizers that collapse newlines.
fn extract_code(reply: &str, lang: Lang) -> Option<String> {
    let clean = strip_role(reply);
    let mut blocks: Vec<(Option<String>, String)> = Vec::new();
    let mut pos = 0usize;
    while let Some(open_rel) = clean[pos..].find("```") {
        let after = pos + open_rel + 3;
        let Some(close_rel) = clean[after..].find("```") else {
            break;
        };
        let close = after + close_rel;
        let mut inner = clean[after..close].trim().to_string();
        let mut info: Option<String> = None;
        if !inner.is_empty() {
            if let Some(nl) = inner.find('\n') {
                let first = inner[..nl].trim();
                if !first.is_empty()
                    && first.split_whitespace().count() == 1
                    && is_lang_label(first)
                {
                    info = Some(first.to_ascii_lowercase());
                    inner = inner[nl + 1..].trim_start().to_string();
                }
            } else if let Some(sp) = inner.find(char::is_whitespace) {
                let first = &inner[..sp];
                if is_lang_label(first) {
                    info = Some(first.to_ascii_lowercase());
                    inner = inner[sp..].trim_start().to_string();
                }
            } else if is_lang_label(&inner) {
                info = Some(inner.to_ascii_lowercase());
                inner.clear();
            }
        }
        blocks.push((info, inner));
        pos = close + 3;
    }
    if !blocks.is_empty() {
        let matching = blocks.iter().position(|(info, code)| {
            !code.is_empty()
                && info
                    .as_deref()
                    .map(|l| lang_matches(lang, l))
                    .unwrap_or(true)
        });
        if let Some(i) = matching {
            return Some(blocks[i].1.clone());
        }
        if let Some((_, code)) = blocks.into_iter().find(|(_, c)| !c.is_empty()) {
            return Some(code);
        }
    }
    let fallback = clean.trim();
    if fallback.is_empty() {
        None
    } else {
        Some(fallback.to_string())
    }
}

fn build_source(task: &Task, code: &str) -> (String, &'static str) {
    match task.lang {
        Lang::Python => (
            format!("{code}\n{}\nprint(\"{MARKER}\")\n", task.test),
            "main.py",
        ),
        Lang::JavaScript => (
            format!(
                "{code}\nconst __assert = require('assert');\n{}\nconsole.log('{MARKER}');\n",
                task.test
            ),
            "main.js",
        ),
        Lang::Rust => (
            format!(
                "{code}\nfn main() {{\n{}\nprintln!(\"{MARKER}\");\n}}\n",
                task.test
            ),
            "main.rs",
        ),
        Lang::C => (
            format!(
                "#include <stdio.h>\n#include <assert.h>\n{code}\nint main(void) {{\n{}\nputs(\"{MARKER}\");\nreturn 0;\n}}\n",
                task.test
            ),
            "main.c",
        ),
    }
}

fn kill_process_tree(child: &mut Child) {
    #[cfg(unix)]
    {
        let pid = child.id();
        if pid > 0 {
            let _ = Command::new("kill")
                .arg("-KILL")
                .arg("--")
                .arg(format!("-{pid}"))
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .status();
        }
    }
    let _ = child.kill();
}

const MAX_CAPTURED_OUTPUT: usize = 4 * 1024 * 1024;

fn read_limited(mut r: impl Read + Send + 'static) -> std::thread::JoinHandle<Vec<u8>> {
    std::thread::spawn(move || {
        let mut out = Vec::new();
        let mut buf = [0u8; 8192];
        loop {
            match r.read(&mut buf) {
                Ok(0) | Err(_) => break,
                Ok(n) => {
                    let room = MAX_CAPTURED_OUTPUT.saturating_sub(out.len());
                    if room > 0 {
                        out.extend_from_slice(&buf[..n.min(room)]);
                    }
                }
            }
        }
        out
    })
}

fn run_cmd(mut cmd: Command, timeout: Duration) -> Result<Output, String> {
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        cmd.process_group(0);
    }
    let mut child = cmd
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("spawn {:?}: {e}", cmd.get_program()))?;
    // Drain stdout/stderr concurrently so verbose children cannot deadlock on
    // full pipe buffers before exiting.
    let stdout = child
        .stdout
        .take()
        .ok_or_else(|| "stdout pipe unavailable".to_string())?;
    let stderr = child
        .stderr
        .take()
        .ok_or_else(|| "stderr pipe unavailable".to_string())?;
    let stdout_reader = read_limited(stdout);
    let stderr_reader = read_limited(stderr);
    let start = Instant::now();
    let status = loop {
        match child.try_wait() {
            Ok(Some(status)) => break status,
            Ok(None) => {
                if start.elapsed() > timeout {
                    kill_process_tree(&mut child);
                    let _ = child.wait();
                    let _ = stdout_reader.join();
                    let _ = stderr_reader.join();
                    return Err(format!("timed out after {} ms", timeout.as_millis()));
                }
                std::thread::sleep(Duration::from_millis(5));
            }
            Err(e) => {
                kill_process_tree(&mut child);
                let _ = child.wait();
                let _ = stdout_reader.join();
                let _ = stderr_reader.join();
                return Err(format!("wait: {e}"));
            }
        }
    };
    let stdout = stdout_reader.join().unwrap_or_default();
    let stderr = stderr_reader.join().unwrap_or_default();
    Ok(Output {
        status,
        stdout,
        stderr,
    })
}

fn excerpt(output: &Output) -> String {
    let stderr = String::from_utf8_lossy(&output.stderr);
    let stdout = String::from_utf8_lossy(&output.stdout);
    let raw = if !stderr.trim().is_empty() {
        stderr.trim().to_string()
    } else {
        stdout.trim().to_string()
    };
    raw.chars().take(600).collect()
}

fn compile_error(out: &Output) -> String {
    format!("compile failed: {}", excerpt(out))
}

static WORKDIR_COUNTER: AtomicU64 = AtomicU64::new(0);

fn create_workdir(task: &Task) -> Result<PathBuf, String> {
    let base = std::env::temp_dir();
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    for _ in 0..32 {
        let seq = WORKDIR_COUNTER.fetch_add(1, Ordering::Relaxed);
        let name = format!(
            "0z-swebench-{}-{}-{nanos}-{seq}-{}",
            std::process::id(),
            task.id,
            task.lang.name()
        );
        let path = base.join(name);
        #[cfg(unix)]
        let result = {
            use std::os::unix::fs::DirBuilderExt;
            std::fs::DirBuilder::new().mode(0o700).create(&path)
        };
        #[cfg(not(unix))]
        let result = std::fs::create_dir(&path);
        match result {
            Ok(()) => return Ok(path),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(format!("mkdir {:?}: {e}", path)),
        }
    }
    Err("could not allocate a unique temporary work directory".into())
}

fn cleanup_workdir(workdir: &Path) {
    match std::fs::symlink_metadata(workdir) {
        Ok(meta) if meta.file_type().is_dir() => {
            let _ = std::fs::remove_dir_all(workdir);
        }
        Ok(meta) if meta.file_type().is_symlink() => {
            let _ = std::fs::remove_file(workdir);
        }
        _ => {}
    }
}

fn run_code(task: &Task, code: &str, timeout: Duration) -> Result<(), String> {
    let workdir = create_workdir(task)?;
    let (source, filename) = build_source(task, code);
    let src_path: PathBuf = workdir.join(filename);
    if let Err(e) = std::fs::write(&src_path, source) {
        cleanup_workdir(&workdir);
        return Err(format!("write {:?}: {e}", src_path));
    }
    let result = run_code_inner(task, &workdir, filename, timeout);
    cleanup_workdir(&workdir);
    result
}

fn run_code_inner(
    task: &Task,
    workdir: &Path,
    filename: &str,
    timeout: Duration,
) -> Result<(), String> {
    let compile_timeout = timeout.max(Duration::from_secs(15));
    match task.lang {
        Lang::Python => {
            let mut cmd = Command::new("python3");
            cmd.arg("-I").arg(filename).current_dir(workdir);
            let out = run_cmd(cmd, timeout)?;
            check_run(task, &out)
        }
        Lang::JavaScript => {
            let mut cmd = Command::new("node");
            cmd.arg(filename).current_dir(workdir);
            let out = run_cmd(cmd, timeout)?;
            check_run(task, &out)
        }
        Lang::Rust => {
            let mut c = Command::new("rustc");
            c.args(["--edition=2021", filename, "-o", "prog"])
                .current_dir(workdir);
            let build = run_cmd(c, compile_timeout)?;
            if !build.status.success() {
                return Err(compile_error(&build));
            }
            let mut run = Command::new("./prog");
            run.current_dir(workdir);
            let out = run_cmd(run, timeout)?;
            check_run(task, &out)
        }
        Lang::C => {
            let mut c = Command::new("gcc");
            c.args(["-std=c11", filename, "-o", "prog", "-lm"])
                .current_dir(workdir);
            let build = run_cmd(c, compile_timeout)?;
            if !build.status.success() {
                return Err(compile_error(&build));
            }
            let mut run = Command::new("./prog");
            run.current_dir(workdir);
            let out = run_cmd(run, timeout)?;
            check_run(task, &out)
        }
    }
}

fn check_run(task: &Task, out: &Output) -> Result<(), String> {
    if !out.status.success() {
        return Err(format!("test failed ({}): {}", task.id, excerpt(out)));
    }
    if !String::from_utf8_lossy(&out.stdout).contains(MARKER) {
        return Err(format!("pass marker missing: {}", excerpt(out)));
    }
    Ok(())
}

struct TaskResult {
    task: &'static Task,
    passed: bool,
    duration_ms: f64,
    completion_tokens: Option<u64>,
    reply: String,
    code: Option<String>,
    error: Option<String>,
}

fn select_tasks(opts: &Opts) -> Vec<&'static Task> {
    let filt = opts.filter.as_ref().map(|s| s.to_ascii_lowercase());
    let lang = opts.language.as_ref().map(|s| s.to_ascii_lowercase());
    let cat = opts.category.as_ref().map(|s| s.to_ascii_lowercase());
    TASKS
        .iter()
        .filter(|t| {
            if let Some(f) = &filt {
                if !t.id.to_ascii_lowercase().contains(f)
                    && !t.prompt.to_ascii_lowercase().contains(f)
                {
                    return false;
                }
            }
            if let Some(l) = &lang {
                if t.lang.name() != l.as_str() {
                    return false;
                }
            }
            if let Some(c) = &cat {
                if t.category != c.as_str() {
                    return false;
                }
            }
            true
        })
        .collect()
}

#[derive(Default)]
struct Stat {
    passed: usize,
    total: usize,
}

fn json_stats(map: &BTreeMap<&'static str, Stat>) -> JsonValue {
    JsonValue::Array(
        map.iter()
            .map(|(k, st)| {
                jobj(vec![
                    ("name", jstr(k)),
                    ("passed", jnum(st.passed as f64)),
                    ("total", jnum(st.total as f64)),
                    (
                        "score",
                        jnum(if st.total == 0 {
                            0.0
                        } else {
                            st.passed as f64 / st.total as f64
                        }),
                    ),
                ])
            })
            .collect(),
    )
}

fn build_report(opts: &Opts, results: &[TaskResult]) -> JsonValue {
    let total = results.len();
    let passed = results.iter().filter(|r| r.passed).count();
    let mut by_lang: BTreeMap<&'static str, Stat> = BTreeMap::new();
    let mut by_cat: BTreeMap<&'static str, Stat> = BTreeMap::new();
    for r in results {
        let le = by_lang.entry(r.task.lang.name()).or_default();
        le.total += 1;
        le.passed += usize::from(r.passed);
        let ce = by_cat.entry(r.task.category).or_default();
        ce.total += 1;
        ce.passed += usize::from(r.passed);
    }
    let tasks_json = results
        .iter()
        .map(|r| {
            jobj(vec![
                ("id", jstr(r.task.id)),
                ("language", jstr(r.task.lang.name())),
                ("category", jstr(r.task.category)),
                ("passed", JsonValue::Bool(r.passed)),
                ("duration_ms", jnum(r.duration_ms)),
                (
                    "completion_tokens",
                    r.completion_tokens
                        .map(|n| jnum(n as f64))
                        .unwrap_or(JsonValue::Null),
                ),
                ("prompt", jstr(r.task.prompt)),
                ("reply", jstr(&r.reply)),
                (
                    "code",
                    r.code.as_deref().map(jstr).unwrap_or(JsonValue::Null),
                ),
                (
                    "error",
                    r.error.as_deref().map(jstr).unwrap_or(JsonValue::Null),
                ),
            ])
        })
        .collect();
    jobj(vec![
        ("benchmark", jstr("0z-swe-bench")),
        ("version", jstr("1")),
        ("base", jstr(&opts.base)),
        ("total", jnum(total as f64)),
        ("passed", jnum(passed as f64)),
        (
            "score",
            jnum(if total == 0 {
                0.0
            } else {
                passed as f64 / total as f64
            }),
        ),
        ("by_language", json_stats(&by_lang)),
        ("by_category", json_stats(&by_cat)),
        ("tasks", JsonValue::Array(tasks_json)),
    ])
}

fn short_error(err: &str) -> String {
    let first = err.lines().next().unwrap_or(err).trim();
    first.chars().take(140).collect()
}

fn run_live(opts: &Opts, tasks: &[&'static Task]) -> i32 {
    let host = match parse_base(&opts.base) {
        Ok(h) => h,
        Err(e) => {
            eprintln!("{e}\n{USAGE}");
            return 2;
        }
    };
    if !health_ok(&host, opts.timeout) {
        eprintln!(
            "cannot reach 0z server at {} (GET /health failed)",
            opts.base
        );
        return 2;
    }
    if !opts.json {
        println!(
            "0z swe-bench: {} task(s) against {}",
            tasks.len(),
            opts.base
        );
    }
    let mut results = Vec::with_capacity(tasks.len());
    for &task in tasks {
        let start = Instant::now();
        let (reply, tokens, error, code) =
            match chat_request(&host, task.prompt, opts.max_tokens, opts.timeout) {
                Ok((reply, tokens)) => {
                    let code = extract_code(&reply, task.lang);
                    match &code {
                        Some(c) => match run_code(task, c, Duration::from_secs(5)) {
                            Ok(()) => (reply, tokens, None, code),
                            Err(e) => (reply, tokens, Some(e), code),
                        },
                        None => (
                            reply,
                            tokens,
                            Some("no code found in model reply".to_string()),
                            code,
                        ),
                    }
                }
                Err(e) => (String::new(), None, Some(e), None),
            };
        let passed = error.is_none();
        let duration_ms = start.elapsed().as_secs_f64() * 1000.0;
        let r = TaskResult {
            task,
            passed,
            duration_ms,
            completion_tokens: tokens,
            reply,
            code,
            error,
        };
        if !opts.json {
            let status = if passed { "PASS" } else { "FAIL" };
            let toks = r
                .completion_tokens
                .map(|n| format!("{n} tok"))
                .unwrap_or_else(|| "- tok".into());
            let tail = r
                .error
                .as_deref()
                .map(|e| format!(" — {}", short_error(e)))
                .unwrap_or_default();
            println!(
                "[{status}] {:<24} {:<10} {:<10} {:>5}ms {:>8}{}",
                task.id,
                task.lang.name(),
                task.category,
                duration_ms.round() as u64,
                toks,
                tail
            );
            if opts.verbose {
                println!("  prompt: {}", task.prompt);
                println!("  reply:  {:?}", r.reply);
                if let Some(c) = &r.code {
                    println!("  code:   {:?}", c);
                }
                if let Some(e) = &r.error {
                    println!("  error:  {e}");
                }
            }
        }
        results.push(r);
    }

    let mut by_lang: BTreeMap<&'static str, Stat> = BTreeMap::new();
    let mut by_cat: BTreeMap<&'static str, Stat> = BTreeMap::new();
    for r in &results {
        let le = by_lang.entry(r.task.lang.name()).or_default();
        le.total += 1;
        le.passed += usize::from(r.passed);
        let ce = by_cat.entry(r.task.category).or_default();
        ce.total += 1;
        ce.passed += usize::from(r.passed);
    }
    let total = results.len();
    let passed = results.iter().filter(|r| r.passed).count();
    let report = build_report(opts, &results);
    let report_json = report.to_json_string();
    if let Some(path) = &opts.out {
        let contents = format!("{report_json}\n");
        if let Err(e) = atomic_write(path, contents.as_bytes()) {
            eprintln!("cannot write {path}: {e}");
            return 1;
        }
    }
    if opts.json {
        println!("{report_json}");
    } else {
        println!("=== BY LANGUAGE ===");
        for (name, st) in &by_lang {
            println!("{:<10} {}/{}", name, st.passed, st.total);
        }
        println!("=== BY CATEGORY ===");
        for (name, st) in &by_cat {
            println!("{:<10} {}/{}", name, st.passed, st.total);
        }
        let pct = if total == 0 {
            0.0
        } else {
            passed as f64 * 100.0 / total as f64
        };
        println!("=== SUMMARY ===");
        println!("TOTAL {passed}/{total} ({pct:.1}%)");
        if let Some(path) = &opts.out {
            println!("report: {path}");
        }
    }
    0
}

fn run_self_test(_opts: &Opts, tasks: &[&'static Task]) -> i32 {
    let mut passed = 0usize;
    for &task in tasks {
        match run_code(task, task.solution, Duration::from_secs(10)) {
            Ok(()) => {
                passed += 1;
                println!("[PASS] {} (reference solution)", task.id);
            }
            Err(e) => println!("[FAIL] {} (reference solution): {e}", task.id),
        }
    }
    println!(
        "self-test: {passed}/{} reference solutions passed",
        tasks.len()
    );
    if passed == tasks.len() {
        0
    } else {
        1
    }
}

pub fn run(args: &[String]) -> i32 {
    let mut opts = Opts::default();
    let fail = |msg: &str| -> i32 {
        eprintln!("{msg}\n{USAGE}");
        2
    };
    let mut i = 0;
    while i < args.len() {
        let flag = args[i].as_str();
        let val = |i: &mut usize| -> String {
            *i += 1;
            if *i >= args.len() {
                eprintln!("missing value for {flag}\n{USAGE}");
                std::process::exit(2);
            }
            args[*i].clone()
        };
        match flag {
            "--base" => opts.base = val(&mut i),
            "--filter" | "--id" => opts.filter = Some(val(&mut i)),
            "--language" | "--lang" => opts.language = Some(val(&mut i)),
            "--category" | "--cat" => opts.category = Some(val(&mut i)),
            "--max-tokens" => {
                opts.max_tokens = match val(&mut i).parse() {
                    Ok(v) if v > 0 => v,
                    _ => return fail("invalid --max-tokens"),
                };
            }
            "--timeout-sec" => {
                opts.timeout = match val(&mut i).parse::<u64>() {
                    Ok(v) if v > 0 => Duration::from_secs(v),
                    _ => return fail("invalid --timeout-sec"),
                };
            }
            "--json" => opts.json = true,
            "--out" => opts.out = Some(val(&mut i)),
            "--verbose" | "-v" => opts.verbose = true,
            "--list" => opts.list = true,
            "--self-test" => opts.self_test = true,
            "-h" | "--help" => {
                println!("{USAGE}");
                return 0;
            }
            other => return fail(&format!("unknown argument: {other}")),
        }
        i += 1;
    }

    let tasks = select_tasks(&opts);
    if tasks.is_empty() {
        eprintln!("no tasks matched the selected filters");
        return 2;
    }
    if opts.list {
        for t in &tasks {
            println!(
                "{:<24} {:<10} {:<10} {}",
                t.id,
                t.lang.name(),
                t.category,
                t.prompt
            );
        }
        return 0;
    }
    if opts.self_test {
        return run_self_test(&opts, &tasks);
    }
    run_live(&opts, &tasks)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_base_validates_host_and_port() {
        assert_eq!(
            parse_base("http://127.0.0.1:8080").unwrap(),
            "127.0.0.1:8080"
        );
        assert_eq!(parse_base("http://localhost/").unwrap(), "localhost");
        assert_eq!(parse_base("http://[::1]:8080").unwrap(), "[::1]:8080");
        for bad in [
            "https://localhost:8080",
            "http://",
            "http://host:0",
            "http://host:99999",
            "http://host:abc",
            "http://host\r\nX: y",
            "http://user@host",
            "http://host:1:2",
            "http://[zz]:80",
        ] {
            assert!(parse_base(bad).is_err(), "expected rejection for {bad:?}");
        }
    }

    #[test]
    fn http_request_builder_rejects_header_injection() {
        assert!(build_http_request("host:80", "GET", "/health", None).is_ok());
        assert!(build_http_request("host\r\nX: y", "GET", "/health", None).is_err());
        assert!(build_http_request("host", "GET", "/a\r\nX: y", None).is_err());
        assert!(build_http_request("host", "bad method", "/health", None).is_err());
    }

    #[test]
    fn chunked_decoder_rejects_malformed_chunks() {
        assert_eq!(decode_chunked(b"4\r\nabcd\r\n0\r\n\r\n").unwrap(), b"abcd");
        assert_eq!(
            decode_chunked(b"4\r\nabcd\r\n0\r\nX-Trailer: y\r\n\r\n").unwrap(),
            b"abcd"
        );
        assert!(decode_chunked(b"zz\r\nabcd\r\n").is_err());
        assert!(decode_chunked(b"4\r\nabcdXX0\r\n\r\n").is_err());
        assert!(decode_chunked(b"4\r\nab\r\n").is_err());
        assert!(decode_chunked(b"ffffffffffffffff\r\n").is_err());
        assert!(decode_chunked(b"0\r\n").is_err());
        assert!(decode_chunked(b"0\r\n\r\ntrailing").is_err());
        assert!(decode_chunked(b"0\r\ntrailer-without-end").is_err());
    }

    #[test]
    fn http_request_rejects_malformed_status_lines() {
        let respond = |response: &[u8]| -> Result<(u16, Vec<u8>), String> {
            let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
            let addr = listener.local_addr().unwrap();
            let response = response.to_vec();
            let handle = std::thread::spawn(move || {
                let (mut sock, _) = listener.accept().unwrap();
                let mut buf = [0u8; 512];
                let _ = sock.read(&mut buf);
                sock.write_all(&response).unwrap();
            });
            let result = http_request(
                &addr.to_string(),
                "GET",
                "/health",
                None,
                Duration::from_secs(2),
            );
            handle.join().unwrap();
            result
        };
        assert!(respond(b"garbage 200 OK\r\n\r\n").is_err());
        assert!(respond(b"HTTP/2.0 200 OK\r\n\r\n").is_err());
        assert!(respond(b"HTTP/1.1 2000 OK\r\n\r\n").is_err());
        assert_eq!(
            respond(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nok").unwrap(),
            (200, b"ok".to_vec())
        );
    }
}
