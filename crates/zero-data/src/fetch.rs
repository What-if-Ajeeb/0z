//! Manifest-driven corpus fetcher.
//!
//! Manifest lines: `source [TAB dest]` (blank lines and `#` comments ignored).
//! `source` can be a local file/directory or an `http://` URL; `https://`
//! needs a TLS stack that std does not provide, so those entries return a
//! clear error (download HTTPS dumps out-of-band and reference them locally).
//! Local directories are copied recursively.

use std::fs;
use std::io::{Read, Write};
use std::net::TcpStream;
use std::path::{Component, Path, PathBuf};
use std::time::Duration;

use crate::{DResult, DataError};

const MAX_HTTP_HEADER_BYTES: usize = 64 * 1024;
const MAX_HTTP_BODY_BYTES: usize = 512 * 1024 * 1024;

#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct FetchStats {
    pub entries: u64,
    pub files: u64,
    pub bytes: u64,
    pub skipped: u64,
}

fn safe_dest_path(dest: &str) -> DResult<PathBuf> {
    if dest.is_empty() || dest.contains('\0') {
        return Err(DataError::Invalid("empty or invalid destination path".into()));
    }
    let path = Path::new(dest);
    if path.is_absolute() {
        return Err(DataError::Invalid(format!(
            "destination path must be relative: {dest}"
        )));
    }
    let mut clean = PathBuf::new();
    for component in path.components() {
        match component {
            Component::Normal(part) => clean.push(part),
            Component::CurDir => {}
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                return Err(DataError::Invalid(format!(
                    "destination path escapes output directory: {dest}"
                )));
            }
        }
    }
    if clean.as_os_str().is_empty() {
        return Err(DataError::Invalid(format!(
            "destination path has no file name: {dest}"
        )));
    }
    Ok(clean)
}

fn write_file(path: &Path, bytes: &[u8]) -> DResult<u64> {
    if let Ok(meta) = fs::symlink_metadata(path) {
        if meta.file_type().is_symlink() {
            return Err(DataError::Invalid(format!(
                "refusing to write through symlink: {}",
                path.display()
            )));
        }
    }
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    fs::write(path, bytes)?;
    Ok(bytes.len() as u64)
}

fn copy_dir(src: &Path, dst: &Path, stats: &mut FetchStats) -> DResult<()> {
    fs::create_dir_all(dst)?;
    let mut entries: Vec<PathBuf> = fs::read_dir(src)?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .collect();
    entries.sort();
    for path in entries {
        let name = path.file_name().unwrap_or_default();
        let target = dst.join(name);
        let meta = fs::symlink_metadata(&path)?;
        if meta.file_type().is_symlink() {
            stats.skipped += 1;
        } else if meta.is_dir() {
            copy_dir(&path, &target, stats)?;
        } else if meta.is_file() {
            let bytes = fs::read(&path)?;
            let n = write_file(&target, &bytes)?;
            stats.files += 1;
            stats.bytes += n;
        } else {
            stats.skipped += 1;
        }
    }
    Ok(())
}

fn parse_http_url(url: &str) -> DResult<(String, u16, String)> {
    if url.bytes().any(|b| b <= 0x20 || b == 0x7f) {
        return Err(DataError::Invalid(format!(
            "URL contains whitespace or control characters: {url:?}"
        )));
    }
    let rest = url
        .strip_prefix("http://")
        .ok_or_else(|| DataError::Invalid(format!("unsupported URL scheme: {url}")))?;
    let (authority, path) = match rest.find('/') {
        Some(i) => (&rest[..i], &rest[i..]),
        None => (rest, "/"),
    };
    if authority.is_empty() {
        return Err(DataError::Invalid(format!("missing host in URL: {url}")));
    }
    if authority.contains('@')
        || authority.contains('?')
        || authority.contains('#')
        || authority.contains('\\')
    {
        return Err(DataError::Invalid(format!("invalid host in URL: {url}")));
    }
    let (host, port) = match authority.rsplit_once(':') {
        Some((h, p)) => {
            if p.is_empty() || !p.bytes().all(|b| b.is_ascii_digit()) {
                return Err(DataError::Invalid(format!("bad port in URL: {url}")));
            }
            let port: u16 = p
                .parse()
                .map_err(|_| DataError::Invalid(format!("bad port in URL: {url}")))?;
            if port == 0 {
                return Err(DataError::Invalid(format!("bad port in URL: {url}")));
            }
            (h.to_string(), port)
        }
        None => (authority.to_string(), 80),
    };
    if host.is_empty() || host.contains(':') {
        return Err(DataError::Invalid(format!("bad host in URL: {url}")));
    }
    if path.bytes().any(|b| b <= 0x20 || b == 0x7f) {
        return Err(DataError::Invalid(format!(
            "URL path contains whitespace or control characters: {url:?}"
        )));
    }
    Ok((host, port, path.to_string()))
}

fn decode_chunked_limited(mut body: &[u8], max_bytes: usize) -> DResult<Vec<u8>> {
    let mut out = Vec::new();
    loop {
        let Some(pos) = body.windows(2).position(|w| w == b"\r\n") else {
            return Err(DataError::Invalid("truncated chunked body".into()));
        };
        let len_str = std::str::from_utf8(&body[..pos])
            .map_err(|_| DataError::Invalid("bad chunk size".into()))?;
        let len_hex = len_str.split(';').next().unwrap_or("").trim();
        if len_hex.is_empty() || !len_hex.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(DataError::Invalid(format!("bad chunk size '{len_hex}'")));
        }
        let len = usize::from_str_radix(len_hex, 16)
            .map_err(|_| DataError::Invalid(format!("bad chunk size '{len_hex}'")))?;
        body = &body[pos + 2..];
        if len == 0 {
            if body.starts_with(b"\r\n") {
                break;
            }
            // Allow optional trailers terminated by an empty line.
            let Some(trailer_end) = body.windows(4).position(|w| w == b"\r\n\r\n") else {
                return Err(DataError::Invalid("truncated chunked trailer".into()));
            };
            body = &body[trailer_end + 4..];
            if !body.is_empty() {
                return Err(DataError::Invalid("trailing bytes after chunked body".into()));
            }
            break;
        }
        let next_len = out
            .len()
            .checked_add(len)
            .ok_or_else(|| DataError::Invalid("chunked body length overflow".into()))?;
        if next_len > max_bytes {
            return Err(DataError::Invalid("chunked body too large".into()));
        }
        let data_end = len
            .checked_add(2)
            .ok_or_else(|| DataError::Invalid("chunk size overflow".into()))?;
        if body.len() < data_end {
            return Err(DataError::Invalid("truncated chunk data".into()));
        }
        if &body[len..data_end] != b"\r\n" {
            return Err(DataError::Invalid("missing CRLF after chunk data".into()));
        }
        out.extend_from_slice(&body[..len]);
        body = &body[data_end..];
    }
    Ok(out)
}

#[allow(dead_code)]
fn decode_chunked(body: &[u8]) -> DResult<Vec<u8>> {
    decode_chunked_limited(body, MAX_HTTP_BODY_BYTES)
}

fn parse_content_length(value: &str) -> DResult<usize> {
    if value.is_empty() || !value.bytes().all(|b| b.is_ascii_digit()) {
        return Err(DataError::Invalid("invalid Content-Length".into()));
    }
    value
        .parse::<usize>()
        .map_err(|_| DataError::Invalid("invalid Content-Length".into()))
}

/// Minimal HTTP/1.1 GET over plain TCP (`http://` only).
pub fn http_get(url: &str) -> DResult<Vec<u8>> {
    let (host, port, path) = parse_http_url(url)?;
    let mut stream = TcpStream::connect((host.as_str(), port))?;
    stream.set_read_timeout(Some(Duration::from_secs(60)))?;
    stream.set_write_timeout(Some(Duration::from_secs(60)))?;
    let host_header = if port == 80 {
        host.clone()
    } else {
        format!("{host}:{port}")
    };
    let req = format!(
        "GET {path} HTTP/1.1\r\nHost: {host_header}\r\nUser-Agent: 0z-data/0.1\r\nConnection: close\r\n\r\n"
    );
    stream.write_all(req.as_bytes())?;
    let raw_limit = MAX_HTTP_HEADER_BYTES
        .saturating_add(MAX_HTTP_BODY_BYTES)
        .saturating_add(1);
    let mut raw = Vec::new();
    (&mut stream)
        .take(raw_limit as u64)
        .read_to_end(&mut raw)?;
    if raw.len() >= raw_limit {
        return Err(DataError::Invalid(
            "HTTP response exceeds maximum size".into(),
        ));
    }
    let Some(hdr_end) = raw.windows(4).position(|w| w == b"\r\n\r\n") else {
        return Err(DataError::Invalid(
            "bad HTTP response (no header terminator)".into(),
        ));
    };
    if hdr_end > MAX_HTTP_HEADER_BYTES {
        return Err(DataError::Invalid("HTTP response headers too large".into()));
    }
    let head = String::from_utf8_lossy(&raw[..hdr_end]).to_string();
    let mut lines = head.split("\r\n");
    let status = lines.next().unwrap_or("");
    let mut status_parts = status.split_whitespace();
    let version = status_parts.next().unwrap_or("");
    let code = status_parts.next().unwrap_or("");
    if !matches!(version, "HTTP/1.1" | "HTTP/1.0") || code != "200" {
        return Err(DataError::Invalid(format!("HTTP GET failed: {status}")));
    }
    let mut chunked = false;
    let mut transfer_encoding_seen = false;
    let mut content_length: Option<usize> = None;
    for line in lines {
        if line.contains('\n') || line.contains('\r') {
            return Err(DataError::Invalid("malformed HTTP header line".into()));
        }
        let Some((k, v)) = line.split_once(':') else {
            return Err(DataError::Invalid("malformed HTTP header".into()));
        };
        let name = k.trim();
        if name.is_empty()
            || !name
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_'))
        {
            return Err(DataError::Invalid("malformed HTTP header name".into()));
        }
        let name = name.to_ascii_lowercase();
        let value = v.trim();
        if name == "transfer-encoding" {
            if transfer_encoding_seen {
                return Err(DataError::Invalid(
                    "multiple Transfer-Encoding headers".into(),
                ));
            }
            transfer_encoding_seen = true;
            let lower = value.to_ascii_lowercase();
            if lower != "chunked" {
                return Err(DataError::Invalid(format!(
                    "unsupported Transfer-Encoding: {value}"
                )));
            }
            chunked = true;
        } else if name == "content-length" {
            let parsed = parse_content_length(value)?;
            if let Some(prev) = content_length {
                if prev != parsed {
                    return Err(DataError::Invalid(
                        "conflicting Content-Length headers".into(),
                    ));
                }
            } else {
                content_length = Some(parsed);
            }
        }
    }
    if chunked && content_length.is_some() {
        return Err(DataError::Invalid(
            "conflicting Transfer-Encoding and Content-Length".into(),
        ));
    }
    let body = &raw[hdr_end + 4..];
    if chunked {
        decode_chunked_limited(body, MAX_HTTP_BODY_BYTES)
    } else if let Some(len) = content_length {
        if len > MAX_HTTP_BODY_BYTES {
            return Err(DataError::Invalid("HTTP body too large".into()));
        }
        if body.len() < len {
            return Err(DataError::Invalid(format!(
                "truncated HTTP body: got {}, expected {len}",
                body.len()
            )));
        }
        Ok(body[..len].to_vec())
    } else {
        if body.len() > MAX_HTTP_BODY_BYTES {
            return Err(DataError::Invalid("HTTP body too large".into()));
        }
        Ok(body.to_vec())
    }
}

fn url_filename(url: &str) -> String {
    let rest = url.strip_prefix("http://").unwrap_or(url);
    let path = rest.find('/').map(|i| &rest[i..]).unwrap_or("/");
    let path = path.split(|c| c == '?' || c == '#').next().unwrap_or(path);
    let seg = path.rsplit('/').next().unwrap_or("");
    let seg = seg.replace('\\', "_");
    if seg.is_empty() || seg == "." || seg == ".." {
        "download.bin".into()
    } else {
        seg
    }
}

/// Fetch every entry in a manifest file into `out_dir`.
pub fn fetch_manifest(manifest: &Path, out_dir: &Path) -> DResult<FetchStats> {
    let text = fs::read_to_string(manifest)?;
    let base_dir = manifest.parent().unwrap_or_else(|| Path::new("."));
    fs::create_dir_all(out_dir)?;
    let mut stats = FetchStats::default();
    for (lineno, raw) in text.lines().enumerate() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let (src, dest) = match line.split_once('\t') {
            Some((s, d)) => (s.trim(), Some(d.trim())),
            None => (line, None),
        };
        stats.entries += 1;
        if src.is_empty() {
            return Err(DataError::Invalid(format!(
                "manifest line {}: empty source",
                lineno + 1
            )));
        }
        if src.starts_with("https://") {
            return Err(DataError::Invalid(format!(
                "manifest line {}: HTTPS is not supported by std-only fetch; pre-download {} and use a local path",
                lineno + 1,
                src
            )));
        }
        if src.starts_with("http://") {
            let bytes = http_get(src)?;
            let name = match dest {
                Some(d) => safe_dest_path(d).map_err(|e| {
                    DataError::Invalid(format!("manifest line {}: {e}", lineno + 1))
                })?,
                None => safe_dest_path(&url_filename(src)).map_err(|e| {
                    DataError::Invalid(format!("manifest line {}: {e}", lineno + 1))
                })?,
            };
            let n = write_file(&out_dir.join(name), &bytes)?;
            stats.files += 1;
            stats.bytes += n;
            continue;
        }
        let src_path = {
            let p = PathBuf::from(src);
            if p.is_absolute() {
                p
            } else {
                base_dir.join(p)
            }
        };
        let src_meta = match fs::symlink_metadata(&src_path) {
            Ok(meta) => meta,
            Err(_) => {
                return Err(DataError::Invalid(format!(
                    "manifest line {}: source not found: {src}",
                    lineno + 1
                )))
            }
        };
        if src_meta.file_type().is_symlink() {
            return Err(DataError::Invalid(format!(
                "manifest line {}: refusing symlink source: {src}",
                lineno + 1
            )));
        }
        let target_name = match dest {
            Some(d) => safe_dest_path(d).map_err(|e| {
                DataError::Invalid(format!("manifest line {}: {e}", lineno + 1))
            })?,
            None => src_path
                .file_name()
                .map(PathBuf::from)
                .unwrap_or_else(|| PathBuf::from("corpus")),
        };
        let target = out_dir.join(target_name);
        if src_meta.is_dir() {
            copy_dir(&src_path, &target, &mut stats)?;
        } else if src_meta.is_file() {
            let bytes = fs::read(&src_path)?;
            let n = write_file(&target, &bytes)?;
            stats.files += 1;
            stats.bytes += n;
        } else {
            return Err(DataError::Invalid(format!(
                "manifest line {}: unsupported source type: {src}",
                lineno + 1
            )));
        }
    }
    Ok(stats)
}

#[cfg(test)]
#[path = "fetch_tests.rs"]
mod tests;
