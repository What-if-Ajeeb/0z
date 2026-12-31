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
use std::path::{Path, PathBuf};
use std::time::Duration;

use crate::{DResult, DataError};

#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct FetchStats {
    pub entries: u64,
    pub files: u64,
    pub bytes: u64,
    pub skipped: u64,
}

fn write_file(path: &Path, bytes: &[u8]) -> DResult<u64> {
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
        if path.is_dir() {
            copy_dir(&path, &target, stats)?;
        } else if path.is_file() {
            let bytes = fs::read(&path)?;
            let n = write_file(&target, &bytes)?;
            stats.files += 1;
            stats.bytes += n;
        }
    }
    Ok(())
}

fn parse_http_url(url: &str) -> DResult<(String, u16, String)> {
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
    let (host, port) = match authority.rsplit_once(':') {
        Some((h, p)) => {
            let port: u16 = p
                .parse()
                .map_err(|_| DataError::Invalid(format!("bad port in URL: {url}")))?;
            (h.to_string(), port)
        }
        None => (authority.to_string(), 80),
    };
    Ok((host, port, path.to_string()))
}

fn decode_chunked(mut body: &[u8]) -> DResult<Vec<u8>> {
    let mut out = Vec::new();
    loop {
        let Some(pos) = body.windows(2).position(|w| w == b"\r\n") else {
            return Err(DataError::Invalid("truncated chunked body".into()));
        };
        let len_str = std::str::from_utf8(&body[..pos])
            .map_err(|_| DataError::Invalid("bad chunk size".into()))?;
        let len_hex = len_str.split(';').next().unwrap_or("").trim();
        let len = usize::from_str_radix(len_hex, 16)
            .map_err(|_| DataError::Invalid(format!("bad chunk size '{len_hex}'")))?;
        body = &body[pos + 2..];
        if len == 0 {
            break;
        }
        if body.len() < len + 2 {
            return Err(DataError::Invalid("truncated chunk data".into()));
        }
        out.extend_from_slice(&body[..len]);
        body = &body[len + 2..];
    }
    Ok(out)
}

/// Minimal HTTP/1.1 GET over plain TCP (`http://` only).
pub fn http_get(url: &str) -> DResult<Vec<u8>> {
    let (host, port, path) = parse_http_url(url)?;
    let mut stream = TcpStream::connect((host.as_str(), port))?;
    stream.set_read_timeout(Some(Duration::from_secs(60)))?;
    stream.set_write_timeout(Some(Duration::from_secs(60)))?;
    let req = format!(
        "GET {path} HTTP/1.1\r\nHost: {host}\r\nUser-Agent: 0z-data/0.1\r\nConnection: close\r\n\r\n"
    );
    stream.write_all(req.as_bytes())?;
    let mut raw = Vec::new();
    stream.read_to_end(&mut raw)?;
    let Some(hdr_end) = raw.windows(4).position(|w| w == b"\r\n\r\n") else {
        return Err(DataError::Invalid(
            "bad HTTP response (no header terminator)".into(),
        ));
    };
    let head = String::from_utf8_lossy(&raw[..hdr_end]).to_string();
    let mut lines = head.lines();
    let status = lines.next().unwrap_or("");
    if !(status.starts_with("HTTP/1.1 200") || status.starts_with("HTTP/1.0 200")) {
        return Err(DataError::Invalid(format!("HTTP GET failed: {status}")));
    }
    let mut chunked = false;
    let mut content_length: Option<usize> = None;
    for line in lines {
        if let Some((k, v)) = line.split_once(':') {
            let k = k.trim().to_ascii_lowercase();
            let v = v.trim();
            if k == "transfer-encoding" && v.to_ascii_lowercase().contains("chunked") {
                chunked = true;
            } else if k == "content-length" {
                content_length = v.parse().ok();
            }
        }
    }
    let body = &raw[hdr_end + 4..];
    if chunked {
        decode_chunked(body)
    } else if let Some(len) = content_length {
        if body.len() < len {
            return Err(DataError::Invalid(format!(
                "truncated HTTP body: got {}, expected {len}",
                body.len()
            )));
        }
        Ok(body[..len].to_vec())
    } else {
        Ok(body.to_vec())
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
            let name = dest
                .map(PathBuf::from)
                .or_else(|| {
                    src.rsplit('/')
                        .next()
                        .filter(|s| !s.is_empty())
                        .map(PathBuf::from)
                })
                .unwrap_or_else(|| PathBuf::from("download.bin"));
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
        if !src_path.exists() {
            return Err(DataError::Invalid(format!(
                "manifest line {}: source not found: {src}",
                lineno + 1
            )));
        }
        let target_name = dest.map(PathBuf::from).unwrap_or_else(|| {
            src_path
                .file_name()
                .map(PathBuf::from)
                .unwrap_or_else(|| PathBuf::from("corpus"))
        });
        let target = out_dir.join(target_name);
        if src_path.is_dir() {
            copy_dir(&src_path, &target, &mut stats)?;
        } else {
            let bytes = fs::read(&src_path)?;
            let n = write_file(&target, &bytes)?;
            stats.files += 1;
            stats.bytes += n;
        }
    }
    Ok(stats)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::TcpListener;

    #[test]
    fn fetch_manifest_copies_local_and_http() {
        let base = std::env::temp_dir().join(format!("0z-fetch-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        let src_dir = base.join("src");
        fs::create_dir_all(src_dir.join("sub")).unwrap();
        fs::write(src_dir.join("a.txt"), b"hello").unwrap();
        fs::write(src_dir.join("sub/b.txt"), b"world").unwrap();
        let manifest = base.join("manifest.txt");
        fs::write(
            &manifest,
            format!(
                "# test\n{}\n{}\n",
                src_dir.display(),
                "local.txt\trenamed.txt"
            ),
        )
        .unwrap();
        fs::write(base.join("local.txt"), b"data").unwrap();

        // Tiny local HTTP server.
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let handle = std::thread::spawn(move || {
            let (mut sock, _) = listener.accept().unwrap();
            let mut buf = [0u8; 512];
            let _ = sock.read(&mut buf);
            let body = b"http-body";
            let resp = format!("HTTP/1.1 200 OK\r\nContent-Length: {}\r\n\r\n", body.len());
            sock.write_all(resp.as_bytes()).unwrap();
            sock.write_all(body).unwrap();
        });
        fs::write(
            &manifest,
            format!(
                "{}\nlocal.txt\trenamed.txt\nhttp://{}/dump.txt\tfrom_http.txt\n",
                src_dir.display(),
                addr
            ),
        )
        .unwrap();

        let out_dir = base.join("out");
        let stats = fetch_manifest(&manifest, &out_dir).unwrap();
        handle.join().unwrap();
        assert_eq!(stats.files, 4);
        assert_eq!(stats.bytes, 5 + 5 + 4 + 9);
        assert_eq!(fs::read(out_dir.join("src/a.txt")).unwrap(), b"hello");
        assert_eq!(fs::read(out_dir.join("src/sub/b.txt")).unwrap(), b"world");
        assert_eq!(fs::read(out_dir.join("renamed.txt")).unwrap(), b"data");
        assert_eq!(
            fs::read(out_dir.join("from_http.txt")).unwrap(),
            b"http-body"
        );
        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn chunked_decoding() {
        let body = b"4\r\nWiki\r\n5\r\npedia\r\n0\r\n\r\n";
        assert_eq!(decode_chunked(body).unwrap(), b"Wikipedia");
    }
}
