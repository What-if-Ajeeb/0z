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

#[test]
fn chunked_decoding_rejects_malformed_and_oversized_input() {
    assert!(decode_chunked(b"+4\r\nWiki\r\n0\r\n\r\n").is_err());
    assert!(decode_chunked(b"4\r\nWikiX\r\n0\r\n\r\n").is_err());
    assert!(decode_chunked(b"4\r\nWik").is_err());
    assert!(decode_chunked(b"ffffffffffffffffffffffff\r\n").is_err());
    assert!(decode_chunked(b"4\r\nWiki\r\n0\r\n").is_err());
    assert_eq!(
        decode_chunked_limited(b"4\r\nWiki\r\n0\r\n\r\n", 4).unwrap(),
        b"Wiki"
    );
    assert!(decode_chunked_limited(b"4\r\nWiki\r\n0\r\n\r\n", 3).is_err());
}

#[test]
fn destination_paths_and_url_names_are_safe() {
    assert!(safe_dest_path("../escape").is_err());
    assert!(safe_dest_path("a/../../escape").is_err());
    assert!(safe_dest_path("/etc/passwd").is_err());
    assert_eq!(
        safe_dest_path("./ok/file.txt").unwrap(),
        PathBuf::from("ok/file.txt")
    );
    assert_eq!(url_filename("http://host/path/data.bin?x=1"), "data.bin");
    assert_eq!(url_filename("http://host/"), "download.bin");
    assert_eq!(url_filename("http://host/.."), "download.bin");
}

#[test]
fn fetch_manifest_rejects_destination_traversal() {
    let base = std::env::temp_dir().join(format!("0z-fetch-traversal-{}", std::process::id()));
    let _ = fs::remove_dir_all(&base);
    fs::create_dir_all(&base).unwrap();
    fs::write(base.join("local.txt"), b"data").unwrap();
    let manifest = base.join("manifest.txt");
    fs::write(&manifest, "local.txt\t../escape.txt\n").unwrap();
    let out_dir = base.join("out");
    let err = fetch_manifest(&manifest, &out_dir).unwrap_err();
    assert!(err.to_string().contains("escapes"), "{err}");
    assert!(!base.join("escape.txt").exists());
    fs::write(&manifest, "local.txt\t/tmp/absolute.txt\n").unwrap();
    let err = fetch_manifest(&manifest, &out_dir).unwrap_err();
    assert!(err.to_string().contains("relative"), "{err}");
    let _ = fs::remove_dir_all(&base);
}

#[cfg(unix)]
#[test]
fn fetch_refuses_symlink_parent_destinations() {
    use std::os::unix::fs::symlink;
    let base_root =
        std::env::temp_dir().join(format!("0z-fetch-symlink-parent-{}", std::process::id()));
    let _ = fs::remove_dir_all(&base_root);
    fs::create_dir_all(&base_root).unwrap();
    let base = fs::canonicalize(&base_root).unwrap();
    let src = base.join("src");
    fs::create_dir_all(&src).unwrap();
    fs::write(src.join("ok.txt"), b"ok").unwrap();
    let outside = base.join("outside");
    fs::create_dir_all(&outside).unwrap();
    let out_dir = base.join("out");
    fs::create_dir_all(&out_dir).unwrap();
    symlink(&outside, out_dir.join("copy")).unwrap();
    symlink(&outside, out_dir.join("nested")).unwrap();
    let manifest = base.join("manifest.txt");

    fs::write(&manifest, format!("{}\tcopy\n", src.display())).unwrap();
    let err = fetch_manifest(&manifest, &out_dir).unwrap_err();
    assert!(err.to_string().contains("symlink"), "{err}");
    assert!(!outside.join("ok.txt").exists());

    fs::write(base.join("local.txt"), b"secret").unwrap();
    fs::write(&manifest, "local.txt\tnested/escaped.txt\n").unwrap();
    let err = fetch_manifest(&manifest, &out_dir).unwrap_err();
    assert!(err.to_string().contains("symlink"), "{err}");
    assert!(!outside.join("escaped.txt").exists());
    let _ = fs::remove_dir_all(&base);
}

#[cfg(unix)]
#[test]
fn fetch_skips_symlinks_inside_directories_and_rejects_symlink_sources() {
    use std::os::unix::fs::symlink;
    let base = std::env::temp_dir().join(format!("0z-fetch-symlink-{}", std::process::id()));
    let _ = fs::remove_dir_all(&base);
    let src = base.join("src");
    fs::create_dir_all(&src).unwrap();
    fs::write(base.join("secret.txt"), b"secret").unwrap();
    fs::write(src.join("ok.txt"), b"ok").unwrap();
    symlink(base.join("secret.txt"), src.join("link.txt")).unwrap();
    symlink(&base, src.join("linkdir")).unwrap();
    let manifest = base.join("manifest.txt");
    fs::write(&manifest, format!("{}\tcopy\n", src.display())).unwrap();
    let out_dir = base.join("out");
    let stats = fetch_manifest(&manifest, &out_dir).unwrap();
    assert_eq!(stats.files, 1);
    assert!(out_dir.join("copy/ok.txt").exists());
    assert!(!out_dir.join("copy/link.txt").exists());
    assert!(!out_dir.join("copy/linkdir").exists());

    fs::write(
        &manifest,
        format!("{}\tlinked.txt\n", src.join("link.txt").display()),
    )
    .unwrap();
    let err = fetch_manifest(&manifest, &out_dir).unwrap_err();
    assert!(err.to_string().contains("symlink"), "{err}");
    let _ = fs::remove_dir_all(&base);
}

fn http_get_once_with_config(response: &[u8], cfg: &FetchConfig) -> DResult<Vec<u8>> {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let response = response.to_vec();
    let handle = std::thread::spawn(move || {
        let (mut sock, _) = listener.accept().unwrap();
        let mut buf = [0u8; 512];
        let _ = sock.read(&mut buf);
        let _ = sock.write_all(&response);
    });
    let result = http_get_with_config(&format!("http://{addr}/file"), cfg);
    handle.join().unwrap();
    result
}

fn http_get_once(response: &[u8]) -> DResult<Vec<u8>> {
    http_get_once_with_config(response, &FetchConfig::default())
}

#[test]
fn http_get_rejects_smuggling_and_malformed_responses() {
    assert!(
        http_get_once(b"HTTP/1.1 200 OK\r\nContent-Length: 1\r\nContent-Length: 2\r\n\r\nab")
            .is_err()
    );
    assert!(http_get_once(
        b"HTTP/1.1 200 OK\r\nContent-Length: 1\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n\r\n"
    )
    .is_err());
    assert!(http_get_once(b"HTTP/1.1 200 OK\r\nContent-Length: nope\r\n\r\nx").is_err());
    assert!(http_get_once(b"HTTP/1.1 2000 OK\r\nContent-Length: 0\r\n\r\n").is_err());
    assert!(http_get_once(b"HTTP/1.1 200 OK\r\nTransfer-Encoding: gzip\r\n\r\n").is_err());
    assert_eq!(
        http_get_once(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nok").unwrap(),
        b"ok"
    );
}

#[test]
fn http_get_config_limits_and_absolute_deadline() {
    let response = b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nok";
    let cfg = FetchConfig {
        max_header_bytes: 16,
        ..Default::default()
    };
    assert!(http_get_once_with_config(response, &cfg).is_err());

    let cfg = FetchConfig {
        max_body_bytes: 1,
        ..Default::default()
    };
    assert!(http_get_once_with_config(response, &cfg).is_err());

    // A server that trickles bytes forever must still hit the absolute
    // response deadline rather than being reset by each individual read.
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let handle = std::thread::spawn(move || {
        let (mut sock, _) = listener.accept().unwrap();
        let mut buf = [0u8; 512];
        let _ = sock.read(&mut buf);
        for _ in 0..50 {
            if sock.write_all(b"H").is_err() {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
    });
    let cfg = FetchConfig {
        io_timeout: std::time::Duration::from_secs(5),
        read_deadline: std::time::Duration::from_millis(120),
        ..FetchConfig::default()
    };
    let start = std::time::Instant::now();
    assert!(http_get_with_config(&format!("http://{addr}/slow"), &cfg).is_err());
    assert!(start.elapsed() < std::time::Duration::from_secs(2));
    handle.join().unwrap();
}
