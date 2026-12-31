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
