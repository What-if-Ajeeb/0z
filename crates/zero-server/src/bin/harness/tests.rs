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
