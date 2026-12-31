//! `0z-data-fetch` — stage local dumps/files (and plain http:// URLs) listed
//! in a manifest into an output directory.

use std::path::Path;
use std::time::Duration;

use zero_data::fetch::{fetch_manifest_with_config, FetchConfig};

const USAGE: &str = "\
usage: 0z-data-fetch --manifest FILE --out DIR
                     [--connect-timeout-secs N] [--io-timeout-secs N]
                     [--read-deadline-secs N] [--max-header-bytes N]
                     [--max-body-bytes N]";

fn main() {
    let raw: Vec<String> = std::env::args().skip(1).collect();
    let mut manifest: Option<String> = None;
    let mut out: Option<String> = None;
    let mut cfg = FetchConfig::default();
    let fail = |msg: &str| -> ! {
        eprintln!("{msg}\n{USAGE}");
        std::process::exit(2);
    };
    let mut i = 0;
    while i < raw.len() {
        match raw[i].as_str() {
            "--manifest" => {
                i += 1;
                if i >= raw.len() {
                    fail("missing value for --manifest");
                }
                manifest = Some(raw[i].clone());
            }
            "--out" => {
                i += 1;
                if i >= raw.len() {
                    fail("missing value for --out");
                }
                out = Some(raw[i].clone());
            }
            "--connect-timeout-secs" => {
                i += 1;
                let v = raw
                    .get(i)
                    .unwrap_or_else(|| fail("missing value for --connect-timeout-secs"));
                cfg.connect_timeout = Duration::from_secs(
                    v.parse::<u64>()
                        .ok()
                        .filter(|&n| n > 0)
                        .unwrap_or_else(|| fail("invalid --connect-timeout-secs")),
                );
            }
            "--io-timeout-secs" => {
                i += 1;
                let v = raw
                    .get(i)
                    .unwrap_or_else(|| fail("missing value for --io-timeout-secs"));
                cfg.io_timeout = Duration::from_secs(
                    v.parse::<u64>()
                        .ok()
                        .filter(|&n| n > 0)
                        .unwrap_or_else(|| fail("invalid --io-timeout-secs")),
                );
            }
            "--read-deadline-secs" => {
                i += 1;
                let v = raw
                    .get(i)
                    .unwrap_or_else(|| fail("missing value for --read-deadline-secs"));
                cfg.read_deadline = Duration::from_secs(
                    v.parse::<u64>()
                        .ok()
                        .filter(|&n| n > 0)
                        .unwrap_or_else(|| fail("invalid --read-deadline-secs")),
                );
            }
            "--max-header-bytes" => {
                i += 1;
                let v = raw
                    .get(i)
                    .unwrap_or_else(|| fail("missing value for --max-header-bytes"));
                cfg.max_header_bytes = v
                    .parse::<usize>()
                    .ok()
                    .filter(|&n| n > 0)
                    .unwrap_or_else(|| fail("invalid --max-header-bytes"));
            }
            "--max-body-bytes" => {
                i += 1;
                let v = raw
                    .get(i)
                    .unwrap_or_else(|| fail("missing value for --max-body-bytes"));
                cfg.max_body_bytes = v
                    .parse::<usize>()
                    .ok()
                    .filter(|&n| n > 0)
                    .unwrap_or_else(|| fail("invalid --max-body-bytes"));
            }
            "-h" | "--help" => {
                eprintln!("{USAGE}");
                std::process::exit(0);
            }
            other => fail(&format!("unknown argument: {other}")),
        }
        i += 1;
    }
    let Some(manifest) = manifest else {
        fail("--manifest is required");
    };
    let Some(out) = out else {
        fail("--out is required");
    };
    match fetch_manifest_with_config(Path::new(&manifest), Path::new(&out), &cfg) {
        Ok(s) => println!(
            "fetch: entries={} files={} bytes={} skipped={} out={out}",
            s.entries, s.files, s.bytes, s.skipped
        ),
        Err(e) => {
            eprintln!("fetch failed: {e}");
            std::process::exit(1);
        }
    }
}
