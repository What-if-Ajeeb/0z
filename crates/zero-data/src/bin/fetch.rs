//! `0z-data-fetch` — stage local dumps/files (and plain http:// URLs) listed
//! in a manifest into an output directory.

use std::path::Path;

use zero_data::fetch::fetch_manifest;

const USAGE: &str = "usage: 0z-data-fetch --manifest FILE --out DIR";

fn main() {
    let raw: Vec<String> = std::env::args().skip(1).collect();
    let mut manifest: Option<String> = None;
    let mut out: Option<String> = None;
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
    match fetch_manifest(Path::new(&manifest), Path::new(&out)) {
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
