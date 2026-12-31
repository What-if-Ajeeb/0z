//! `0z-data-extract` — turn raw text / HTML files into a `.0zdocs` stream.
//!
//! Usage: 0z-data-extract --input PATH [--input PATH ...] --out FILE.0zdocs
//! PATH may be a file or a directory (recursively processed in sorted order).

use std::fs;
use std::io::BufWriter;
use std::path::{Path, PathBuf};

use zero_data::clean::html_to_text;
use zero_data::record::DocWriter;

const USAGE: &str = "usage: 0z-data-extract --input PATH [--input PATH ...] --out FILE.0zdocs";

fn collect_files(path: &Path, out: &mut Vec<PathBuf>) -> std::io::Result<()> {
    if path.is_file() {
        out.push(path.to_path_buf());
        return Ok(());
    }
    let mut entries: Vec<PathBuf> = fs::read_dir(path)?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .collect();
    entries.sort();
    for p in entries {
        if p.is_dir() {
            collect_files(&p, out)?;
        } else if p.is_file() {
            out.push(p);
        }
    }
    Ok(())
}

fn run() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut inputs: Vec<String> = Vec::new();
    let mut out_path: Option<String> = None;
    let mut i = 0;
    let fail = |msg: &str| -> ! {
        eprintln!("{msg}\n{USAGE}");
        std::process::exit(2);
    };
    while i < args.len() {
        match args[i].as_str() {
            "--input" => {
                i += 1;
                if i >= args.len() {
                    fail("missing value for --input");
                }
                inputs.push(args[i].clone());
            }
            "--out" => {
                i += 1;
                if i >= args.len() {
                    fail("missing value for --out");
                }
                out_path = Some(args[i].clone());
            }
            "-h" | "--help" => {
                eprintln!("{USAGE}");
                std::process::exit(0);
            }
            other => fail(&format!("unknown argument: {other}")),
        }
        i += 1;
    }
    if inputs.is_empty() {
        fail("--input is required");
    }
    let Some(out_path) = out_path else {
        fail("--out is required");
    };

    let mut files = Vec::new();
    for inp in &inputs {
        collect_files(Path::new(inp), &mut files)
            .map_err(|e| format!("cannot read input {inp}: {e}"))?;
    }
    let (pending, file) = zero_data::fsutil::PendingFile::create(Path::new(&out_path))
        .map_err(|e| format!("cannot create {out_path}: {e}"))?;
    let mut writer = DocWriter::new(BufWriter::new(file))
        .map_err(|e| format!("cannot write {out_path}: {e}"))?;
    let mut docs = 0u64;
    let mut skipped = 0u64;
    for path in &files {
        let bytes = match fs::read(path) {
            Ok(b) => b,
            Err(e) => {
                eprintln!("skip {}: {e}", path.display());
                skipped += 1;
                continue;
            }
        };
        if bytes.contains(&0) {
            skipped += 1;
            continue;
        }
        let text = String::from_utf8_lossy(&bytes);
        let ext = path
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        let processed = if matches!(ext.as_str(), "html" | "htm" | "xhtml") {
            html_to_text(&text)
        } else {
            text.into_owned()
        };
        if processed.trim().is_empty() {
            skipped += 1;
            continue;
        }
        writer
            .write(&processed)
            .map_err(|e| format!("write error: {e}"))?;
        docs += 1;
    }
    let file = writer
        .into_inner()
        .and_then(|buf| buf.into_inner().map_err(|e| e.into_error()))
        .map_err(|e| format!("flush error: {e}"))?;
    pending
        .commit(file)
        .map_err(|e| format!("commit error: {e}"))?;
    println!(
        "extract: files={} docs={} skipped={} out={out_path}",
        files.len(),
        docs,
        skipped
    );
    Ok(())
}

fn main() {
    if let Err(e) = run() {
        eprintln!("{e}");
        std::process::exit(1);
    }
}
