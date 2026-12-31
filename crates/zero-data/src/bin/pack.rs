//! `0z-data-pack` — re-shard tokenized `.0zdata` shards into fixed-size shards.

use std::fs;
use std::path::Path;

use zero_data::tokenize::{pack_shards, write_shards};
use zero_format::DataShard;

const USAGE: &str = "\
usage: 0z-data-pack --out-dir DIR [--name packed] [--tokens-per-shard N]
                    INPUT.0zdata [INPUT.0zdata ...]";

fn main() {
    let raw: Vec<String> = std::env::args().skip(1).collect();
    let mut out_dir: Option<String> = None;
    let mut name = "packed".to_string();
    let mut tokens_per_shard = 1_000_000usize;
    let mut inputs: Vec<String> = Vec::new();
    let fail = |msg: &str| -> ! {
        eprintln!("{msg}\n{USAGE}");
        std::process::exit(2);
    };
    let mut i = 0;
    while i < raw.len() {
        let flag = raw[i].as_str();
        let value = |i: &mut usize| -> String {
            *i += 1;
            if *i >= raw.len() {
                fail(&format!("missing value for {flag}"));
            }
            raw[*i].clone()
        };
        match flag {
            "--out-dir" => out_dir = Some(value(&mut i)),
            "--name" => name = value(&mut i),
            "--tokens-per-shard" => {
                tokens_per_shard = match value(&mut i).parse() {
                    Ok(v) if v > 0 => v,
                    _ => fail("invalid --tokens-per-shard"),
                };
            }
            "-h" | "--help" => {
                eprintln!("{USAGE}");
                std::process::exit(0);
            }
            other if other.starts_with("--") => fail(&format!("unknown argument: {other}")),
            other => inputs.push(other.to_string()),
        }
        i += 1;
    }
    let Some(out_dir) = out_dir else {
        fail("--out-dir is required");
    };
    if inputs.is_empty() {
        fail("at least one input shard is required");
    }
    let mut shards = Vec::new();
    for path in &inputs {
        match fs::read(path) {
            Ok(b) => shards.push(b),
            Err(e) => {
                eprintln!("cannot read {path}: {e}");
                std::process::exit(1);
            }
        }
    }
    let packed = match pack_shards(&shards, tokens_per_shard) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("pack failed: {e}");
            std::process::exit(1);
        }
    };
    let files = match write_shards(Path::new(&out_dir), &name, &packed) {
        Ok(f) => f,
        Err(e) => {
            eprintln!("cannot write shards: {e}");
            std::process::exit(1);
        }
    };
    let mut total = 0u64;
    for f in &files {
        if let Ok(bytes) = fs::read(f) {
            if let Ok(sh) = DataShard::parse(&bytes) {
                total += sh.token_count;
            }
        }
    }
    println!(
        "pack: inputs={} out_shards={} tokens={} tokens_per_shard={} out_dir={out_dir}",
        inputs.len(),
        files.len(),
        total,
        tokens_per_shard
    );
}
