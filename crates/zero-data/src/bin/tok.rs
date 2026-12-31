//! `0z-data-tok` — tokenize a cleaned `.0zdocs` stream into train/val
//! `.0zdata` shards using the own BPE tokenizer.

use std::fs::File;
use std::io::BufReader;
use std::path::Path;

use zero_data::record::DocReader;
use zero_data::tokenize::{tokenize_documents, write_shards, TokenizeConfig};
use zero_tokenizer::BpeVocab;

const USAGE: &str = "\
usage: 0z-data-tok --input FILE.0zdocs --vocab FILE.0ztok --out DIR
                   [--tokens-per-shard N] [--val-permille N]
                   [--train-prefix train] [--val-prefix val] [--no-specials]";

fn main() {
    let raw: Vec<String> = std::env::args().skip(1).collect();
    let mut input: Option<String> = None;
    let mut vocab_path: Option<String> = None;
    let mut out_dir: Option<String> = None;
    let mut tokens_per_shard = 1_000_000usize;
    let mut val_permille = 10u32;
    let mut train_prefix = "train".to_string();
    let mut val_prefix = "val".to_string();
    let mut add_specials = true;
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
            "--input" => input = Some(value(&mut i)),
            "--vocab" => vocab_path = Some(value(&mut i)),
            "--out" => out_dir = Some(value(&mut i)),
            "--tokens-per-shard" => {
                tokens_per_shard = match value(&mut i).parse() {
                    Ok(v) if v > 0 => v,
                    _ => fail("invalid --tokens-per-shard"),
                };
            }
            "--val-permille" => {
                val_permille = match value(&mut i).parse() {
                    Ok(v) if v <= 1000 => v,
                    _ => fail("invalid --val-permille"),
                };
            }
            "--train-prefix" => train_prefix = value(&mut i),
            "--val-prefix" => val_prefix = value(&mut i),
            "--no-specials" => add_specials = false,
            "-h" | "--help" => {
                eprintln!("{USAGE}");
                std::process::exit(0);
            }
            other => fail(&format!("unknown argument: {other}")),
        }
        i += 1;
    }
    let Some(input) = input else {
        fail("--input is required");
    };
    let Some(vocab_path) = vocab_path else {
        fail("--vocab is required");
    };
    let Some(out_dir) = out_dir else {
        fail("--out is required");
    };

    let vocab = match BpeVocab::load(&vocab_path) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("cannot load vocab {vocab_path}: {e}");
            std::process::exit(1);
        }
    };
    let file = match File::open(&input) {
        Ok(f) => f,
        Err(e) => {
            eprintln!("cannot open {input}: {e}");
            std::process::exit(1);
        }
    };
    let docs: Vec<String> = match DocReader::new(BufReader::new(file)) {
        Ok(iter) => {
            let mut v = Vec::new();
            for d in iter {
                match d {
                    Ok(d) => v.push(d),
                    Err(e) => {
                        eprintln!("read error: {e}");
                        std::process::exit(1);
                    }
                }
            }
            v
        }
        Err(e) => {
            eprintln!("bad docs file {input}: {e}");
            std::process::exit(1);
        }
    };
    let cfg = TokenizeConfig {
        tokens_per_shard,
        val_permille,
        add_specials,
    };
    let res = match tokenize_documents(&docs, &vocab, &cfg) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("tokenize failed: {e}");
            std::process::exit(1);
        }
    };
    let dir = Path::new(&out_dir);
    let train_files = match write_shards(dir, &train_prefix, &res.train) {
        Ok(f) => f,
        Err(e) => {
            eprintln!("cannot write train shards: {e}");
            std::process::exit(1);
        }
    };
    let val_files = match write_shards(dir, &val_prefix, &res.val) {
        Ok(f) => f,
        Err(e) => {
            eprintln!("cannot write val shards: {e}");
            std::process::exit(1);
        }
    };
    println!(
        "tok: docs_train={} docs_val={} train_tokens={} val_tokens={} vocab={} train_shards={} val_shards={} out={}",
        res.train_docs,
        res.val_docs,
        res.train_tokens,
        res.val_tokens,
        vocab.len(),
        train_files.len(),
        val_files.len(),
        out_dir
    );
}
