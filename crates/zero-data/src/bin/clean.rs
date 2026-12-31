//! `0z-data-clean` — clean, language-filter and dedup a `.0zdocs` stream.

use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::{BufReader, BufWriter};

use zero_data::clean::{clean_text, CleanConfig};
use zero_data::dedup::{ExactDeduper, MinHashConfig, MinHashDeduper};
use zero_data::langid::{detect_language, Language};
use zero_data::record::{DocReader, DocWriter};

const USAGE: &str = "\
usage: 0z-data-clean --input FILE.0zdocs --out FILE.0zdocs
                     [--lang en,bn,hi,code] [--min-chars N] [--min-words N]
                     [--max-symbol-ratio F] [--max-digit-ratio F]
                     [--max-line-repeat N] [--no-exact-dedup]
                     [--no-near-dedup] [--near-threshold F]";

struct Args {
    input: Option<String>,
    out: Option<String>,
    langs: HashSet<Language>,
    cfg: CleanConfig,
    exact_dedup: bool,
    near_dedup: bool,
    near_threshold: f32,
}

impl Default for Args {
    fn default() -> Self {
        Args {
            input: None,
            out: None,
            langs: ["en", "bn", "hi", "code"]
                .iter()
                .map(|s| Language::parse(s).unwrap())
                .collect(),
            cfg: CleanConfig::default(),
            exact_dedup: true,
            near_dedup: true,
            near_threshold: 0.7,
        }
    }
}

fn parse_langs(s: &str) -> Result<HashSet<Language>, String> {
    let mut set = HashSet::new();
    for part in s.split(',') {
        let p = part.trim();
        if p.is_empty() {
            continue;
        }
        let l = Language::parse(p).ok_or_else(|| format!("unknown language '{p}'"))?;
        set.insert(l);
    }
    if set.is_empty() {
        return Err("empty --lang list".into());
    }
    Ok(set)
}

fn main() {
    let raw: Vec<String> = std::env::args().skip(1).collect();
    let mut a = Args::default();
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
            "--input" => a.input = Some(value(&mut i)),
            "--out" => a.out = Some(value(&mut i)),
            "--lang" => {
                a.langs = match parse_langs(&value(&mut i)) {
                    Ok(l) => l,
                    Err(e) => fail(&e),
                };
            }
            "--min-chars" => {
                a.cfg.min_chars = match value(&mut i).parse() {
                    Ok(v) => v,
                    Err(_) => fail("invalid --min-chars"),
                };
            }
            "--min-words" => {
                a.cfg.min_words = match value(&mut i).parse() {
                    Ok(v) => v,
                    Err(_) => fail("invalid --min-words"),
                };
            }
            "--max-symbol-ratio" => {
                a.cfg.max_symbol_ratio = match value(&mut i).parse() {
                    Ok(v) => v,
                    Err(_) => fail("invalid --max-symbol-ratio"),
                };
            }
            "--max-digit-ratio" => {
                a.cfg.max_digit_ratio = match value(&mut i).parse() {
                    Ok(v) => v,
                    Err(_) => fail("invalid --max-digit-ratio"),
                };
            }
            "--max-line-repeat" => {
                a.cfg.max_line_repeat = match value(&mut i).parse() {
                    Ok(v) => v,
                    Err(_) => fail("invalid --max-line-repeat"),
                };
            }
            "--no-exact-dedup" => a.exact_dedup = false,
            "--no-near-dedup" => a.near_dedup = false,
            "--near-threshold" => {
                a.near_threshold = match value(&mut i).parse() {
                    Ok(v) => v,
                    Err(_) => fail("invalid --near-threshold"),
                };
            }
            "-h" | "--help" => {
                eprintln!("{USAGE}");
                std::process::exit(0);
            }
            other => fail(&format!("unknown argument: {other}")),
        }
        i += 1;
    }
    let Some(input) = a.input else {
        fail("--input is required");
    };
    let Some(out) = a.out else {
        fail("--out is required");
    };

    let reader_file = match File::open(&input) {
        Ok(f) => f,
        Err(e) => {
            eprintln!("cannot open {input}: {e}");
            std::process::exit(1);
        }
    };
    let docs = match DocReader::new(BufReader::new(reader_file)) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("bad docs file {input}: {e}");
            std::process::exit(1);
        }
    };
    let out_file = match File::create(&out) {
        Ok(f) => f,
        Err(e) => {
            eprintln!("cannot create {out}: {e}");
            std::process::exit(1);
        }
    };
    let mut writer = match DocWriter::new(BufWriter::new(out_file)) {
        Ok(w) => w,
        Err(e) => {
            eprintln!("cannot write {out}: {e}");
            std::process::exit(1);
        }
    };

    let mut exact = ExactDeduper::new();
    let mut near = MinHashDeduper::new(MinHashConfig {
        threshold: a.near_threshold,
        ..MinHashConfig::default()
    });
    let mut seen = 0u64;
    let mut kept = 0u64;
    let mut rejected: HashMap<&'static str, u64> = HashMap::new();
    let mut by_lang: HashMap<&'static str, u64> = HashMap::new();

    for doc in docs {
        let doc = match doc {
            Ok(d) => d,
            Err(e) => {
                eprintln!("read error: {e}");
                std::process::exit(1);
            }
        };
        seen += 1;
        let cleaned = match clean_text(&doc, &a.cfg) {
            Ok(c) => c,
            Err(reason) => {
                *rejected.entry(reason.as_str()).or_insert(0) += 1;
                continue;
            }
        };
        let lang = detect_language(&cleaned);
        *by_lang.entry(lang.as_str()).or_insert(0) += 1;
        if !a.langs.contains(&lang) {
            *rejected.entry("language").or_insert(0) += 1;
            continue;
        }
        if a.exact_dedup && !exact.add(&cleaned) {
            *rejected.entry("exact_dup").or_insert(0) += 1;
            continue;
        }
        if a.near_dedup && !near.add(&cleaned) {
            *rejected.entry("near_dup").or_insert(0) += 1;
            continue;
        }
        if let Err(e) = writer.write(&cleaned) {
            eprintln!("write error: {e}");
            std::process::exit(1);
        }
        kept += 1;
    }
    if let Err(e) = writer.finish() {
        eprintln!("flush error: {e}");
        std::process::exit(1);
    }
    let mut reasons: Vec<(&str, u64)> = rejected.into_iter().collect();
    reasons.sort_by_key(|(k, _)| *k);
    let reason_str: Vec<String> = reasons.iter().map(|(k, v)| format!("{k}:{v}")).collect();
    let mut langs: Vec<(&str, u64)> = by_lang.into_iter().collect();
    langs.sort_by_key(|(k, _)| *k);
    let lang_str: Vec<String> = langs.iter().map(|(k, v)| format!("{k}:{v}")).collect();
    println!(
        "clean: seen={seen} kept={kept} rejected={{{}}} langs={{ {} }} out={out}",
        reason_str.join(","),
        lang_str.join(",")
    );
}
