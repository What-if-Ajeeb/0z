//! `0z dataset` — original dataset generation, tokenizer training, quality
//! validation and inspection.
//!
//! The generator is deterministic and self-verifying (see `dataset_gen.rs`).
//! `validate` checks schema, empty/malformed records, duplicates, cross-split
//! leakage, metadata checksums, tokenizer compatibility and domain/difficulty
//! distributions, and writes `quality_report.json` for training provenance.

use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};

use zero_core::{ModelConfig, Rng};
use zero_econ::json::{parse_json, JsonValue};
use zero_tokenizer::{encode_chat_sft, BpeTrainer, BpeVocab, ChatMessage};

use super::train::atomic_write;

#[path = "dataset_gen.rs"]
mod generator;

const USAGE: &str = "\
usage: 0z dataset <command> [args]

commands:
  generate         --out DIR [--size N] [--seed N] [--val-frac F] [--test-frac F] [--overwrite]
  train-tokenizer  --data FILE|DIR... --vocab-size N --out FILE [--max-records N] [--overwrite]
  validate         --dir DIR [--vocab FILE] [--config FILE] [--report FILE] [--no-write-report]
  inspect          --dir DIR [--vocab FILE] [--config FILE] [--samples N]
";

pub fn run(args: &[String]) -> i32 {
    match run_inner(args) {
        Ok(()) => 0,
        Err((code, msg)) => {
            eprintln!("{msg}");
            if code == 2 {
                eprintln!("{USAGE}");
            }
            code
        }
    }
}

fn run_inner(args: &[String]) -> Result<(), (i32, String)> {
    let Some(cmd) = args.first().map(String::as_str) else {
        return Err((2, "missing dataset command".into()));
    };
    if matches!(cmd, "help" | "--help" | "-h") {
        print!("{USAGE}");
        return Ok(());
    }
    let rest = &args[1..];
    match cmd {
        "generate" => cmd_generate(rest),
        "train-tokenizer" => cmd_train_tokenizer(rest),
        "validate" => cmd_validate(rest),
        "inspect" => cmd_inspect(rest),
        other => Err((2, format!("unknown dataset command: {other}"))),
    }
}

fn value<'a>(args: &'a [String], i: &mut usize, flag: &str) -> Result<&'a String, String> {
    let v = args
        .get(*i + 1)
        .ok_or_else(|| format!("missing value for {flag}"))?;
    *i += 2;
    Ok(v)
}

fn parse_num<T: std::str::FromStr>(
    args: &[String],
    i: &mut usize,
    flag: &str,
) -> Result<T, String> {
    let raw = value(args, i, flag)?;
    raw.parse::<T>()
        .map_err(|_| format!("invalid value for {flag}: {raw}"))
}

fn obj(fields: Vec<(&str, JsonValue)>) -> JsonValue {
    JsonValue::Object(
        fields
            .into_iter()
            .map(|(k, v)| (k.to_string(), v))
            .collect(),
    )
}

fn jstr(s: impl Into<String>) -> JsonValue {
    JsonValue::String(s.into())
}

fn jnum_u(n: usize) -> JsonValue {
    JsonValue::Number(n as f64)
}

fn jnum_f(n: f64) -> JsonValue {
    JsonValue::Number(n)
}

fn get_str<'a>(v: &'a JsonValue, key: &str) -> Option<&'a str> {
    v.get(key).and_then(JsonValue::as_str)
}

fn get_usize(v: &JsonValue, key: &str) -> Option<usize> {
    v.get(key)
        .and_then(JsonValue::as_f64)
        .filter(|x| x.is_finite() && *x >= 0.0)
        .map(|x| x as usize)
}

fn counts_json(map: &BTreeMap<String, usize>) -> JsonValue {
    JsonValue::Object(map.iter().map(|(k, v)| (k.clone(), jnum_u(*v))).collect())
}

fn check_write_files(paths: &[PathBuf], overwrite: bool) -> Result<(), String> {
    if overwrite {
        return Ok(());
    }
    for p in paths {
        if p.exists() {
            return Err(format!(
                "refusing to overwrite existing file {} (pass --overwrite)",
                p.display()
            ));
        }
    }
    Ok(())
}

fn write_jsonl(
    path: &Path,
    records: &[generator::GeneratedRecord],
) -> Result<(usize, String), String> {
    let mut text = String::new();
    for r in records {
        text.push_str(&r.to_json_value().to_json_compact());
        text.push('\n');
    }
    let bytes = text.as_bytes();
    let path_s = path.to_string_lossy().to_string();
    atomic_write(&path_s, bytes).map_err(|e| format!("cannot write {}: {e}", path.display()))?;
    Ok((bytes.len(), sha256_hex(bytes)))
}

fn shuffle<T>(items: &mut [T], rng: &mut Rng) {
    for i in (1..items.len()).rev() {
        let j = rng.gen_range(i + 1);
        items.swap(i, j);
    }
}

fn split_sizes(
    size: usize,
    val_frac: f64,
    test_frac: f64,
) -> Result<(usize, usize, usize), String> {
    if !val_frac.is_finite() || val_frac < 0.0 || !test_frac.is_finite() || test_frac < 0.0 {
        return Err("--val-frac and --test-frac must be finite and >= 0".into());
    }
    if val_frac + test_frac >= 0.95 {
        return Err("--val-frac + --test-frac must be < 0.95 (leave training data)".into());
    }
    if size < 6 {
        return Err("--size must be at least 6".into());
    }
    let mut val = ((size as f64) * val_frac).round() as usize;
    let mut test = ((size as f64) * test_frac).round() as usize;
    if val_frac > 0.0 && val == 0 {
        val = 1;
    }
    if test_frac > 0.0 && test == 0 {
        test = 1;
    }
    while val + test >= size {
        if test >= val && test > 1 {
            test -= 1;
        } else if val > 1 {
            val -= 1;
        } else {
            return Err("dataset size too small for requested splits".into());
        }
    }
    Ok((size - val - test, val, test))
}

fn cmd_generate(args: &[String]) -> Result<(), (i32, String)> {
    let mut out: Option<String> = None;
    let mut size: usize = 240;
    let mut seed: u64 = 42;
    let mut val_frac: f64 = 0.15;
    let mut test_frac: f64 = 0.15;
    let mut overwrite = false;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--out" => out = Some(value(args, &mut i, "--out").map_err(|e| (2, e))?.clone()),
            "--size" => size = parse_num(args, &mut i, "--size").map_err(|e| (2, e))?,
            "--seed" => seed = parse_num(args, &mut i, "--seed").map_err(|e| (2, e))?,
            "--val-frac" => val_frac = parse_num(args, &mut i, "--val-frac").map_err(|e| (2, e))?,
            "--test-frac" => {
                test_frac = parse_num(args, &mut i, "--test-frac").map_err(|e| (2, e))?
            }
            "--overwrite" => {
                overwrite = true;
                i += 1;
            }
            other => return Err((2, format!("unknown argument: {other}"))),
        }
    }
    let out = out.ok_or((2, "--out DIR is required".to_string()))?;
    let dir = PathBuf::from(&out);
    let (train_n, val_n, test_n) = split_sizes(size, val_frac, test_frac).map_err(|e| (2, e))?;
    if size > 100_000 {
        return Err((2, "--size is capped at 100000 for safe memory use".into()));
    }
    let paths = [
        dir.join("train.jsonl"),
        dir.join("val.jsonl"),
        dir.join("test.jsonl"),
        dir.join("metadata.json"),
        dir.join("quality_report.json"),
    ];
    check_write_files(&paths, overwrite).map_err(|e| (1, e))?;
    std::fs::create_dir_all(&dir).map_err(|e| (1, format!("cannot create {out}: {e}")))?;

    let mut records = generator::generate_records(size, seed);
    if records.len() != size {
        return Err((
            1,
            format!(
                "generator produced {} unique records instead of requested {size}",
                records.len()
            ),
        ));
    }
    let mut order_rng = Rng::new(seed ^ 0x9E37_79B9_7F4A_7C15);
    shuffle(&mut records, &mut order_rng);
    let test_records: Vec<_> = records[..test_n].to_vec();
    let val_records: Vec<_> = records[test_n..test_n + val_n].to_vec();
    let train_records: Vec<_> = records[test_n + val_n..].to_vec();
    debug_assert_eq!(train_records.len(), train_n);

    let (train_bytes, train_sha) =
        write_jsonl(&dir.join("train.jsonl"), &train_records).map_err(|e| (1, e))?;
    let (val_bytes, val_sha) =
        write_jsonl(&dir.join("val.jsonl"), &val_records).map_err(|e| (1, e))?;
    let (test_bytes, test_sha) =
        write_jsonl(&dir.join("test.jsonl"), &test_records).map_err(|e| (1, e))?;

    let metadata = obj(vec![
        ("dataset", jstr("0z-original-synthetic-v2")),
        ("schema_version", jnum_u(2)),
        ("license", jstr("CC0-1.0")),
        (
            "provenance",
            obj(vec![
                ("source", jstr("original-synthetic")),
                ("license", jstr("CC0-1.0")),
                ("generator", jstr(generator::GENERATOR_NAME)),
                ("generator_version", jstr(generator::GENERATOR_VERSION)),
                (
                    "verification",
                    jstr("computed answers are generated programmatically; a small curated subset of basic facts is marked per-record as manually curated and not externally cross-checked"),
                ),
                (
                    "notes",
                    jstr(
                        "No external corpus, web scrape, or third-party data was used. Records carry per-record provenance. Computed tasks have deterministic generator-checked answers; curated basic-fact records are authored for this dataset and explicitly flagged rather than presented as externally verified knowledge.",
                    ),
                ),
            ]),
        ),
        (
            "generation",
            obj(vec![
                ("seed", jnum_u(seed as usize)),
                ("requested_records", jnum_u(size)),
                ("actual_records", jnum_u(records.len())),
                ("val_frac", jnum_f(val_frac)),
                ("test_frac", jnum_f(test_frac)),
                ("generator_version", jstr(generator::GENERATOR_VERSION)),
                (
                    "domains",
                    JsonValue::Array(
                        generator::DOMAINS.iter().map(|d| jstr(*d)).collect(),
                    ),
                ),
                ("split_method", jstr("deterministic seeded shuffle then disjoint slices")),
            ]),
        ),
        (
            "splits",
            obj(vec![
                (
                    "train",
                    obj(vec![
                        ("file", jstr("train.jsonl")),
                        ("records", jnum_u(train_records.len())),
                        ("bytes", jnum_u(train_bytes)),
                        ("sha256", jstr(train_sha.clone())),
                    ]),
                ),
                (
                    "val",
                    obj(vec![
                        ("file", jstr("val.jsonl")),
                        ("records", jnum_u(val_records.len())),
                        ("bytes", jnum_u(val_bytes)),
                        ("sha256", jstr(val_sha.clone())),
                    ]),
                ),
                (
                    "test",
                    obj(vec![
                        ("file", jstr("test.jsonl")),
                        ("records", jnum_u(test_records.len())),
                        ("bytes", jnum_u(test_bytes)),
                        ("sha256", jstr(test_sha.clone())),
                    ]),
                ),
            ]),
        ),
    ]);
    let metadata_text = format!("{}\n", metadata.to_json_string());
    atomic_write(
        &dir.join("metadata.json").to_string_lossy(),
        metadata_text.as_bytes(),
    )
    .map_err(|e| (1, e))?;

    let summary = validate_dataset(&dir, None, None).map_err(|e| (1, e))?;
    atomic_write(
        &dir.join("quality_report.json").to_string_lossy(),
        format!("{}\n", summary.report.to_json_string()).as_bytes(),
    )
    .map_err(|e| (1, e))?;
    println!(
        "generated {} records in {} (train={} val={} test={})",
        records.len(),
        dir.display(),
        train_records.len(),
        val_records.len(),
        test_records.len()
    );
    println!(
        "metadata: {} (train sha256={}, val sha256={}, test sha256={})",
        dir.join("metadata.json").display(),
        train_sha,
        val_sha,
        test_sha
    );
    println!(
        "baseline validation: valid={} duplicates={} empty={} malformed={} leakage={}",
        summary.valid, summary.duplicates, summary.empty, summary.malformed, summary.leakage
    );
    if !summary.valid {
        return Err((1, "generated dataset failed baseline validation".into()));
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// SHA-256 (dependency-free)
// ---------------------------------------------------------------------------

fn sha256_hex(data: &[u8]) -> String {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];
    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut msg = Vec::with_capacity(data.len() + 72);
    msg.extend_from_slice(data);
    msg.push(0x80);
    while msg.len() % 64 != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&bit_len.to_be_bytes());
    for chunk in msg.as_chunks::<64>().0 {
        let mut w = [0u32; 64];
        for (i, word) in chunk.as_chunks::<4>().0.iter().enumerate() {
            w[i] = u32::from_be_bytes(*word);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        for (slot, value) in h.iter_mut().zip([a, b, c, d, e, f, g, hh]) {
            *slot = slot.wrapping_add(value);
        }
    }
    let mut out = String::with_capacity(64);
    for word in h {
        out.push_str(&format!("{word:08x}"));
    }
    out
}

// ---------------------------------------------------------------------------
// Validation / quality report
// ---------------------------------------------------------------------------

struct ValidationSummary {
    valid: bool,
    total: usize,
    train: usize,
    val: usize,
    test: usize,
    empty: usize,
    malformed: usize,
    duplicates: usize,
    leakage: usize,
    checksum_ok: bool,
    tokenizer_checked: bool,
    tokenizer_compatible: bool,
    sequence_fit_checked: bool,
    sequence_fit_ok: bool,
    over_context: usize,
    report: JsonValue,
}

struct RecordInfo {
    id: String,
    domain: String,
    task_type: String,
    difficulty: String,
    chars: usize,
    prompt_key: String,
    exchange_key: String,
    messages: Vec<ChatMessage>,
    source: String,
    verification: String,
    user_turns: usize,
    assistant_turns: usize,
    has_reasoning: bool,
}

fn normalize_key(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn parse_record(v: &JsonValue) -> Result<RecordInfo, String> {
    let id = get_str(v, "id")
        .filter(|s| !s.trim().is_empty())
        .ok_or("missing/empty `id`")?
        .to_string();
    let domain = get_str(v, "domain")
        .filter(|s| !s.trim().is_empty())
        .ok_or("missing/empty `domain`")?
        .to_string();
    let task_type = get_str(v, "task_type")
        .filter(|s| !s.trim().is_empty())
        .ok_or("missing/empty `task_type`")?
        .to_string();
    let difficulty = get_str(v, "difficulty")
        .filter(|s| matches!(*s, "easy" | "medium" | "hard"))
        .ok_or("missing/invalid `difficulty` (expected easy|medium|hard)")?
        .to_string();
    let provenance = v.get("provenance").ok_or("missing `provenance`")?;
    for field in ["source", "generator", "license", "verification", "version"] {
        if get_str(provenance, field)
            .filter(|s| !s.trim().is_empty())
            .is_none()
        {
            return Err(format!("provenance missing/empty `{field}`"));
        }
    }
    let source = get_str(provenance, "source").unwrap_or("").to_string();
    let verification = get_str(provenance, "verification")
        .unwrap_or("")
        .to_string();
    let messages = v
        .get("messages")
        .and_then(JsonValue::as_array)
        .ok_or("missing `messages` array")?;
    if messages.len() < 2 {
        return Err("`messages` must contain at least a user and assistant message".into());
    }
    let mut out_messages = Vec::with_capacity(messages.len());
    let mut chars = 0usize;
    let mut prompt_text = String::new();
    let mut exchange_text = String::new();
    let mut prev_role: Option<&str> = None;
    let mut user_turns = 0usize;
    let mut assistant_turns = 0usize;
    let mut has_reasoning = false;
    for (idx, m) in messages.iter().enumerate() {
        let role = get_str(m, "role")
            .filter(|r| !r.trim().is_empty())
            .ok_or_else(|| format!("message {idx} missing/empty `role`"))?;
        if !matches!(role, "system" | "user" | "assistant") {
            return Err(format!("message {idx} has invalid role `{role}`"));
        }
        if role == "system" && idx != 0 {
            return Err(format!("message {idx}: system role is only allowed first"));
        }
        if let Some(prev) = prev_role {
            if prev == "user" && role == "user" {
                return Err(format!("message {idx}: consecutive user turns"));
            }
            if prev == "assistant" && role == "assistant" {
                return Err(format!("message {idx}: consecutive assistant turns"));
            }
            if prev == "system" {
                return Err(format!("message {idx}: message after system must be user"));
            }
        }
        let content = get_str(m, "content")
            .filter(|s| !s.trim().is_empty())
            .ok_or_else(|| format!("message {idx} missing/empty `content`"))?;
        let reasoning = match m.get("reasoning") {
            Some(JsonValue::String(r)) if !r.trim().is_empty() => Some(r.clone()),
            Some(_) => return Err(format!("message {idx} has invalid/empty `reasoning`")),
            None => None,
        };
        if reasoning.is_some() && role != "assistant" {
            return Err(format!(
                "message {idx}: reasoning is only valid on assistant turns"
            ));
        }
        if reasoning.is_some() {
            has_reasoning = true;
        }
        chars += content.chars().count();
        if let Some(r) = &reasoning {
            chars += r.chars().count();
            exchange_text.push_str(r);
            exchange_text.push('\n');
        }
        if role == "assistant" {
            assistant_turns += 1;
            exchange_text.push_str("assistant: ");
            exchange_text.push_str(content);
            exchange_text.push('\n');
        } else {
            if role == "user" {
                user_turns += 1;
            }
            prompt_text.push_str(role);
            prompt_text.push_str(": ");
            prompt_text.push_str(content);
            prompt_text.push('\n');
            exchange_text.push_str(role);
            exchange_text.push_str(": ");
            exchange_text.push_str(content);
            exchange_text.push('\n');
        }
        out_messages.push(match reasoning {
            Some(r) => ChatMessage::with_reasoning(role, content, r),
            None => ChatMessage::new(role, content),
        });
        prev_role = Some(role);
    }
    if prev_role != Some("assistant") {
        return Err("final message must have role `assistant`".into());
    }
    if user_turns == 0 {
        return Err("conversation must contain at least one user message".into());
    }
    if assistant_turns == 0 {
        return Err("conversation must contain at least one assistant message".into());
    }
    Ok(RecordInfo {
        id,
        domain,
        task_type,
        difficulty,
        chars,
        prompt_key: normalize_key(&prompt_text),
        exchange_key: normalize_key(&exchange_text),
        messages: out_messages,
        source,
        verification,
        user_turns,
        assistant_turns,
        has_reasoning,
    })
}

fn validate_dataset(
    dir: &Path,
    vocab_path: Option<&str>,
    config_path: Option<&str>,
) -> Result<ValidationSummary, String> {
    let mut issues: Vec<String> = Vec::new();
    let mut push_issue = |msg: String| {
        if issues.len() < 100 {
            issues.push(msg);
        }
    };

    let metadata_path = dir.join("metadata.json");
    let metadata = match std::fs::read_to_string(&metadata_path) {
        Ok(s) => match parse_json(&s) {
            Ok(v) => Some(v),
            Err(e) => {
                push_issue(format!("metadata.json parse error: {e}"));
                None
            }
        },
        Err(e) => {
            push_issue(format!("cannot read metadata.json: {e}"));
            None
        }
    };
    let metadata_present = metadata.is_some();

    let config_loaded: Option<ModelConfig> = match config_path {
        Some(cp) => {
            let src =
                std::fs::read_to_string(cp).map_err(|e| format!("cannot read config {cp}: {e}"))?;
            Some(ModelConfig::from_toml_str(&src).map_err(|e| format!("config error {cp}: {e}"))?)
        }
        None => None,
    };
    let model_vocab_size = config_loaded.as_ref().map(|c| c.vocab_size);
    let model_context_len = config_loaded.as_ref().map(|c| c.context_len);
    let vocab_loaded: Option<BpeVocab> = match vocab_path {
        Some(path) => {
            let vocab =
                BpeVocab::load(path).map_err(|e| format!("cannot load vocab {path}: {e}"))?;
            if let Some(mv) = model_vocab_size {
                if vocab.len() > mv {
                    push_issue(format!(
                        "tokenizer vocab {} is larger than model vocab_size {mv}",
                        vocab.len()
                    ));
                }
            }
            Some(vocab)
        }
        None => None,
    };

    let split_names = ["train", "val", "test"];
    let mut split_records: BTreeMap<String, usize> = BTreeMap::new();
    let mut split_chars: BTreeMap<String, usize> = BTreeMap::new();
    let mut split_tokens: BTreeMap<String, Option<usize>> = BTreeMap::new();
    let mut split_supervised: BTreeMap<String, Option<usize>> = BTreeMap::new();
    let mut split_domains: BTreeMap<String, BTreeMap<String, usize>> = BTreeMap::new();
    let mut split_difficulties: BTreeMap<String, BTreeMap<String, usize>> = BTreeMap::new();
    let mut split_checksums: BTreeMap<String, String> = BTreeMap::new();
    let mut checksum_match: BTreeMap<String, bool> = BTreeMap::new();

    let mut domain_counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut task_counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut difficulty_counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut all_lengths: Vec<usize> = Vec::new();
    let mut source_counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut verification_counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut multi_turn_records = 0usize;
    let mut reasoning_records = 0usize;
    let mut user_turns_total = 0usize;
    let mut assistant_turns_total = 0usize;
    let mut message_counts: Vec<usize> = Vec::new();

    let mut empty = 0usize;
    let mut malformed = 0usize;
    let mut duplicates = 0usize;
    let mut leakage = 0usize;
    let mut total = 0usize;
    let mut ids: HashMap<String, String> = HashMap::new();
    let mut prompts: HashMap<String, String> = HashMap::new();
    let mut exchanges: HashMap<String, String> = HashMap::new();

    let tokenizer_checked = vocab_loaded.is_some();
    let mut tokenizer_compatible = true;
    let mut encoded_records = 0usize;
    let mut encode_errors = 0usize;
    let mut total_tokens = 0usize;
    let mut total_supervised = 0usize;
    let mut max_token_id = 0u32;
    let mut token_lengths: Vec<usize> = Vec::new();
    let mut over_context = 0usize;

    let mut metadata_splits = metadata.as_ref().and_then(|m| m.get("splits")).cloned();

    for split in split_names {
        let file = dir.join(format!("{split}.jsonl"));
        let bytes = match std::fs::read(&file) {
            Ok(b) => b,
            Err(e) => {
                push_issue(format!("cannot read {}: {e}", file.display()));
                split_records.insert(split.to_string(), 0);
                split_chars.insert(split.to_string(), 0);
                split_tokens.insert(
                    split.to_string(),
                    if vocab_loaded.is_some() {
                        Some(0)
                    } else {
                        None
                    },
                );
                split_supervised.insert(
                    split.to_string(),
                    if vocab_loaded.is_some() {
                        Some(0)
                    } else {
                        None
                    },
                );
                split_domains.insert(split.to_string(), BTreeMap::new());
                split_difficulties.insert(split.to_string(), BTreeMap::new());
                split_checksums.insert(split.to_string(), String::new());
                checksum_match.insert(split.to_string(), false);
                continue;
            }
        };
        let sha = sha256_hex(&bytes);
        split_checksums.insert(split.to_string(), sha.clone());
        let expected_sha = metadata_splits
            .as_mut()
            .and_then(|s| s.get(split))
            .and_then(|v| get_str(v, "sha256"))
            .map(ToOwned::to_owned);
        let hash_ok = expected_sha.as_deref() == Some(sha.as_str());
        checksum_match.insert(split.to_string(), hash_ok);
        if !hash_ok {
            push_issue(format!(
                "{split}.jsonl checksum mismatch or missing in metadata.json (actual {sha})"
            ));
        }
        let expected_count = metadata_splits
            .as_mut()
            .and_then(|s| s.get(split))
            .and_then(|v| get_usize(v, "records"));
        let src = String::from_utf8_lossy(&bytes);
        let mut s_records = 0usize;
        let mut s_chars = 0usize;
        let mut s_domains: BTreeMap<String, usize> = BTreeMap::new();
        let mut s_diffs: BTreeMap<String, usize> = BTreeMap::new();
        let mut s_tokens = 0usize;
        let mut s_supervised = 0usize;

        for (idx, raw) in src.lines().enumerate() {
            let lineno = idx + 1;
            let line = raw.trim();
            if line.is_empty() {
                empty += 1;
                push_issue(format!("{split}.jsonl:{lineno}: empty record"));
                continue;
            }
            let value = match parse_json(line) {
                Ok(v) => v,
                Err(e) => {
                    malformed += 1;
                    push_issue(format!("{split}.jsonl:{lineno}: malformed JSON: {e}"));
                    continue;
                }
            };
            let info = match parse_record(&value) {
                Ok(r) => r,
                Err(e) => {
                    malformed += 1;
                    push_issue(format!("{split}.jsonl:{lineno}: invalid schema: {e}"));
                    continue;
                }
            };
            s_records += 1;
            total += 1;
            s_chars += info.chars;
            all_lengths.push(info.chars);
            *domain_counts.entry(info.domain.clone()).or_insert(0) += 1;
            *task_counts.entry(info.task_type.clone()).or_insert(0) += 1;
            *difficulty_counts
                .entry(info.difficulty.clone())
                .or_insert(0) += 1;
            *s_domains.entry(info.domain.clone()).or_insert(0) += 1;
            *s_diffs.entry(info.difficulty.clone()).or_insert(0) += 1;

            let mut leaked = false;
            let mut is_duplicate = false;
            match ids.get(&info.id) {
                Some(prev) if prev != split => leaked = true,
                Some(_) => is_duplicate = true,
                None => {
                    ids.insert(info.id.clone(), split.to_string());
                }
            }
            match prompts.get(&info.prompt_key) {
                Some(prev) if prev != split => leaked = true,
                Some(_) => is_duplicate = true,
                None => {
                    prompts.insert(info.prompt_key.clone(), split.to_string());
                }
            }
            match exchanges.get(&info.exchange_key) {
                Some(prev) if prev != split => leaked = true,
                Some(_) => is_duplicate = true,
                None => {
                    exchanges.insert(info.exchange_key.clone(), split.to_string());
                }
            }
            if leaked {
                leakage += 1;
                push_issue(format!(
                    "{split}.jsonl:{lineno}: cross-split leakage for id `{}`",
                    info.id
                ));
            }
            if is_duplicate {
                duplicates += 1;
                push_issue(format!(
                    "{split}.jsonl:{lineno}: duplicate id/prompt/exchange (id `{}`)",
                    info.id
                ));
            }

            *source_counts.entry(info.source.clone()).or_insert(0) += 1;
            *verification_counts
                .entry(info.verification.clone())
                .or_insert(0) += 1;
            message_counts.push(info.messages.len());
            user_turns_total += info.user_turns;
            assistant_turns_total += info.assistant_turns;
            if info.user_turns >= 2 {
                multi_turn_records += 1;
            }
            if info.has_reasoning {
                reasoning_records += 1;
            }

            if let Some(vocab) = &vocab_loaded {
                match encode_chat_sft(&info.messages, vocab) {
                    Ok((toks, mask)) => {
                        encoded_records += 1;
                        s_tokens += toks.len();
                        total_tokens += toks.len();
                        let sup = mask.iter().filter(|&&w| w > 0.0).count();
                        s_supervised += sup;
                        total_supervised += sup;
                        token_lengths.push(toks.len());
                        for &t in &toks {
                            if t > max_token_id {
                                max_token_id = t;
                            }
                        }
                        if let Some(mv) = model_vocab_size {
                            if toks.iter().any(|&t| t >= mv) {
                                tokenizer_compatible = false;
                                push_issue(format!(
                                    "{split}.jsonl:{lineno}: token >= model vocab_size {mv}"
                                ));
                            }
                        }
                        if let Some(ctx) = model_context_len {
                            if toks.len() > ctx {
                                over_context += 1;
                                push_issue(format!(
                                    "{split}.jsonl:{lineno}: encoded length {} exceeds model context_len {ctx} (id `{}`)",
                                    toks.len(),
                                    info.id
                                ));
                            }
                        }
                    }
                    Err(e) => {
                        encode_errors += 1;
                        tokenizer_compatible = false;
                        push_issue(format!("{split}.jsonl:{lineno}: SFT encode failed: {e}"));
                    }
                }
            }
        }
        if let Some(exp) = expected_count {
            if exp != s_records {
                push_issue(format!(
                    "{split}.jsonl has {s_records} records but metadata says {exp}"
                ));
            }
        }
        split_records.insert(split.to_string(), s_records);
        split_chars.insert(split.to_string(), s_chars);
        split_tokens.insert(
            split.to_string(),
            if tokenizer_checked {
                Some(s_tokens)
            } else {
                None
            },
        );
        split_supervised.insert(
            split.to_string(),
            if tokenizer_checked {
                Some(s_supervised)
            } else {
                None
            },
        );
        split_domains.insert(split.to_string(), s_domains);
        split_difficulties.insert(split.to_string(), s_diffs);
    }

    let checksum_ok =
        metadata_present && split_checksums.len() == 3 && checksum_match.values().all(|&v| v);
    if !metadata_present {
        push_issue("metadata.json missing or unparseable (provenance/checksums unverified)".into());
    }
    if let (Some(vocab), Some(model_vocab)) = (&vocab_loaded, model_vocab_size) {
        if vocab.len() > model_vocab {
            tokenizer_compatible = false;
        }
    }
    let sequence_fit_checked = vocab_loaded.is_some() && model_context_len.is_some();
    let sequence_fit_ok = !sequence_fit_checked || over_context == 0;

    let min_chars = all_lengths.iter().copied().min().unwrap_or(0);
    let max_chars = all_lengths.iter().copied().max().unwrap_or(0);
    let mean_chars = if all_lengths.is_empty() {
        0.0
    } else {
        all_lengths.iter().sum::<usize>() as f64 / all_lengths.len() as f64
    };
    let duplicate_rate = if total == 0 {
        0.0
    } else {
        duplicates as f64 / total as f64
    };
    let valid = metadata_present
        && checksum_ok
        && empty == 0
        && malformed == 0
        && duplicates == 0
        && leakage == 0
        && tokenizer_compatible
        && sequence_fit_ok
        && total > 0;
    let min_tokens = token_lengths.iter().copied().min().unwrap_or(0);
    let max_tokens = token_lengths.iter().copied().max().unwrap_or(0);
    let mean_tokens = if token_lengths.is_empty() {
        0.0
    } else {
        token_lengths.iter().sum::<usize>() as f64 / token_lengths.len() as f64
    };
    let mean_messages = if message_counts.is_empty() {
        0.0
    } else {
        message_counts.iter().sum::<usize>() as f64 / message_counts.len() as f64
    };
    let supervised_ratio = if total_tokens == 0 {
        0.0
    } else {
        total_supervised as f64 / total_tokens as f64
    };

    let tokenizer_report = if let Some(vocab) = &vocab_loaded {
        obj(vec![
            ("checked", JsonValue::Bool(true)),
            ("vocab_path", jstr(vocab_path.unwrap_or(""))),
            ("vocab_size", jnum_u(vocab.len() as usize)),
            (
                "model_vocab_size",
                model_vocab_size
                    .map(|v| jnum_u(v as usize))
                    .unwrap_or(JsonValue::Null),
            ),
            ("compatible", JsonValue::Bool(tokenizer_compatible)),
            ("encoded_records", jnum_u(encoded_records)),
            ("encode_errors", jnum_u(encode_errors)),
            ("total_tokens", jnum_u(total_tokens)),
            ("supervised_tokens", jnum_u(total_supervised)),
            ("supervised_token_ratio", jnum_f(supervised_ratio)),
            ("min_tokens", jnum_u(min_tokens)),
            ("mean_tokens", jnum_f(mean_tokens)),
            ("max_tokens", jnum_u(max_tokens)),
            (
                "context_len",
                model_context_len.map(jnum_u).unwrap_or(JsonValue::Null),
            ),
            (
                "sequence_fit_checked",
                JsonValue::Bool(sequence_fit_checked),
            ),
            ("sequence_fit_ok", JsonValue::Bool(sequence_fit_ok)),
            ("over_context_records", jnum_u(over_context)),
            ("max_token_id", jnum_u(max_token_id as usize)),
        ])
    } else {
        obj(vec![
            ("checked", JsonValue::Bool(false)),
            ("compatible", JsonValue::Null),
            (
                "note",
                jstr("pass --vocab FILE.0ztok (and optionally --config) to verify tokenizer compatibility and sequence fit"),
            ),
        ])
    };

    let by_split = JsonValue::Object(
        split_names
            .iter()
            .map(|split| {
                let s = split.to_string();
                (
                    (*split).to_string(),
                    obj(vec![
                        ("records", jnum_u(*split_records.get(&s).unwrap_or(&0))),
                        ("chars", jnum_u(*split_chars.get(&s).unwrap_or(&0))),
                        (
                            "tokens",
                            split_tokens
                                .get(&s)
                                .and_then(|v| *v)
                                .map(jnum_u)
                                .unwrap_or(JsonValue::Null),
                        ),
                        (
                            "supervised_tokens",
                            split_supervised
                                .get(&s)
                                .and_then(|v| *v)
                                .map(jnum_u)
                                .unwrap_or(JsonValue::Null),
                        ),
                        ("domains", counts_json(split_domains.get(&s).unwrap())),
                        (
                            "difficulties",
                            counts_json(split_difficulties.get(&s).unwrap()),
                        ),
                        (
                            "sha256",
                            jstr(split_checksums.get(&s).cloned().unwrap_or_default()),
                        ),
                        (
                            "checksum_matches_metadata",
                            JsonValue::Bool(*checksum_match.get(&s).unwrap_or(&false)),
                        ),
                    ]),
                )
            })
            .collect(),
    );

    let report = obj(vec![
        ("dataset_dir", jstr(dir.display().to_string())),
        ("valid", JsonValue::Bool(valid)),
        (
            "record_counts",
            obj(vec![
                ("train", jnum_u(*split_records.get("train").unwrap_or(&0))),
                ("val", jnum_u(*split_records.get("val").unwrap_or(&0))),
                ("test", jnum_u(*split_records.get("test").unwrap_or(&0))),
                ("total", jnum_u(total)),
            ]),
        ),
        (
            "char_counts",
            obj(vec![
                ("train", jnum_u(*split_chars.get("train").unwrap_or(&0))),
                ("val", jnum_u(*split_chars.get("val").unwrap_or(&0))),
                ("test", jnum_u(*split_chars.get("test").unwrap_or(&0))),
                ("total", jnum_u(split_chars.values().sum::<usize>())),
            ]),
        ),
        ("empty_records", jnum_u(empty)),
        ("malformed_records", jnum_u(malformed)),
        ("duplicate_count", jnum_u(duplicates)),
        ("duplicate_rate", jnum_f(duplicate_rate)),
        ("cross_split_leakage", jnum_u(leakage)),
        (
            "checksum_verification",
            obj(vec![
                ("metadata_present", JsonValue::Bool(metadata_present)),
                ("all_match", JsonValue::Bool(checksum_ok)),
                (
                    "files",
                    JsonValue::Object(
                        split_checksums
                            .iter()
                            .map(|(k, v)| {
                                (
                                    k.clone(),
                                    obj(vec![
                                        ("sha256", jstr(v.clone())),
                                        (
                                            "matches_metadata",
                                            JsonValue::Bool(
                                                *checksum_match.get(k).unwrap_or(&false),
                                            ),
                                        ),
                                    ]),
                                )
                            })
                            .collect(),
                    ),
                ),
            ]),
        ),
        ("tokenizer", tokenizer_report),
        (
            "sequence_fit",
            obj(vec![
                ("checked", JsonValue::Bool(sequence_fit_checked)),
                ("ok", JsonValue::Bool(sequence_fit_ok)),
                (
                    "context_len",
                    model_context_len
                        .map(jnum_u)
                        .unwrap_or(JsonValue::Null),
                ),
                ("over_context_records", jnum_u(over_context)),
                ("min_tokens", jnum_u(min_tokens)),
                ("mean_tokens", jnum_f(mean_tokens)),
                ("max_tokens", jnum_u(max_tokens)),
                (
                    "note",
                    jstr("sequence fit requires --vocab and --config; over-context records fail validation rather than being silently truncated"),
                ),
            ]),
        ),
        (
            "structure",
            obj(vec![
                ("multi_turn_records", jnum_u(multi_turn_records)),
                ("single_turn_records", jnum_u(total.saturating_sub(multi_turn_records))),
                ("records_with_reasoning", jnum_u(reasoning_records)),
                ("user_turns", jnum_u(user_turns_total)),
                ("assistant_turns", jnum_u(assistant_turns_total)),
                ("mean_messages_per_record", jnum_f(mean_messages)),
            ]),
        ),
        (
            "record_provenance",
            obj(vec![
                ("sources", counts_json(&source_counts)),
                ("verifications", counts_json(&verification_counts)),
            ]),
        ),
        (
            "length_chars",
            obj(vec![
                ("min", jnum_u(min_chars)),
                ("mean", jnum_f(mean_chars)),
                ("max", jnum_u(max_chars)),
            ]),
        ),
        (
            "distribution",
            obj(vec![
                ("domains", counts_json(&domain_counts)),
                ("task_types", counts_json(&task_counts)),
                ("difficulties", counts_json(&difficulty_counts)),
                ("by_split", by_split),
            ]),
        ),
        ("issue_count", jnum_u(issues.len())),
        (
            "issues",
            JsonValue::Array(issues.iter().map(|s| jstr(s.clone())).collect()),
        ),
    ]);

    Ok(ValidationSummary {
        valid,
        total,
        train: *split_records.get("train").unwrap_or(&0),
        val: *split_records.get("val").unwrap_or(&0),
        test: *split_records.get("test").unwrap_or(&0),
        empty,
        malformed,
        duplicates,
        leakage,
        checksum_ok,
        tokenizer_checked,
        tokenizer_compatible,
        sequence_fit_checked,
        sequence_fit_ok,
        over_context,
        report,
    })
}

fn cmd_validate(args: &[String]) -> Result<(), (i32, String)> {
    let mut dir: Option<String> = None;
    let mut vocab: Option<String> = None;
    let mut config: Option<String> = None;
    let mut report_path: Option<String> = None;
    let mut no_write = false;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--dir" => dir = Some(value(args, &mut i, "--dir").map_err(|e| (2, e))?.clone()),
            "--vocab" => vocab = Some(value(args, &mut i, "--vocab").map_err(|e| (2, e))?.clone()),
            "--config" => {
                config = Some(value(args, &mut i, "--config").map_err(|e| (2, e))?.clone())
            }
            "--report" => {
                report_path = Some(value(args, &mut i, "--report").map_err(|e| (2, e))?.clone())
            }
            "--no-write-report" => {
                no_write = true;
                i += 1;
            }
            other => return Err((2, format!("unknown argument: {other}"))),
        }
    }
    let dir = dir.ok_or((2, "--dir DIR is required".to_string()))?;
    let path = PathBuf::from(&dir);
    let summary =
        validate_dataset(&path, vocab.as_deref(), config.as_deref()).map_err(|e| (1, e))?;
    println!(
        "valid={} total={} train={} val={} test={} empty={} malformed={} duplicates={} leakage={} checksum_ok={} tokenizer_checked={} tokenizer_compatible={} sequence_fit_checked={} sequence_fit_ok={} over_context={}",
        summary.valid,
        summary.total,
        summary.train,
        summary.val,
        summary.test,
        summary.empty,
        summary.malformed,
        summary.duplicates,
        summary.leakage,
        summary.checksum_ok,
        summary.tokenizer_checked,
        summary.tokenizer_compatible,
        summary.sequence_fit_checked,
        summary.sequence_fit_ok,
        summary.over_context
    );
    if !no_write {
        let target = report_path.unwrap_or_else(|| {
            path.join("quality_report.json")
                .to_string_lossy()
                .to_string()
        });
        let text = format!("{}\n", summary.report.to_json_string());
        atomic_write(&target, text.as_bytes()).map_err(|e| (1, e))?;
        println!("quality report: {target}");
    }
    if !summary.valid {
        return Err((
            1,
            "dataset validation failed (see quality report issues)".into(),
        ));
    }
    Ok(())
}

fn truncate_chars(s: &str, max: usize) -> String {
    if s.chars().count() <= max {
        s.to_string()
    } else {
        let mut out: String = s.chars().take(max).collect();
        out.push_str("...");
        out
    }
}

fn cmd_inspect(args: &[String]) -> Result<(), (i32, String)> {
    let mut dir: Option<String> = None;
    let mut vocab: Option<String> = None;
    let mut config: Option<String> = None;
    let mut samples: usize = 2;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--dir" => dir = Some(value(args, &mut i, "--dir").map_err(|e| (2, e))?.clone()),
            "--vocab" => vocab = Some(value(args, &mut i, "--vocab").map_err(|e| (2, e))?.clone()),
            "--config" => {
                config = Some(value(args, &mut i, "--config").map_err(|e| (2, e))?.clone())
            }
            "--samples" => samples = parse_num(args, &mut i, "--samples").map_err(|e| (2, e))?,
            other => return Err((2, format!("unknown argument: {other}"))),
        }
    }
    let dir = dir.ok_or((2, "--dir DIR is required".to_string()))?;
    let path = PathBuf::from(&dir);
    let summary =
        validate_dataset(&path, vocab.as_deref(), config.as_deref()).map_err(|e| (1, e))?;
    println!("dataset: {}", path.display());
    if let Ok(meta_src) = std::fs::read_to_string(path.join("metadata.json")) {
        if let Ok(meta) = parse_json(&meta_src) {
            if let Some(gen) = meta.get("generation") {
                println!(
                    "generation: seed={} size={} domains={}",
                    gen.get("seed").and_then(JsonValue::as_f64).unwrap_or(0.0) as u64,
                    gen.get("actual_records")
                        .and_then(JsonValue::as_f64)
                        .unwrap_or(0.0) as usize,
                    gen.get("domains")
                        .and_then(JsonValue::as_array)
                        .map(|a| a
                            .iter()
                            .filter_map(JsonValue::as_str)
                            .collect::<Vec<_>>()
                            .join(","))
                        .unwrap_or_default()
                );
            }
            if let Some(prov) = meta.get("provenance") {
                println!(
                    "provenance: source={} generator={} license={}",
                    get_str(prov, "source").unwrap_or("?"),
                    get_str(prov, "generator").unwrap_or("?"),
                    get_str(prov, "license").unwrap_or("?")
                );
            }
        }
    }
    println!(
        "records: total={} train={} val={} test={}",
        summary.total, summary.train, summary.val, summary.test
    );
    println!(
        "quality: valid={} duplicates={} empty={} malformed={} leakage={} checksum_ok={} tokenizer_checked={} tokenizer_compatible={} sequence_fit_checked={} sequence_fit_ok={} over_context={}",
        summary.valid,
        summary.duplicates,
        summary.empty,
        summary.malformed,
        summary.leakage,
        summary.checksum_ok,
        summary.tokenizer_checked,
        summary.tokenizer_compatible,
        summary.sequence_fit_checked,
        summary.sequence_fit_ok,
        summary.over_context
    );
    if let Some(dist) = summary.report.get("distribution") {
        if let Some(domains) = dist.get("domains") {
            println!("domains: {}", domains.to_json_compact());
        }
        if let Some(diffs) = dist.get("difficulties") {
            println!("difficulties: {}", diffs.to_json_compact());
        }
    }
    if let Some(tok) = summary.report.get("tokenizer") {
        if tok.get("checked").and_then(JsonValue::as_bool) == Some(true) {
            println!(
                "tokenizer: vocab_size={} total_tokens={} supervised_tokens={} min_tokens={} mean_tokens={:.2} max_tokens={} context_len={} sequence_fit_ok={} over_context={}",
                tok.get("vocab_size")
                    .and_then(JsonValue::as_f64)
                    .unwrap_or(0.0) as usize,
                tok.get("total_tokens")
                    .and_then(JsonValue::as_f64)
                    .unwrap_or(0.0) as usize,
                tok.get("supervised_tokens")
                    .and_then(JsonValue::as_f64)
                    .unwrap_or(0.0) as usize,
                tok.get("min_tokens")
                    .and_then(JsonValue::as_f64)
                    .unwrap_or(0.0) as usize,
                tok.get("mean_tokens")
                    .and_then(JsonValue::as_f64)
                    .unwrap_or(0.0),
                tok.get("max_tokens")
                    .and_then(JsonValue::as_f64)
                    .unwrap_or(0.0) as usize,
                tok.get("context_len")
                    .and_then(JsonValue::as_f64)
                    .map(|v| v as usize)
                    .map(|v| v.to_string())
                    .unwrap_or_else(|| "n/a".into()),
                tok.get("sequence_fit_ok").and_then(JsonValue::as_bool).unwrap_or(false),
                tok.get("over_context_records")
                    .and_then(JsonValue::as_f64)
                    .unwrap_or(0.0) as usize
            );
        }
    }
    if let Some(structure) = summary.report.get("structure") {
        println!("structure: {}", structure.to_json_compact());
    }
    if let Some(prov) = summary.report.get("record_provenance") {
        println!("record_provenance: {}", prov.to_json_compact());
    }

    if samples > 0 {
        println!("sample records:");
        let mut shown = 0usize;
        for split in ["train", "val", "test"] {
            let file = path.join(format!("{split}.jsonl"));
            let Ok(src) = std::fs::read_to_string(&file) else {
                continue;
            };
            for line in src.lines() {
                if shown >= samples {
                    break;
                }
                let Ok(v) = parse_json(line.trim()) else {
                    continue;
                };
                let Some(msgs) = v.get("messages").and_then(JsonValue::as_array) else {
                    continue;
                };
                if msgs.len() < 2 {
                    continue;
                }
                let prompt = get_str(&msgs[0], "content").unwrap_or("");
                let answer = get_str(&msgs[msgs.len() - 1], "content").unwrap_or("");
                println!(
                    "  [{split}] {} domain={} task={} difficulty={}",
                    get_str(&v, "id").unwrap_or("?"),
                    get_str(&v, "domain").unwrap_or("?"),
                    get_str(&v, "task_type").unwrap_or("?"),
                    get_str(&v, "difficulty").unwrap_or("?")
                );
                println!(
                    "    prompt: {}",
                    truncate_chars(prompt, 180).replace('\n', "\\n")
                );
                println!(
                    "    response: {}",
                    truncate_chars(answer, 180).replace('\n', "\\n")
                );
                shown += 1;
            }
            if shown >= samples {
                break;
            }
        }
    }
    if !summary.valid {
        return Err((
            1,
            "dataset validation failed (run `0z dataset validate` for details)".into(),
        ));
    }
    Ok(())
}

fn cmd_train_tokenizer(args: &[String]) -> Result<(), (i32, String)> {
    let mut data_paths: Vec<String> = Vec::new();
    let mut vocab_size: Option<u32> = None;
    let mut out: Option<String> = None;
    let mut max_records: usize = usize::MAX;
    let mut overwrite = false;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--data" => data_paths.push(value(args, &mut i, "--data").map_err(|e| (2, e))?.clone()),
            "--vocab-size" => {
                vocab_size = Some(parse_num(args, &mut i, "--vocab-size").map_err(|e| (2, e))?)
            }
            "--out" => out = Some(value(args, &mut i, "--out").map_err(|e| (2, e))?.clone()),
            "--max-records" => {
                max_records = parse_num(args, &mut i, "--max-records").map_err(|e| (2, e))?
            }
            "--overwrite" => {
                overwrite = true;
                i += 1;
            }
            other => return Err((2, format!("unknown argument: {other}"))),
        }
    }
    let vocab_size = vocab_size.ok_or((2, "--vocab-size N is required".to_string()))?;
    if vocab_size < 259 {
        return Err((
            2,
            "--vocab-size must be >= 259 (256 byte tokens + 3 special tokens)".into(),
        ));
    }
    if vocab_size > 65_536 {
        return Err((2, "--vocab-size is capped at 65536".into()));
    }
    let out = out.ok_or((2, "--out FILE is required".to_string()))?;
    if data_paths.is_empty() {
        return Err((2, "--data FILE|DIR is required".into()));
    }
    if Path::new(&out).exists() && !overwrite {
        return Err((
            1,
            format!("refusing to overwrite existing tokenizer {out} (pass --overwrite)"),
        ));
    }

    let mut files: Vec<PathBuf> = Vec::new();
    for raw in &data_paths {
        let p = PathBuf::from(raw);
        let meta = std::fs::metadata(&p).map_err(|e| (1, format!("cannot stat {raw}: {e}")))?;
        if meta.is_dir() {
            let train = p.join("train.jsonl");
            if train.is_file() {
                files.push(train);
            } else {
                let mut entries: Vec<PathBuf> = std::fs::read_dir(&p)
                    .map_err(|e| (1, format!("cannot read dir {raw}: {e}")))?
                    .filter_map(|e| e.ok().map(|e| e.path()))
                    .filter(|p| p.extension().and_then(|x| x.to_str()) == Some("jsonl"))
                    .collect();
                entries.sort();
                if entries.is_empty() {
                    return Err((1, format!("directory {raw} has no .jsonl files")));
                }
                files.extend(entries);
            }
        } else {
            files.push(p);
        }
    }

    let mut trainer = BpeTrainer::new(vocab_size);
    let mut records = 0usize;
    let mut chars = 0usize;
    'files: for file in &files {
        let src = std::fs::read_to_string(file)
            .map_err(|e| (1, format!("cannot read {}: {e}", file.display())))?;
        for (idx, line) in src.lines().enumerate() {
            if records >= max_records {
                break 'files;
            }
            let line = line.trim();
            if line.is_empty() {
                continue;
            }
            let v = parse_json(line).map_err(|e| {
                (
                    1,
                    format!("{}:{}: invalid JSON: {e}", file.display(), idx + 1),
                )
            })?;
            let msgs = v
                .get("messages")
                .and_then(JsonValue::as_array)
                .ok_or_else(|| {
                    (
                        1,
                        format!("{}:{}: expected `messages` array", file.display(), idx + 1),
                    )
                })?;
            let mut text = String::new();
            for m in msgs {
                let role = get_str(m, "role").unwrap_or("");
                let content = get_str(m, "content").unwrap_or("");
                if content.is_empty() {
                    continue;
                }
                if !text.is_empty() {
                    text.push('\n');
                }
                text.push_str(role);
                text.push_str(": ");
                text.push_str(content);
                if let Some(r) = get_str(m, "reasoning") {
                    text.push('\n');
                    text.push_str(r);
                }
            }
            if text.trim().is_empty() {
                continue;
            }
            chars += text.chars().count();
            trainer.feed(&text);
            records += 1;
        }
    }
    if records == 0 {
        return Err((1, "no usable records found for tokenizer training".into()));
    }
    let vocab = trainer.train();
    if let Some(parent) = Path::new(&out).parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .map_err(|e| (1, format!("cannot create tokenizer output dir: {e}")))?;
        }
    }
    vocab
        .save(&out)
        .map_err(|e| (1, format!("cannot save tokenizer {out}: {e}")))?;
    println!(
        "trained tokenizer: records={} chars={} requested_vocab_size={} actual_vocab_size={} merges={} out={out}",
        records,
        chars,
        vocab_size,
        vocab.len(),
        vocab.len().saturating_sub(259)
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn generator_is_deterministic_unique_and_nonempty() {
        let a = generator::generate_records(180, 7);
        let b = generator::generate_records(180, 7);
        assert_eq!(a.len(), 180);
        assert_eq!(a, b);
        let mut ids = HashSet::new();
        let mut conversations = HashSet::new();
        let mut domains = HashSet::new();
        let mut multi_turn = 0usize;
        let mut with_reasoning = 0usize;
        let mut curated = 0usize;
        for x in &a {
            assert!(ids.insert(x.id.clone()));
            assert!(!x.source.trim().is_empty());
            assert!(!x.verification.trim().is_empty());
            assert!(matches!(x.difficulty, "easy" | "medium" | "hard"));
            domains.insert(x.domain);
            assert!(x.messages.len() >= 2);
            assert_eq!(x.messages[0].role, "user");
            assert_eq!(x.messages.last().unwrap().role, "assistant");
            let mut key = String::new();
            for m in &x.messages {
                assert!(!m.content.trim().is_empty());
                assert!(matches!(m.role.as_str(), "user" | "assistant"));
                key.push_str(&m.role);
                key.push(':');
                key.push_str(&m.content);
                key.push('\n');
                if let Some(r) = &m.reasoning {
                    assert_eq!(m.role, "assistant");
                    assert!(!r.trim().is_empty());
                }
            }
            assert!(conversations.insert(key));
            if x.messages.iter().filter(|m| m.role == "user").count() >= 2 {
                multi_turn += 1;
            }
            if x.messages.iter().any(|m| m.reasoning.is_some()) {
                with_reasoning += 1;
            }
            if x.source == generator::CURATED_SOURCE {
                curated += 1;
            }
        }
        assert_eq!(domains.len(), 7);
        assert!(multi_turn > 0);
        assert!(with_reasoning > 0);
        assert!(curated > 0);
        let c = generator::generate_records(180, 8);
        assert_ne!(a, c, "different seeds should change generated parameters");
    }

    #[test]
    fn generated_dataset_validates_and_detects_tampering() {
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir =
            std::env::temp_dir().join(format!("0z-dataset-gen-{}-{stamp}", std::process::id()));
        let dir_s = dir.to_string_lossy().to_string();
        cmd_generate(&[
            "--out".into(),
            dir_s.clone(),
            "--size".into(),
            "30".into(),
            "--seed".into(),
            "11".into(),
        ])
        .unwrap();
        let summary = validate_dataset(&dir, None, None).unwrap();
        assert!(summary.valid);
        assert_eq!(summary.total, 30);
        assert_eq!(summary.empty, 0);
        assert_eq!(summary.malformed, 0);
        assert_eq!(summary.duplicates, 0);
        assert_eq!(summary.leakage, 0);
        assert!(summary.checksum_ok);

        // Copying a train record into val must be caught as leakage even though
        // the val checksum then also mismatches metadata.
        let train = std::fs::read_to_string(dir.join("train.jsonl")).unwrap();
        let val_path = dir.join("val.jsonl");
        let mut val = std::fs::read_to_string(&val_path).unwrap();
        val.push_str(train.lines().next().unwrap());
        val.push('\n');
        std::fs::write(&val_path, val).unwrap();
        let tampered = validate_dataset(&dir, None, None).unwrap();
        assert!(!tampered.valid);
        assert!(tampered.leakage >= 1);
        assert!(!tampered.checksum_ok);

        // Empty and malformed lines are reported separately.
        let test_path = dir.join("test.jsonl");
        let test_src = std::fs::read_to_string(&test_path).unwrap();
        std::fs::write(&test_path, format!("\nnot-json\n{test_src}")).unwrap();
        let broken = validate_dataset(&dir, None, None).unwrap();
        assert!(!broken.valid);
        assert!(broken.empty >= 1);
        assert!(broken.malformed >= 1);

        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn tokenizer_training_and_compatibility_check() {
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir =
            std::env::temp_dir().join(format!("0z-dataset-tok-{}-{stamp}", std::process::id()));
        let data = dir.join("data");
        cmd_generate(&[
            "--out".into(),
            data.to_string_lossy().to_string(),
            "--size".into(),
            "18".into(),
            "--seed".into(),
            "3".into(),
        ])
        .unwrap();
        let tok = dir.join("tok.0ztok");
        cmd_train_tokenizer(&[
            "--data".into(),
            data.to_string_lossy().to_string(),
            "--vocab-size".into(),
            "300".into(),
            "--out".into(),
            tok.to_string_lossy().to_string(),
        ])
        .unwrap();
        let ok_cfg = dir.join("ok.toml");
        let tiny_src = include_str!("../../../../configs/model/0z-tiny.toml")
            .replace("context_len = 128", "context_len = 2048");
        std::fs::write(&ok_cfg, &tiny_src).unwrap();
        let summary = validate_dataset(
            &data,
            Some(&tok.to_string_lossy()),
            Some(&ok_cfg.to_string_lossy()),
        )
        .unwrap();
        assert!(summary.valid);
        assert!(summary.tokenizer_checked);
        assert!(summary.tokenizer_compatible);

        let tiny_cfg = dir.join("tiny.toml");
        let tiny = std::fs::read_to_string(&ok_cfg)
            .unwrap()
            .replace("vocab_size = 512", "vocab_size = 259");
        std::fs::write(&tiny_cfg, tiny).unwrap();
        let bad = validate_dataset(
            &data,
            Some(&tok.to_string_lossy()),
            Some(&tiny_cfg.to_string_lossy()),
        )
        .unwrap();
        assert!(!bad.valid);
        assert!(!bad.tokenizer_compatible);

        let short_ctx = dir.join("short.toml");
        let tiny_ctx = tiny_src.replace("context_len = 2048", "context_len = 8");
        std::fs::write(&short_ctx, tiny_ctx).unwrap();
        let overflow = validate_dataset(
            &data,
            Some(&tok.to_string_lossy()),
            Some(&short_ctx.to_string_lossy()),
        )
        .unwrap();
        assert!(!overflow.valid);
        assert!(overflow.sequence_fit_checked);
        assert!(!overflow.sequence_fit_ok);
        assert!(overflow.over_context >= 1);

        std::fs::remove_dir_all(&dir).unwrap();
    }
}
