//! `0z evaluate` — held-out loss/perplexity and generation quality report.
//!
//! Loss uses the same real masked SFT objective as `0z train` (through
//! `Trainer::eval_loss_masked`), token-weighted across supervised tokens.
//! Generation uses the real inference engine with deterministic greedy
//! decoding by default and reports repetition/malformed/match heuristics
//! honestly (these are diagnostics, not a claim of general capability).

use std::collections::{BTreeMap, HashSet};
use std::path::{Path, PathBuf};

use zero_core::ModelConfig;
use zero_econ::json::{parse_json, JsonValue};
use zero_format::ModelFile;
use zero_infer::{Engine, SamplerConfig};
use zero_model::{Model, Weights};
use zero_tokenizer::{
    chat_prompt_text_with_thinking, decode, encode_prompt, split_reasoning, ChatMessage, EOS_ID,
};
use zero_train::{AdamWConfig, Trainer};

use super::train::{atomic_write, load_jsonl_samples, parse_chat_example};

const USAGE: &str = "\
usage: 0z evaluate --model FILE.0z --vocab FILE.0ztok
                   [--data DIR|FILE.jsonl] [--split train|val|test|all]
                   [--seq-len N] [--max-samples N] [--report FILE.json]
                   [--gen-split none|train|val|test] [--gen-samples N]
                   [--max-new N] [--temperature F] [--top-k N] [--top-p F]
                   [--repetition-penalty F] [--seed N]";

struct Args {
    model: String,
    vocab: String,
    data: Option<String>,
    split: String,
    seq_len: Option<usize>,
    max_samples: Option<usize>,
    report: Option<String>,
    gen_split: String,
    gen_samples: usize,
    max_new: usize,
    temperature: f32,
    top_k: usize,
    top_p: f32,
    repetition_penalty: f32,
    seed: u64,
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
    if n.is_finite() {
        JsonValue::Number(n)
    } else {
        JsonValue::Null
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

fn parse_args(args: &[String]) -> Result<Args, String> {
    let mut model: Option<String> = None;
    let mut vocab: Option<String> = None;
    let mut data: Option<String> = None;
    let mut split = "all".to_string();
    let mut seq_len = None;
    let mut max_samples = None;
    let mut report = None;
    let mut gen_split = "test".to_string();
    let mut gen_samples = 12usize;
    let mut max_new = 64usize;
    let mut temperature = 0.0f32;
    let mut top_k = 0usize;
    let mut top_p = 1.0f32;
    let mut repetition_penalty = 1.0f32;
    let mut seed = 42u64;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--model" => model = Some(value(args, &mut i, "--model")?.clone()),
            "--vocab" => vocab = Some(value(args, &mut i, "--vocab")?.clone()),
            "--data" => data = Some(value(args, &mut i, "--data")?.clone()),
            "--split" => split = value(args, &mut i, "--split")?.clone(),
            "--seq-len" => seq_len = Some(parse_num(args, &mut i, "--seq-len")?),
            "--max-samples" => max_samples = Some(parse_num(args, &mut i, "--max-samples")?),
            "--report" => report = Some(value(args, &mut i, "--report")?.clone()),
            "--gen-split" => gen_split = value(args, &mut i, "--gen-split")?.clone(),
            "--gen-samples" => gen_samples = parse_num(args, &mut i, "--gen-samples")?,
            "--max-new" => max_new = parse_num(args, &mut i, "--max-new")?,
            "--temperature" => temperature = parse_num(args, &mut i, "--temperature")?,
            "--top-k" => top_k = parse_num(args, &mut i, "--top-k")?,
            "--top-p" => top_p = parse_num(args, &mut i, "--top-p")?,
            "--repetition-penalty" => {
                repetition_penalty = parse_num(args, &mut i, "--repetition-penalty")?
            }
            "--seed" => seed = parse_num(args, &mut i, "--seed")?,
            other => return Err(format!("unknown argument: {other}")),
        }
    }
    let model = model.ok_or("--model FILE.0z is required")?;
    let vocab = vocab.ok_or("--vocab FILE.0ztok is required")?;
    if seq_len == Some(0) {
        return Err("--seq-len must be > 0".into());
    }
    if max_samples == Some(0) {
        return Err("--max-samples must be > 0".into());
    }
    if !temperature.is_finite() || temperature < 0.0 {
        return Err("--temperature must be finite and >= 0".into());
    }
    if !top_p.is_finite() || top_p <= 0.0 || top_p > 1.0 {
        return Err("--top-p must be finite in (0, 1]".into());
    }
    if !repetition_penalty.is_finite() || repetition_penalty <= 0.0 {
        return Err("--repetition-penalty must be finite and > 0".into());
    }
    if max_new == 0 {
        return Err("--max-new must be > 0".into());
    }
    Ok(Args {
        model,
        vocab,
        data,
        split,
        seq_len,
        max_samples,
        report,
        gen_split,
        gen_samples,
        max_new,
        temperature,
        top_k,
        top_p,
        repetition_penalty,
        seed,
    })
}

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

fn split_paths(data: &str, split: &str) -> Result<Vec<(String, PathBuf)>, String> {
    let p = PathBuf::from(data);
    let meta = std::fs::metadata(&p).map_err(|e| format!("cannot stat {data}: {e}"))?;
    if meta.is_file() {
        let label = if split == "all" { "data" } else { split };
        return Ok(vec![(label.to_string(), p)]);
    }
    if !meta.is_dir() {
        return Err(format!("{data} is neither a file nor a directory"));
    }
    let requested: Vec<&str> = if split == "all" {
        vec!["train", "val", "test"]
    } else {
        split
            .split(',')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .collect()
    };
    if requested.is_empty() {
        return Err("--split must name train/val/test/all".into());
    }
    let mut out = Vec::new();
    for name in requested {
        if !matches!(name, "train" | "val" | "test") {
            return Err(format!(
                "unknown split `{name}` (expected train|val|test|all)"
            ));
        }
        let file = p.join(format!("{name}.jsonl"));
        if !file.is_file() {
            return Err(format!("missing split file {}", file.display()));
        }
        out.push((name.to_string(), file));
    }
    Ok(out)
}

fn resolve_gen_file(data: &str, gen_split: &str) -> Option<PathBuf> {
    if gen_split == "none" {
        return None;
    }
    let p = PathBuf::from(data);
    if p.is_file() {
        return Some(p);
    }
    let file = p.join(format!("{gen_split}.jsonl"));
    file.is_file().then_some(file)
}

fn eval_split(
    trainer: &Trainer,
    cfg: &ModelConfig,
    vocab: &zero_tokenizer::BpeVocab,
    path: &Path,
    seq_len: usize,
    max_samples: Option<usize>,
) -> Result<JsonValue, String> {
    let samples = load_jsonl_samples(&[path.to_path_buf()], vocab, cfg, seq_len)
        .map_err(|e| format!("cannot load {}: {e}", path.display()))?;
    let available = samples.len();
    let limit = max_samples.unwrap_or(usize::MAX);
    let mut loss_sum = 0.0f64;
    let mut supervised = 0f64;
    let mut evaluated = 0usize;
    let mut nonfinite = 0usize;
    for s in samples.iter().take(limit) {
        let active = match &s.mask {
            Some(m) => m.iter().filter(|&&w| w > 0.0).count(),
            None => s.targets.len(),
        };
        if active == 0 {
            continue;
        }
        let loss = trainer.eval_loss_masked(&s.input, &s.targets, s.mask.as_deref()) as f64;
        if !loss.is_finite() {
            nonfinite += 1;
            continue;
        }
        loss_sum += loss * active as f64;
        supervised += active as f64;
        evaluated += 1;
    }
    let mean = if supervised > 0.0 {
        Some(loss_sum / supervised)
    } else {
        None
    };
    let ppl = mean.filter(|l| *l < 709.0).map(|l| l.exp());
    Ok(obj(vec![
        ("samples_available", jnum_u(available)),
        ("samples_evaluated", jnum_u(evaluated)),
        ("supervised_tokens", jnum_u(supervised as usize)),
        ("loss", mean.map(jnum_f).unwrap_or(JsonValue::Null)),
        ("perplexity", ppl.map(jnum_f).unwrap_or(JsonValue::Null)),
        ("nonfinite_samples", jnum_u(nonfinite)),
    ]))
}

fn normalized(s: &str) -> String {
    s.split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_lowercase()
}

fn has_unbalanced_delimiters(s: &str) -> bool {
    let mut paren = 0i64;
    let mut bracket = 0i64;
    let mut brace = 0i64;
    for c in s.chars() {
        match c {
            '(' => paren += 1,
            ')' => paren -= 1,
            '[' => bracket += 1,
            ']' => bracket -= 1,
            '{' => brace += 1,
            '}' => brace -= 1,
            _ => {}
        }
        if paren < 0 || bracket < 0 || brace < 0 {
            return true;
        }
    }
    paren != 0 || bracket != 0 || brace != 0
}

struct GenMetrics {
    empty: bool,
    repetition: bool,
    malformed: bool,
    truncated: bool,
    exact: bool,
    substring: bool,
    distinct_1: f64,
    distinct_2: f64,
    n_tokens: usize,
}

fn measure_generation(
    ids: &[u32],
    text: &str,
    expected: &str,
    hit_limit: bool,
    thinking_truncated: bool,
) -> GenMetrics {
    let n = ids.len();
    let distinct_1 = if n == 0 {
        0.0
    } else {
        ids.iter().collect::<HashSet<_>>().len() as f64 / n as f64
    };
    let distinct_2 = if n < 2 {
        0.0
    } else {
        let mut bigrams: HashSet<(u32, u32)> = HashSet::new();
        for w in ids.windows(2) {
            bigrams.insert((w[0], w[1]));
        }
        bigrams.len() as f64 / (n - 1) as f64
    };
    let mut max_run = 0usize;
    let mut run = 0usize;
    let mut prev = None;
    for &t in ids {
        if Some(t) == prev {
            run += 1;
        } else {
            run = 1;
            prev = Some(t);
        }
        max_run = max_run.max(run);
    }
    let mut repeated_4gram = false;
    if n >= 4 {
        let mut seen: HashSet<(u32, u32, u32, u32)> = HashSet::new();
        for w in ids.windows(4) {
            if !seen.insert((w[0], w[1], w[2], w[3])) {
                repeated_4gram = true;
                break;
            }
        }
    }
    let empty = text.trim().is_empty();
    let repetition = n >= 8 && (distinct_1 < 0.45 || max_run >= 4 || repeated_4gram);
    let control = text
        .chars()
        .any(|c| c != '\n' && c != '\r' && c != '\t' && (c as u32) < 0x20);
    let malformed = empty
        || thinking_truncated
        || text.contains('\u{FFFD}')
        || control
        || has_unbalanced_delimiters(text);
    let truncated = thinking_truncated || (hit_limit && ids.last().copied() != Some(EOS_ID));
    let norm_out = normalized(text);
    let norm_exp = normalized(expected);
    let exact = !norm_exp.is_empty() && norm_out == norm_exp;
    let substring = !norm_exp.is_empty() && norm_out.contains(&norm_exp);
    GenMetrics {
        empty,
        repetition,
        malformed,
        truncated,
        exact,
        substring,
        distinct_1,
        distinct_2,
        n_tokens: n,
    }
}

fn run_generation(
    cfg: &ModelConfig,
    weights: &Weights,
    vocab: &zero_tokenizer::BpeVocab,
    file: &Path,
    args: &Args,
) -> Result<JsonValue, String> {
    let src = std::fs::read_to_string(file)
        .map_err(|e| format!("cannot read generation file {}: {e}", file.display()))?;
    let mut records: Vec<(String, String, Vec<ChatMessage>, String, bool)> = Vec::new();
    for (idx, line) in src.lines().enumerate() {
        if records.len() >= args.gen_samples {
            break;
        }
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let v = parse_json(line).map_err(|e| format!("{}:{}: {e}", file.display(), idx + 1))?;
        let msgs =
            parse_chat_example(&v).map_err(|e| format!("{}:{}: {e}", file.display(), idx + 1))?;
        if msgs.last().map(|m| m.role.as_str()) != Some("assistant") {
            return Err(format!(
                "{}:{}: final message is not assistant",
                file.display(),
                idx + 1
            ));
        }
        let expected = msgs.last().unwrap().content.clone();
        let thinking = msgs.last().unwrap().has_reasoning();
        let context = msgs[..msgs.len() - 1].to_vec();
        let domain = v
            .get("domain")
            .and_then(JsonValue::as_str)
            .unwrap_or("unknown")
            .to_string();
        let id = v
            .get("id")
            .and_then(JsonValue::as_str)
            .unwrap_or("")
            .to_string();
        records.push((id, domain, context, expected, thinking));
    }
    if records.is_empty() {
        return Ok(obj(vec![
            ("enabled", JsonValue::Bool(false)),
            ("samples", jnum_u(0)),
            (
                "note",
                jstr("no records available for generation evaluation"),
            ),
        ]));
    }

    let sampler = SamplerConfig {
        temperature: args.temperature,
        top_k: args.top_k,
        top_p: args.top_p,
        repetition_penalty: args.repetition_penalty,
        seed: args.seed,
    };
    let model = Model::new(cfg.clone(), weights.clone());
    let mut engine = Engine::new(model, sampler);
    let eos = (vocab.len() > EOS_ID).then_some(EOS_ID);
    let mut counts = [0usize; 6]; // empty, repetition, malformed, truncated, exact, substring
    let mut distinct1_sum = 0.0f64;
    let mut distinct2_sum = 0.0f64;
    let mut tokens_sum = 0usize;
    let mut prompt_truncated = 0usize;
    let mut by_domain: BTreeMap<String, (usize, usize, usize)> = BTreeMap::new();
    let mut examples = Vec::new();

    for (idx, (id, domain, context, expected, thinking)) in records.iter().enumerate() {
        let mut prompt_ids =
            encode_prompt(&chat_prompt_text_with_thinking(context, *thinking), vocab);
        let keep = cfg
            .context_len
            .saturating_sub(args.max_new.min(cfg.context_len / 2).max(1));
        if prompt_ids.len() > keep && keep > 0 {
            prompt_ids = prompt_ids[prompt_ids.len() - keep..].to_vec();
            prompt_truncated += 1;
        }
        let max_new_eff = args
            .max_new
            .min(cfg.context_len.saturating_sub(prompt_ids.len()));
        let generated_ids = engine
            .generate(&prompt_ids, max_new_eff, eos, |_| {})
            .map_err(|e| format!("generation failed on {id}: {e}"))?;
        let hit_limit = generated_ids.len() >= max_new_eff && max_new_eff > 0;
        let text = decode(&generated_ids, vocab);
        let parsed = split_reasoning(&text, *thinking);
        let final_text = parsed.content;
        let m = measure_generation(
            &generated_ids,
            final_text,
            expected,
            hit_limit,
            parsed.truncated,
        );
        counts[0] += usize::from(m.empty);
        counts[1] += usize::from(m.repetition);
        counts[2] += usize::from(m.malformed);
        counts[3] += usize::from(m.truncated);
        counts[4] += usize::from(m.exact);
        counts[5] += usize::from(m.substring);
        distinct1_sum += m.distinct_1;
        distinct2_sum += m.distinct_2;
        tokens_sum += m.n_tokens;
        let entry = by_domain.entry(domain.clone()).or_insert((0, 0, 0));
        entry.0 += 1;
        entry.1 += usize::from(m.exact);
        entry.2 += usize::from(m.substring);
        if idx < 5 {
            let prompt_preview: String = context
                .iter()
                .map(|m| format!("{}: {}", m.role, m.content))
                .collect::<Vec<_>>()
                .join(" | ")
                .chars()
                .take(160)
                .collect();
            let expected_preview: String = expected.chars().take(160).collect();
            let generated_preview: String = final_text.chars().take(240).collect();
            let raw_preview: String = text.chars().take(240).collect();
            examples.push(obj(vec![
                ("id", jstr(id.clone())),
                ("domain", jstr(domain.clone())),
                ("prompt_preview", jstr(prompt_preview)),
                ("expected_preview", jstr(expected_preview)),
                ("generated_preview", jstr(generated_preview)),
                ("raw_generated_preview", jstr(raw_preview)),
                ("generated_tokens", jnum_u(m.n_tokens)),
                ("exact_match", JsonValue::Bool(m.exact)),
                ("answer_substring_match", JsonValue::Bool(m.substring)),
                ("repetition", JsonValue::Bool(m.repetition)),
                ("malformed", JsonValue::Bool(m.malformed)),
                ("truncated", JsonValue::Bool(m.truncated)),
            ]));
        }
    }

    let n = records.len() as f64;
    let rate = |c: usize| c as f64 / n;
    let domain_obj = JsonValue::Object(
        by_domain
            .into_iter()
            .map(|(d, (count, exact, sub))| {
                (
                    d,
                    obj(vec![
                        ("samples", jnum_u(count)),
                        ("exact_match_rate", jnum_f(exact as f64 / count as f64)),
                        (
                            "answer_substring_match_rate",
                            jnum_f(sub as f64 / count as f64),
                        ),
                    ]),
                )
            })
            .collect(),
    );

    Ok(obj(vec![
        ("enabled", JsonValue::Bool(true)),
        ("split_file", jstr(file.display().to_string())),
        ("samples", jnum_u(records.len())),
        ("greedy", JsonValue::Bool(args.temperature <= 0.0)),
        (
            "sampling",
            obj(vec![
                ("temperature", jnum_f(args.temperature as f64)),
                ("top_k", jnum_u(args.top_k)),
                ("top_p", jnum_f(args.top_p as f64)),
                (
                    "repetition_penalty",
                    jnum_f(args.repetition_penalty as f64),
                ),
                ("seed", jnum_u(args.seed as usize)),
            ]),
        ),
        ("max_new", jnum_u(args.max_new)),
        ("prompt_truncated", jnum_u(prompt_truncated)),
        ("empty_rate", jnum_f(rate(counts[0]))),
        ("repetition_rate", jnum_f(rate(counts[1]))),
        ("malformed_rate", jnum_f(rate(counts[2]))),
        ("truncation_rate", jnum_f(rate(counts[3]))),
        ("exact_match_rate", jnum_f(rate(counts[4]))),
        (
            "answer_substring_match_rate",
            jnum_f(rate(counts[5])),
        ),
        ("mean_generated_tokens", jnum_f(tokens_sum as f64 / n)),
        ("mean_distinct_1", jnum_f(distinct1_sum / n)),
        ("mean_distinct_2", jnum_f(distinct2_sum / n)),
        ("by_domain", domain_obj),
        (
            "heuristic_note",
            jstr(
                "exact/substring match compares the normalized final answer (after separating any reasoning block) against the reference answer; the match is a diagnostic, not a claim of general reasoning ability",
            ),
        ),
        ("examples", JsonValue::Array(examples)),
    ]))
}

fn run_inner(args: &[String]) -> Result<(), (i32, String)> {
    let a = parse_args(args).map_err(|e| (2, e))?;
    let file = ModelFile::open(&a.model)
        .map_err(|e| (1, format!("cannot load model {}: {e}", a.model)))?;
    let cfg = ModelConfig::from_toml_str(&file.config)
        .map_err(|e| (1, format!("model config error: {e}")))?;
    let weights = Weights::from_model_file_with_config(&file, &cfg)
        .map_err(|e| (1, format!("weight load failed: {e}")))?;
    let vocab = zero_tokenizer::BpeVocab::load(&a.vocab)
        .map_err(|e| (1, format!("cannot load vocab {}: {e}", a.vocab)))?;
    if vocab.len() > cfg.vocab_size {
        return Err((
            1,
            format!(
                "tokenizer vocab ({}) is larger than model vocab_size ({})",
                vocab.len(),
                cfg.vocab_size
            ),
        ));
    }
    let seq_len = a.seq_len.unwrap_or(cfg.context_len);
    if seq_len == 0 || seq_len > cfg.context_len {
        return Err((
            2,
            format!(
                "--seq-len must be in 1..={} (model context_len)",
                cfg.context_len
            ),
        ));
    }
    let pc = cfg.param_count();
    let model_json = obj(vec![
        ("path", jstr(a.model.clone())),
        ("vocab_size", jnum_u(cfg.vocab_size as usize)),
        ("context_len", jnum_u(cfg.context_len)),
        ("d_model", jnum_u(cfg.d_model)),
        ("unique_blocks", jnum_u(cfg.unique_blocks)),
        ("loops", jnum_u(cfg.loops)),
        ("parameters_total", jnum_u(pc.total as usize)),
        (
            "parameters_active_per_pass",
            jnum_u(pc.active_per_pass as usize),
        ),
        ("parameters_embedding", jnum_u(pc.embedding as usize)),
        ("parameters_attention", jnum_u(pc.attention as usize)),
        ("parameters_experts", jnum_u(pc.experts as usize)),
        ("parameters_router", jnum_u(pc.router as usize)),
    ]);

    let trainer = Trainer::new(cfg.clone(), weights.clone(), AdamWConfig::default());
    let eval_json = if let Some(data) = &a.data {
        let paths = split_paths(data, &a.split).map_err(|e| (2, e))?;
        let mut fields: Vec<(String, JsonValue)> = Vec::new();
        for (name, path) in paths {
            let stats = eval_split(&trainer, &cfg, &vocab, &path, seq_len, a.max_samples)
                .map_err(|e| (1, e))?;
            fields.push((name, stats));
        }
        obj(vec![
            ("dataset", jstr(data.clone())),
            ("seq_len", jnum_u(seq_len)),
            ("splits", JsonValue::Object(fields)),
        ])
    } else {
        obj(vec![
            ("dataset", JsonValue::Null),
            ("seq_len", jnum_u(seq_len)),
            ("splits", JsonValue::Object(Vec::new())),
        ])
    };

    let generation_json = if let Some(data) = &a.data {
        if a.gen_samples == 0 {
            obj(vec![
                ("enabled", JsonValue::Bool(false)),
                ("samples", jnum_u(0)),
                (
                    "note",
                    jstr("--gen-samples 0 disabled generation evaluation"),
                ),
            ])
        } else if let Some(path) = resolve_gen_file(data, &a.gen_split) {
            run_generation(&cfg, &weights, &vocab, &path, &a).map_err(|e| (1, e))?
        } else {
            obj(vec![
                ("enabled", JsonValue::Bool(false)),
                ("samples", jnum_u(0)),
                (
                    "note",
                    jstr(format!(
                        "no generation split `{}` found under {}",
                        a.gen_split, data
                    )),
                ),
            ])
        }
    } else {
        obj(vec![
            ("enabled", JsonValue::Bool(false)),
            ("samples", jnum_u(0)),
            ("note", jstr("no --data provided for generation evaluation")),
        ])
    };

    let report = obj(vec![
        ("model", model_json),
        (
            "tokenizer",
            obj(vec![
                ("path", jstr(a.vocab.clone())),
                ("vocab_size", jnum_u(vocab.len() as usize)),
            ]),
        ),
        ("loss_eval", eval_json.clone()),
        ("generation_eval", generation_json.clone()),
    ]);

    println!(
        "model={} params={} vocab={}/{} context_len={}",
        a.model,
        pc.total,
        vocab.len(),
        cfg.vocab_size,
        cfg.context_len
    );
    if let Some(splits) = eval_json.get("splits").and_then(|v| match v {
        JsonValue::Object(fields) => Some(fields),
        _ => None,
    }) {
        for (name, stats) in splits {
            let loss = stats
                .get("loss")
                .and_then(JsonValue::as_f64)
                .map(|v| format!("{v:.4}"))
                .unwrap_or_else(|| "n/a".into());
            let ppl = stats
                .get("perplexity")
                .and_then(JsonValue::as_f64)
                .map(|v| format!("{v:.2}"))
                .unwrap_or_else(|| "n/a".into());
            let toks = stats
                .get("supervised_tokens")
                .and_then(JsonValue::as_f64)
                .unwrap_or(0.0) as usize;
            let n = stats
                .get("samples_evaluated")
                .and_then(JsonValue::as_f64)
                .unwrap_or(0.0) as usize;
            println!(
                "split={name} samples={n} supervised_tokens={toks} loss={loss} perplexity={ppl}"
            );
        }
    }
    if generation_json.get("enabled").and_then(JsonValue::as_bool) == Some(true) {
        let get_num = |key: &str| -> String {
            generation_json
                .get(key)
                .and_then(JsonValue::as_f64)
                .map(|v| format!("{v:.4}"))
                .unwrap_or_else(|| "n/a".into())
        };
        println!(
            "generation split={} samples={} empty_rate={} repetition_rate={} malformed_rate={} truncation_rate={} exact_match_rate={} answer_substring_match_rate={} mean_distinct_1={} mean_distinct_2={}",
            a.gen_split,
            generation_json
                .get("samples")
                .and_then(JsonValue::as_f64)
                .unwrap_or(0.0) as usize,
            get_num("empty_rate"),
            get_num("repetition_rate"),
            get_num("malformed_rate"),
            get_num("truncation_rate"),
            get_num("exact_match_rate"),
            get_num("answer_substring_match_rate"),
            get_num("mean_distinct_1"),
            get_num("mean_distinct_2"),
        );
    }
    if let Some(path) = &a.report {
        let text = format!("{}\n", report.to_json_string());
        atomic_write(path, text.as_bytes()).map_err(|e| (1, e))?;
        println!("report: {path}");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn generation_heuristics_flag_repetition_malformed_and_match() {
        let repeated = vec![5u32; 12];
        let m = measure_generation(
            &repeated,
            "5 5 5 5 5 5 5 5 5 5 5 5",
            "5 5 5 5 5 5 5 5 5 5 5 5",
            true,
            false,
        );
        assert!(m.repetition);
        assert!(!m.malformed);
        assert!(m.truncated);
        assert!(m.exact);
        assert!(m.substring);

        let malformed = vec![1, 2, 3, 4, 5, 6, 7, 8];
        let m = measure_generation(&malformed, "value = (1 + 2", "3", true, false);
        assert!(m.malformed);
        assert!(!m.exact);

        let empty = measure_generation(&[], "", "3", false, false);
        assert!(empty.empty);
        assert!(empty.malformed);
        assert!(!empty.truncated);

        let good_ids: Vec<u32> = (10..20).collect();
        let m = measure_generation(&good_ids, "It prints 42.", "42", false, false);
        assert!(!m.repetition);
        assert!(!m.malformed);
        assert!(!m.truncated);
        assert_eq!(m.distinct_1, 1.0);
        assert!(m.substring);
        assert!(!m.exact);

        let unclosed = measure_generation(&good_ids, "", "42", false, true);
        assert!(unclosed.empty);
        assert!(unclosed.malformed);
        assert!(unclosed.truncated);
        assert!(!unclosed.exact);
    }

    #[test]
    fn evaluator_parses_repetition_penalty_and_rejects_invalid() {
        let base = [
            "--model",
            "m.0z",
            "--vocab",
            "v.0ztok",
            "--repetition-penalty",
            "1.2",
        ];
        let args: Vec<String> = base.iter().map(|s| s.to_string()).collect();
        let parsed = parse_args(&args).unwrap();
        assert!((parsed.repetition_penalty - 1.2).abs() < 1e-6);
        let bad = [
            "--model",
            "m.0z",
            "--vocab",
            "v.0ztok",
            "--repetition-penalty",
            "0",
        ];
        let args: Vec<String> = bad.iter().map(|s| s.to_string()).collect();
        assert!(parse_args(&args).is_err());
    }
}
