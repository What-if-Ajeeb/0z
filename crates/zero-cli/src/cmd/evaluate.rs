//! `0z evaluate` — held-out loss/perplexity and generation quality report.
//!
//! Loss uses the same real masked SFT objective as `0z train` (through
//! `Trainer::eval_loss_masked`), token-weighted across supervised tokens.
//! Generation uses the real inference engine with deterministic greedy
//! decoding by default and reports v2 diagnostics that separate empty
//! generation, reasoning-format failure, repetition, token-limit truncation,
//! EOS termination, normalized exact match, and safe whole-token answer match.
//! Legacy v1 report fields remain with their original documented meanings.
//! These are diagnostics, not a claim of general capability.

use std::collections::{BTreeMap, HashSet};
use std::path::{Path, PathBuf};

use zero_core::ModelConfig;
use zero_econ::json::{parse_json, JsonValue};
use zero_format::ModelFile;
use zero_infer::{Engine, SamplerConfig};
use zero_model::{Model, Weights};
use zero_tokenizer::{
    chat_prompt_text_with_thinking, decode, encode_prompt, split_reasoning, ChatMessage, EOS_ID,
    THINK_CLOSE, THINK_OPEN,
};
use zero_train::{supervised_token_weight, AdamWConfig, LossAccumulator, Trainer};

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
    let mut acc = LossAccumulator::new();
    for s in samples.iter().take(limit) {
        let active = supervised_token_weight(s.mask.as_deref(), s.targets.len());
        if active <= 0.0 {
            continue;
        }
        let loss = trainer.eval_loss_masked(&s.input, &s.targets, s.mask.as_deref());
        acc.add_weighted(loss, active);
    }
    let mean = acc.token_weighted_loss();
    let ppl = mean.filter(|l| *l < 709.0).map(|l| l.exp());
    Ok(obj(vec![
        ("samples_available", jnum_u(available)),
        ("samples_evaluated", jnum_u(acc.samples_evaluated())),
        (
            "supervised_tokens",
            jnum_u(acc.supervised_tokens() as usize),
        ),
        (
            "loss_aggregation",
            jstr("token_weighted: total_supervised_loss / total_supervised_tokens"),
        ),
        ("loss", mean.map(jnum_f).unwrap_or(JsonValue::Null)),
        ("perplexity", ppl.map(jnum_f).unwrap_or(JsonValue::Null)),
        (
            "sample_averaged_loss",
            acc.sample_averaged_loss()
                .map(jnum_f)
                .unwrap_or(JsonValue::Null),
        ),
        (
            "sample_averaged_aggregation",
            jstr("unweighted mean of sample mean losses"),
        ),
        ("nonfinite_samples", jnum_u(acc.nonfinite_samples())),
    ]))
}

fn normalized(s: &str) -> String {
    s.split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_lowercase()
}

fn is_answer_edge_punctuation(c: char) -> bool {
    matches!(
        c,
        '.' | ','
            | ';'
            | ':'
            | '!'
            | '?'
            | '"'
            | '\''
            | '`'
            | '('
            | ')'
            | '['
            | ']'
            | '{'
            | '}'
            | '“'
            | '”'
            | '‘'
            | '’'
    )
}

/// v2 normalization for exact answer matching.
///
/// Lowercases, collapses whitespace, and strips surrounding sentence/closing
/// punctuation from each whitespace token. Internal punctuation that carries
/// meaning (decimal points, signs, percent/currency symbols, hyphens, slashes)
/// is preserved.
fn normalize_answer(s: &str) -> String {
    let mut tokens = Vec::new();
    for raw in s.split_whitespace() {
        let lowered = raw.to_lowercase();
        let trimmed = lowered.trim_matches(is_answer_edge_punctuation);
        if !trimmed.is_empty() {
            tokens.push(trimmed.to_string());
        }
    }
    tokens.join(" ")
}

fn exact_answer_match(final_text: &str, expected: &str) -> bool {
    let norm_expected = normalize_answer(expected);
    !norm_expected.is_empty() && normalize_answer(final_text) == norm_expected
}

/// Split an answer into whole-word/number tokens without matching substrings
/// inside larger numbers. Decimal points, leading signs, currency prefixes,
/// percent suffixes, and numeric slashes stay attached to their number.
fn answer_tokens(text: &str) -> Vec<String> {
    let chars: Vec<char> = text.to_lowercase().chars().collect();
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < chars.len() {
        let c = chars[i];
        let next_is_digit = chars.get(i + 1).is_some_and(|n| n.is_ascii_digit());
        let sign = (c == '-' || c == '+') && next_is_digit;
        let currency = matches!(c, '$' | '€' | '£' | '¥') && next_is_digit;
        if sign || currency || c.is_alphanumeric() {
            let mut tok = String::new();
            if sign || currency {
                tok.push(c);
                i += 1;
            }
            while i < chars.len() {
                let ch = chars[i];
                let prev_is_digit = tok.chars().last().is_some_and(|p| p.is_ascii_digit());
                let keep = ch.is_alphanumeric()
                    || (matches!(ch, '.' | '/' | ',' | '_')
                        && prev_is_digit
                        && chars.get(i + 1).is_some_and(|n| n.is_ascii_digit()));
                if keep {
                    tok.push(ch);
                    i += 1;
                } else {
                    break;
                }
            }
            if chars.get(i) == Some(&'%') {
                tok.push('%');
                i += 1;
            }
            out.push(tok);
        } else {
            i += 1;
        }
    }
    out
}

fn canonical_answer_token(token: &str) -> String {
    let numeric_clean: String = token.chars().filter(|c| !matches!(c, ',' | '_')).collect();
    let numeric_syntax = !numeric_clean.is_empty()
        && numeric_clean
            .chars()
            .all(|c| c.is_ascii_digit() || matches!(c, '.' | '-' | '+'));
    if numeric_syntax {
        if let Ok(value) = numeric_clean.parse::<f64>() {
            if value.is_finite() {
                let value = if value == 0.0 { 0.0 } else { value };
                if value.fract() == 0.0 && value.abs() < 9e15 {
                    return format!("{}", value as i64);
                }
                let mut s = format!("{value}");
                if s.contains('.') {
                    while s.ends_with('0') {
                        s.pop();
                    }
                    if s.ends_with('.') {
                        s.pop();
                    }
                }
                return s;
            }
        }
    }
    token.to_string()
}

/// v2 robust answer-level match: normalized exact equality, or the expected
/// answer's whole-token sequence appears contiguously in the final answer.
/// Whole-token numeric comparison rejects unsafe substring hits such as
/// expected `3` inside `33` or `33.0`.
fn answer_matches(final_text: &str, expected: &str) -> bool {
    let norm_expected = normalize_answer(expected);
    if norm_expected.is_empty() {
        return false;
    }
    let norm_out = normalize_answer(final_text);
    if norm_out == norm_expected {
        return true;
    }
    let expected_tokens: Vec<String> = answer_tokens(&norm_expected)
        .iter()
        .map(|t| canonical_answer_token(t))
        .collect();
    let output_tokens: Vec<String> = answer_tokens(&norm_out)
        .iter()
        .map(|t| canonical_answer_token(t))
        .collect();
    if expected_tokens.is_empty() || expected_tokens.len() > output_tokens.len() {
        return false;
    }
    output_tokens
        .windows(expected_tokens.len())
        .any(|w| w == expected_tokens.as_slice())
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
    // v2 semantics
    generation_empty: bool,
    reasoning_format_failure: bool,
    repetition: bool,
    token_limit_truncated: bool,
    eos_terminated: bool,
    exact: bool,
    answer_match: bool,
    // legacy v1 semantics (preserved for explicit report compatibility)
    legacy_empty: bool,
    legacy_malformed: bool,
    legacy_truncated: bool,
    legacy_exact: bool,
    legacy_substring: bool,
    distinct_1: f64,
    distinct_2: f64,
    n_tokens: usize,
}

#[allow(clippy::too_many_arguments)]
fn measure_generation(
    ids: &[u32],
    raw_text: &str,
    final_text: &str,
    expected: &str,
    expect_reasoning: bool,
    hit_token_limit: bool,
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
    let repetition = n >= 8 && (distinct_1 < 0.45 || max_run >= 4 || repeated_4gram);

    // v2 generation/format/truncation separation.
    let generation_empty = raw_text.trim().is_empty();
    let delimiter_failure = {
        let trimmed = raw_text.trim_start();
        let open_count = raw_text.matches(THINK_OPEN).count();
        let close_count = raw_text.matches(THINK_CLOSE).count();
        if expect_reasoning {
            // The opening tag is prefilled by the prompt for thinking-mode
            // samples, so generated text should close the block exactly once.
            close_count != 1 || open_count != 0
        } else if trimmed.starts_with(THINK_OPEN) {
            open_count != 1 || close_count != 1
        } else {
            open_count != 0 || close_count != 0
        }
    };
    let control = final_text
        .chars()
        .any(|c| c != '\n' && c != '\r' && c != '\t' && (c as u32) < 0x20);
    let content_malformed =
        final_text.contains('\u{FFFD}') || control || has_unbalanced_delimiters(final_text);
    // Empty generations are reported solely under generation_empty_rate; they
    // do not also enter reasoning_format_failure_rate.
    let reasoning_format_failure = !generation_empty && (delimiter_failure || content_malformed);
    let eos_terminated = ids.last().copied() == Some(EOS_ID);
    let token_limit_truncated = hit_token_limit && !eos_terminated;
    let exact = exact_answer_match(final_text, expected);
    let answer_match = answer_matches(final_text, expected);

    // Legacy v1 fields retained with their original meanings:
    // empty_rate was final extracted content empty, malformed overlapped empty,
    // and truncation mixed missing-close with token-limit truncation.
    let legacy_empty = final_text.trim().is_empty();
    let legacy_malformed = legacy_empty
        || thinking_truncated
        || final_text.contains('\u{FFFD}')
        || control
        || has_unbalanced_delimiters(final_text);
    let legacy_truncated =
        thinking_truncated || (hit_token_limit && ids.last().copied() != Some(EOS_ID));
    let norm_out = normalized(final_text);
    let norm_exp = normalized(expected);
    let legacy_exact = !norm_exp.is_empty() && norm_out == norm_exp;
    let legacy_substring = !norm_exp.is_empty() && norm_out.contains(&norm_exp);

    GenMetrics {
        generation_empty,
        reasoning_format_failure,
        repetition,
        token_limit_truncated,
        eos_terminated,
        exact,
        answer_match,
        legacy_empty,
        legacy_malformed,
        legacy_truncated,
        legacy_exact,
        legacy_substring,
        distinct_1,
        distinct_2,
        n_tokens: n,
    }
}

#[derive(Debug, Clone, Copy, Default)]
struct RateCounts {
    generation_empty: usize,
    reasoning_format_failure: usize,
    repetition: usize,
    token_limit_truncated: usize,
    eos_terminated: usize,
    exact: usize,
    answer_match: usize,
    legacy_empty: usize,
    legacy_malformed: usize,
    legacy_truncated: usize,
    legacy_exact: usize,
    legacy_substring: usize,
}

impl RateCounts {
    fn add(&mut self, m: &GenMetrics) {
        self.generation_empty += usize::from(m.generation_empty);
        self.reasoning_format_failure += usize::from(m.reasoning_format_failure);
        self.repetition += usize::from(m.repetition);
        self.token_limit_truncated += usize::from(m.token_limit_truncated);
        self.eos_terminated += usize::from(m.eos_terminated);
        self.exact += usize::from(m.exact);
        self.answer_match += usize::from(m.answer_match);
        self.legacy_empty += usize::from(m.legacy_empty);
        self.legacy_malformed += usize::from(m.legacy_malformed);
        self.legacy_truncated += usize::from(m.legacy_truncated);
        self.legacy_exact += usize::from(m.legacy_exact);
        self.legacy_substring += usize::from(m.legacy_substring);
    }
}

fn rate(count: usize, total: usize) -> f64 {
    if total == 0 {
        0.0
    } else {
        count as f64 / total as f64
    }
}

fn metric_definitions() -> JsonValue {
    obj(vec![
        (
            "generation_empty_rate",
            jstr("Fraction of samples with no non-whitespace generated text after decoding (special tokens excluded). Reasoning text without a closing tag is not empty."),
        ),
        (
            "reasoning_format_failure_rate",
            jstr("Fraction of all samples with a non-empty generation whose reasoning delimiters are missing or malformed (expected-reasoning samples require exactly one closing think tag and no extra opening tag; non-reasoning samples reject stray/unbalanced think tags), or whose final content has replacement/control characters or unbalanced bracket delimiters. Empty generations are reported separately and do not count as format failures."),
        ),
        (
            "repetition_rate",
            jstr("Fraction of generations with >=8 tokens satisfying the token-level repetition heuristic: distinct-1 < 0.45, max same-token run >= 4, or a repeated 4-gram."),
        ),
        (
            "token_limit_truncation_rate",
            jstr("Fraction of generations that reached max-new-tokens (effective context-limited limit) without ending in EOS."),
        ),
        (
            "eos_termination_rate",
            jstr("Fraction of generations whose token sequence ends with EOS."),
        ),
        (
            "exact_match_rate",
            jstr("Fraction of samples where the punctuation/whitespace-normalized final answer equals the normalized expected answer exactly."),
        ),
        (
            "answer_match_rate",
            jstr("Fraction of samples where the normalized expected answer equals the final answer or appears as a contiguous sequence of whole answer tokens in it; numeric tokens are compared by whole numeric value so expected 3 does not match 33 or 33.0."),
        ),
        (
            "empty_rate",
            jstr("LEGACY v1: final extracted content is empty after split_reasoning; counts missing reasoning closing tags as empty even when reasoning tokens were generated."),
        ),
        (
            "malformed_rate",
            jstr("LEGACY v1: legacy_empty OR missing-close thinking truncation OR replacement/control characters OR unbalanced delimiters; overlaps empty rate."),
        ),
        (
            "truncation_rate",
            jstr("LEGACY v1: missing reasoning closing tag OR reached token limit without terminal EOS; mixes format failure with token-limit truncation."),
        ),
        (
            "legacy_exact_match_rate",
            jstr("LEGACY v1 exact match: lowercase + whitespace collapse only (no punctuation normalization). This was the historical exact_match_rate value."),
        ),
        (
            "answer_substring_match_rate",
            jstr("LEGACY v1: normalized expected answer is a substring of normalized final text; unsafe for short numeric answers (e.g. 3 inside 33.0)."),
        ),
    ])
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
            ("metric_semantics_version", jnum_u(2)),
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
    let mut counts = RateCounts::default();
    let mut distinct1_sum = 0.0f64;
    let mut distinct2_sum = 0.0f64;
    let mut tokens_sum = 0usize;
    let mut prompt_truncated = 0usize;
    let mut by_domain: BTreeMap<String, (usize, RateCounts)> = BTreeMap::new();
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
        let hit_token_limit = generated_ids.len() >= max_new_eff && max_new_eff > 0;
        let raw_text = decode(&generated_ids, vocab);
        let parsed = split_reasoning(&raw_text, *thinking);
        let final_text = parsed.content;
        let m = measure_generation(
            &generated_ids,
            &raw_text,
            final_text,
            expected,
            *thinking,
            hit_token_limit,
            parsed.truncated,
        );
        counts.add(&m);
        distinct1_sum += m.distinct_1;
        distinct2_sum += m.distinct_2;
        tokens_sum += m.n_tokens;
        let entry = by_domain
            .entry(domain.clone())
            .or_insert_with(|| (0, RateCounts::default()));
        entry.0 += 1;
        entry.1.add(&m);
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
            let raw_preview: String = raw_text.chars().take(240).collect();
            examples.push(obj(vec![
                ("id", jstr(id.clone())),
                ("domain", jstr(domain.clone())),
                ("prompt_preview", jstr(prompt_preview)),
                ("expected_preview", jstr(expected_preview)),
                ("generated_preview", jstr(generated_preview)),
                ("raw_generated_preview", jstr(raw_preview)),
                ("generated_tokens", jnum_u(m.n_tokens)),
                // Legacy v1 example fields (kept with original meanings):
                ("exact_match", JsonValue::Bool(m.legacy_exact)),
                (
                    "answer_substring_match",
                    JsonValue::Bool(m.legacy_substring),
                ),
                ("malformed", JsonValue::Bool(m.legacy_malformed)),
                ("truncated", JsonValue::Bool(m.legacy_truncated)),
                // v2 example fields:
                ("normalized_exact_match", JsonValue::Bool(m.exact)),
                ("answer_match", JsonValue::Bool(m.answer_match)),
                ("generation_empty", JsonValue::Bool(m.generation_empty)),
                (
                    "reasoning_format_failure",
                    JsonValue::Bool(m.reasoning_format_failure),
                ),
                ("repetition", JsonValue::Bool(m.repetition)),
                (
                    "token_limit_truncated",
                    JsonValue::Bool(m.token_limit_truncated),
                ),
                ("eos_terminated", JsonValue::Bool(m.eos_terminated)),
            ]));
        }
    }

    let n = records.len();
    let domain_obj = JsonValue::Object(
        by_domain
            .into_iter()
            .map(|(d, (count, c))| {
                (
                    d,
                    obj(vec![
                        ("samples", jnum_u(count)),
                        (
                            "generation_empty_rate",
                            jnum_f(rate(c.generation_empty, count)),
                        ),
                        (
                            "reasoning_format_failure_rate",
                            jnum_f(rate(c.reasoning_format_failure, count)),
                        ),
                        ("repetition_rate", jnum_f(rate(c.repetition, count))),
                        (
                            "token_limit_truncation_rate",
                            jnum_f(rate(c.token_limit_truncated, count)),
                        ),
                        (
                            "eos_termination_rate",
                            jnum_f(rate(c.eos_terminated, count)),
                        ),
                        ("exact_match_rate", jnum_f(rate(c.exact, count))),
                        ("answer_match_rate", jnum_f(rate(c.answer_match, count))),
                        (
                            "legacy_exact_match_rate",
                            jnum_f(rate(c.legacy_exact, count)),
                        ),
                        (
                            "answer_substring_match_rate",
                            jnum_f(rate(c.legacy_substring, count)),
                        ),
                    ]),
                )
            })
            .collect(),
    );

    Ok(obj(vec![
        ("enabled", JsonValue::Bool(true)),
        ("split_file", jstr(file.display().to_string())),
        ("metric_semantics_version", jnum_u(2)),
        ("samples", jnum_u(n)),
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
        // v2 metrics
        (
            "generation_empty_rate",
            jnum_f(rate(counts.generation_empty, n)),
        ),
        (
            "reasoning_format_failure_rate",
            jnum_f(rate(counts.reasoning_format_failure, n)),
        ),
        ("repetition_rate", jnum_f(rate(counts.repetition, n))),
        (
            "token_limit_truncation_rate",
            jnum_f(rate(counts.token_limit_truncated, n)),
        ),
        (
            "eos_termination_rate",
            jnum_f(rate(counts.eos_terminated, n)),
        ),
        ("exact_match_rate", jnum_f(rate(counts.exact, n))),
        ("answer_match_rate", jnum_f(rate(counts.answer_match, n))),
        // Legacy v1 fields retained with original semantics.
        ("empty_rate", jnum_f(rate(counts.legacy_empty, n))),
        ("malformed_rate", jnum_f(rate(counts.legacy_malformed, n))),
        ("truncation_rate", jnum_f(rate(counts.legacy_truncated, n))),
        (
            "legacy_exact_match_rate",
            jnum_f(rate(counts.legacy_exact, n)),
        ),
        (
            "answer_substring_match_rate",
            jnum_f(rate(counts.legacy_substring, n)),
        ),
        ("mean_generated_tokens", jnum_f(tokens_sum as f64 / n as f64)),
        ("mean_distinct_1", jnum_f(distinct1_sum / n as f64)),
        ("mean_distinct_2", jnum_f(distinct2_sum / n as f64)),
        ("by_domain", domain_obj),
        ("metric_definitions", metric_definitions()),
        (
            "legacy_metric_note",
            jstr(
                "Reports before metric_semantics_version=2 used empty_rate/malformed_rate/truncation_rate/exact_match_rate/answer_substring_match_rate with the legacy definitions in metric_definitions. New reports retain the legacy rate fields, store the old exact-match values as legacy_exact_match_rate (top-level and by_domain), and add v2 fields; examples[].exact_match remains legacy while normalized_exact_match is v2. Historical JSON reports are not rewritten.",
            ),
        ),
        (
            "heuristic_note",
            jstr(
                "v2 exact_match_rate uses punctuation/whitespace-normalized exact equality; answer_match_rate uses whole-token answer matching. Both compare final extracted content after separating any reasoning block and are diagnostics, not a claim of general reasoning ability.",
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
        ("parameters_trainable", jnum_u(pc.total as usize)),
        ("parameters_non_trainable_buffers", jnum_u(0)),
        (
            "parameters_active_per_pass",
            jnum_u(pc.active_per_pass as usize),
        ),
        ("parameters_embedding", jnum_u(pc.embedding as usize)),
        ("parameters_attention", jnum_u(pc.attention as usize)),
        ("parameters_experts", jnum_u(pc.experts as usize)),
        ("parameters_router", jnum_u(pc.router as usize)),
        ("parameters_norms", jnum_u(pc.norms as usize)),
        (
            "parameters_loop_embedding",
            jnum_u(pc.loop_embedding as usize),
        ),
        ("parameters_head", jnum_u(pc.head as usize)),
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
            (
                "loss_aggregation",
                jstr("token_weighted: total_supervised_loss / total_supervised_tokens"),
            ),
            (
                "sample_averaged_aggregation",
                jstr("unweighted mean of sample mean losses (diagnostic only)"),
            ),
            ("splits", JsonValue::Object(fields)),
        ])
    } else {
        obj(vec![
            ("dataset", JsonValue::Null),
            ("seq_len", jnum_u(seq_len)),
            (
                "loss_aggregation",
                jstr("token_weighted: total_supervised_loss / total_supervised_tokens"),
            ),
            (
                "sample_averaged_aggregation",
                jstr("unweighted mean of sample mean losses (diagnostic only)"),
            ),
            ("splits", JsonValue::Object(Vec::new())),
        ])
    };

    let generation_json = if let Some(data) = &a.data {
        if a.gen_samples == 0 {
            obj(vec![
                ("enabled", JsonValue::Bool(false)),
                ("metric_semantics_version", jnum_u(2)),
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
                ("metric_semantics_version", jnum_u(2)),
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
            ("metric_semantics_version", jnum_u(2)),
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
        "model={} params={} trainable_params={} non_trainable_buffers=0 vocab={}/{} context_len={}",
        a.model,
        pc.total,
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
        let gen_samples = generation_json
            .get("samples")
            .and_then(JsonValue::as_f64)
            .unwrap_or(0.0) as usize;
        // Legacy v1 line preserved with legacy field values.
        println!(
            "generation split={} samples={} empty_rate={} repetition_rate={} malformed_rate={} truncation_rate={} exact_match_rate={} answer_substring_match_rate={} mean_distinct_1={} mean_distinct_2={}",
            a.gen_split,
            gen_samples,
            get_num("empty_rate"),
            get_num("repetition_rate"),
            get_num("malformed_rate"),
            get_num("truncation_rate"),
            get_num("legacy_exact_match_rate"),
            get_num("answer_substring_match_rate"),
            get_num("mean_distinct_1"),
            get_num("mean_distinct_2"),
        );
        println!(
            "generation_v2 split={} samples={} generation_empty_rate={} reasoning_format_failure_rate={} repetition_rate={} token_limit_truncation_rate={} eos_termination_rate={} exact_match_rate={} answer_match_rate={}",
            a.gen_split,
            gen_samples,
            get_num("generation_empty_rate"),
            get_num("reasoning_format_failure_rate"),
            get_num("repetition_rate"),
            get_num("token_limit_truncation_rate"),
            get_num("eos_termination_rate"),
            get_num("exact_match_rate"),
            get_num("answer_match_rate"),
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
            "5 5 5 5 5 5 5 5 5 5 5 5",
            false,
            true,
            false,
        );
        assert!(m.repetition);
        assert!(!m.reasoning_format_failure);
        assert!(m.token_limit_truncated);
        assert!(!m.eos_terminated);
        assert!(m.exact);
        assert!(m.answer_match);

        let malformed: Vec<u32> = (1..=8).collect();
        let m = measure_generation(
            &malformed,
            "value = (1 + 2",
            "value = (1 + 2",
            "3",
            false,
            true,
            false,
        );
        assert!(m.reasoning_format_failure);
        assert!(!m.exact);
        assert!(!m.answer_match);

        let mut good_ids: Vec<u32> = (10..20).collect();
        good_ids.push(EOS_ID);
        let m = measure_generation(
            &good_ids,
            "It prints 42.",
            "It prints 42.",
            "42",
            false,
            true,
            false,
        );
        assert!(!m.repetition);
        assert!(!m.reasoning_format_failure);
        assert!(m.eos_terminated);
        assert!(!m.token_limit_truncated);
        assert!(m.answer_match);
        assert!(!m.exact);
    }

    #[test]
    fn empty_generation_is_distinct_from_missing_reasoning_close() {
        let mut ids = vec![1u32, 2, 3, EOS_ID];
        let empty = measure_generation(&ids, "", "", "3", false, false, false);
        assert!(empty.generation_empty);
        assert!(!empty.reasoning_format_failure);
        assert!(!empty.token_limit_truncated);
        assert!(empty.eos_terminated);
        // Legacy fields retain their original overlapping meanings.
        assert!(empty.legacy_empty);
        assert!(empty.legacy_malformed);
        assert!(!empty.legacy_truncated);

        ids.pop();
        let unclosed = measure_generation(&ids, "2 + 1 = 3", "", "3", true, true, true);
        assert!(!unclosed.generation_empty);
        assert!(unclosed.reasoning_format_failure);
        assert!(unclosed.token_limit_truncated);
        assert!(!unclosed.eos_terminated);
        assert!(unclosed.legacy_empty);
        assert!(unclosed.legacy_malformed);
        assert!(unclosed.legacy_truncated);

        // Missing close but EOS terminated: format failure, not token-limit truncation.
        let eos_ids = [7u32, 8, EOS_ID];
        let m = measure_generation(&eos_ids, "2 + 1 = 3", "", "3", true, true, true);
        assert!(!m.generation_empty);
        assert!(m.reasoning_format_failure);
        assert!(!m.token_limit_truncated);
        assert!(m.eos_terminated);
        assert!(
            m.legacy_truncated,
            "legacy truncation still includes missing close"
        );
    }

    #[test]
    fn reasoning_delimiters_split_format_failures_from_token_limit() {
        let closed_raw = format!("2+3=5{} 5", THINK_CLOSE);
        let eos_ids = [11u32, 12, EOS_ID];
        let m = measure_generation(&eos_ids, &closed_raw, "5", "5", true, true, false);
        assert!(!m.reasoning_format_failure);
        assert!(m.eos_terminated);
        assert!(!m.token_limit_truncated);
        assert!(m.exact);

        let nonthinking_stray = format!("{}hidden 5", THINK_CLOSE);
        let m = measure_generation(
            &[21u32, 22, 23],
            &nonthinking_stray,
            "5",
            "5",
            false,
            true,
            false,
        );
        assert!(m.reasoning_format_failure);
        assert!(m.token_limit_truncated);
        assert!(!m.eos_terminated);

        let proper_think = format!("{}reason{} 5", THINK_OPEN, THINK_CLOSE);
        let m = measure_generation(
            &[31u32, 32, EOS_ID],
            &proper_think,
            "5",
            "5",
            false,
            true,
            false,
        );
        assert!(!m.reasoning_format_failure);
        assert!(m.exact);
    }

    #[test]
    fn exact_match_normalizes_whitespace_and_edge_punctuation() {
        assert_eq!(normalize_answer("  Hello,   World!  "), "hello world");
        assert_eq!(normalize_answer("\"Paris\"."), "paris");
        assert_eq!(normalize_answer("(4)"), "4");
        assert_eq!(normalize_answer("3.14"), "3.14");
        assert_eq!(normalize_answer("-4"), "-4");
        assert_eq!(normalize_answer("50%"), "50%");

        assert!(exact_answer_match("  Hello,   World! ", "\"hello world\"."));
        assert!(exact_answer_match("4.", "4"));
        assert!(exact_answer_match("4", "4!"));
        assert!(!exact_answer_match("3.0", "3"));
        assert!(!exact_answer_match("314", "3.14"));
        assert!(!exact_answer_match("-4", "4"));
        assert!(!exact_answer_match("50", "50%"));
        assert!(!exact_answer_match("", "4"));
    }

    #[test]
    fn answer_match_uses_whole_tokens_for_numbers() {
        assert!(answer_matches("The answer is 3.", "3"));
        assert!(answer_matches("It prints 3.0.", "3"));
        assert!(!answer_matches("It prints 33.0.", "3"));
        assert!(!answer_matches("It prints 33.", "3"));
        assert!(!answer_matches("It prints 93.", "3"));
        assert!(!answer_matches("The product is 33.0", "3"));
        assert!(answer_matches("It prints 42.", "42"));
        assert!(!answer_matches("It prints 420.", "42"));
        assert!(!answer_matches("123", "3"));
        assert!(!answer_matches("The total is 3,000.", "3"));
        assert!(answer_matches("The total is 3,000.", "3000"));
        assert!(answer_matches("The total is 3,000.", "3,000"));
        assert!(answer_matches("The answer is -4.", "-4"));
        assert!(!answer_matches("The answer is 4.", "-4"));
        assert!(answer_matches("The capital is Paris.", "Paris"));
        assert!(!answer_matches("The capital is Parisian.", "Paris"));
        assert!(answer_matches("The answer is 120 km.", "120 km"));
        assert!(!answer_matches("The answer is 1200 km.", "120 km"));
        assert!(answer_matches("Fifty percent is 50%.", "50%"));
        assert!(!answer_matches("Fifty percent is 50.", "50%"));
        assert!(!answer_matches("", "3"));
        assert!(!answer_matches("anything", ""));
    }

    #[test]
    fn eos_and_token_limit_are_distinct() {
        let eos_ids = [4u32, 5, EOS_ID];
        let eos = measure_generation(&eos_ids, "4", "4", "4", false, true, false);
        assert!(eos.eos_terminated);
        assert!(!eos.token_limit_truncated);

        let cut_ids = [4u32, 4, 4, 4];
        let cut = measure_generation(&cut_ids, "4444", "4444", "4", false, true, false);
        assert!(!cut.eos_terminated);
        assert!(cut.token_limit_truncated);
        assert!(!cut.exact);
    }

    #[test]
    fn metric_definitions_document_new_and_legacy_fields() {
        let defs = metric_definitions();
        for key in [
            "generation_empty_rate",
            "reasoning_format_failure_rate",
            "token_limit_truncation_rate",
            "eos_termination_rate",
            "exact_match_rate",
            "answer_match_rate",
            "empty_rate",
            "malformed_rate",
            "truncation_rate",
            "legacy_exact_match_rate",
            "answer_substring_match_rate",
        ] {
            assert!(
                defs.get(key).and_then(JsonValue::as_str).is_some(),
                "missing metric definition for {key}"
            );
        }
    }

    #[test]
    fn checked_in_benchmark_is_complete_and_categorized() {
        let path =
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../data/eval/benchmark-v1.jsonl");
        let src = std::fs::read_to_string(&path).unwrap();
        let mut ids = HashSet::new();
        let mut domains: BTreeMap<String, usize> = BTreeMap::new();
        let mut lines = 0usize;
        for (idx, line) in src.lines().enumerate() {
            let line = line.trim();
            if line.is_empty() {
                continue;
            }
            lines += 1;
            let v = parse_json(line).unwrap_or_else(|e| panic!("line {}: {e}", idx + 1));
            let id = v
                .get("id")
                .and_then(JsonValue::as_str)
                .unwrap_or_else(|| panic!("line {} missing id", idx + 1));
            assert!(ids.insert(id.to_string()), "duplicate benchmark id {id}");
            let domain = v
                .get("domain")
                .and_then(JsonValue::as_str)
                .unwrap_or_else(|| panic!("line {} missing domain", idx + 1));
            *domains.entry(domain.to_string()).or_default() += 1;
            let msgs = parse_chat_example(&v)
                .unwrap_or_else(|e| panic!("line {} invalid chat: {e}", idx + 1));
            let last = msgs.last().expect("benchmark message");
            assert_eq!(last.role.as_str(), "assistant");
            assert!(!last.content.trim().is_empty());
        }
        assert_eq!(lines, 80);
        for domain in ["arithmetic", "reasoning", "code", "language"] {
            assert_eq!(domains.get(domain), Some(&20), "{domain} count");
        }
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
