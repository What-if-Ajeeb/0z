//! Text cleaning and quality filtering for the 0z corpus.
//!
//! Conservative for Bangla / Devanagari: only whitespace normalization is
//! applied (no Unicode recomposition, never strip matras/virama/zwnj).

use std::collections::HashMap;

use zero_tokenizer::normalize;

/// Why a document was rejected by [`clean_text`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RejectReason {
    Empty,
    TooShort,
    TooLong,
    TooFewWords,
    TooManySymbols,
    TooManyDigits,
    Repetitive,
}

impl RejectReason {
    pub fn as_str(self) -> &'static str {
        match self {
            RejectReason::Empty => "empty",
            RejectReason::TooShort => "too_short",
            RejectReason::TooLong => "too_long",
            RejectReason::TooFewWords => "too_few_words",
            RejectReason::TooManySymbols => "too_many_symbols",
            RejectReason::TooManyDigits => "too_many_digits",
            RejectReason::Repetitive => "repetitive",
        }
    }
}

/// Quality thresholds and cleaning switches.
#[derive(Debug, Clone)]
pub struct CleanConfig {
    pub min_chars: usize,
    pub max_chars: usize,
    pub min_words: usize,
    pub max_symbol_ratio: f32,
    pub max_digit_ratio: f32,
    /// Reject a document if any non-empty line repeats more than this many
    /// times (when there are at least 4 non-empty lines).
    pub max_line_repeat: usize,
    pub strip_urls: bool,
    pub redact_pii: bool,
}

impl Default for CleanConfig {
    fn default() -> Self {
        CleanConfig {
            min_chars: 50,
            max_chars: 1_000_000,
            min_words: 8,
            max_symbol_ratio: 0.35,
            max_digit_ratio: 0.35,
            max_line_repeat: 3,
            strip_urls: true,
            redact_pii: true,
        }
    }
}

fn is_script_mark(c: char) -> bool {
    matches!(c as u32, 0x0900..=0x09FF) && !c.is_alphanumeric()
}

fn looks_like_url(tok: &str) -> bool {
    let lower = tok.to_ascii_lowercase();
    lower.starts_with("http://")
        || lower.starts_with("https://")
        || lower.starts_with("www.")
        || lower.contains("://")
}

fn looks_like_email(tok: &str) -> bool {
    if tok.len() < 5 || tok.starts_with('@') || tok.ends_with('@') {
        return false;
    }
    match tok.split_once('@') {
        Some((local, domain)) => {
            !local.is_empty()
                && !domain.is_empty()
                && domain.contains('.')
                && !domain.starts_with('.')
                && !domain.ends_with('.')
        }
        None => false,
    }
}

fn is_phone_piece(t: &str) -> bool {
    t.chars().any(|c| c.is_ascii_digit())
        && t.chars()
            .all(|c| c.is_ascii_digit() || matches!(c, '+' | '-' | '(' | ')' | '.'))
}

fn trim_punct(raw: &str) -> &str {
    raw.trim_matches(|c: char| {
        matches!(
            c,
            '.' | ',' | ';' | ':' | '!' | '?' | '"' | '\'' | '(' | ')' | '[' | ']'
        )
    })
}

fn clean_line(line: &str, cfg: &CleanConfig) -> String {
    // Preserve leading indentation so code (Python etc.) stays valid.
    let mut indent = String::new();
    for c in line.chars().take_while(|c| c.is_whitespace()) {
        if c == '\t' {
            indent.push_str("    ");
        } else if c == ' ' {
            indent.push(' ');
        }
    }
    let toks: Vec<&str> = line.split_whitespace().collect();
    let mut kept: Vec<&str> = Vec::new();
    let mut i = 0usize;
    while i < toks.len() {
        let raw_tok = toks[i];
        let t = trim_punct(raw_tok);
        if cfg.strip_urls && looks_like_url(t) {
            i += 1;
            continue;
        }
        if cfg.redact_pii && looks_like_email(t) {
            i += 1;
            continue;
        }
        if cfg.redact_pii && is_phone_piece(t) {
            // Group adjacent phone-like pieces (e.g. "+1 (555) 123-4567").
            let start = i;
            let mut digits = 0usize;
            while i < toks.len() {
                let tt = trim_punct(toks[i]);
                if !is_phone_piece(tt) {
                    break;
                }
                digits += tt.chars().filter(|c| c.is_ascii_digit()).count();
                i += 1;
            }
            if digits >= 10 {
                continue;
            }
            kept.extend_from_slice(&toks[start..i]);
            continue;
        }
        kept.push(raw_tok);
        i += 1;
    }
    let joined = kept.join(" ");
    let cleaned = normalize(&joined);
    if cleaned.is_empty() {
        String::new()
    } else {
        // `zero_tokenizer::normalize` removes zero-width/BOM chars and
        // collapses runs of whitespace; indentation is reattached explicitly.
        format!("{indent}{cleaned}")
    }
}

/// Clean one document and enforce quality thresholds.
pub fn clean_text(raw: &str, cfg: &CleanConfig) -> Result<String, RejectReason> {
    let mut lines: Vec<String> = Vec::new();
    for raw_line in raw.lines() {
        let mut line = String::with_capacity(raw_line.len());
        for c in raw_line.chars() {
            if c == '\t' {
                line.push('\t');
            } else if !c.is_control() {
                line.push(c);
            }
        }
        let cleaned = clean_line(&line, cfg);
        if !cleaned.is_empty() {
            lines.push(cleaned);
        }
    }
    if lines.is_empty() {
        return Err(RejectReason::Empty);
    }

    // Repetition / boilerplate check.
    let mut line_counts: HashMap<&str, usize> = HashMap::new();
    for l in &lines {
        *line_counts.entry(l.as_str()).or_insert(0) += 1;
    }
    if lines.len() >= 4 {
        let dup_lines: usize = line_counts.values().filter(|&&n| n >= 2).copied().sum();
        if dup_lines * 2 > lines.len() {
            return Err(RejectReason::Repetitive);
        }
        if let Some(&mx) = line_counts.values().max() {
            if mx > cfg.max_line_repeat {
                return Err(RejectReason::Repetitive);
            }
        }
    }

    let text = lines.join("\n");
    let chars = text.chars().count();
    if chars < cfg.min_chars {
        return Err(RejectReason::TooShort);
    }
    if chars > cfg.max_chars {
        return Err(RejectReason::TooLong);
    }
    let words = text.split_whitespace().count();
    if words < cfg.min_words {
        return Err(RejectReason::TooFewWords);
    }

    let mut symbols = 0usize;
    let mut digits = 0usize;
    let mut non_ws = 0usize;
    for c in text.chars() {
        if c.is_whitespace() {
            continue;
        }
        non_ws += 1;
        if c.is_numeric() {
            digits += 1;
        } else if c.is_alphabetic() || is_script_mark(c) {
            // letters / combining marks
        } else if c.is_ascii_punctuation() {
            symbols += 1;
        } else if c.is_alphanumeric() {
            // non-ASCII digits/numbers counted as digits above when numeric
        } else {
            symbols += 1;
        }
    }
    let denom = non_ws.max(1) as f32;
    if symbols as f32 / denom > cfg.max_symbol_ratio {
        return Err(RejectReason::TooManySymbols);
    }
    if digits as f32 / denom > cfg.max_digit_ratio {
        return Err(RejectReason::TooManyDigits);
    }
    Ok(text)
}

/// Remove HTML boilerplate and tags, returning readable text.
///
/// Supports `<script>` / `<style>` removal, block-level tags to line breaks,
/// tag stripping, comment removal and common HTML entities. Not a full parser
/// (no DOM/attributes semantics), but deterministic and dependency-free.
pub fn html_to_text(html: &str) -> String {
    let mut out = String::with_capacity(html.len() / 2);
    let bytes = html.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'<' {
            // Comment?
            if html[i..].starts_with("<!--") {
                if let Some(end) = html[i + 4..].find("-->") {
                    i += 4 + end + 3;
                    continue;
                }
                break;
            }
            // Find closing '>'.
            let Some(rel_end) = html[i..].find('>') else {
                break;
            };
            let end = i + rel_end;
            let tag_inner = html[i + 1..end].trim();
            let tag_name = tag_inner
                .trim_start_matches('/')
                .split(|c: char| c.is_whitespace() || c == '/')
                .next()
                .unwrap_or("")
                .to_ascii_lowercase();
            let closing = tag_inner.starts_with('/');
            if !closing && (tag_name == "script" || tag_name == "style") {
                let needle = format!("</{tag_name}");
                let lower = html[end + 1..].to_ascii_lowercase();
                if let Some(rel) = lower.find(&needle) {
                    let after = end + 1 + rel;
                    if let Some(gt) = html[after..].find('>') {
                        i = after + gt + 1;
                    } else {
                        break;
                    }
                    continue;
                }
                break;
            }
            if matches!(
                tag_name.as_str(),
                "br" | "p"
                    | "div"
                    | "li"
                    | "tr"
                    | "h1"
                    | "h2"
                    | "h3"
                    | "h4"
                    | "h5"
                    | "h6"
                    | "section"
                    | "article"
                    | "blockquote"
                    | "pre"
            ) {
                out.push('\n');
            } else if matches!(tag_name.as_str(), "td" | "th") {
                out.push(' ');
            }
            i = end + 1;
        } else {
            let ch_len = html[i..].chars().next().map(|c| c.len_utf8()).unwrap_or(1);
            out.push_str(&html[i..i + ch_len]);
            i += ch_len;
        }
    }
    decode_entities(&out)
}

fn decode_entities(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(pos) = rest.find('&') {
        out.push_str(&rest[..pos]);
        rest = &rest[pos..];
        let Some(semi) = rest.find(';') else {
            out.push_str(rest);
            return out;
        };
        let ent = &rest[1..semi];
        let replacement = match ent {
            "amp" => Some("&".to_string()),
            "lt" => Some("<".to_string()),
            "gt" => Some(">".to_string()),
            "quot" => Some("\"".to_string()),
            "apos" => Some("'".to_string()),
            "nbsp" => Some(" ".to_string()),
            e if e.starts_with("#x") || e.starts_with("#X") => u32::from_str_radix(&e[2..], 16)
                .ok()
                .and_then(char::from_u32)
                .map(|c| c.to_string()),
            e if e.starts_with('#') => e[1..]
                .parse::<u32>()
                .ok()
                .and_then(char::from_u32)
                .map(|c| c.to_string()),
            _ => None,
        };
        if let Some(r) = replacement {
            out.push_str(&r);
            rest = &rest[semi + 1..];
        } else {
            // Keep unknown entity literally.
            out.push('&');
            rest = &rest[1..];
        }
    }
    out.push_str(rest);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg_tiny() -> CleanConfig {
        CleanConfig {
            min_chars: 5,
            min_words: 1,
            ..CleanConfig::default()
        }
    }

    #[test]
    fn keeps_normal_text_and_strips_urls_pii() {
        let raw = "Hello world check https://example.com/a?b=1 and mail me at user@example.com or +1 (555) 123-4567.\r\nSecond line here!";
        let out = clean_text(raw, &cfg_tiny()).unwrap();
        assert!(out.contains("Hello world check"));
        assert!(out.contains("Second line here!"));
        assert!(!out.contains("https"));
        assert!(!out.contains("user@example.com"));
        assert!(!out.contains("555"));
    }

    #[test]
    fn keeps_combining_marks_in_bangla_and_devanagari() {
        let raw = "আমি বাংলায় গান গাই। এটি একটি ছোট বাক্য যাতে সব মাত্রা অক্ষুণ্ণ থাকবে।\nहिन्दी वाक्य में मात्राएँ और संयुक्ताक्षर सुरक्षित रहेंगे।";
        let out = clean_text(raw, &cfg_tiny()).unwrap();
        assert_eq!(out, raw);
    }

    #[test]
    fn clean_text_preserves_code_newlines_and_indent() {
        let raw = "def add(a, b):\n\tresult = a + b\n\treturn result\n";
        let out = clean_text(raw, &cfg_tiny()).unwrap();
        assert_eq!(out, "def add(a, b):\n    result = a + b\n    return result");
    }

    #[test]
    fn rejects_quality_failures() {
        let cfg = CleanConfig {
            min_chars: 20,
            min_words: 3,
            max_symbol_ratio: 0.2,
            max_digit_ratio: 0.2,
            ..CleanConfig::default()
        };
        assert_eq!(clean_text("", &cfg), Err(RejectReason::Empty));
        assert_eq!(clean_text("short text", &cfg), Err(RejectReason::TooShort));
        assert_eq!(
            clean_text(
                "supercalifragilistic expialidocious",
                &CleanConfig {
                    min_words: 4,
                    ..cfg.clone()
                }
            ),
            Err(RejectReason::TooFewWords)
        );
        assert_eq!(
            clean_text("word word word !!!!!!!!!!!!!!!!!!!!!!!!!", &cfg),
            Err(RejectReason::TooManySymbols)
        );
        assert_eq!(
            clean_text("word 123 456 789 word words words", &cfg),
            Err(RejectReason::TooManyDigits)
        );
        let rep = "same line repeated here\nsame line repeated here\nsame line repeated here\nsame line repeated here\nsame line repeated here\n";
        assert_eq!(clean_text(rep, &cfg), Err(RejectReason::Repetitive));
    }

    #[test]
    fn html_extraction_removes_scripts_and_tags() {
        let html = "<html><head><style>body{color:red}</style><script>alert('x')</script></head><body><h1>Title</h1><p>Hello &amp; welcome to <b>0z</b>.</p><!-- secret --><p>বাংলা লেখা</p></body></html>";
        let text = html_to_text(html);
        assert!(text.contains("Title"));
        assert!(text.contains("Hello & welcome to 0z."));
        assert!(text.contains("বাংলা লেখা"));
        assert!(!text.contains("alert"));
        assert!(!text.contains("color:red"));
        assert!(!text.contains("secret"));
        assert!(!text.contains("<b>"));
    }
}
