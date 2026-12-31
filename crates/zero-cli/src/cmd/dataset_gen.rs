//! Deterministic, original, programmatically verified dataset generator (v2).
//!
//! Every example is constructed from first principles. Computed answers are
//! produced by the generator itself (arithmetic, logic, code tracing, science
//! calculations, encodings); a small curated set of basic factual definitions
//! is explicitly marked as manually curated rather than programmatically
//! verified. No external corpus, web scrape, or model output is used.
//!
//! Records include single-turn and multi-turn conversations across math,
//! reasoning, Python, Rust, science, general exact tasks, and natural-language
//! conversation/summarization/planning. Domain modules live in `dataset_gen/`.

use std::collections::HashSet;

use zero_core::Rng;
use zero_econ::json::JsonValue;

#[path = "dataset_gen/conversation.rs"]
mod conversation;
#[path = "dataset_gen/general.rs"]
mod general;
#[path = "dataset_gen/math.rs"]
mod math;
#[path = "dataset_gen/python.rs"]
mod python;
#[path = "dataset_gen/reasoning.rs"]
mod reasoning;
#[path = "dataset_gen/rust.rs"]
mod rust;
#[path = "dataset_gen/science.rs"]
mod science;

pub const GENERATOR_NAME: &str = "0z-original-programmatic";
pub const GENERATOR_VERSION: &str = "2.0.0";

pub const DOMAINS: [&str; 7] = [
    "math",
    "reasoning",
    "python",
    "rust",
    "science",
    "general",
    "conversation",
];

const DEFAULT_SOURCE: &str = "0z-original";
const DEFAULT_VERIFICATION: &str = "programmatic-deterministic";
pub(super) const CURATED_SOURCE: &str = "0z-curated-basic-facts";
pub(super) const CURATED_VERIFICATION: &str =
    "manually-curated-basic-facts-not-externally-crosschecked";

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GeneratedMessage {
    pub role: String,
    pub content: String,
    pub reasoning: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GeneratedRecord {
    pub id: String,
    pub domain: &'static str,
    pub task_type: &'static str,
    pub difficulty: &'static str,
    pub source: &'static str,
    pub verification: &'static str,
    pub messages: Vec<GeneratedMessage>,
}

impl GeneratedRecord {
    pub fn to_json_value(&self) -> JsonValue {
        let messages = self
            .messages
            .iter()
            .map(|m| {
                let mut fields = vec![
                    ("role".to_string(), JsonValue::String(m.role.clone())),
                    ("content".to_string(), JsonValue::String(m.content.clone())),
                ];
                if let Some(r) = &m.reasoning {
                    if !r.trim().is_empty() {
                        fields.push(("reasoning".to_string(), JsonValue::String(r.clone())));
                    }
                }
                JsonValue::Object(fields)
            })
            .collect();
        JsonValue::Object(vec![
            ("id".to_string(), JsonValue::String(self.id.clone())),
            (
                "domain".to_string(),
                JsonValue::String(self.domain.to_string()),
            ),
            (
                "task_type".to_string(),
                JsonValue::String(self.task_type.to_string()),
            ),
            (
                "difficulty".to_string(),
                JsonValue::String(self.difficulty.to_string()),
            ),
            (
                "provenance".to_string(),
                JsonValue::Object(vec![
                    (
                        "source".to_string(),
                        JsonValue::String(self.source.to_string()),
                    ),
                    (
                        "generator".to_string(),
                        JsonValue::String(GENERATOR_NAME.to_string()),
                    ),
                    (
                        "version".to_string(),
                        JsonValue::String(GENERATOR_VERSION.to_string()),
                    ),
                    (
                        "license".to_string(),
                        JsonValue::String("CC0-1.0".to_string()),
                    ),
                    (
                        "verification".to_string(),
                        JsonValue::String(self.verification.to_string()),
                    ),
                ]),
            ),
            ("messages".to_string(), JsonValue::Array(messages)),
        ])
    }
}

#[derive(Clone)]
pub(super) struct Turn {
    pub role: &'static str,
    pub content: String,
    pub reasoning: Option<String>,
}

pub(super) struct Content {
    pub task_type: &'static str,
    pub difficulty: &'static str,
    pub turns: Vec<Turn>,
    pub source: Option<&'static str>,
    pub verification: Option<&'static str>,
}

pub(super) fn user(content: impl Into<String>) -> Turn {
    Turn {
        role: "user",
        content: content.into(),
        reasoning: None,
    }
}

pub(super) fn assistant(content: impl Into<String>) -> Turn {
    Turn {
        role: "assistant",
        content: content.into(),
        reasoning: None,
    }
}

pub(super) fn assistant_r(content: impl Into<String>, reasoning: impl Into<String>) -> Turn {
    Turn {
        role: "assistant",
        content: content.into(),
        reasoning: Some(reasoning.into()),
    }
}

pub(super) fn qa(
    task_type: &'static str,
    difficulty: &'static str,
    prompt: impl Into<String>,
    response: impl Into<String>,
    reasoning: Option<String>,
) -> Content {
    Content {
        task_type,
        difficulty,
        turns: vec![
            user(prompt),
            Turn {
                role: "assistant",
                content: response.into(),
                reasoning,
            },
        ],
        source: None,
        verification: None,
    }
}

pub(super) fn multi(
    task_type: &'static str,
    difficulty: &'static str,
    turns: Vec<Turn>,
) -> Content {
    Content {
        task_type,
        difficulty,
        turns,
        source: None,
        verification: None,
    }
}

pub(super) fn curated_qa(
    task_type: &'static str,
    difficulty: &'static str,
    prompt: impl Into<String>,
    response: impl Into<String>,
) -> Content {
    Content {
        task_type,
        difficulty,
        turns: vec![user(prompt), assistant(response)],
        source: Some(CURATED_SOURCE),
        verification: Some(CURATED_VERIFICATION),
    }
}

fn family_count(domain: &str) -> usize {
    match domain {
        "math" => math::FAMILIES,
        "reasoning" => reasoning::FAMILIES,
        "python" => python::FAMILIES,
        "rust" => rust::FAMILIES,
        "science" => science::FAMILIES,
        "general" => general::FAMILIES,
        "conversation" => conversation::FAMILIES,
        _ => 1,
    }
}

fn make_variant(domain: &str, variant: usize, rng: &mut Rng) -> Option<Content> {
    match domain {
        "math" => math::variant(variant, rng),
        "reasoning" => reasoning::variant(variant, rng),
        "python" => python::variant(variant, rng),
        "rust" => rust::variant(variant, rng),
        "science" => science::variant(variant, rng),
        "general" => general::variant(variant, rng),
        "conversation" => conversation::variant(variant, rng),
        _ => None,
    }
}

fn normalize_key(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Key used for deduplication: all non-assistant turns, mirroring validation's
/// prompt-leakage check.
fn prompt_key(turns: &[Turn]) -> String {
    let mut text = String::new();
    for t in turns {
        if t.role != "assistant" {
            text.push_str(t.role);
            text.push_str(": ");
            text.push_str(&t.content);
            text.push('\n');
        }
    }
    normalize_key(&text)
}

pub fn generate_records(size: usize, seed: u64) -> Vec<GeneratedRecord> {
    let mut rng = Rng::new(seed);
    let mut records = Vec::with_capacity(size);
    let mut seen_prompts: HashSet<String> = HashSet::new();
    let mut attempt = 0usize;
    let max_attempts = size.saturating_mul(400).max(10_000);

    while records.len() < size && attempt < max_attempts {
        let slot = attempt;
        attempt += 1;
        let domain = DOMAINS[slot % DOMAINS.len()];
        let families = family_count(domain).max(1);
        let variant = (slot / DOMAINS.len()) % families;
        let Some(c) = make_variant(domain, variant, &mut rng) else {
            continue;
        };
        if c.turns.is_empty() {
            continue;
        }
        let key = prompt_key(&c.turns);
        if key.is_empty() || !seen_prompts.insert(key) {
            continue;
        }
        let idx = records.len();
        records.push(GeneratedRecord {
            id: format!("0z-orig-v2-{seed:x}-{idx:06}"),
            domain,
            task_type: c.task_type,
            difficulty: c.difficulty,
            source: c.source.unwrap_or(DEFAULT_SOURCE),
            verification: c.verification.unwrap_or(DEFAULT_VERIFICATION),
            messages: c
                .turns
                .into_iter()
                .map(|t| GeneratedMessage {
                    role: t.role.to_string(),
                    content: t.content,
                    reasoning: t.reasoning,
                })
                .collect(),
        });
    }
    records
}

// ---------------------------------------------------------------------------
// Shared deterministic helpers for domain modules
// ---------------------------------------------------------------------------

pub(super) fn rr(rng: &mut Rng, lo: i64, hi: i64) -> i64 {
    assert!(lo <= hi);
    lo + rng.gen_range((hi - lo + 1) as usize) as i64
}

pub(super) fn pick<'a>(rng: &mut Rng, items: &'a [&'a str]) -> &'a str {
    items[rng.gen_range(items.len())]
}

pub(super) fn gcd(mut a: i64, mut b: i64) -> i64 {
    a = a.abs();
    b = b.abs();
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a
}

pub(super) fn lcm(a: i64, b: i64) -> i64 {
    if a == 0 || b == 0 {
        0
    } else {
        (a / gcd(a, b) * b).abs()
    }
}

pub(super) fn signed(b: i64) -> String {
    if b >= 0 {
        format!("+ {b}")
    } else {
        format!("- {}", -b)
    }
}

pub(super) fn pick_names(rng: &mut Rng, n: usize) -> Vec<&'static str> {
    const POOL: [&str; 24] = [
        "Amina", "Biraj", "Chitra", "Dinesh", "Esha", "Farid", "Gita", "Hasan", "Isha", "Jamil",
        "Kavya", "Liam", "Meera", "Nabil", "Omar", "Priya", "Qasim", "Rina", "Sahil", "Tara",
        "Uma", "Vikram", "Wren", "Zoya",
    ];
    let mut pool: Vec<&'static str> = POOL.to_vec();
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        let idx = rng.gen_range(pool.len());
        out.push(pool.remove(idx));
    }
    out
}

pub(super) fn ascii_word(rng: &mut Rng) -> String {
    const PREFIX: [&str; 10] = [
        "mar", "bel", "cor", "dan", "fel", "gar", "lin", "tor", "sol", "ven",
    ];
    const MIDDLE: [&str; 10] = ["a", "e", "i", "o", "an", "er", "in", "or", "al", "en"];
    const SUFFIX: [&str; 8] = ["k", "n", "r", "s", "t", "x", "m", "l"];
    format!(
        "{}{}{}{}",
        PREFIX[rng.gen_range(PREFIX.len())],
        MIDDLE[rng.gen_range(MIDDLE.len())],
        MIDDLE[rng.gen_range(MIDDLE.len())],
        SUFFIX[rng.gen_range(SUFFIX.len())]
    )
}

pub(super) fn int_list(vals: &[i64]) -> String {
    format!(
        "[{}]",
        vals.iter()
            .map(|x| x.to_string())
            .collect::<Vec<_>>()
            .join(", ")
    )
}

pub(super) fn reduced_fraction(num: i64, den: i64) -> String {
    if num == 0 {
        return "0".to_string();
    }
    let sign = if (num < 0) ^ (den < 0) { "-" } else { "" };
    let g = gcd(num, den);
    let n = num.abs() / g;
    let d = den.abs() / g;
    if d == 1 {
        format!("{sign}{n}")
    } else {
        format!("{sign}{n}/{d}")
    }
}

pub(super) fn is_leap_year(y: i64) -> bool {
    y % 4 == 0 && (y % 100 != 0 || y % 400 == 0)
}

pub(super) fn month_length(year: i64, month: usize) -> i64 {
    const LENGTHS: [i64; 12] = [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31];
    if month == 2 && is_leap_year(year) {
        29
    } else {
        LENGTHS[month - 1]
    }
}

pub(super) fn day_of_year(year: i64, month: usize, day: i64) -> i64 {
    let mut n = day;
    for m in 1..month {
        n += month_length(year, m);
    }
    n
}
