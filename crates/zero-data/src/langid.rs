//! Script detection and lightweight language identification.
//!
//! Target corpus languages are English, Bangla and Hindi/Devanagari, plus
//! permissively licensed code. This module uses deterministic Unicode range
//! counting (no third-party crates) and a simple code-marker heuristic.

/// Detected document language.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Language {
    English,
    Bangla,
    Hindi,
    Code,
    Other,
}

impl Language {
    pub fn as_str(self) -> &'static str {
        match self {
            Language::English => "en",
            Language::Bangla => "bn",
            Language::Hindi => "hi",
            Language::Code => "code",
            Language::Other => "other",
        }
    }

    pub fn parse(s: &str) -> Option<Language> {
        match s.trim().to_ascii_lowercase().as_str() {
            "en" | "english" => Some(Language::English),
            "bn" | "bangla" | "bengali" => Some(Language::Bangla),
            "hi" | "hindi" | "devanagari" => Some(Language::Hindi),
            "code" | "programming" => Some(Language::Code),
            "other" => Some(Language::Other),
            _ => None,
        }
    }
}

/// Character class counts for a piece of text.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ScriptStats {
    pub latin: usize,
    pub bengali: usize,
    pub devanagari: usize,
    pub other_letters: usize,
    pub digits: usize,
    pub code_markers: usize,
    pub whitespace: usize,
    pub other: usize,
}

impl ScriptStats {
    pub fn letters(&self) -> usize {
        self.latin + self.bengali + self.devanagari + self.other_letters
    }
}

pub fn is_bengali(c: char) -> bool {
    ('\u{0980}'..='\u{09FF}').contains(&c)
}

pub fn is_devanagari(c: char) -> bool {
    ('\u{0900}'..='\u{097F}').contains(&c)
}

/// Characters that strongly suggest program source code.
pub fn is_code_marker(c: char) -> bool {
    matches!(
        c,
        '{' | '}'
            | '['
            | ']'
            | '('
            | ')'
            | ';'
            | '='
            | '<'
            | '>'
            | '_'
            | '\\'
            | '|'
            | '&'
            | '#'
            | '`'
            | '@'
            | '$'
    )
}

pub fn script_stats(text: &str) -> ScriptStats {
    let mut s = ScriptStats::default();
    for c in text.chars() {
        if c.is_ascii_alphabetic() {
            s.latin += 1;
        } else if is_bengali(c) {
            if c.is_alphabetic() || is_bengali_mark(c) {
                s.bengali += 1;
            } else {
                s.other += 1;
            }
        } else if is_devanagari(c) {
            if c.is_alphabetic() || is_devanagari_mark(c) {
                s.devanagari += 1;
            } else {
                s.other += 1;
            }
        } else if c.is_alphabetic() {
            s.other_letters += 1;
        } else if c.is_numeric() {
            s.digits += 1;
        } else if is_code_marker(c) {
            s.code_markers += 1;
        } else if c.is_whitespace() {
            s.whitespace += 1;
        } else {
            s.other += 1;
        }
    }
    s
}

fn is_bengali_mark(c: char) -> bool {
    matches!(c as u32, 0x09BC..=0x09CD | 0x09BE..=0x09D7 | 0x09E2..=0x09E3)
}

fn is_devanagari_mark(c: char) -> bool {
    matches!(c as u32, 0x093A..=0x094D | 0x0951..=0x0957 | 0x0962..=0x0963)
}

/// Identify the dominant language / content type of a document.
///
/// A document with at least 25% Bangla or Devanagari letters is classified as
/// Bangla/Hindi respectively (the larger share wins). Latin-script text with
/// a high density of code markers is classified as `Code`, otherwise `English`.
pub fn detect_language(text: &str) -> Language {
    let s = script_stats(text);
    let letters = s.letters();
    if letters == 0 {
        return Language::Other;
    }
    let bengali_share = s.bengali as f32 / letters as f32;
    let dev_share = s.devanagari as f32 / letters as f32;
    if bengali_share >= 0.25 || dev_share >= 0.25 {
        return if s.bengali >= s.devanagari {
            Language::Bangla
        } else {
            Language::Hindi
        };
    }
    let total_non_ws = letters + s.digits + s.code_markers + s.other;
    let marker_density = if total_non_ws == 0 {
        0.0
    } else {
        s.code_markers as f32 / total_non_ws as f32
    };
    if s.latin > 0 && s.code_markers >= 2 && marker_density >= 0.05 {
        return Language::Code;
    }
    if s.latin as f32 / letters as f32 >= 0.5 {
        return Language::English;
    }
    Language::Other
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detects_scripts_and_languages() {
        assert_eq!(
            detect_language("The quick brown fox jumps over the lazy dog."),
            Language::English
        );
        assert_eq!(
            detect_language("আমি বাংলায় গান গাই, এটি একটি পরীক্ষা।"),
            Language::Bangla
        );
        assert_eq!(
            detect_language("यह हिन्दी में लिखा हुआ एक वाक्य है।"),
            Language::Hindi
        );
        assert_eq!(
            detect_language("fn main() { let x = foo(1, 2); println!(\"{}\", x); }"),
            Language::Code
        );
        assert_eq!(detect_language("12345 ..."), Language::Other);
        assert_eq!(detect_language(""), Language::Other);
    }

    #[test]
    fn mixed_script_picks_dominant() {
        let s = "English words with some বাংলা শব্দ and more English text here.";
        assert_eq!(detect_language(s), Language::English);
        let s2 = "বাংলা লেখা প্রধান অংশ এখানে আছে এবং কিছু English words mixed in.";
        assert_eq!(detect_language(s2), Language::Bangla);
    }

    #[test]
    fn language_codes_roundtrip() {
        for l in [
            Language::English,
            Language::Bangla,
            Language::Hindi,
            Language::Code,
            Language::Other,
        ] {
            assert_eq!(Language::parse(l.as_str()), Some(l));
        }
        assert_eq!(Language::parse("xx"), None);
    }
}
