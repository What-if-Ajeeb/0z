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
