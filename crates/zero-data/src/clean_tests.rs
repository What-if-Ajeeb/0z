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
