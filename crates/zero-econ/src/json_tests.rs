use super::*;

#[test]
fn roundtrip_object_with_unicode_and_escapes() {
    let v = JsonValue::Object(vec![
        (
            "name".into(),
            JsonValue::String("বাংলা \"quoted\"\nline".into()),
        ),
        ("n".into(), JsonValue::Number(12.5)),
        ("zero".into(), JsonValue::Number(0.0)),
        ("flag".into(), JsonValue::Bool(true)),
        (
            "arr".into(),
            JsonValue::Array(vec![
                JsonValue::Null,
                JsonValue::Object(vec![("k".into(), JsonValue::String("v\\x".into()))]),
            ]),
        ),
    ]);
    let s = v.to_json_string();
    let parsed = parse_json(&s).unwrap();
    assert_eq!(
        parsed.get("name").unwrap().as_str(),
        Some("বাংলা \"quoted\"\nline")
    );
    assert_eq!(parsed.get("n").unwrap().as_f64(), Some(12.5));
    assert_eq!(parsed.get("flag").unwrap().as_bool(), Some(true));
    assert_eq!(parsed.get("arr").unwrap().as_array().unwrap().len(), 2);
    assert!(!parse_json("hello").unwrap_err().0.is_empty());
}

#[test]
fn as_u64_rejects_fractional_negative_and_non_finite() {
    assert_eq!(parse_json("12").unwrap().as_u64(), Some(12));
    assert_eq!(parse_json("1.5").unwrap().as_u64(), None);
    assert_eq!(parse_json("-1").unwrap().as_u64(), None);
    assert_eq!(parse_json("1e100").unwrap().as_u64(), None);
    assert_eq!(JsonValue::Number(f64::NAN).as_u64(), None);
    assert_eq!(JsonValue::Number(-0.5).as_u64(), None);
}

#[test]
fn rejects_invalid_numbers() {
    for bad in [
        "-", "--1", "1e", "1e+", "1.", ".5", "01", "-01", "+1", "0x10", "NaN", "Infinity",
        "1e400",
    ] {
        assert!(parse_json(bad).is_err(), "accepted {bad:?}");
    }
    assert_eq!(parse_json("-0.5e2").unwrap().as_f64(), Some(-50.0));
    assert_eq!(parse_json("0").unwrap().as_f64(), Some(0.0));
}

#[test]
fn rejects_raw_control_chars_and_bad_surrogates() {
    assert!(parse_json("\"a\nb\"").is_err());
    assert!(parse_json("\"a\u{0}b\"").is_err());
    assert!(parse_json("\"\\uD800\"").is_err());
    assert!(parse_json("\"\\uDC00\"").is_err());
    assert!(parse_json("\"\\uD800\\u0041\"").is_err());
    assert_eq!(
        parse_json("\"\\uD83D\\uDE00\"").unwrap().as_str(),
        Some("😀")
    );
}

#[test]
fn rejects_excessive_nesting() {
    let depth = MAX_DEPTH + 2;
    let deep = format!("{}0{}", "[".repeat(depth), "]".repeat(depth));
    assert!(parse_json(&deep).is_err());
    let ok = format!("{}0{}", "[".repeat(MAX_DEPTH), "]".repeat(MAX_DEPTH));
    assert!(parse_json(&ok).is_ok());
}
