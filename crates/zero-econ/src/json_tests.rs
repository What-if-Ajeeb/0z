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
