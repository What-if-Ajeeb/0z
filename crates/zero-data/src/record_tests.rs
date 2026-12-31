use super::*;

#[test]
fn roundtrip_empty_and_unicode() {
    for docs in [
        vec![],
        vec!["hello".to_string()],
        vec!["বাংলা".into(), "हिन्दी".into(), "".into()],
    ] {
        let bytes = encode_docs(&docs).unwrap();
        let got: Vec<String> = DocReader::new(bytes.as_slice())
            .unwrap()
            .map(|r| r.unwrap())
            .collect();
        assert_eq!(got, docs);
    }
}

#[test]
fn rejects_bad_magic_and_truncation() {
    assert!(DocReader::new(&b"not a docs file"[..]).is_err());
    let mut bytes = encode_docs(&["hello".to_string()]).unwrap();
    bytes.pop();
    let mut r = DocReader::new(bytes.as_slice()).unwrap();
    assert!(r.next().unwrap().is_err());
}
