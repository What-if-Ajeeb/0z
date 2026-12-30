use zero_tokenizer::{
    decode, encode, encode_with_specials, normalize, BpeTrainer, BpeVocab, BOS_ID, EOS_ID,
    FIRST_MERGE_ID,
};

const CORPUS: &[&str] = &[
    "hello world, hello 0z!",
    "the quick brown fox jumps over the lazy dog",
    "আমি 0z, একটি সিন্থেটিক ইন্টেলিজেন্স",
    "বাংলা ভাষা সুন্দর, বাংলা লিপি সমৃদ্ধ",
    "नमस्ते दुनिया, यह हिंदी है",
    "देवनागरी लिपि और हिंदी भाषा",
];

#[test]
fn normalize_whitespace() {
    assert_eq!(normalize("  a\t b\r\nc  "), "a b c");
    assert_eq!(normalize("বাংলা   ভাষা"), "বাংলা ভাষা");
    // Combining marks must be preserved.
    let s = "क्षत्रिय";
    assert_eq!(normalize(s), s);
}

#[test]
fn train_and_roundtrip_multilingual() {
    let mut t = BpeTrainer::new(320);
    for line in CORPUS {
        t.feed(line);
    }
    let vocab = t.train();
    assert!(vocab.len() > FIRST_MERGE_ID);
    assert!(vocab.len() <= 320);
    assert_eq!(vocab.len(), FIRST_MERGE_ID + vocab.merges().len() as u32);

    for line in CORPUS {
        let ids = encode(line, &vocab);
        assert!(!ids.is_empty());
        assert!(ids.iter().all(|&id| id >= FIRST_MERGE_ID || id < 256));
        let back = decode(&ids, &vocab);
        assert_eq!(back, normalize(line), "roundtrip failed for {line:?}");
    }
}

#[test]
fn merges_compress_common_words() {
    let mut t = BpeTrainer::new(300);
    for line in CORPUS {
        t.feed(line);
    }
    let vocab = t.train();
    let raw_len = normalize(&CORPUS[0]).len();
    let ids = encode(CORPUS[0], &vocab);
    assert!(ids.len() < raw_len, "expected compression: {} >= {}", ids.len(), raw_len);
}

#[test]
fn special_tokens_wrap() {
    let mut t = BpeTrainer::new(280);
    for line in CORPUS {
        t.feed(line);
    }
    let vocab = t.train();
    let mut ids = encode_with_specials("hello", &vocab);
    assert_eq!(ids.first(), Some(&BOS_ID));
    assert_eq!(ids.pop(), Some(EOS_ID));
}

#[test]
fn vocab_serialization_roundtrip() {
    let mut t = BpeTrainer::new(300);
    for line in CORPUS {
        t.feed(line);
    }
    let vocab = t.train();
    let bytes = vocab.to_bytes();
    let loaded = BpeVocab::from_bytes(&bytes).unwrap();
    assert_eq!(loaded.len(), vocab.len());
    assert_eq!(loaded.merges(), vocab.merges());
    assert_eq!(encode("বাংলা ভাষা", &loaded), encode("বাংলা ভাষা", &vocab));
    assert_eq!(decode(&encode("hello world", &loaded), &loaded), "hello world");
}
