use zero_tokenizer::{
    decode, encode, encode_with_specials, normalize, BpeTrainer, BpeVocab, TokenizerError, BOS_ID,
    EOS_ID, FIRST_MERGE_ID,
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
    assert_eq!(normalize("  a\t b\r\nc  "), "a b\nc");
    assert_eq!(normalize("বাংলা   ভাষা"), "বাংলা ভাষা");
    // Newlines and code indentation are preserved; leading tabs become 4 spaces.
    assert_eq!(
        normalize("def f():\n\tif x:\n\t\treturn 1  \n\n    y  = 2"),
        "def f():\n    if x:\n        return 1\n\n    y = 2"
    );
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
fn roundtrip_preserves_code_layout_and_scripts() {
    let samples = [
        "def div(a, b):\n    if b == 0:\n        return None\n    return a / b",
        "user: hi\nassistant: হ্যালো!\nuser: नमस्ते\nassistant: नमस्ते!",
    ];
    let mut t = BpeTrainer::new(360);
    for s in samples {
        t.feed(s);
    }
    // Also feed each line so the BPE trainer sees the script vocabulary.
    for line in CORPUS {
        t.feed(line);
    }
    let vocab = t.train();
    for s in samples {
        let ids = encode(s, &vocab);
        let back = decode(&ids, &vocab);
        assert_eq!(back, s);
        assert!(!back.contains('\u{FFFD}'), "replacement char in {back:?}");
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
fn malformed_vocab_files_are_rejected() {
    let base = BpeVocab::base().to_bytes();
    // Trailing bytes after the last merge.
    let mut trailing = base.clone();
    trailing.push(0);
    assert!(matches!(
        BpeVocab::from_bytes(&trailing),
        Err(TokenizerError::InvalidFormat(_))
    ));
    // Inconsistent vocab_size / merge_count layout.
    let mut wrong_layout = base.clone();
    wrong_layout[12..16].copy_from_slice(&u32::MAX.to_le_bytes());
    assert!(matches!(
        BpeVocab::from_bytes(&wrong_layout),
        Err(TokenizerError::InvalidFormat(_))
    ));
    // Merge referencing a token id that does not exist yet.
    let mut future_ref = base.clone();
    let n = future_ref.len();
    future_ref[n - 8..n - 4].copy_from_slice(&u32::MAX.to_le_bytes());
    assert!(matches!(
        BpeVocab::from_bytes(&future_ref),
        Err(TokenizerError::InvalidFormat(_))
    ));
    // Huge token length prefix must not allocate or panic.
    let mut huge_len = base.clone();
    huge_len[20..24].copy_from_slice(&u32::MAX.to_le_bytes());
    assert!(matches!(
        BpeVocab::from_bytes(&huge_len),
        Err(TokenizerError::InvalidFormat(_))
    ));
    // Truncated token / merge section.
    assert!(matches!(
        BpeVocab::from_bytes(&base[..base.len() / 2]),
        Err(TokenizerError::InvalidFormat(_))
    ));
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
