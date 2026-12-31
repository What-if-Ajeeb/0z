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
        assert!(ids.iter().all(|&id| !(256..FIRST_MERGE_ID).contains(&id)));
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
    let raw_len = normalize(CORPUS[0]).len();
    let ids = encode(CORPUS[0], &vocab);
    assert!(
        ids.len() < raw_len,
        "expected compression: {} >= {}",
        ids.len(),
        raw_len
    );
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
    assert_eq!(
        decode(&encode("hello world", &loaded), &loaded),
        "hello world"
    );
}

#[test]
fn normalize_marked_matches_normalize_and_preserves_marks() {
    use zero_tokenizer::normalize::normalize_marked;
    let samples = [
        "  a\t b\r\nc  ",
        "বাংলা   ভাষা",
        "def f():\n\tif x:\n\t\treturn 1  \n\n    y  = 2",
        "user: hi\nassistant: Hello!\nuser: नमस्ते\nassistant: नमस्ते!",
    ];
    for s in samples {
        let (norm, marks) = normalize_marked(s, &vec![false; s.len()]);
        assert_eq!(norm, normalize(s), "normalize_marked drift for {s:?}");
        assert!(marks.iter().all(|&m| !m));
    }
    // Mark a reply span (including its newline/code indentation) and check the
    // normalized output keeps marks on those bytes only.
    let s = "user: q\nassistant: line1\n\tline2";
    let reply_start = s.find(" line1").unwrap() + 1;
    let mut marks = vec![false; s.len()];
    marks[reply_start..].fill(true);
    let (norm, nm) = normalize_marked(s, &marks);
    assert_eq!(norm, normalize(s));
    let out_reply = norm.find("line1").unwrap();
    assert!(nm[out_reply..].iter().all(|&m| m));
    let q_end = norm.find(" q").unwrap() + 2;
    assert!(nm[..q_end].iter().all(|&m| !m));

    // Mismatched mark lengths must not panic, and long leading whitespace is
    // trimmed without quadratic behavior.
    let (norm, nm) = normalize_marked("  hello", &[true]);
    assert_eq!(norm, "hello");
    assert_eq!(nm, vec![false; 5]);
    let long = format!("{}hello", " ".repeat(100_000));
    let (norm, _) = normalize_marked(&long, &vec![false; long.len()]);
    assert_eq!(norm, "hello");
}

#[test]
fn chat_template_prompt_and_sft_mask_match_serving() {
    use zero_tokenizer::{
        chat_prompt_text, chat_sft_text, encode_chat_prompt, encode_chat_sft, encode_marked,
        encode_prompt, ChatMessage,
    };
    let mut t = BpeTrainer::new(340);
    for s in [
        "user: Hi\nassistant: Hello! I am 0z.",
        "user: कैसे हो?\nassistant: मैं ठीक हूँ!",
        "user: write code\nassistant: ```rust\nfn add(a: i32, b: i32) -> i32 {\n    a + b\n}\n```",
    ] {
        t.feed(s);
    }
    for line in CORPUS {
        t.feed(line);
    }
    let vocab = t.train();

    let one_turn = vec![
        ChatMessage::new("user", "write code"),
        ChatMessage::new(
            "assistant",
            "```rust\nfn add(a: i32, b: i32) -> i32 {\n    a + b\n}\n```",
        ),
    ];
    let prompt_msgs = &one_turn[..1];
    assert_eq!(
        chat_prompt_text(prompt_msgs),
        "user: write code\nassistant:"
    );
    assert_eq!(
        encode_chat_prompt(prompt_msgs, &vocab),
        encode_prompt(&chat_prompt_text(prompt_msgs), &vocab)
    );
    assert_eq!(
        chat_sft_text(&one_turn),
        "user: write code\nassistant: ```rust\nfn add(a: i32, b: i32) -> i32 {\n    a + b\n}\n```"
    );

    let (tokens, mask) = encode_chat_sft(&one_turn, &vocab).unwrap();
    assert_eq!(tokens.len(), mask.len());
    assert_eq!(tokens[0], BOS_ID);
    assert_eq!(*tokens.last().unwrap(), EOS_ID);
    assert_eq!(*mask.last().unwrap(), 1.0);

    // Prompt prefix is byte-for-byte identical to serving prompt encoding, and
    // every prompt token is masked out of the loss.
    let prompt = encode_chat_prompt(prompt_msgs, &vocab);
    assert_eq!(&tokens[..prompt.len()], prompt.as_slice());
    assert!(mask[..prompt.len()].iter().all(|&m| m == 0.0));
    assert!(mask[prompt.len()..].iter().all(|&m| m == 1.0));

    // Token stream equals encoding the full normalized conversation plus EOS.
    let body: Vec<u32> = tokens[1..tokens.len() - 1].to_vec();
    assert_eq!(decode(&body, &vocab), normalize(&chat_sft_text(&one_turn)));

    // Multi-turn: only assistant content spans are supervised.
    let multi = vec![
        ChatMessage::new("user", "Hi"),
        ChatMessage::new("assistant", "Hello!"),
        ChatMessage::new("user", "नमस्ते"),
        ChatMessage::new("assistant", "नमस्ते!"),
    ];
    let (mt, mm) = encode_chat_sft(&multi, &vocab).unwrap();
    assert_eq!(mt.len(), mm.len());
    let text = chat_sft_text(&multi);
    assert_eq!(decode(&mt[1..mt.len() - 1], &vocab), normalize(&text));
    // Find a prompt-only token (the first user message) and check mask is 0.
    let (_, marked) = encode_marked(&text, &vec![false; text.len()], &vocab);
    let _ = marked;
    assert_eq!(mm[0], 0.0);
    assert!(mm.iter().filter(|&&m| m == 1.0).count() >= 4);

    // Invalid examples are rejected.
    assert!(encode_chat_sft(&[ChatMessage::new("user", "hi")], &vocab).is_err());
    assert!(encode_chat_sft(
        &[
            ChatMessage::new("user", "hi"),
            ChatMessage::new("assistant", "  ")
        ],
        &vocab
    )
    .is_err());
}

#[test]
fn reasoning_chat_template_masks_prefix_and_supervises_trace() {
    use zero_tokenizer::{
        chat_prompt_text_with_thinking, chat_sft_text, encode_chat_prompt_with_thinking,
        encode_chat_sft, ChatMessage,
    };
    let mut t = BpeTrainer::new(360);
    for s in [
        "user: What is 6 * 7?\nassistant: <think>\n6 * 7 = 42\n</think>\n\n42",
        "user: hi\nassistant: <think>\nthinking\n</think>\n\nhello",
    ] {
        t.feed(s);
    }
    for line in CORPUS {
        t.feed(line);
    }
    let vocab = t.train();

    let conv = vec![
        ChatMessage::new("user", "What is 6 * 7?"),
        ChatMessage::with_reasoning("assistant", "42", "6 * 7 = 42"),
    ];
    assert_eq!(
        chat_prompt_text_with_thinking(&conv[..1], true),
        "user: What is 6 * 7?\nassistant: <think>"
    );
    assert_eq!(
        chat_sft_text(&conv),
        "user: What is 6 * 7?\nassistant: <think>\n6 * 7 = 42\n</think>\n\n42"
    );

    let (tokens, mask) = encode_chat_sft(&conv, &vocab).unwrap();
    assert_eq!(tokens.len(), mask.len());
    let prompt = encode_chat_prompt_with_thinking(&conv[..1], &vocab, true);
    assert_eq!(&tokens[..prompt.len()], prompt.as_slice());
    assert!(mask[..prompt.len()].iter().all(|&m| m == 0.0));
    assert!(mask[prompt.len()..].iter().all(|&m| m == 1.0));
    assert_eq!(tokens[0], BOS_ID);
    assert_eq!(*tokens.last().unwrap(), EOS_ID);
    let body: Vec<u32> = tokens[1..tokens.len() - 1].to_vec();
    assert_eq!(decode(&body, &vocab), normalize(&chat_sft_text(&conv)));
}

#[test]
fn reasoning_split_and_stream_parity() {
    use zero_tokenizer::{split_reasoning, ReasoningStream, THINK_CLOSE, THINK_OPEN};

    let full = format!("{THINK_OPEN}\nstep 1\nstep 2\n{THINK_CLOSE}\n\nanswer\n");
    let parsed = split_reasoning(&full, false);
    assert_eq!(parsed.reasoning, Some("step 1\nstep 2"));
    assert_eq!(parsed.content, "answer\n");
    assert!(!parsed.truncated);
    let full_reasoning = parsed.reasoning.unwrap().to_string();
    let full_content = parsed.content.to_string();

    // Prefilled opening tag: generated text starts inside the block.
    let prefilled = "still thinking";
    let parsed = split_reasoning(prefilled, true);
    assert_eq!(parsed.reasoning, Some("still thinking"));
    assert_eq!(parsed.content, "");
    assert!(parsed.truncated);

    // No tag, or literal tag not at the start, stays user-visible content.
    let plain = "2 + 2 = 4";
    assert_eq!(split_reasoning(plain, false).content, plain);
    assert!(split_reasoning(plain, false).reasoning.is_none());
    let literal = format!("code example: {THINK_OPEN}not hidden");
    let parsed_literal = split_reasoning(&literal, false);
    assert!(parsed_literal.reasoning.is_none());
    assert_eq!(parsed_literal.content, literal);
    assert!(!parsed_literal.truncated);

    let stream_all = |frags: &[&str], prefill: bool| -> (String, String) {
        let mut s = ReasoningStream::new(prefill);
        let mut reasoning = String::new();
        let mut content = String::new();
        for frag in frags {
            let (r, c) = s.push(frag);
            reasoning.push_str(&r);
            content.push_str(&c);
        }
        let (r, c) = s.finish();
        reasoning.push_str(&r);
        content.push_str(&c);
        (reasoning, content)
    };

    // Tags split across multiple token fragments.
    let (r, c) = stream_all(
        &["<thi", "nk>\nstep 1\n", "step 2\n</thi", "nk>\n\nanswer\n"],
        false,
    );
    assert_eq!(r, "step 1\nstep 2");
    assert_eq!(c, "answer\n");
    assert_eq!((r, c), (full_reasoning, full_content));

    // Prefilled mode + closed vs unclosed block flush.
    let stream_truncated = |frags: &[&str], prefill: bool| -> (String, String, bool) {
        let mut s = ReasoningStream::new(prefill);
        let mut reasoning = String::new();
        let mut content = String::new();
        for frag in frags {
            let (r, c) = s.push(frag);
            reasoning.push_str(&r);
            content.push_str(&c);
        }
        let (r, c) = s.finish();
        reasoning.push_str(&r);
        content.push_str(&c);
        (reasoning, content, s.truncated())
    };
    let (r, c, truncated) = stream_truncated(&["\nstep 1\n", "</thi", "nk>\n\nanswer"], true);
    assert_eq!(r, "step 1");
    assert_eq!(c, "answer");
    assert!(!truncated);
    let (r, c, truncated) = stream_truncated(&["still ", "thinking"], true);
    assert_eq!(r, "still thinking");
    assert_eq!(c, "");
    assert!(truncated);

    // Plain content and literal tags pass through unchanged.
    let plain_frags = ["hello ", "<thi", "s is literal"];
    let (r, c) = stream_all(&plain_frags, false);
    assert_eq!(r, "");
    assert_eq!(c, plain_frags.concat());
}
