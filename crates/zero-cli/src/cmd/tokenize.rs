//! `0z tokenize` — tokenize text with an existing vocab, a freshly trained
//! vocab, or the byte-level base vocab.

use zero_tokenizer::{decode, encode, BpeTrainer, BpeVocab};

const USAGE: &str =
    "usage: 0z tokenize [--vocab FILE] [--train VOCAB_SIZE] [--save FILE] <text...>";

pub fn run(args: &[String]) -> i32 {
    let mut vocab_path: Option<String> = None;
    let mut train_size: Option<u32> = None;
    let mut save_path: Option<String> = None;
    let mut input_path: Option<String> = None;
    let mut text_parts: Vec<String> = Vec::new();

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--vocab" => {
                let Some(v) = args.get(i + 1) else {
                    eprintln!("missing value for --vocab\n{USAGE}");
                    return 2;
                };
                vocab_path = Some(v.clone());
                i += 2;
            }
            "--train" => {
                let Some(v) = args.get(i + 1) else {
                    eprintln!("missing value for --train\n{USAGE}");
                    return 2;
                };
                match v.parse::<u32>() {
                    Ok(n) => train_size = Some(n),
                    Err(_) => {
                        eprintln!("invalid --train value: {v}");
                        return 2;
                    }
                }
                i += 2;
            }
            "--save" => {
                let Some(v) = args.get(i + 1) else {
                    eprintln!("missing value for --save\n{USAGE}");
                    return 2;
                };
                save_path = Some(v.clone());
                i += 2;
            }
            "--input" => {
                let Some(v) = args.get(i + 1) else {
                    eprintln!("missing value for --input\n{USAGE}");
                    return 2;
                };
                input_path = Some(v.clone());
                i += 2;
            }
            other if other.starts_with("--") => {
                eprintln!("unknown flag: {other}\n{USAGE}");
                return 2;
            }
            other => {
                text_parts.push(other.to_string());
                i += 1;
            }
        }
    }

    if let Some(path) = &input_path {
        match std::fs::read_to_string(path) {
            Ok(s) => text_parts.push(s),
            Err(e) => {
                eprintln!("cannot read {path}: {e}");
                return 1;
            }
        }
    }
    if text_parts.is_empty() {
        eprintln!("{USAGE}");
        return 2;
    }
    let text = text_parts.join(" ");

    let vocab: BpeVocab = if let Some(path) = &vocab_path {
        match BpeVocab::load(path) {
            Ok(v) => v,
            Err(e) => {
                eprintln!("vocab load failed: {e}");
                return 1;
            }
        }
    } else if let Some(n) = train_size {
        let mut trainer = BpeTrainer::new(n);
        trainer.feed(&text);
        trainer.train()
    } else {
        BpeVocab::base()
    };

    if let Some(path) = &save_path {
        if let Err(e) = vocab.save(path) {
            eprintln!("vocab save failed: {e}");
            return 1;
        }
        eprintln!("saved vocab ({} tokens) to {path}", vocab.len());
    }

    let ids = encode(&text, &vocab);
    let back = decode(&ids, &vocab);
    println!("vocab_size: {}", vocab.len());
    println!("text: {text}");
    println!("tokens: {ids:?}");
    println!("count: {}", ids.len());
    println!("decoded: {back}");
    if back != zero_tokenizer::normalize(&text) {
        eprintln!("roundtrip mismatch!");
        return 1;
    }
    0
}
