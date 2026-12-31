//! `0z generate` — raw completion with a real `.0z` model or a random tiny model.

use zero_tokenizer::{decode, encode_prompt, EOS_ID};

use super::common::{load_engine, parse_model_args};

const USAGE: &str = "\
usage: 0z generate (--random [--config FILE] | --model FILE.0z) [--vocab FILE]
                   [--prompt TEXT] [--max-new N] [--temperature F] [--top-k N]
                   [--top-p F] [--seed N]";

pub fn run(args: &[String]) -> i32 {
    let (a, pos) = match parse_model_args(args) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("{e}\n{USAGE}");
            return 2;
        }
    };

    if a.thinking {
        eprintln!("--thinking is only supported by `0z chat`\n{USAGE}");
        return 2;
    }

    let prompt = a.prompt.clone().unwrap_or_else(|| {
        if pos.is_empty() {
            "hello".to_string()
        } else {
            pos.join(" ")
        }
    });
    let (mut engine, vocab) = match load_engine(&a) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("{e}\n{USAGE}");
            return 2;
        }
    };

    let prompt_ids = encode_prompt(&prompt, &vocab);
    let eos = if vocab.len() > EOS_ID {
        Some(EOS_ID)
    } else {
        None
    };
    let out = match engine.generate(&prompt_ids, a.max_new, eos, |_| {}) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("generation failed: {e}");
            return 1;
        }
    };
    let reply = decode(&out, &vocab);
    println!("prompt: {prompt}");
    println!("generated ids: {out:?}");
    println!("reply: {reply}");
    0
}
