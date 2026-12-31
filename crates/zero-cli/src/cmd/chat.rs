//! `0z chat` — interactive REPL over the inference engine.

use std::io::{BufRead, Write};

use zero_tokenizer::{
    decode, encode_chat_prompt_with_thinking, encode_prompt, split_reasoning, ChatMessage, EOS_ID,
    THINK_CLOSE,
};

use super::common::{load_engine, parse_model_args};

const USAGE: &str = "\
usage: 0z chat (--random [--config FILE] | --model FILE.0z) [--vocab FILE]
               [--max-new N] [--temperature F] [--top-k N] [--top-p F] [--seed N]
               [--thinking]";

fn effective_max_new(parsed: usize, args: &[String]) -> usize {
    if args.iter().any(|arg| arg == "--max-new") {
        parsed
    } else {
        48
    }
}

pub fn run(args: &[String]) -> i32 {
    let (mut a, _pos) = match parse_model_args(args) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("{e}\n{USAGE}");
            return 2;
        }
    };
    a.max_new = effective_max_new(a.max_new, args);
    let (mut engine, vocab) = match load_engine(&a) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("{e}\n{USAGE}");
            return 2;
        }
    };

    let eos = if vocab.len() > EOS_ID {
        Some(EOS_ID)
    } else {
        None
    };
    println!("0z chat — random/tiny weights or loaded model. Type 'exit' to quit.");
    println!(
        "(model: vocab={} loops={} blocks={})",
        engine.model.cfg.vocab_size, engine.model.cfg.loops, engine.model.cfg.unique_blocks
    );

    let stdin = std::io::stdin();
    let mut stdout = std::io::stdout();
    loop {
        print!("you> ");
        let _ = stdout.flush();
        let mut line = String::new();
        match stdin.lock().read_line(&mut line) {
            Ok(0) => break,
            Ok(_) => {}
            Err(e) => {
                eprintln!("input error: {e}");
                break;
            }
        }
        let text = line.trim();
        if text.is_empty() {
            continue;
        }
        if text == "exit" || text == "quit" {
            break;
        }
        let (prompt_ids, prefill_open) = if a.thinking {
            let msgs = [ChatMessage::new("user", text)];
            (encode_chat_prompt_with_thinking(&msgs, &vocab, true), true)
        } else {
            (encode_prompt(text, &vocab), false)
        };
        match engine.generate(&prompt_ids, a.max_new, eos, |_| {}) {
            Ok(out) => {
                let reply = decode(&out, &vocab);
                if a.thinking {
                    let parsed = split_reasoning(&reply, prefill_open);
                    if let Some(reasoning) = parsed.reasoning {
                        println!("[thinking] {reasoning}");
                    }
                    if parsed.truncated {
                        println!("[thinking truncated — closing {THINK_CLOSE} tag missing]");
                    }
                    println!("0z> {}", parsed.content);
                } else {
                    println!("0z> {reply}");
                }
            }
            Err(e) => eprintln!("generation failed: {e}"),
        }
    }
    0
}


#[cfg(test)]
mod tests {
    use super::effective_max_new;
    use crate::cmd::common::parse_model_args;

    fn args(items: &[&str]) -> Vec<String> {
        items.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn chat_default_does_not_override_explicit_max_new_64() {
        let args = args(&["--random", "--max-new", "64"]);
        let (a, _) = parse_model_args(&args).unwrap();
        assert_eq!(effective_max_new(a.max_new, &args), 64);
    }

    #[test]
    fn chat_uses_smaller_default_when_max_new_omitted() {
        let args = args(&["--random"]);
        let (a, _) = parse_model_args(&args).unwrap();
        assert_eq!(a.max_new, 64);
        assert_eq!(effective_max_new(a.max_new, &args), 48);
    }
}
