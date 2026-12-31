//! `0z bench` — measure single-stream prefill/decode throughput and write a
//! JSON benchmark report for `0z econ`.

use zero_econ::BenchReport;
use zero_infer::Engine;

use super::common::{load_engine, ModelArgs};

const USAGE: &str = "\
usage: 0z bench (--random [--config FILE] | --model FILE.0z) [--vocab FILE]
                [--seed N] [--prompt-tokens N] [--decode-tokens N] [--out FILE.json]";

pub fn run(args: &[String]) -> i32 {
    let mut a = ModelArgs::default();
    let mut prompt_tokens = 32usize;
    let mut decode_tokens = 16usize;
    let mut out: Option<String> = None;
    let fail = |msg: &str| -> i32 {
        eprintln!("{msg}\n{USAGE}");
        2
    };
    let mut i = 0;
    while i < args.len() {
        let flag = args[i].as_str();
        let val = |i: &mut usize| -> String {
            *i += 1;
            if *i >= args.len() {
                eprintln!("missing value for {flag}\n{USAGE}");
                std::process::exit(2);
            }
            args[*i].clone()
        };
        match flag {
            "--model" => a.model = Some(val(&mut i)),
            "--vocab" => a.vocab = Some(val(&mut i)),
            "--random" => a.random = true,
            "--config" => a.config = val(&mut i),
            "--seed" => {
                a.seed = match val(&mut i).parse() {
                    Ok(v) => v,
                    Err(_) => return fail("invalid --seed"),
                }
            }
            "--prompt-tokens" => {
                prompt_tokens = match val(&mut i).parse() {
                    Ok(v) if v > 0 => v,
                    _ => return fail("invalid --prompt-tokens"),
                };
            }
            "--decode-tokens" => {
                decode_tokens = match val(&mut i).parse() {
                    Ok(v) if v > 0 => v,
                    _ => return fail("invalid --decode-tokens"),
                };
            }
            "--out" => out = Some(val(&mut i)),
            "-h" | "--help" => {
                eprintln!("{USAGE}");
                return 0;
            }
            other => return fail(&format!("unknown argument: {other}")),
        }
        i += 1;
    }

    let (mut engine, _) = match load_engine(&a) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("{e}\n{USAGE}");
            return 2;
        }
    };
    // Verify timings against the engine's own model config.
    let report = match BenchReport::run(&mut engine, prompt_tokens, decode_tokens) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("benchmark failed: {e}");
            return 1;
        }
    };
    let json = report.to_json().to_json_string();
    if let Some(path) = &out {
        if let Err(e) = std::fs::write(path, format!("{json}\n")) {
            eprintln!("cannot write {path}: {e}");
            return 1;
        }
        println!("bench: wrote {path}");
    }
    println!("{json}");
    0
}

/// Keep `Engine` referenced so the import is clearly used for API clarity.
#[allow(dead_code)]
fn _engine_type_check(_: &Engine) {}
