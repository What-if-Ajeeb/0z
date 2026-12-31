//! `0z bench` — measure single-stream prefill/decode throughput and write a
//! JSON benchmark report for `0z econ`.

use zero_econ::BenchReport;

use super::common::{load_engine, ModelArgs};
use super::train::atomic_write;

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
        let val = |i: &mut usize| -> Result<String, String> {
            *i += 1;
            args.get(*i)
                .cloned()
                .ok_or_else(|| format!("missing value for {flag}"))
        };
        match flag {
            "--model" => match val(&mut i) {
                Ok(v) => a.model = Some(v),
                Err(e) => return fail(&e),
            },
            "--vocab" => match val(&mut i) {
                Ok(v) => a.vocab = Some(v),
                Err(e) => return fail(&e),
            },
            "--random" => a.random = true,
            "--config" => match val(&mut i) {
                Ok(v) => a.config = v,
                Err(e) => return fail(&e),
            },
            "--seed" => match val(&mut i)
                .and_then(|v| v.parse().map_err(|_| "invalid --seed".to_string()))
            {
                Ok(v) => a.seed = v,
                Err(e) => return fail(&e),
            },
            "--prompt-tokens" => match val(&mut i).and_then(|v| {
                v.parse()
                    .ok()
                    .filter(|&n| n > 0)
                    .ok_or_else(|| "invalid --prompt-tokens".to_string())
            }) {
                Ok(v) => prompt_tokens = v,
                Err(e) => return fail(&e),
            },
            "--decode-tokens" => match val(&mut i).and_then(|v| {
                v.parse()
                    .ok()
                    .filter(|&n| n > 0)
                    .ok_or_else(|| "invalid --decode-tokens".to_string())
            }) {
                Ok(v) => decode_tokens = v,
                Err(e) => return fail(&e),
            },
            "--out" => match val(&mut i) {
                Ok(v) => out = Some(v),
                Err(e) => return fail(&e),
            },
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
    let report = match BenchReport::run(&mut engine, prompt_tokens, decode_tokens) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("benchmark failed: {e}");
            return 1;
        }
    };
    let json = report.to_json().to_json_string();
    if let Some(path) = &out {
        let contents = format!("{json}\n");
        if let Err(e) = atomic_write(path, contents.as_bytes()) {
            eprintln!("cannot write {path}: {e}");
            return 1;
        }
        println!("bench: wrote {path}");
    }
    println!("{json}");
    0
}
