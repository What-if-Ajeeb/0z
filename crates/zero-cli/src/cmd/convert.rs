//! `0z convert` — create a `.0z` file from random weights (for pipeline tests).

use zero_core::{ModelConfig, Rng};
use zero_model::Weights;

use super::train::atomic_write;

const USAGE: &str = "usage: 0z convert --random --config FILE --out FILE.0z [--seed N]";

pub fn run(args: &[String]) -> i32 {
    let mut random = false;
    let mut config: Option<String> = None;
    let mut out: Option<String> = None;
    let mut seed: u64 = 42;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--random" => {
                random = true;
                i += 1;
            }
            "--config" => {
                config = args.get(i + 1).cloned();
                i += 2;
            }
            "--out" => {
                out = args.get(i + 1).cloned();
                i += 2;
            }
            "--seed" => {
                match args.get(i + 1).and_then(|v| v.parse::<u64>().ok()) {
                    Some(s) => seed = s,
                    None => {
                        eprintln!("invalid --seed\n{USAGE}");
                        return 2;
                    }
                }
                i += 2;
            }
            other => {
                eprintln!("unknown argument: {other}\n{USAGE}");
                return 2;
            }
        }
    }

    let (Some(config_path), Some(out_path)) = (config, out) else {
        eprintln!("{USAGE}");
        return 2;
    };
    if !random {
        eprintln!("{USAGE}");
        return 2;
    }

    let src = match std::fs::read_to_string(&config_path) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("cannot read config {config_path}: {e}");
            return 1;
        }
    };
    let cfg = match ModelConfig::from_toml_str(&src) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("config error: {e}");
            return 1;
        }
    };
    let mut rng = Rng::new(seed);
    let weights = Weights::random(&cfg, &mut rng);
    let bytes = match weights.to_model_writer(&cfg, &cfg.to_toml()).finish() {
        Ok(b) => b,
        Err(e) => {
            eprintln!("serialize failed: {e}");
            return 1;
        }
    };
    match atomic_write(&out_path, &bytes) {
        Ok(()) => {
            println!("wrote random model to {out_path} (config: {config_path})");
            0
        }
        Err(e) => {
            eprintln!("write failed: {e}");
            1
        }
    }
}
