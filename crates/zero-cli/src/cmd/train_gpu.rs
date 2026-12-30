//! `0z train-gpu` — device-backed training loop (CUDA via `zero-gpu`).
//!
//! Uses the same buffer-based training graph as the CPU parity tests, but maps
//! every op to our own CUDA kernels. Gradient checkpointing is enabled by
//! default (disable with `--no-checkpoint`).

use zero_core::{ModelConfig, Rng};
use zero_model::Weights;
use zero_train::{AdamWConfig, DeviceTrainer, GpuBackend, TokenData};

use super::train::{parse, synthetic_tokens, Args};

const USAGE: &str = "\
usage: 0z train-gpu --config FILE [--data FILE.0zdata] [--steps N] [--seq-len N]
                    [--lr F] [--weight-decay F] [--grad-clip F] [--seed N]
                    [--save FILE.0z] [--log-every N] [--device N]
                    [--no-checkpoint]";

fn run_inner(a: Args) -> i32 {
    let Some(config_path) = &a.config else {
        eprintln!("--config is required\n{USAGE}");
        return 2;
    };
    let cfg_src = match std::fs::read_to_string(config_path) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("cannot read config {config_path}: {e}");
            return 1;
        }
    };
    let cfg = match ModelConfig::from_toml_str(&cfg_src) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("config error: {e}");
            return 1;
        }
    };
    if a.seq_len > cfg.context_len {
        eprintln!("--seq-len {} exceeds model context_len {}", a.seq_len, cfg.context_len);
        return 2;
    }

    let tokens: Vec<u32> = if let Some(path) = &a.data {
        match TokenData::open(path) {
            Ok(d) => {
                if d.tokens.iter().any(|&t| t >= cfg.vocab_size) {
                    eprintln!("data contains token ids >= model vocab_size {}", cfg.vocab_size);
                    return 1;
                }
                d.tokens
            }
            Err(e) => {
                eprintln!("cannot load data {path}: {e}");
                return 1;
            }
        }
    } else {
        synthetic_tokens(cfg.vocab_size, a.seq_len, a.steps)
    };
    if tokens.len() < a.seq_len + 1 {
        eprintln!(
            "not enough tokens: need at least {} (seq_len + 1), have {}",
            a.seq_len + 1,
            tokens.len()
        );
        return 1;
    }

    let be = match GpuBackend::open(a.device) {
        Ok(be) => be,
        Err(e) => {
            eprintln!("cannot open CUDA device {}: {e}", a.device);
            return 1;
        }
    };
    println!(
        "device [{}] {}  (checkpoint={})",
        be.device().info().ordinal,
        be.device().info().name,
        if a.checkpoint { "on" } else { "off" }
    );

    let mut rng = Rng::new(a.seed);
    let weights = Weights::random(&cfg, &mut rng);
    let opt_cfg = AdamWConfig {
        lr: a.lr,
        weight_decay: a.weight_decay,
        grad_clip: a.grad_clip,
        ..AdamWConfig::default()
    };
    let mut trainer =
        match DeviceTrainer::new(be, cfg.clone(), &weights, opt_cfg, a.checkpoint) {
            Ok(t) => t,
            Err(e) => {
                eprintln!("cannot initialize trainer on device: {e}");
                return 1;
            }
        };

    let max_start = tokens.len() - a.seq_len - 1;
    let mut start = 0usize;
    let mut first_loss = None;
    let mut last_loss = 0.0f32;
    let mut last_norm = 0.0f32;

    for step in 1..=a.steps {
        if start > max_start {
            start = 0;
        }
        let input = tokens[start..start + a.seq_len].to_vec();
        let targets = tokens[start + 1..start + 1 + a.seq_len].to_vec();
        start += a.seq_len;
        if start > max_start {
            start = 0;
        }
        let stats = match trainer.train_step(&input, &targets) {
            Ok(s) => s,
            Err(e) => {
                eprintln!("step {step} failed: {e}");
                return 1;
            }
        };
        if first_loss.is_none() {
            first_loss = Some(stats.loss);
        }
        last_loss = stats.loss;
        last_norm = stats.grad_norm;
        if step == 1 || step == a.steps || step % a.log_every == 0 {
            println!(
                "step {step}/{} loss={:.4} grad_norm={:.3} tokens={}",
                a.steps, stats.loss, stats.grad_norm, stats.tokens
            );
        }
    }

    println!(
        "done: steps={} tokens_seen={} first_loss={:.4} last_loss={:.4} grad_norm={:.3}",
        a.steps,
        a.steps as usize * a.seq_len,
        first_loss.unwrap_or(0.0),
        last_loss,
        last_norm
    );

    if let Some(path) = &a.save {
        let host = match trainer.weights_to_host() {
            Ok(w) => w,
            Err(e) => {
                eprintln!("cannot download weights: {e}");
                return 1;
            }
        };
        let writer = host.to_model_writer(&trainer.cfg, &trainer.cfg.to_toml());
        match writer.finish() {
            Ok(bytes) => match std::fs::write(path, bytes) {
                Ok(()) => println!("saved model to {path}"),
                Err(e) => {
                    eprintln!("cannot write {path}: {e}");
                    return 1;
                }
            },
            Err(e) => {
                eprintln!("serialize failed: {e}");
                return 1;
            }
        }
    }
    0
}

pub fn run(args: &[String]) -> i32 {
    let a = match parse(args) {
        Ok(a) => a,
        Err(e) => {
            eprintln!("{e}\n{USAGE}");
            return 2;
        }
    };
    run_inner(a)
}
