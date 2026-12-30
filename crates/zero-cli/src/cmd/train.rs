//! `0z train` — CPU reference training loop (P2): forward + backward + AdamW.
//!
//! With `--data FILE.0zdata` it trains on a tokenized shard; without `--data`
//! it uses a small synthetic repeating token pattern (useful as a smoke test).

use zero_core::{ModelConfig, Rng};
use zero_format::ModelFile;
use zero_model::Weights;
use zero_train::{AdamWConfig, TokenData, Trainer};

const USAGE: &str = "\
usage: 0z train --config FILE [--data FILE.0zdata] [--steps N] [--seq-len N]
                [--lr F] [--weight-decay F] [--grad-clip F] [--seed N]
                [--resume FILE.0z] [--save FILE.0z] [--save-every N] [--log-every N]
                [--by-doc] [--stride N]";

pub(crate) struct Args {
    pub(crate) config: Option<String>,
    pub(crate) data: Option<String>,
    pub(crate) steps: u64,
    pub(crate) seq_len: usize,
    pub(crate) stride: usize,
    pub(crate) by_doc: bool,
    pub(crate) lr: f32,
    pub(crate) weight_decay: f32,
    pub(crate) grad_clip: f32,
    pub(crate) seed: u64,
    pub(crate) save: Option<String>,
    pub(crate) save_every: u64,
    pub(crate) resume: Option<String>,
    pub(crate) log_every: u64,
    pub(crate) device: usize,
    pub(crate) checkpoint: bool,
}

impl Default for Args {
    fn default() -> Self {
        Args {
            config: None,
            data: None,
            steps: 10,
            seq_len: 16,
            stride: 0,
            by_doc: false,
            lr: 3e-4,
            weight_decay: 0.1,
            grad_clip: 1.0,
            seed: 42,
            save: None,
            save_every: 0,
            resume: None,
            log_every: 1,
            device: 0,
            checkpoint: true,
        }
    }
}

fn value<'a>(args: &'a [String], i: &mut usize, flag: &str) -> Result<&'a String, String> {
    let v = args.get(*i + 1).ok_or_else(|| format!("missing value for {flag}"))?;
    *i += 2;
    Ok(v)
}

pub(crate) fn parse(args: &[String]) -> Result<Args, String> {
    let mut a = Args::default();
    let mut i = 0;
    while i < args.len() {
        let flag = args[i].as_str();
        match flag {
            "--config" => a.config = Some(value(args, &mut i, flag)?.clone()),
            "--data" => a.data = Some(value(args, &mut i, flag)?.clone()),
            "--steps" => {
                a.steps = value(args, &mut i, flag)?
                    .parse()
                    .map_err(|_| format!("invalid value for {flag}"))?;
            }
            "--seq-len" => {
                a.seq_len = value(args, &mut i, flag)?
                    .parse()
                    .map_err(|_| format!("invalid value for {flag}"))?;
            }
            "--stride" => {
                a.stride = value(args, &mut i, flag)?
                    .parse()
                    .map_err(|_| format!("invalid value for {flag}"))?;
            }
            "--by-doc" => {
                a.by_doc = true;
                i += 1;
            }
            "--lr" => {
                a.lr = value(args, &mut i, flag)?
                    .parse()
                    .map_err(|_| format!("invalid value for {flag}"))?;
            }
            "--weight-decay" => {
                a.weight_decay = value(args, &mut i, flag)?
                    .parse()
                    .map_err(|_| format!("invalid value for {flag}"))?;
            }
            "--grad-clip" => {
                a.grad_clip = value(args, &mut i, flag)?
                    .parse()
                    .map_err(|_| format!("invalid value for {flag}"))?;
            }
            "--seed" => {
                a.seed = value(args, &mut i, flag)?
                    .parse()
                    .map_err(|_| format!("invalid value for {flag}"))?;
            }
            "--save" => a.save = Some(value(args, &mut i, flag)?.clone()),
            "--save-every" => {
                a.save_every = value(args, &mut i, flag)?
                    .parse()
                    .map_err(|_| format!("invalid value for {flag}"))?;
            }
            "--resume" => a.resume = Some(value(args, &mut i, flag)?.clone()),
            "--log-every" => {
                a.log_every = value(args, &mut i, flag)?
                    .parse()
                    .map_err(|_| format!("invalid value for {flag}"))?;
            }
            "--device" => {
                a.device = value(args, &mut i, flag)?
                    .parse()
                    .map_err(|_| format!("invalid value for {flag}"))?;
            }
            "--no-checkpoint" => {
                a.checkpoint = false;
                i += 1;
            }
            other => return Err(format!("unknown argument: {other}")),
        }
    }
    if a.steps == 0 {
        return Err("--steps must be > 0".into());
    }
    if a.seq_len == 0 {
        return Err("--seq-len must be > 0".into());
    }
    if a.log_every == 0 {
        return Err("--log-every must be > 0".into());
    }
    if a.save_every > 0 && a.save.is_none() {
        return Err("--save-every requires --save FILE.0z".into());
    }
    Ok(a)
}

pub(crate) fn synthetic_tokens(vocab: u32, seq_len: usize, steps: u64) -> Vec<u32> {
    // A repeating short cycle: the model can learn the pattern, so loss drops.
    let period = vocab.min(32).max(2);
    let n_windows = (steps as usize).clamp(1, 8);
    let needed = n_windows * seq_len + 1;
    (0..needed).map(|i| (i as u32 * 7 + 1) % period).collect()
}

pub fn run(args: &[String]) -> i32 {
    let a = match parse(args) {
        Ok(a) => a,
        Err(e) => {
            eprintln!("{e}\n{USAGE}");
            return 2;
        }
    };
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
        eprintln!(
            "--seq-len {} exceeds model context_len {}",
            a.seq_len, cfg.context_len
        );
        return 2;
    }

    let tokens: Vec<u32> = if let Some(path) = &a.data {
        match TokenData::open(path) {
            Ok(d) => {
                if d.tokens.iter().any(|&t| t >= cfg.vocab_size) {
                    eprintln!(
                        "data contains token ids >= model vocab_size {}",
                        cfg.vocab_size
                    );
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
    if !a.by_doc && tokens.len() < a.seq_len + 1 {
        eprintln!(
            "not enough tokens: need at least {} (seq_len + 1), have {}",
            a.seq_len + 1,
            tokens.len()
        );
        return 1;
    }

    let mut rng = Rng::new(a.seed);
    let weights = if let Some(path) = &a.resume {
        match std::fs::read(path) {
            Ok(bytes) => match ModelFile::parse(&bytes) {
                Ok(file) => match Weights::from_model_file_with_config(&file, &cfg) {
                    Ok(w) => {
                        println!("resumed weights from {path}");
                        w
                    }
                    Err(e) => {
                        eprintln!("cannot load resume weights {path}: {e}");
                        return 1;
                    }
                },
                Err(e) => {
                    eprintln!("cannot parse resume file {path}: {e}");
                    return 1;
                }
            },
            Err(e) => {
                eprintln!("cannot read resume file {path}: {e}");
                return 1;
            }
        }
    } else {
        Weights::random(&cfg, &mut rng)
    };
    let opt_cfg = AdamWConfig {
        lr: a.lr,
        weight_decay: a.weight_decay,
        grad_clip: a.grad_clip,
        ..AdamWConfig::default()
    };
    let mut trainer = Trainer::new(cfg.clone(), weights, opt_cfg);

    // Document-aligned examples: split the token stream at EOS and train
    // each document from BOS to EOS so prompt/answer pairs stay intact.
    let doc_pairs: Vec<(Vec<u32>, Vec<u32>)> = if a.by_doc {
        const EOS_ID: u32 = 257;
        let mut pairs = Vec::new();
        let mut doc: Vec<u32> = Vec::new();
        let flush = |doc: &mut Vec<u32>, pairs: &mut Vec<(Vec<u32>, Vec<u32>)>| {
            if doc.len() >= 2 {
                for chunk in doc.chunks(cfg.context_len + 1) {
                    if chunk.len() >= 2 {
                        pairs.push((chunk[..chunk.len() - 1].to_vec(), chunk[1..].to_vec()));
                    }
                }
            }
            doc.clear();
        };
        for &tok in &tokens {
            doc.push(tok);
            if tok == EOS_ID {
                flush(&mut doc, &mut pairs);
            }
        }
        flush(&mut doc, &mut pairs);
        if pairs.is_empty() {
            eprintln!("--by-doc found no documents (no EOS-separated docs in data)");
            return 1;
        }
        pairs
    } else {
        Vec::new()
    };

    let windows = if a.by_doc {
        doc_pairs.len()
    } else if a.stride > 0 {
        let stride = a.stride.min(a.seq_len);
        (tokens.len() - 1 - a.seq_len) / stride + 1
    } else {
        (tokens.len() - 1) / a.seq_len
    };
    let stride = if a.stride > 0 { a.stride.min(a.seq_len) } else { a.seq_len };
    let max_start = tokens.len() - a.seq_len - 1;
    let mut start = 0usize;
    let mut doc_idx = 0usize;
    let mut tokens_seen = 0usize;
    let mut first_loss = None;
    let mut last_loss = 0.0f32;
    let mut last_norm = 0.0f32;

    for step in 1..=a.steps {
        let (input, targets): (Vec<u32>, Vec<u32>) = if a.by_doc {
            if doc_idx >= doc_pairs.len() {
                doc_idx = 0;
            }
            let pair = doc_pairs[doc_idx].clone();
            doc_idx += 1;
            pair
        } else {
            // Sliding windows over the shard; wrap around at the end.
            if start > max_start {
                start = 0;
            }
            let input = tokens[start..start + a.seq_len].to_vec();
            let targets = tokens[start + 1..start + 1 + a.seq_len].to_vec();
            start += stride;
            if start > max_start {
                start = 0;
            }
            (input, targets)
        };

        let stats = trainer.train_step(&input, &targets);
        tokens_seen += stats.tokens;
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
        if a.save_every > 0 && step % a.save_every == 0 && step != a.steps {
            if let Some(path) = &a.save {
                if let Err(e) = save_model(&trainer.weights, &trainer.cfg, path) {
                    eprintln!("checkpoint save failed: {e}");
                    return 1;
                }
                println!("saved checkpoint to {path} at step {step}");
            }
        }
    }

    println!(
        "done: steps={} tokens_seen={} first_loss={:.4} last_loss={:.4} grad_norm={:.3} data_windows={}",
        a.steps,
        tokens_seen,
        first_loss.unwrap_or(0.0),
        last_loss,
        last_norm,
        windows
    );

    if let Some(path) = &a.save {
        if let Err(e) = save_model(&trainer.weights, &trainer.cfg, path) {
            eprintln!("cannot write {path}: {e}");
            return 1;
        }
        println!("saved model to {path}");
    }
    0
}

fn save_model(weights: &Weights, cfg: &ModelConfig, path: &str) -> Result<(), String> {
    let writer = weights.to_model_writer(cfg, &cfg.to_toml());
    let bytes = writer.finish().map_err(|e| format!("serialize failed: {e}"))?;
    let tmp = format!("{path}.tmp");
    std::fs::write(&tmp, bytes).map_err(|e| e.to_string())?;
    std::fs::rename(&tmp, path).map_err(|e| e.to_string())
}
