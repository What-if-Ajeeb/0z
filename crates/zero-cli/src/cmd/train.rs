//! `0z train` — CPU reference training loop (P2): forward + backward + AdamW.
//!
//! With `--data FILE.0zdata` it trains on a tokenized shard; without `--data`
//! it uses a small synthetic repeating token pattern (useful as a smoke test).

use zero_core::{ModelConfig, Rng};
use zero_format::ModelFile;
use zero_model::Weights;
use zero_tokenizer::BpeVocab;
use zero_train::{AdamWConfig, TokenData, Trainer};

const USAGE: &str = "\
usage: 0z train --config FILE [--data FILE.0zdata] [--steps N] [--seq-len N]
                [--lr F] [--lr-min F] [--warmup N] [--weight-decay F]
                [--grad-clip F] [--seed N]
                [--resume FILE.0z] [--save FILE.0z] [--save-every N] [--log-every N]
                [--by-doc] [--shuffle] [--vocab FILE.0ztok --mask-prompt] [--stride N]
                [--val-data FILE.0zdata] [--eval-every N]";

pub(crate) struct Args {
    pub(crate) config: Option<String>,
    pub(crate) data: Option<String>,
    pub(crate) val_data: Option<String>,
    pub(crate) eval_every: u64,
    pub(crate) steps: u64,
    pub(crate) seq_len: usize,
    pub(crate) stride: usize,
    pub(crate) by_doc: bool,
    pub(crate) shuffle: bool,
    pub(crate) vocab: Option<String>,
    pub(crate) mask_prompt: bool,
    pub(crate) lr: f32,
    pub(crate) lr_min: Option<f32>,
    pub(crate) warmup: u64,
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
            val_data: None,
            eval_every: 0,
            steps: 10,
            seq_len: 16,
            stride: 0,
            by_doc: false,
            shuffle: false,
            vocab: None,
            mask_prompt: false,
            lr: 3e-4,
            lr_min: None,
            warmup: 0,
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
            "--val-data" => a.val_data = Some(value(args, &mut i, flag)?.clone()),
            "--eval-every" => {
                a.eval_every = value(args, &mut i, flag)?
                    .parse()
                    .map_err(|_| format!("invalid value for {flag}"))?;
            }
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
            "--shuffle" => {
                a.shuffle = true;
                i += 1;
            }
            "--vocab" => a.vocab = Some(value(args, &mut i, flag)?.clone()),
            "--mask-prompt" => {
                a.mask_prompt = true;
                i += 1;
            }
            "--lr" => {
                a.lr = value(args, &mut i, flag)?
                    .parse()
                    .map_err(|_| format!("invalid value for {flag}"))?;
            }
            "--lr-min" => {
                a.lr_min = Some(
                    value(args, &mut i, flag)?
                        .parse()
                        .map_err(|_| format!("invalid value for {flag}"))?,
                );
            }
            "--warmup" => {
                a.warmup = value(args, &mut i, flag)?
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
    if let Some(min_lr) = a.lr_min {
        if min_lr < 0.0 || min_lr > a.lr {
            return Err("--lr-min must be between 0 and --lr".into());
        }
    }
    if a.mask_prompt && (!a.by_doc || a.vocab.is_none()) {
        return Err("--mask-prompt requires --by-doc and --vocab FILE.0ztok".into());
    }
    if a.eval_every > 0 && a.val_data.is_none() {
        return Err("--eval-every requires --val-data FILE.0zdata".into());
    }
    Ok(a)
}

/// Learning-rate schedule: optional linear warmup then cosine decay to lr_min.
fn scheduled_lr(step: u64, total: u64, lr: f32, lr_min: Option<f32>, warmup: u64) -> f32 {
    if lr_min.is_none() && warmup == 0 {
        return lr;
    }
    let min_lr = lr_min.unwrap_or(0.0);
    if warmup > 0 && step <= warmup {
        return lr * (step as f32 / warmup as f32);
    }
    let decay_steps = total.saturating_sub(warmup).max(1) as f32;
    let progress = ((step.saturating_sub(warmup)) as f32 / decay_steps).clamp(0.0, 1.0);
    min_lr + 0.5 * (lr - min_lr) * (1.0 + (std::f32::consts::PI * progress).cos())
}

fn shuffle_indices(order: &mut [usize], rng: &mut Rng) {
    for i in (1..order.len()).rev() {
        let j = rng.gen_range(i + 1);
        order.swap(i, j);
    }
}

struct Sample {
    input: Vec<u32>,
    targets: Vec<u32>,
    mask: Option<Vec<f32>>,
}

/// Split an EOS-delimited token stream into document-aligned training samples.
/// When `mask_prompt` is set, only tokens after the last `assistant:` marker
/// contribute to the loss, keeping the prompt as context.
fn build_doc_samples(
    tokens: &[u32],
    cfg: &ModelConfig,
    mask_prompt: bool,
    vocab: Option<&BpeVocab>,
) -> Vec<Sample> {
    const EOS_ID: u32 = 257;
    let mut samples = Vec::new();
    let mut doc: Vec<u32> = Vec::new();
    let make_mask = |doc: &[u32]| -> Vec<f32> {
        if !mask_prompt {
            return vec![1.0; doc.len()];
        }
        let vocab = vocab.expect("mask-prompt requires vocab");
        let mut token_spans: Vec<(usize, usize)> = Vec::with_capacity(doc.len());
        let mut bytes = Vec::new();
        for &tok in doc {
            let tb = vocab.token_bytes(tok).unwrap_or(&[]);
            let start = bytes.len();
            bytes.extend_from_slice(tb);
            token_spans.push((start, bytes.len()));
        }
        let marker = b"assistant:";
        let Some(pos) = bytes.windows(marker.len()).rposition(|w| w == marker) else {
            return vec![1.0; doc.len()];
        };
        let marker_end = pos + marker.len();
        let mut mask: Vec<f32> = token_spans
            .iter()
            .map(|&(_, end)| if end > marker_end { 1.0 } else { 0.0 })
            .collect();
        if mask.iter().all(|&v| v == 0.0) {
            mask.fill(1.0);
        }
        mask
    };
    let flush = |doc: &mut Vec<u32>, samples: &mut Vec<Sample>| {
        if doc.len() >= 2 {
            let mask = make_mask(doc);
            let step = cfg.context_len + 1;
            let mut off = 0usize;
            while off + 1 < doc.len() {
                let end = (off + step).min(doc.len());
                let chunk_len = end - off;
                if chunk_len >= 2 {
                    let input = doc[off..end - 1].to_vec();
                    let targets = doc[off + 1..end].to_vec();
                    let m: Vec<f32> = mask[off + 1..end].to_vec();
                    let mask_opt = if m.iter().any(|&v| v == 0.0) { Some(m) } else { None };
                    samples.push(Sample { input, targets, mask: mask_opt });
                }
                off = end;
            }
        }
        doc.clear();
    };
    for &tok in tokens {
        doc.push(tok);
        if tok == EOS_ID {
            flush(&mut doc, &mut samples);
        }
    }
    flush(&mut doc, &mut samples);
    samples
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
    if let Some(path) = &a.resume {
        let opt_path = format!("{path}.opt");
        if a.checkpoint {
            match std::fs::read(&opt_path) {
                Ok(bytes) => match trainer.load_optimizer_state(&bytes) {
                    Ok(()) => println!("resumed optimizer state from {opt_path}"),
                    Err(e) => {
                        eprintln!("cannot load optimizer state {opt_path}: {e}");
                        return 1;
                    }
                },
                Err(_) => {
                    println!("no optimizer state sidecar at {opt_path}; starting fresh optimizer");
                }
            }
        }
    }

    let vocab: Option<BpeVocab> = match &a.vocab {
        Some(path) => match BpeVocab::load(path) {
            Ok(v) => Some(v),
            Err(e) => {
                eprintln!("cannot load vocab {path}: {e}");
                return 1;
            }
        },
        None => None,
    };

    // Document-aligned examples: split the token stream at EOS and train
    // each document from BOS to EOS so prompt/answer pairs stay intact.
    let doc_samples: Vec<Sample> = if a.by_doc {
        let samples = build_doc_samples(&tokens, &cfg, a.mask_prompt, vocab.as_ref());
        if samples.is_empty() {
            eprintln!("--by-doc found no documents (no EOS-separated docs in data)");
            return 1;
        }
        samples
    } else {
        Vec::new()
    };
    let val_samples: Vec<Sample> = if let Some(path) = &a.val_data {
        match TokenData::open(path) {
            Ok(d) => {
                if d.tokens.iter().any(|&t| t >= cfg.vocab_size) {
                    eprintln!("validation data contains token ids >= model vocab_size {}", cfg.vocab_size);
                    return 1;
                }
                if a.by_doc {
                    build_doc_samples(&d.tokens, &cfg, a.mask_prompt, vocab.as_ref())
                } else {
                    let n = d.tokens.len().saturating_sub(1);
                    if n == 0 {
                        Vec::new()
                    } else {
                        vec![Sample {
                            input: d.tokens[..n].to_vec(),
                            targets: d.tokens[1..].to_vec(),
                            mask: None,
                        }]
                    }
                }
            }
            Err(e) => {
                eprintln!("cannot load validation data {path}: {e}");
                return 1;
            }
        }
    } else {
        Vec::new()
    };

    let windows = if a.by_doc {
        doc_samples.len()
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
    let mut order: Vec<usize> = (0..doc_samples.len()).collect();
    if a.shuffle && order.len() > 1 {
        shuffle_indices(&mut order, &mut rng);
    }
    let eval_val = |trainer: &Trainer, max_samples: usize| -> Option<f32> {
        if val_samples.is_empty() {
            return None;
        }
        let mut sum = 0.0f32;
        let mut n = 0usize;
        for s in val_samples.iter().take(max_samples) {
            sum += trainer.eval_loss_masked(&s.input, &s.targets, s.mask.as_deref());
            n += 1;
        }
        Some(sum / n as f32)
    };
    let mut tokens_seen = 0usize;
    let mut first_loss = None;
    let mut last_loss = 0.0f32;
    let mut last_norm = 0.0f32;

    for step in 1..=a.steps {
        let lr = scheduled_lr(step, a.steps, a.lr, a.lr_min, a.warmup);
        trainer.opt.cfg.lr = lr;
        let (input, targets, mask): (Vec<u32>, Vec<u32>, Option<Vec<f32>>) = if a.by_doc {
            if doc_idx >= order.len() {
                doc_idx = 0;
                if a.shuffle && order.len() > 1 {
                    shuffle_indices(&mut order, &mut rng);
                }
            }
            let s = &doc_samples[order[doc_idx]];
            doc_idx += 1;
            (s.input.clone(), s.targets.clone(), s.mask.clone())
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
            (input, targets, None)
        };

        let stats = trainer.train_step_masked(&input, &targets, mask.as_deref());
        tokens_seen += stats.tokens;
        if first_loss.is_none() {
            first_loss = Some(stats.loss);
        }
        last_loss = stats.loss;
        last_norm = stats.grad_norm;
        if step == 1 || step == a.steps || step % a.log_every == 0 {
            let eval_note = if a.eval_every > 0 && step % a.eval_every == 0 {
                match eval_val(&trainer, 64) {
                    Some(v) => format!(" val_loss={v:.4}"),
                    None => String::new(),
                }
            } else {
                String::new()
            };
            println!(
                "step {step}/{} loss={:.4} grad_norm={:.3} tokens={}{}",
                a.steps, stats.loss, stats.grad_norm, stats.tokens, eval_note
            );
        }
        if a.save_every > 0 && step % a.save_every == 0 && step != a.steps {
            if let Some(path) = &a.save {
                if let Err(e) = save_checkpoint(&trainer, path, a.checkpoint) {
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

    if let Some(vloss) = eval_val(&trainer, usize::MAX) {
        println!("final val_loss={vloss:.4} val_samples={}", val_samples.len());
    }

    if let Some(path) = &a.save {
        if let Err(e) = save_checkpoint(&trainer, path, a.checkpoint) {
            eprintln!("cannot write {path}: {e}");
            return 1;
        }
        println!("saved model to {path}");
    }
    0
}

fn save_checkpoint(trainer: &Trainer, path: &str, with_opt: bool) -> Result<(), String> {
    save_model(&trainer.weights, &trainer.cfg, path)?;
    if with_opt {
        let opt_path = format!("{path}.opt");
        let tmp = format!("{opt_path}.tmp");
        std::fs::write(&tmp, trainer.optimizer_state()).map_err(|e| e.to_string())?;
        std::fs::rename(&tmp, &opt_path).map_err(|e| e.to_string())?;
    }
    Ok(())
}

fn save_model(weights: &Weights, cfg: &ModelConfig, path: &str) -> Result<(), String> {
    let writer = weights.to_model_writer(cfg, &cfg.to_toml());
    let bytes = writer.finish().map_err(|e| format!("serialize failed: {e}"))?;
    let tmp = format!("{path}.tmp");
    std::fs::write(&tmp, bytes).map_err(|e| e.to_string())?;
    std::fs::rename(&tmp, path).map_err(|e| e.to_string())
}
