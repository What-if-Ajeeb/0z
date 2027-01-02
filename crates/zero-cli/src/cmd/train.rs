//! `0z train` — CPU reference training loop (P2): forward + backward + AdamW.
//!
//! Supports the staged pipeline:
//! - `pretrain`: tokenized `.0zdata` shards or synthetic smoke data, full LM loss
//! - `midtrain`: continued pretraining from a checkpoint (full LM loss)
//! - `posttrain`: supervised fine-tuning (SFT) on JSONL chats or chat shards,
//!   loss masked to assistant replies
//! - `finetune`: task/domain SFT from a checkpoint, same masking + lower LR recipes
//!
//! Config recipes (`--train-config configs/train/*.toml`) supply model path,
//! shards, batch size/accumulation, optimizer, LR schedule and log/checkpoint
//! settings; explicit CLI flags override recipe values.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use zero_core::{ModelConfig, Rng};
use zero_econ::json::{parse_json, JsonValue};
use zero_format::ModelFile;
use zero_model::Weights;
use zero_tokenizer::{encode_chat_sft, BpeVocab, ChatMessage, EOS_ID};
use zero_train::{supervised_token_weight, AdamWConfig, LossAccumulator, TokenData, Trainer};

use super::train_recipe::{parse_recipe, Stage, TrainRecipe};

const USAGE: &str = "\
usage: 0z train --config FILE [--data FILE.0zdata|DIR|FILE.jsonl]... [--steps N]
                [--epochs N] [--seq-len N] [--stride N] [--batch-size N] [--grad-accum N]
                [--lr F] [--lr-min F] [--warmup N] [--total-steps N]
                [--weight-decay F] [--beta1 F] [--beta2 F] [--eps F]
                [--grad-clip F] [--seed N] [--device cpu]
                [--stage pretrain|midtrain|posttrain|finetune]
                [--train-config FILE] [--resume FILE.0z] [--save FILE.0z]
                [--checkpoint-dir DIR] [--save-every N] [--log-every N]
                [--by-doc] [--shuffle] [--vocab FILE.0ztok] [--mask-prompt]
                [--val-data FILE.0zdata|DIR|FILE.jsonl]... [--eval-every N]
                [--overwrite]";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum DeviceKind {
    Cpu,
    Cuda,
}

pub(crate) struct Args {
    pub(crate) stage: Stage,
    pub(crate) config: Option<String>,
    pub(crate) train_config: Option<String>,
    pub(crate) data: Vec<String>,
    pub(crate) val_data: Vec<String>,
    pub(crate) eval_every: u64,
    pub(crate) steps: u64,
    pub(crate) epochs: Option<u64>,
    pub(crate) total_steps: Option<u64>,
    pub(crate) seq_len: usize,
    pub(crate) seq_len_explicit: bool,
    pub(crate) stride: usize,
    pub(crate) batch_size: usize,
    pub(crate) grad_accum: usize,
    pub(crate) by_doc: bool,
    pub(crate) shuffle: bool,
    pub(crate) vocab: Option<String>,
    pub(crate) mask_prompt: bool,
    pub(crate) lr: f32,
    pub(crate) lr_min: Option<f32>,
    pub(crate) warmup: u64,
    pub(crate) weight_decay: f32,
    pub(crate) beta1: f32,
    pub(crate) beta2: f32,
    pub(crate) eps: f32,
    pub(crate) grad_clip: f32,
    pub(crate) seed: u64,
    pub(crate) save: Option<String>,
    pub(crate) save_every: u64,
    pub(crate) checkpoint_dir: Option<String>,
    pub(crate) run_name: String,
    pub(crate) resume: Option<String>,
    pub(crate) log_every: u64,
    pub(crate) device: usize,
    pub(crate) device_kind: DeviceKind,
    pub(crate) device_explicit: bool,
    pub(crate) checkpoint: bool,
    pub(crate) overwrite: bool,
}

impl Default for Args {
    fn default() -> Self {
        Args {
            stage: Stage::Pretrain,
            config: None,
            train_config: None,
            data: Vec::new(),
            val_data: Vec::new(),
            eval_every: 0,
            steps: 10,
            epochs: None,
            total_steps: None,
            seq_len: 16,
            seq_len_explicit: false,
            stride: 0,
            batch_size: 1,
            grad_accum: 1,
            by_doc: false,
            shuffle: false,
            vocab: None,
            mask_prompt: false,
            lr: 3e-4,
            lr_min: None,
            warmup: 0,
            weight_decay: 0.1,
            beta1: 0.9,
            beta2: 0.95,
            eps: 1e-8,
            grad_clip: 1.0,
            seed: 42,
            save: None,
            save_every: 0,
            checkpoint_dir: None,
            run_name: "0z".into(),
            resume: None,
            log_every: 1,
            device: 0,
            device_kind: DeviceKind::Cpu,
            device_explicit: false,
            checkpoint: true,
            overwrite: false,
        }
    }
}

pub(crate) fn steps_for_epochs(
    epochs: u64,
    data_len: usize,
    batch_total: usize,
) -> Result<u64, String> {
    if epochs == 0 {
        return Err("--epochs must be > 0".into());
    }
    if batch_total == 0 {
        return Err("effective batch size must be > 0".into());
    }
    let batches_per_epoch = data_len.div_ceil(batch_total).max(1) as u64;
    epochs
        .checked_mul(batches_per_epoch)
        .filter(|s| *s > 0)
        .ok_or_else(|| "epoch-derived step count overflow".into())
}

pub(crate) fn parse_device_value(raw: &str) -> Result<(DeviceKind, usize), String> {
    let lower = raw.trim().to_ascii_lowercase();
    if lower == "cpu" {
        return Ok((DeviceKind::Cpu, 0));
    }
    if lower == "cuda" {
        return Ok((DeviceKind::Cuda, 0));
    }
    if let Some(rest) = lower.strip_prefix("cuda:") {
        let ord = rest
            .parse::<usize>()
            .map_err(|_| format!("invalid CUDA device ordinal in `{raw}`"))?;
        return Ok((DeviceKind::Cuda, ord));
    }
    if let Ok(ord) = lower.parse::<usize>() {
        return Ok((DeviceKind::Cuda, ord));
    }
    Err(format!(
        "invalid device `{raw}` (expected cpu, cuda, cuda:N, or N)"
    ))
}

fn value<'a>(args: &'a [String], i: &mut usize, flag: &str) -> Result<&'a String, String> {
    let v = args
        .get(*i + 1)
        .ok_or_else(|| format!("missing value for {flag}"))?;
    *i += 2;
    Ok(v)
}

fn apply_recipe(a: &mut Args, r: &TrainRecipe) -> Result<(), String> {
    if let Some(v) = &r.model_config {
        a.config = Some(v.clone());
    }
    if let Some(v) = r.name.clone() {
        a.run_name = v;
    }
    if let Some(v) = r.stage {
        a.stage = v;
    }
    if let Some(v) = r.seed {
        a.seed = v;
    }
    if !r.shards.is_empty() {
        a.data = r.shards.clone();
    }
    if !r.val_shards.is_empty() {
        a.val_data = r.val_shards.clone();
    } else if let Some(v) = &r.val_data {
        a.val_data = vec![v.clone()];
    }
    if let Some(v) = &r.vocab {
        a.vocab = Some(v.clone());
    }
    if let Some(v) = r.seq_len {
        a.seq_len = v;
        a.seq_len_explicit = true;
    }
    if let Some(v) = r.stride {
        a.stride = v;
    }
    if let Some(v) = r.batch_size {
        a.batch_size = v;
    }
    if let Some(v) = r.grad_accum {
        a.grad_accum = v;
    }
    if let Some(v) = r.by_doc {
        a.by_doc = v;
    }
    if let Some(v) = r.shuffle {
        a.shuffle = v;
    }
    if let Some(v) = r.mask_prompt {
        a.mask_prompt = v;
    }
    if let Some(v) = r.lr {
        a.lr = v;
    }
    if let Some(v) = r.min_lr {
        a.lr_min = Some(v);
    }
    if let Some(v) = r.warmup_steps {
        a.warmup = v;
    }
    if let Some(v) = r.max_steps {
        a.steps = v;
    }
    if let Some(v) = r.epochs {
        a.epochs = Some(v);
    }
    if let Some(v) = r.total_steps {
        a.total_steps = Some(v);
    }
    if let Some(v) = r.weight_decay {
        a.weight_decay = v;
    }
    if let Some(v) = r.beta1 {
        a.beta1 = v;
    }
    if let Some(v) = r.beta2 {
        a.beta2 = v;
    }
    if let Some(v) = r.eps {
        a.eps = v;
    }
    if let Some(v) = r.grad_clip {
        a.grad_clip = v;
    }
    if let Some(v) = r.log_every {
        a.log_every = v;
    }
    if let Some(v) = r.eval_every {
        a.eval_every = v;
    }
    if let Some(v) = r.checkpoint_every {
        a.save_every = v;
    }
    if let Some(v) = &r.checkpoint_dir {
        a.checkpoint_dir = Some(v.clone());
    }
    if let Some(v) = &r.save {
        a.save = Some(v.clone());
    }
    if let Some(v) = &r.resume {
        a.resume = Some(v.clone());
    }
    if let Some(dev) = r.device.as_deref() {
        let (kind, ord) = parse_device_value(dev)?;
        a.device_kind = kind;
        a.device = ord;
        a.device_explicit = true;
    }
    Ok(())
}

fn find_recipe_path(args: &[String]) -> Result<Option<String>, String> {
    let mut i = 0;
    while i < args.len() {
        if args[i] == "--train-config" || args[i] == "--recipe" {
            let p = args
                .get(i + 1)
                .ok_or_else(|| format!("missing value for {}", args[i]))?;
            return Ok(Some(p.clone()));
        }
        i += 1;
    }
    Ok(None)
}

pub(crate) fn parse(args: &[String]) -> Result<Args, String> {
    let mut a = Args::default();
    if let Some(path) = find_recipe_path(args)? {
        let src = std::fs::read_to_string(&path)
            .map_err(|e| format!("cannot read training config {path}: {e}"))?;
        let recipe = parse_recipe(&src).map_err(|e| format!("{path}: {e}"))?;
        apply_recipe(&mut a, &recipe)?;
        a.train_config = Some(path);
    }

    let mut i = 0;
    let mut data_cli = false;
    let mut val_cli = false;
    while i < args.len() {
        let flag = args[i].as_str();
        match flag {
            "--train-config" | "--recipe" => {
                a.train_config = Some(value(args, &mut i, flag)?.clone());
            }
            "--config" => a.config = Some(value(args, &mut i, flag)?.clone()),
            "--stage" => a.stage = Stage::parse(value(args, &mut i, flag)?)?,
            "--data" => {
                if !data_cli {
                    a.data.clear();
                    data_cli = true;
                }
                a.data.push(value(args, &mut i, flag)?.clone());
            }
            "--val-data" => {
                if !val_cli {
                    a.val_data.clear();
                    val_cli = true;
                }
                a.val_data.push(value(args, &mut i, flag)?.clone());
            }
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
            "--epochs" => {
                a.epochs = Some(
                    value(args, &mut i, flag)?
                        .parse()
                        .map_err(|_| format!("invalid value for {flag}"))?,
                );
            }
            "--total-steps" => {
                a.total_steps = Some(
                    value(args, &mut i, flag)?
                        .parse()
                        .map_err(|_| format!("invalid value for {flag}"))?,
                );
            }
            "--seq-len" => {
                a.seq_len = value(args, &mut i, flag)?
                    .parse()
                    .map_err(|_| format!("invalid value for {flag}"))?;
                a.seq_len_explicit = true;
            }
            "--stride" => {
                a.stride = value(args, &mut i, flag)?
                    .parse()
                    .map_err(|_| format!("invalid value for {flag}"))?;
            }
            "--batch-size" => {
                a.batch_size = value(args, &mut i, flag)?
                    .parse()
                    .map_err(|_| format!("invalid value for {flag}"))?;
            }
            "--grad-accum" => {
                a.grad_accum = value(args, &mut i, flag)?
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
            "--beta1" => {
                a.beta1 = value(args, &mut i, flag)?
                    .parse()
                    .map_err(|_| format!("invalid value for {flag}"))?;
            }
            "--beta2" => {
                a.beta2 = value(args, &mut i, flag)?
                    .parse()
                    .map_err(|_| format!("invalid value for {flag}"))?;
            }
            "--eps" => {
                a.eps = value(args, &mut i, flag)?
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
            "--checkpoint-dir" => {
                a.checkpoint_dir = Some(value(args, &mut i, flag)?.clone());
            }
            "--run-name" => a.run_name = value(args, &mut i, flag)?.clone(),
            "--resume" => a.resume = Some(value(args, &mut i, flag)?.clone()),
            "--log-every" => {
                a.log_every = value(args, &mut i, flag)?
                    .parse()
                    .map_err(|_| format!("invalid value for {flag}"))?;
            }
            "--device" => {
                let raw = value(args, &mut i, flag)?;
                let (kind, ord) = parse_device_value(raw)?;
                a.device_kind = kind;
                a.device = ord;
                a.device_explicit = true;
            }
            "--no-checkpoint" => {
                a.checkpoint = false;
                i += 1;
            }
            "--overwrite" => {
                a.overwrite = true;
                i += 1;
            }
            other => return Err(format!("unknown argument: {other}")),
        }
    }
    if a.steps == 0 {
        return Err("--steps must be > 0".into());
    }
    if let Some(epochs) = a.epochs {
        if epochs == 0 {
            return Err("--epochs must be > 0".into());
        }
    }
    if a.seq_len == 0 {
        return Err("--seq-len must be > 0".into());
    }
    if a.log_every == 0 {
        return Err("--log-every must be > 0".into());
    }
    if a.batch_size == 0 || a.grad_accum == 0 {
        return Err("--batch-size and --grad-accum must be > 0".into());
    }
    if let Some(total) = a.total_steps {
        if total == 0 {
            return Err("--total-steps must be > 0".into());
        }
    }
    if a.save_every > 0 && a.save.is_none() && a.checkpoint_dir.is_none() {
        return Err("--save-every requires --save FILE.0z or --checkpoint-dir DIR".into());
    }
    if !a.lr.is_finite() || a.lr < 0.0 {
        return Err("--lr must be a finite number >= 0".into());
    }
    if let Some(min_lr) = a.lr_min {
        if !min_lr.is_finite() || min_lr < 0.0 || min_lr > a.lr {
            return Err("--lr-min must be a finite number between 0 and --lr".into());
        }
    }
    if !a.weight_decay.is_finite() || a.weight_decay < 0.0 {
        return Err("--weight-decay must be a finite number >= 0".into());
    }
    if !a.beta1.is_finite() || !(0.0..1.0).contains(&a.beta1) {
        return Err("--beta1 must be a finite number in [0, 1)".into());
    }
    if !a.beta2.is_finite() || !(0.0..1.0).contains(&a.beta2) {
        return Err("--beta2 must be a finite number in [0, 1)".into());
    }
    if !a.eps.is_finite() || a.eps <= 0.0 {
        return Err("--eps must be a finite number > 0".into());
    }
    if !a.grad_clip.is_finite() || a.grad_clip < 0.0 {
        return Err("--grad-clip must be a finite number >= 0".into());
    }
    if a.run_name.is_empty()
        || a.run_name == "."
        || a.run_name == ".."
        || a.run_name
            .chars()
            .any(|c| c == '/' || c == '\\' || c == '\0' || c.is_control())
    {
        return Err(
            "--run-name must be a non-empty file-name component without path separators".into(),
        );
    }
    if a.stage.is_supervised() {
        if a.vocab.is_none() {
            return Err(format!("--stage {} requires --vocab FILE.0ztok", a.stage));
        }
    } else if a.mask_prompt && (!a.by_doc || a.vocab.is_none()) {
        return Err("--mask-prompt requires --by-doc and --vocab FILE.0ztok".into());
    }
    if a.stage.requires_checkpoint() && a.resume.is_none() {
        return Err(format!(
            "--stage {} requires --resume FILE.0z (continue from a prior stage)",
            a.stage
        ));
    }
    if a.eval_every > 0 && a.val_data.is_empty() {
        return Err("--eval-every requires --val-data FILE.0zdata|DIR|FILE.jsonl".into());
    }
    Ok(a)
}

/// Learning-rate schedule: optional linear warmup then cosine decay to lr_min.
pub(crate) fn scheduled_lr(
    step: u64,
    total: u64,
    lr: f32,
    lr_min: Option<f32>,
    warmup: u64,
) -> f32 {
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

#[derive(Clone)]
pub(crate) struct Sample {
    pub(crate) input: Vec<u32>,
    pub(crate) targets: Vec<u32>,
    pub(crate) mask: Option<Vec<f32>>,
}

/// Split a token document into context-sized chunks with one-token overlap so
/// every next-token transition (including chunk boundaries) is trained once.
fn push_doc_chunks(tokens: &[u32], token_mask: &[f32], max_len: usize, samples: &mut Vec<Sample>) {
    debug_assert_eq!(tokens.len(), token_mask.len());
    if tokens.len() < 2 || max_len == 0 {
        return;
    }
    let step = max_len + 1;
    let mut off = 0usize;
    while off + 1 < tokens.len() {
        let end = (off + step).min(tokens.len());
        let input = tokens[off..end - 1].to_vec();
        let targets = tokens[off + 1..end].to_vec();
        let m = token_mask[off + 1..end].to_vec();
        if m.iter().any(|&v| v > 0.0) {
            let mask = if m.iter().all(|&v| v > 0.0) {
                None
            } else {
                Some(m)
            };
            samples.push(Sample {
                input,
                targets,
                mask,
            });
        }
        off = end - 1;
    }
}

/// Split an EOS-delimited token stream into document-aligned training samples.
/// When `mask_prompt` is set, only tokens after the last `assistant:` marker
/// contribute to the loss, keeping the prompt as context.
pub(crate) fn build_doc_samples(
    tokens: &[u32],
    max_len: usize,
    mask_prompt: bool,
    vocab: Option<&BpeVocab>,
) -> Vec<Sample> {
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
            .map(|&(start, _)| if start >= marker_end { 1.0 } else { 0.0 })
            .collect();
        if mask.iter().all(|&v| v == 0.0) {
            mask.fill(1.0);
        }
        mask
    };
    let flush = |doc: &mut Vec<u32>, samples: &mut Vec<Sample>| {
        if doc.len() >= 2 {
            let mask = make_mask(doc);
            push_doc_chunks(doc, &mask, max_len, samples);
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

/// Build fixed-length samples from a token stream (validation windows).
pub(crate) fn build_window_samples(
    tokens: &[u32],
    seq_len: usize,
    stride: usize,
    out: &mut Vec<Sample>,
) {
    if tokens.len() < seq_len + 1 || seq_len == 0 {
        return;
    }
    let stride = if stride > 0 {
        stride.min(seq_len)
    } else {
        seq_len
    };
    let max_start = tokens.len() - seq_len - 1;
    let mut start = 0usize;
    while start <= max_start {
        out.push(Sample {
            input: tokens[start..start + seq_len].to_vec(),
            targets: tokens[start + 1..start + 1 + seq_len].to_vec(),
            mask: None,
        });
        start += stride;
    }
}

#[derive(Clone)]
pub(crate) enum SourceKind {
    Windows {
        tokens: Vec<u32>,
        seq_len: usize,
        stride: usize,
        count: usize,
    },
    Samples {
        samples: Vec<Sample>,
    },
}

pub(crate) struct SampleSource {
    kind: SourceKind,
    order: Vec<usize>,
    next: usize,
    shuffle: bool,
    pub(crate) epochs: u64,
}

impl SampleSource {
    pub(crate) fn new(kind: SourceKind, shuffle: bool, rng: &mut Rng) -> Result<Self, String> {
        let n = match &kind {
            SourceKind::Windows { count, .. } => *count,
            SourceKind::Samples { samples } => samples.len(),
        };
        if n == 0 {
            return Err("no training samples produced from data".into());
        }
        let mut order: Vec<usize> = (0..n).collect();
        if shuffle && n > 1 {
            shuffle_indices(&mut order, rng);
        }
        Ok(SampleSource {
            kind,
            order,
            next: 0,
            shuffle,
            epochs: 0,
        })
    }

    pub(crate) fn len(&self) -> usize {
        match &self.kind {
            SourceKind::Windows { count, .. } => *count,
            SourceKind::Samples { samples } => samples.len(),
        }
    }

    fn sample_at(&self, idx: usize) -> Sample {
        match &self.kind {
            SourceKind::Windows {
                tokens,
                seq_len,
                stride,
                ..
            } => {
                let start = idx * stride;
                Sample {
                    input: tokens[start..start + seq_len].to_vec(),
                    targets: tokens[start + 1..start + 1 + seq_len].to_vec(),
                    mask: None,
                }
            }
            SourceKind::Samples { samples } => samples[idx].clone(),
        }
    }

    pub(crate) fn next_cyclic(&mut self, rng: &mut Rng) -> Sample {
        let n = self.len();
        if self.next >= n {
            self.next = 0;
            self.epochs += 1;
            if self.shuffle && n > 1 {
                shuffle_indices(&mut self.order, rng);
            }
        }
        let idx = if self.shuffle && n > 1 {
            self.order[self.next]
        } else {
            self.next
        };
        self.next += 1;
        self.sample_at(idx)
    }
}

pub(crate) fn synthetic_tokens(vocab: u32, seq_len: usize, steps: u64) -> Vec<u32> {
    // A repeating short cycle: the model can learn the pattern, so loss drops.
    let period = vocab.clamp(2, 32);
    let n_windows = (steps as usize).clamp(1, 8);
    let needed = n_windows * seq_len + 1;
    (0..needed).map(|i| (i as u32 * 7 + 1) % period).collect()
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum DataKind {
    Shards,
    Jsonl,
}

fn is_val_name(name: &str) -> bool {
    name.starts_with("val-")
        || name.starts_with("val.")
        || name.starts_with("eval-")
        || name.starts_with("eval.")
}

pub(crate) fn resolve_files(
    paths: &[String],
    role: &str,
) -> Result<(Vec<PathBuf>, DataKind), String> {
    if paths.is_empty() {
        return Err("no data path provided (--data or recipe [data].shards)".into());
    }
    let mut files: Vec<PathBuf> = Vec::new();
    for raw in paths {
        let p = Path::new(raw);
        let meta = std::fs::metadata(p).map_err(|e| format!("cannot stat {raw}: {e}"))?;
        if meta.is_dir() {
            let mut entries: Vec<PathBuf> = std::fs::read_dir(p)
                .map_err(|e| format!("cannot read directory {raw}: {e}"))?
                .filter_map(|e| e.ok().map(|e| e.path()))
                .filter(|p| p.is_file())
                .filter(|p| {
                    let name = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
                    name.ends_with(".jsonl") || name.ends_with(".0zdata")
                })
                .collect();
            entries.sort();
            if entries.is_empty() {
                return Err(format!("directory {raw} has no .0zdata or .jsonl files"));
            }
            let val_entries: Vec<PathBuf> = entries
                .iter()
                .filter(|p| is_val_name(p.file_name().and_then(|n| n.to_str()).unwrap_or("")))
                .cloned()
                .collect();
            let train_entries: Vec<PathBuf> = entries
                .iter()
                .filter(|p| !is_val_name(p.file_name().and_then(|n| n.to_str()).unwrap_or("")))
                .cloned()
                .collect();
            let selected = if role == "val" {
                if !val_entries.is_empty() {
                    val_entries
                } else {
                    entries
                }
            } else if !train_entries.is_empty() {
                train_entries
            } else {
                entries
            };
            files.extend(selected);
        } else {
            files.push(p.to_path_buf());
        }
    }
    if files.is_empty() {
        return Err("no data files resolved".into());
    }
    let mut kind: Option<DataKind> = None;
    for f in &files {
        let is_jsonl = f.extension().and_then(|e| e.to_str()) == Some("jsonl");
        let k = if is_jsonl {
            DataKind::Jsonl
        } else {
            DataKind::Shards
        };
        match kind {
            None => kind = Some(k),
            Some(prev) if prev != k => {
                return Err(format!(
                    "cannot mix .0zdata shards and .jsonl in the same dataset (at {})",
                    f.display()
                ));
            }
            _ => {}
        }
    }
    Ok((files, kind.unwrap_or(DataKind::Shards)))
}

pub(crate) fn load_shard_tokens(files: &[PathBuf], cfg: &ModelConfig) -> Result<Vec<u32>, String> {
    let mut tokens = Vec::new();
    for path in files {
        let d = TokenData::open(path)
            .map_err(|e| format!("cannot load data {}: {e}", path.display()))?;
        if d.tokens.iter().any(|&t| t >= cfg.vocab_size) {
            return Err(format!(
                "data {} contains token ids >= model vocab_size {}",
                path.display(),
                cfg.vocab_size
            ));
        }
        tokens.extend_from_slice(&d.tokens);
    }
    Ok(tokens)
}

fn reasoning_field(v: &JsonValue) -> Option<String> {
    ["reasoning", "reasoning_content", "thinking"]
        .iter()
        .find_map(|key| {
            v.get(key)
                .and_then(|x| x.as_str())
                .filter(|s| !s.trim().is_empty())
                .map(ToOwned::to_owned)
        })
}

fn assistant_message(content: &str, reasoning: Option<String>) -> ChatMessage {
    match reasoning {
        Some(r) => ChatMessage::with_reasoning("assistant", content, r),
        None => ChatMessage::new("assistant", content),
    }
}

pub(crate) fn parse_chat_example(v: &JsonValue) -> Result<Vec<ChatMessage>, String> {
    if let Some(msgs) = v.get("messages") {
        let arr = msgs.as_array().ok_or("`messages` must be an array")?;
        if arr.is_empty() {
            return Err("`messages` is empty".into());
        }
        let mut out = Vec::with_capacity(arr.len());
        for (i, m) in arr.iter().enumerate() {
            let role = m
                .get("role")
                .and_then(|r| r.as_str())
                .ok_or_else(|| format!("message {i} missing string `role`"))?;
            let reasoning = reasoning_field(m);
            let content = match m.get("content").and_then(|c| c.as_str()) {
                Some(c) => c,
                None if reasoning.is_some() => "",
                None => {
                    return Err(format!("message {i} missing string `content`"));
                }
            };
            out.push(match reasoning {
                Some(r) => ChatMessage::with_reasoning(role, content, r),
                None => ChatMessage::new(role, content),
            });
        }
        return Ok(out);
    }
    if let (Some(p), Some(r)) = (
        v.get("prompt").and_then(|x| x.as_str()),
        v.get("response").and_then(|x| x.as_str()),
    ) {
        return Ok(vec![
            ChatMessage::new("user", p),
            assistant_message(r, reasoning_field(v)),
        ]);
    }
    if let (Some(u), Some(a)) = (
        v.get("user").and_then(|x| x.as_str()),
        v.get("assistant").and_then(|x| x.as_str()),
    ) {
        return Ok(vec![
            ChatMessage::new("user", u),
            assistant_message(a, reasoning_field(v)),
        ]);
    }
    if let Some(inst) = v.get("instruction").and_then(|x| x.as_str()) {
        let output = v
            .get("output")
            .and_then(|x| x.as_str())
            .or_else(|| v.get("response").and_then(|x| x.as_str()))
            .ok_or("instruction example missing string `output`")?;
        let input = v.get("input").and_then(|x| x.as_str()).unwrap_or("");
        let prompt = if input.trim().is_empty() {
            inst.to_string()
        } else {
            format!("{inst}\n\n{input}")
        };
        return Ok(vec![
            ChatMessage::new("user", prompt),
            assistant_message(output, reasoning_field(v)),
        ]);
    }
    Err("expected {\"messages\":[...]}, {\"prompt\",\"response\"}, {\"user\",\"assistant\"}, or {\"instruction\",\"input\",\"output\"}".into())
}

pub(crate) fn load_jsonl_samples(
    files: &[PathBuf],
    vocab: &BpeVocab,
    cfg: &ModelConfig,
    max_len: usize,
) -> Result<Vec<Sample>, String> {
    let mut samples = Vec::new();
    for path in files {
        let src = std::fs::read_to_string(path)
            .map_err(|e| format!("cannot read {}: {e}", path.display()))?;
        for (idx, line) in src.lines().enumerate() {
            let lineno = idx + 1;
            let line = line.trim();
            if line.is_empty() {
                continue;
            }
            let val = parse_json(line)
                .map_err(|e| format!("{}:{lineno}: invalid JSON: {e}", path.display()))?;
            let msgs = parse_chat_example(&val)
                .map_err(|e| format!("{}:{lineno}: {e}", path.display()))?;
            let (tokens, mask) = encode_chat_sft(&msgs, vocab)
                .map_err(|e| format!("{}:{lineno}: {e}", path.display()))?;
            if let Some(&bad) = tokens.iter().find(|&&t| t >= cfg.vocab_size) {
                return Err(format!(
                    "{}:{lineno}: token id {bad} >= model vocab_size {} (vocab mismatch?)",
                    path.display(),
                    cfg.vocab_size
                ));
            }
            push_doc_chunks(&tokens, &mask, max_len, &mut samples);
        }
    }
    Ok(samples)
}

static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Write `bytes` to a uniquely named temporary file beside `path` and
/// atomically rename it into place.
pub(crate) fn atomic_write(path: &str, bytes: &[u8]) -> Result<(), String> {
    let target = Path::new(path);
    if let Some(parent) = target.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
    }
    let dir = target
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let name = target
        .file_name()
        .ok_or_else(|| format!("invalid output path: {path}"))?
        .to_string_lossy();
    let mut last_err = None;
    for _ in 0..16 {
        let seq = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let tmp = dir.join(format!(".{name}.tmp.{}.{seq}", std::process::id()));
        match std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&tmp)
        {
            Ok(mut file) => {
                let res = (|| -> std::io::Result<()> {
                    file.write_all(bytes)?;
                    file.sync_all()?;
                    drop(file);
                    std::fs::rename(&tmp, target)
                })();
                if let Err(e) = res {
                    let _ = std::fs::remove_file(&tmp);
                    return Err(e.to_string());
                }
                return Ok(());
            }
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
                last_err = Some(e);
            }
            Err(e) => return Err(e.to_string()),
        }
    }
    Err(last_err
        .map(|e| e.to_string())
        .unwrap_or_else(|| "could not allocate temporary file".into()))
}

pub(crate) fn save_model(weights: &Weights, cfg: &ModelConfig, path: &str) -> Result<(), String> {
    let writer = weights.to_model_writer(cfg, &cfg.to_toml());
    let bytes = writer
        .finish()
        .map_err(|e| format!("serialize failed: {e}"))?;
    atomic_write(path, &bytes)
}

pub(crate) fn checkpoint_targets(path: &str, with_opt: bool, has_vocab: bool) -> Vec<String> {
    let mut targets = vec![path.to_string()];
    if with_opt {
        targets.push(format!("{path}.opt"));
    }
    targets.push(format!("{path}.config.toml"));
    if has_vocab {
        targets.push(format!("{path}.0ztok"));
    }
    targets
}

pub(crate) fn check_checkpoint_overwrite(
    path: &str,
    with_opt: bool,
    has_vocab: bool,
    overwrite: bool,
) -> Result<(), String> {
    if overwrite {
        return Ok(());
    }
    for target in checkpoint_targets(path, with_opt, has_vocab) {
        if Path::new(&target).exists() {
            return Err(format!(
                "refusing to overwrite existing checkpoint file {target} (pass --overwrite)"
            ));
        }
    }
    Ok(())
}

pub(crate) fn write_checkpoint_sidecars(
    cfg: &ModelConfig,
    path: &str,
    vocab: Option<&BpeVocab>,
) -> Result<(), String> {
    let cfg_path = format!("{path}.config.toml");
    atomic_write(&cfg_path, cfg.to_toml().as_bytes())?;
    if let Some(v) = vocab {
        let vp = format!("{path}.0ztok");
        if let Some(parent) = Path::new(&vp).parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)
                    .map_err(|e| format!("cannot create checkpoint dir: {e}"))?;
            }
        }
        v.save(&vp)
            .map_err(|e| format!("cannot save tokenizer sidecar {vp}: {e}"))?;
    }
    Ok(())
}

fn save_checkpoint(
    trainer: &Trainer,
    path: &str,
    with_opt: bool,
    overwrite: bool,
    vocab: Option<&BpeVocab>,
) -> Result<(), String> {
    check_checkpoint_overwrite(path, with_opt, vocab.is_some(), overwrite)?;
    save_model(&trainer.weights, &trainer.cfg, path)?;
    if with_opt {
        let opt_path = format!("{path}.opt");
        atomic_write(&opt_path, &trainer.optimizer_state())?;
    }
    write_checkpoint_sidecars(&trainer.cfg, path, vocab)?;
    Ok(())
}

pub(crate) fn available_ram_bytes() -> Option<u64> {
    let src = std::fs::read_to_string("/proc/meminfo").ok()?;
    for line in src.lines() {
        if let Some(rest) = line.strip_prefix("MemAvailable:") {
            let kb: u64 = rest.split_whitespace().next()?.parse().ok()?;
            return Some(kb.saturating_mul(1024));
        }
    }
    None
}

fn estimate_training_memory_bytes(cfg: &ModelConfig, batch_samples: usize, seq_len: usize) -> u64 {
    let params = cfg.param_count().total;
    // weights + grads + Adam m/v + flattened/temporary copies (conservative).
    let param_bytes = params.saturating_mul(4).saturating_mul(5);
    let d = cfg.d_model as u64;
    let ff = cfg.expert_dim as u64;
    let per_token = d
        .saturating_mul(16)
        .saturating_add(ff.saturating_mul(12))
        .saturating_mul(4);
    let activation = per_token
        .saturating_mul(batch_samples as u64)
        .saturating_mul(seq_len.max(1) as u64)
        .saturating_mul(4);
    param_bytes.saturating_add(activation)
}

pub(crate) fn check_cpu_memory(
    cfg: &ModelConfig,
    batch_samples: usize,
    seq_len: usize,
) -> Result<(), String> {
    let estimate = estimate_training_memory_bytes(cfg, batch_samples, seq_len);
    if let Some(avail) = available_ram_bytes() {
        let budget = avail.saturating_mul(80) / 100;
        if estimate > budget {
            return Err(format!(
                "estimated CPU training memory {:.1} MiB exceeds 80% of available RAM {:.1} MiB; reduce --batch-size/--grad-accum/--seq-len or use a smaller model",
                estimate as f64 / (1024.0 * 1024.0),
                avail as f64 / (1024.0 * 1024.0)
            ));
        }
    }
    Ok(())
}

pub(crate) fn estimate_device_memory_bytes(
    cfg: &ModelConfig,
    batch_samples: usize,
    seq_len: usize,
) -> u64 {
    let params = cfg.param_count().total;
    let param_bytes = params.saturating_mul(4).saturating_mul(5);
    let d = cfg.d_model as u64;
    let ff = cfg.expert_dim as u64;
    let per_token = d
        .saturating_mul(20)
        .saturating_add(ff.saturating_mul(16))
        .saturating_mul(4);
    let activation = per_token
        .saturating_mul(batch_samples as u64)
        .saturating_mul(seq_len.max(1) as u64)
        .saturating_mul(4);
    param_bytes.saturating_add(activation)
}

pub(crate) fn check_device_memory(
    cfg: &ModelConfig,
    batch_samples: usize,
    seq_len: usize,
    free_bytes: usize,
    device_name: &str,
) -> Result<(), String> {
    let estimate = estimate_device_memory_bytes(cfg, batch_samples, seq_len);
    let budget = (free_bytes as u64).saturating_mul(85) / 100;
    if estimate > budget {
        return Err(format!(
            "estimated CUDA memory {:.1} MiB exceeds 85% of free VRAM {:.1} MiB on {device_name}; reduce --batch-size/--grad-accum/--seq-len or use a smaller model",
            estimate as f64 / (1024.0 * 1024.0),
            free_bytes as f64 / (1024.0 * 1024.0)
        ));
    }
    Ok(())
}

fn with_step_suffix(path: &str, global_step: u64) -> String {
    if let Some(stem) = path.strip_suffix(".0z") {
        format!("{stem}.step{global_step:07}.0z")
    } else {
        format!("{path}.step{global_step:07}.0z")
    }
}

pub(crate) fn periodic_save_path(a: &Args, global_step: u64) -> Option<String> {
    if let Some(dir) = &a.checkpoint_dir {
        return Some(format!("{dir}/{}-step{global_step:07}.0z", a.run_name));
    }
    a.save
        .as_ref()
        .map(|path| with_step_suffix(path, global_step))
}

pub(crate) fn final_save_path(a: &Args) -> Option<String> {
    if let Some(path) = &a.save {
        return Some(path.clone());
    }
    a.checkpoint_dir
        .as_ref()
        .map(|dir| format!("{dir}/{}-final.0z", a.run_name))
}

pub fn run(args: &[String]) -> i32 {
    match run_inner(args) {
        Ok(()) => 0,
        Err((code, msg)) => {
            eprintln!("{msg}");
            if code == 2 {
                eprintln!("{USAGE}");
            }
            code
        }
    }
}

fn run_inner(args: &[String]) -> Result<(), (i32, String)> {
    let a = parse(args).map_err(|e| (2, e))?;
    if a.device_kind == DeviceKind::Cuda {
        return Err((
            2,
            "--device cuda/N selects CUDA; use `0z train-gpu` (built with CUDA support) for GPU training".into(),
        ));
    }
    if a.epochs.is_some() && a.data.is_empty() {
        return Err((2, "--epochs requires explicit --data".into()));
    }
    let Some(config_path) = &a.config else {
        return Err((
            2,
            "--config is required (or set model_config in --train-config)".into(),
        ));
    };

    let cfg_src = std::fs::read_to_string(config_path)
        .map_err(|e| (1, format!("cannot read config {config_path}: {e}")))?;
    let cfg =
        ModelConfig::from_toml_str(&cfg_src).map_err(|e| (1, format!("config error: {e}")))?;
    if a.seq_len > cfg.context_len {
        return Err((
            2,
            format!(
                "--seq-len {} exceeds model context_len {}",
                a.seq_len, cfg.context_len
            ),
        ));
    }
    let max_len = if a.seq_len_explicit {
        a.seq_len
    } else {
        cfg.context_len
    };
    if max_len == 0 {
        return Err((2, "effective sequence length is 0".into()));
    }

    let vocab: Option<BpeVocab> = match &a.vocab {
        Some(path) => {
            Some(BpeVocab::load(path).map_err(|e| (1, format!("cannot load vocab {path}: {e}")))?)
        }
        None => None,
    };

    // Resolve data inputs (shards or JSONL chat files) before setting
    // stage-specific defaults so posttrain/finetune can auto-apply doc masking
    // to tokenized chat shards while JSONL always uses the exact template mask.
    let (data_files, data_kind) = if a.data.is_empty() {
        if a.stage.is_supervised() {
            return Err((
                1,
                format!(
                    "--stage {} requires --data FILE/DIR (JSONL chat or tokenized shards)",
                    a.stage
                ),
            ));
        }
        // Synthetic smoke data remains supported for quick CPU pipeline tests.
        (Vec::new(), DataKind::Shards)
    } else {
        resolve_files(&a.data, "train").map_err(|e| (1, e))?
    };

    let mut by_doc = a.by_doc;
    let mut mask_prompt = a.mask_prompt;
    if a.stage.is_supervised() && data_kind == DataKind::Shards {
        by_doc = true;
        mask_prompt = true;
    }
    if data_kind == DataKind::Jsonl {
        if !a.stage.is_supervised() {
            return Err((
                2,
                format!(
                    "--stage {} does not accept JSONL chat data; use --stage posttrain or finetune",
                    a.stage
                ),
            ));
        }
        if vocab.is_none() {
            return Err((2, "JSONL chat training requires --vocab FILE.0ztok".into()));
        }
    }

    let data_tokens: Vec<u32> = if data_files.is_empty() {
        synthetic_tokens(cfg.vocab_size, max_len, a.steps)
    } else if data_kind == DataKind::Shards {
        load_shard_tokens(&data_files, &cfg).map_err(|e| (1, e))?
    } else {
        Vec::new()
    };

    let train_samples: Vec<Sample> = if data_kind == DataKind::Jsonl {
        load_jsonl_samples(
            &data_files,
            vocab.as_ref().expect("validated vocab"),
            &cfg,
            max_len,
        )
        .map_err(|e| (1, e))?
    } else if by_doc {
        build_doc_samples(&data_tokens, max_len, mask_prompt, vocab.as_ref())
    } else {
        Vec::new()
    };

    let kind = if data_kind == DataKind::Jsonl || by_doc {
        if train_samples.is_empty() {
            return Err((
                1,
                "no training samples produced (check --by-doc/--mask-prompt/data)".into(),
            ));
        }
        SourceKind::Samples {
            samples: train_samples,
        }
    } else {
        if data_tokens.len() < a.seq_len + 1 {
            return Err((
                1,
                format!(
                    "not enough tokens: need at least {} (seq_len + 1), have {}",
                    a.seq_len + 1,
                    data_tokens.len()
                ),
            ));
        }
        let stride = if a.stride > 0 {
            a.stride.min(a.seq_len)
        } else {
            a.seq_len
        };
        let max_start = data_tokens.len() - a.seq_len - 1;
        let count = max_start / stride + 1;
        SourceKind::Windows {
            tokens: data_tokens,
            seq_len: a.seq_len,
            stride,
            count,
        }
    };

    let mut rng = Rng::new(a.seed);
    let mut source = SampleSource::new(kind, a.shuffle, &mut rng).map_err(|e| (1, e))?;
    let batch_total = a
        .batch_size
        .checked_mul(a.grad_accum)
        .ok_or((2, "--batch-size * --grad-accum overflow".to_string()))?;
    let data_len = source.len();
    let steps = match a.epochs {
        Some(epochs) => {
            let total = steps_for_epochs(epochs, data_len, batch_total).map_err(|e| (2, e))?;
            println!(
                "epochs={epochs} data_samples={data_len} effective_batch={batch_total} derived_steps={total}"
            );
            total
        }
        None => a.steps,
    };
    let train_seq_len = if data_kind == DataKind::Shards && !by_doc && !a.data.is_empty() {
        a.seq_len
    } else {
        max_len
    };
    check_cpu_memory(&cfg, batch_total, train_seq_len).map_err(|e| (1, e))?;
    if let Some(path) = final_save_path(&a) {
        check_checkpoint_overwrite(&path, a.checkpoint, vocab.is_some(), a.overwrite)
            .map_err(|e| (1, e))?;
    }

    // Validation set.
    let mut val_samples: Vec<Sample> = Vec::new();
    if !a.val_data.is_empty() {
        let (val_files, val_kind) = resolve_files(&a.val_data, "val").map_err(|e| (1, e))?;
        if val_kind == DataKind::Jsonl {
            if !a.stage.is_supervised() {
                return Err((
                    2,
                    "JSONL validation data requires --stage posttrain or finetune".into(),
                ));
            }
            val_samples = load_jsonl_samples(
                &val_files,
                vocab.as_ref().expect("validated vocab"),
                &cfg,
                max_len,
            )
            .map_err(|e| (1, e))?;
        } else {
            let vtokens = load_shard_tokens(&val_files, &cfg).map_err(|e| (1, e))?;
            if by_doc || mask_prompt {
                val_samples = build_doc_samples(&vtokens, max_len, mask_prompt, vocab.as_ref());
            } else {
                build_window_samples(&vtokens, a.seq_len, a.stride, &mut val_samples);
            }
        }
        if val_samples.is_empty() {
            return Err((1, "validation data produced no samples".into()));
        }
    }

    let weights = if let Some(path) = &a.resume {
        let bytes =
            std::fs::read(path).map_err(|e| (1, format!("cannot read resume file {path}: {e}")))?;
        let file = ModelFile::parse(&bytes)
            .map_err(|e| (1, format!("cannot parse resume file {path}: {e}")))?;
        let w = Weights::from_model_file_with_config(&file, &cfg)
            .map_err(|e| (1, format!("cannot load resume weights {path}: {e}")))?;
        println!("resumed weights from {path}");
        w
    } else {
        Weights::random(&cfg, &mut rng)
    };
    let opt_cfg = AdamWConfig {
        lr: a.lr,
        beta1: a.beta1,
        beta2: a.beta2,
        eps: a.eps,
        weight_decay: a.weight_decay,
        grad_clip: a.grad_clip,
    };
    let mut trainer = Trainer::new(cfg.clone(), weights, opt_cfg);
    if let Some(path) = &a.resume {
        let opt_path = format!("{path}.opt");
        if a.checkpoint {
            match std::fs::read(&opt_path) {
                Ok(bytes) => match trainer.load_optimizer_state(&bytes) {
                    Ok(()) => {
                        println!(
                            "resumed optimizer state from {opt_path} at step {}",
                            trainer.steps
                        );
                    }
                    Err(e) => {
                        return Err((1, format!("cannot load optimizer state {opt_path}: {e}")))
                    }
                },
                Err(_) => {
                    println!("no optimizer state sidecar at {opt_path}; starting fresh optimizer");
                }
            }
        }
    }

    let global_start = trainer.steps;
    let schedule_total = a.total_steps.unwrap_or(global_start + steps);
    println!(
        "stage={} data={} samples={} val_samples={} seq_len={} batch_size={} grad_accum={} effective_batch={} shuffle={} mask_prompt={} global_start={} schedule_total={}",
        a.stage,
        if data_files.is_empty() { "synthetic".to_string() } else { format!("{data_kind:?}") },
        data_len,
        val_samples.len(),
        if kind_uses_windows(&a, data_kind, by_doc) { a.seq_len } else { max_len },
        a.batch_size,
        a.grad_accum,
        batch_total,
        a.shuffle,
        mask_prompt || data_kind == DataKind::Jsonl,
        global_start,
        schedule_total
    );

    let eval_val = |trainer: &Trainer, max_samples: usize| -> Option<LossAccumulator> {
        let mut acc = LossAccumulator::new();
        for s in val_samples.iter().take(max_samples) {
            let active = supervised_token_weight(s.mask.as_deref(), s.targets.len());
            if active <= 0.0 {
                continue;
            }
            let loss = trainer.eval_loss_masked(&s.input, &s.targets, s.mask.as_deref());
            acc.add_weighted(loss, active);
        }
        acc.token_weighted_loss().map(|_| acc)
    };

    // Report held-out loss before training so fine-tuning progress is visible.
    if let Some(v) = eval_val(&trainer, usize::MAX) {
        println!(
            "initial {} val_samples={}",
            format_val_metrics(&v),
            val_samples.len()
        );
    }

    let mut tokens_seen = 0usize;
    let mut first_loss = None;
    let mut last_loss = 0.0f32;
    let mut last_norm = 0.0f32;

    for step in 1..=steps {
        let global_step = global_start + step;
        let lr = scheduled_lr(global_step, schedule_total, a.lr, a.lr_min, a.warmup);
        trainer.opt.cfg.lr = lr;

        let mut batch: Vec<Sample> = Vec::with_capacity(batch_total);
        for _ in 0..batch_total {
            batch.push(source.next_cyclic(&mut rng));
        }
        #[allow(clippy::type_complexity)]
        let refs: Vec<(&[u32], &[u32], Option<&[f32]>)> = batch
            .iter()
            .map(|s| (s.input.as_slice(), s.targets.as_slice(), s.mask.as_deref()))
            .collect();
        let stats = trainer.train_batch_masked(&refs);

        tokens_seen += stats.tokens;
        if first_loss.is_none() {
            first_loss = Some(stats.loss);
        }
        last_loss = stats.loss;
        last_norm = stats.grad_norm;
        if step == 1 || step == steps || step % a.log_every == 0 {
            let eval_note = if a.eval_every > 0 && step % a.eval_every == 0 {
                match eval_val(&trainer, 64) {
                    Some(v) => format!(" {}", format_val_metrics(&v)),
                    None => String::new(),
                }
            } else {
                String::new()
            };
            println!(
                "step {step}/{} loss={:.4} grad_norm={:.3} tokens={}{}",
                steps, stats.loss, stats.grad_norm, stats.tokens, eval_note
            );
        }
        if a.save_every > 0 && step % a.save_every == 0 && step != steps {
            if let Some(path) = periodic_save_path(&a, global_step) {
                save_checkpoint(&trainer, &path, a.checkpoint, a.overwrite, vocab.as_ref())
                    .map_err(|e| (1, format!("checkpoint save failed: {e}")))?;
                println!("saved checkpoint to {path} at step {global_step}");
            }
        }
    }

    println!(
        "done: stage={} steps={} global_step={} tokens_seen={} first_loss={:.4} last_loss={:.4} grad_norm={:.3} data_samples={} epochs={}",
        a.stage,
        steps,
        global_start + steps,
        tokens_seen,
        first_loss.unwrap_or(0.0),
        last_loss,
        last_norm,
        data_len,
        source.epochs
    );

    if let Some(v) = eval_val(&trainer, usize::MAX) {
        println!(
            "final {} val_samples={}",
            format_val_metrics(&v),
            val_samples.len()
        );
    }

    if let Some(path) = final_save_path(&a) {
        save_checkpoint(&trainer, &path, a.checkpoint, a.overwrite, vocab.as_ref())
            .map_err(|e| (1, format!("cannot write {path}: {e}")))?;
        println!("saved model to {path}");
    }
    Ok(())
}

fn kind_uses_windows(a: &Args, data_kind: DataKind, by_doc: bool) -> bool {
    data_kind == DataKind::Shards && !by_doc && !a.data.is_empty()
}

/// Format canonical token-weighted validation loss and the separately labelled
/// diagnostic sample-averaged loss.
pub(crate) fn format_val_metrics(acc: &LossAccumulator) -> String {
    let token = acc.token_weighted_loss().unwrap_or(f64::NAN);
    let sample = acc.sample_averaged_loss().unwrap_or(f64::NAN);
    format!(
        "val_loss={token:.4} val_sample_loss={sample:.4} val_supervised_tokens={} val_samples_evaluated={}",
        acc.supervised_tokens() as usize,
        acc.samples_evaluated()
    )
}

#[cfg(test)]
#[path = "train_tests.rs"]
mod tests;
