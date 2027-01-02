//! `0z train-gpu` — device-backed training loop (CUDA via `zero-gpu`).
//!
//! Uses the same buffer-based training graph as the CPU parity tests, but maps
//! every op to our own CUDA kernels. Supports the same staged pipeline as
//! `0z train`: token-shard pretraining/midtraining, JSONL/shards SFT with
//! prompt masking, `--resume` (`.0z` + `.opt` sidecar), batch accumulation,
//! cosine LR schedule, validation loss and periodic checkpoints.
//! Gradient checkpointing is enabled by default (disable with `--no-checkpoint`).

use std::path::Path;

use zero_core::{ModelConfig, Rng};
use zero_format::ModelFile;
use zero_model::Weights;
use zero_tokenizer::BpeVocab;
use zero_train::{
    supervised_token_weight, AdamWConfig, DeviceTrainer, GpuBackend, LossAccumulator,
};

use super::train::{
    atomic_write, build_doc_samples, build_window_samples, check_checkpoint_overwrite,
    check_device_memory, final_save_path, format_val_metrics, load_jsonl_samples,
    load_shard_tokens, parse, periodic_save_path, resolve_files, save_model, scheduled_lr,
    steps_for_epochs, synthetic_tokens, write_checkpoint_sidecars, DataKind, DeviceKind, Sample,
    SampleSource, SourceKind,
};

const USAGE: &str = "\
usage: 0z train-gpu --config FILE [--data FILE.0zdata|DIR|FILE.jsonl]... [--steps N]
                    [--seq-len N] [--stride N] [--batch-size N] [--grad-accum N]
                    [--lr F] [--lr-min F] [--warmup N] [--total-steps N]
                    [--weight-decay F] [--grad-clip F] [--seed N]
                    [--stage pretrain|midtrain|posttrain|finetune]
                    [--train-config FILE] [--resume FILE.0z] [--save FILE.0z]
                    [--checkpoint-dir DIR] [--save-every N] [--log-every N]
                    [--by-doc] [--shuffle] [--vocab FILE.0ztok] [--mask-prompt]
                    [--val-data FILE.0zdata|DIR|FILE.jsonl]... [--eval-every N]
                    [--device N] [--no-checkpoint]";

fn save_gpu_checkpoint(
    trainer: &DeviceTrainer<GpuBackend>,
    path: &str,
    with_opt: bool,
    overwrite: bool,
    vocab: Option<&BpeVocab>,
) -> Result<(), String> {
    check_checkpoint_overwrite(path, with_opt, vocab.is_some(), overwrite)?;
    let host = trainer.weights_to_host().map_err(|e| e.to_string())?;
    save_model(&host, &trainer.cfg, path)?;
    if with_opt {
        let opt_path = format!("{path}.opt");
        atomic_write(&opt_path, &trainer.optimizer_state()?)?;
    }
    write_checkpoint_sidecars(&trainer.cfg, path, vocab)?;
    Ok(())
}

fn run_inner(args: &[String]) -> Result<(), (i32, String)> {
    let a = parse(args).map_err(|e| (2, e))?;
    if a.device_explicit && a.device_kind == DeviceKind::Cpu {
        return Err((
            2,
            "--device cpu selects CPU; use `0z train` for CPU training".into(),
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

    // Data setup mirrors the CPU staged trainer exactly.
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
    if let Some(path) = final_save_path(&a) {
        check_checkpoint_overwrite(&path, a.checkpoint, vocab.is_some(), a.overwrite)
            .map_err(|e| (1, e))?;
    }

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

    let be = GpuBackend::open(a.device)
        .map_err(|e| (1, format!("cannot open CUDA device {}: {e}", a.device)))?;
    println!(
        "device [{}] {}  (checkpoint={})",
        be.device().info().ordinal,
        be.device().info().name,
        if a.checkpoint { "on" } else { "off" }
    );
    match be.device().memory_info() {
        Ok((free, total)) => {
            check_device_memory(
                &cfg,
                batch_total,
                train_seq_len,
                free,
                &be.device().info().name,
            )
            .map_err(|e| (1, e))?;
            println!(
                "device memory: free={:.1} MiB total={:.1} MiB",
                free as f64 / (1024.0 * 1024.0),
                total as f64 / (1024.0 * 1024.0)
            );
        }
        Err(e) => {
            return Err((1, format!("cannot query CUDA memory: {e}")));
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
    let mut trainer = DeviceTrainer::new(be, cfg.clone(), &weights, opt_cfg, a.checkpoint)
        .map_err(|e| (1, format!("cannot initialize trainer on device: {e}")))?;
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
    let uses_windows = data_kind == DataKind::Shards && !by_doc && !a.data.is_empty();
    println!(
        "stage={} data={} samples={} val_samples={} seq_len={} batch_size={} grad_accum={} effective_batch={} shuffle={} mask_prompt={} global_start={} schedule_total={}",
        a.stage,
        if data_files.is_empty() { "synthetic".to_string() } else { format!("{data_kind:?}") },
        data_len,
        val_samples.len(),
        if uses_windows { a.seq_len } else { max_len },
        a.batch_size,
        a.grad_accum,
        batch_total,
        a.shuffle,
        mask_prompt || data_kind == DataKind::Jsonl,
        global_start,
        schedule_total
    );

    let eval_val =
        |trainer: &DeviceTrainer<GpuBackend>, max_samples: usize| -> Option<LossAccumulator> {
            let mut acc = LossAccumulator::new();
            for s in val_samples.iter().take(max_samples) {
                let active = supervised_token_weight(s.mask.as_deref(), s.targets.len());
                if active <= 0.0 {
                    continue;
                }
                match trainer.eval_loss_masked(&s.input, &s.targets, s.mask.as_deref()) {
                    Ok(v) => {
                        acc.add_weighted(v, active);
                    }
                    Err(e) => {
                        eprintln!("val eval failed: {e}");
                        return None;
                    }
                }
            }
            acc.token_weighted_loss().map(|_| acc)
        };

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
        trainer.opt_cfg.lr = lr;

        let mut batch: Vec<Sample> = Vec::with_capacity(batch_total);
        for _ in 0..batch_total {
            batch.push(source.next_cyclic(&mut rng));
        }
        #[allow(clippy::type_complexity)]
        let refs: Vec<(&[u32], &[u32], Option<&[f32]>)> = batch
            .iter()
            .map(|s| (s.input.as_slice(), s.targets.as_slice(), s.mask.as_deref()))
            .collect();
        let stats = trainer
            .train_batch_masked(&refs)
            .map_err(|e| (1, format!("step {step} failed: {e}")))?;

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
                save_gpu_checkpoint(&trainer, &path, a.checkpoint, a.overwrite, vocab.as_ref())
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
        if let Some(parent) = Path::new(&path).parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)
                    .map_err(|e| (1, format!("cannot create checkpoint dir: {e}")))?;
            }
        }
        save_gpu_checkpoint(&trainer, &path, a.checkpoint, a.overwrite, vocab.as_ref())
            .map_err(|e| (1, format!("cannot write {path}: {e}")))?;
        println!("saved model to {path}");
    }
    Ok(())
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
