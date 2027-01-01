use super::*;

#[test]
fn parse_validates_optimizer_numbers_and_run_name() {
    let args = |extra: &[&str]| -> Vec<String> {
        let mut v = vec!["--config".to_string(), "model.toml".to_string()];
        v.extend(extra.iter().map(|s| s.to_string()));
        v
    };
    assert!(parse(&args(&["--lr", "nan"])).is_err());
    assert!(parse(&args(&["--lr", "inf"])).is_err());
    assert!(parse(&args(&["--lr", "-0.1"])).is_err());
    assert!(parse(&args(&["--lr", "0.1", "--lr-min", "nan"])).is_err());
    assert!(parse(&args(&["--lr", "0.1", "--lr-min", "0.2"])).is_err());
    assert!(parse(&args(&["--weight-decay", "-0.1"])).is_err());
    assert!(parse(&args(&["--weight-decay", "nan"])).is_err());
    assert!(parse(&args(&["--beta1", "1.0"])).is_err());
    assert!(parse(&args(&["--beta2", "nan"])).is_err());
    assert!(parse(&args(&["--eps", "0"])).is_err());
    assert!(parse(&args(&["--eps", "inf"])).is_err());
    assert!(parse(&args(&["--grad-clip", "nan"])).is_err());
    assert!(parse(&args(&["--grad-clip", "-1"])).is_err());
    assert!(parse(&args(&["--run-name", "../escape"])).is_err());
    assert!(parse(&args(&["--run-name", "bad/name"])).is_err());
    assert!(parse(&args(&["--run-name", ".."])).is_err());
    let a = parse(&args(&[
        "--lr",
        "0.001",
        "--lr-min",
        "0.0001",
        "--beta1",
        "0.9",
        "--beta2",
        "0.99",
        "--eps",
        "1e-8",
        "--grad-clip",
        "0",
        "--run-name",
        "ok-name_2",
    ]))
    .unwrap();
    assert_eq!(a.lr, 0.001);
    assert_eq!(a.run_name, "ok-name_2");
}

#[test]
fn atomic_write_replaces_file_without_leaving_temp() {
    let stamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("0z-train-atomic-{}-{stamp}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("out.bin");
    let path_s = path.to_string_lossy().to_string();
    atomic_write(&path_s, b"first").unwrap();
    atomic_write(&path_s, b"second").unwrap();
    assert_eq!(std::fs::read(&path).unwrap(), b"second");
    let leftovers: Vec<_> = std::fs::read_dir(&dir)
        .unwrap()
        .filter_map(|e| e.ok())
        .filter(|e| e.file_name() != "out.bin")
        .collect();
    assert!(leftovers.is_empty(), "temporary files left behind");
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn doc_chunks_overlap_by_one_token_and_keep_all_transitions() {
    // context_len tiny config 128; use max_len=4 to test chunking directly.
    let doc: Vec<u32> = vec![10, 11, 12, 13, 14, 15, 16, 17, 18];
    let mask = vec![0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0];
    let mut samples = Vec::new();
    push_doc_chunks(&doc, &mask, 4, &mut samples);
    // chunks of input len 4 starting at 0, 4, 8? Wait overlap: next off=end-1=4,8.
    // Transitions cover all pairs (doc[i], doc[i+1]) exactly once.
    let mut seen = Vec::new();
    for s in &samples {
        assert_eq!(s.input.len(), s.targets.len());
        for (&i, &t) in s.input.iter().zip(&s.targets) {
            seen.push((i, t));
        }
    }
    let expected: Vec<(u32, u32)> = doc.windows(2).map(|w| (w[0], w[1])).collect();
    assert_eq!(seen, expected);
    assert!(samples[0].mask.is_some(), "masked targets preserved");
}

#[test]
fn doc_chunk_mask_is_sliced_to_targets() {
    let doc: Vec<u32> = (0..=8).collect();
    let mut mask = vec![0.0; 9];
    mask[7..].fill(1.0);
    let mut samples = Vec::new();
    push_doc_chunks(&doc, &mask, 4, &mut samples);
    // First chunk targets doc[1..=4] all masked out -> skipped; the next
    // chunk has both prompt and reply targets so the aligned mask is kept.
    assert!(!samples.is_empty());
    for s in &samples {
        let m = s.mask.as_ref().expect("partial mask");
        assert_eq!(m.len(), s.targets.len());
        for (t, &w) in s.targets.iter().zip(m) {
            let expected = if *t >= 7 { 1.0 } else { 0.0 };
            assert_eq!(w, expected, "target {t} mask");
        }
    }
}

#[test]
fn build_doc_samples_splits_at_eos_and_masks_prompt() {
    let vocab = BpeVocab::base();
    let mut tokens = Vec::new();
    let prompt = "user: hi\nassistant:";
    for b in prompt.bytes() {
        tokens.push(b as u32);
    }
    for b in " ok".bytes() {
        tokens.push(b as u32);
    }
    tokens.push(EOS_ID);
    let samples = build_doc_samples(&tokens, 64, true, Some(&vocab));
    assert_eq!(samples.len(), 1);
    let s = &samples[0];
    let m = s.mask.as_ref().unwrap();
    // Prompt positions including the marker are masked; reply and EOS are targets.
    let prompt_tokens = prompt.len();
    for (i, &w) in m.iter().enumerate() {
        let target_index = i + 1; // targets start at token 1
        if target_index >= prompt_tokens {
            assert_eq!(w, 1.0, "reply/eos target index {target_index}");
        } else {
            assert_eq!(w, 0.0, "prompt target index {target_index}");
        }
    }
    assert_eq!(s.targets.last().copied(), Some(EOS_ID));
}

#[test]
fn window_shuffle_is_deterministic_and_covers_all_windows() {
    let tokens: Vec<u32> = (0..=40).collect();
    let kind = SourceKind::Windows {
        tokens: tokens.clone(),
        seq_len: 4,
        stride: 4,
        count: (tokens.len() - 1 - 4) / 4 + 1,
    };
    let mut r1 = Rng::new(7);
    let mut s1 = SampleSource::new(kind.clone(), true, &mut r1).unwrap();
    let mut r2 = Rng::new(7);
    let mut s2 = SampleSource::new(kind, true, &mut r2).unwrap();
    let n = s1.len();
    let seq: Vec<u32> = (0..n).map(|_| s1.next_cyclic(&mut r1).input[0]).collect();
    let seq2: Vec<u32> = (0..n).map(|_| s2.next_cyclic(&mut r2).input[0]).collect();
    assert_eq!(seq, seq2, "same seed -> same shuffle");
    let sequential: Vec<u32> = (0..n).map(|i| tokens[i * 4]).collect();
    assert_ne!(seq, sequential, "shuffle should reorder windows");
    let mut sorted = seq.clone();
    sorted.sort_unstable();
    let mut expected = sequential.clone();
    expected.sort_unstable();
    assert_eq!(sorted, expected, "all windows covered exactly once");
}

#[test]
fn resolve_files_splits_train_val_dirs_and_handles_jsonl() {
    use std::time::{SystemTime, UNIX_EPOCH};
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("0z-train-test-{}-{stamp}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    for name in [
        "train-000000.0zdata",
        "train-000001.0zdata",
        "val-000000.0zdata",
        "notes.txt",
    ] {
        std::fs::write(dir.join(name), b"x").unwrap();
    }
    let (train, kind) = resolve_files(&[dir.to_string_lossy().to_string()], "train").unwrap();
    assert_eq!(kind, DataKind::Shards);
    let names: Vec<String> = train
        .iter()
        .map(|p| p.file_name().unwrap().to_string_lossy().to_string())
        .collect();
    assert_eq!(names, vec!["train-000000.0zdata", "train-000001.0zdata"]);
    let (val, _) = resolve_files(&[dir.to_string_lossy().to_string()], "val").unwrap();
    assert_eq!(
        val[0].file_name().unwrap().to_string_lossy(),
        "val-000000.0zdata"
    );

    let jdir = dir.join("jsonl");
    std::fs::create_dir_all(&jdir).unwrap();
    std::fs::write(
            jdir.join("train.jsonl"),
            "{\"messages\":[{\"role\":\"user\",\"content\":\"Hi\"},{\"role\":\"assistant\",\"content\":\"Hello!\"}]}\n",
        )
        .unwrap();
    std::fs::write(
        jdir.join("val.jsonl"),
        "{\"instruction\":\"Add\",\"input\":\"1+1\",\"output\":\"2\"}\n",
    )
    .unwrap();
    let (jf, jk) = resolve_files(&[jdir.to_string_lossy().to_string()], "train").unwrap();
    assert_eq!(jk, DataKind::Jsonl);
    assert_eq!(jf.len(), 1);
    assert!(jf[0].to_string_lossy().ends_with("train.jsonl"));

    let vocab = BpeVocab::base();
    let cfg =
        ModelConfig::from_toml_str(include_str!("../../../../configs/model/0z-tiny.toml")).unwrap();
    let (vf, _) = resolve_files(&[jdir.to_string_lossy().to_string()], "val").unwrap();
    let vs = load_jsonl_samples(&vf, &vocab, &cfg, 64).unwrap();
    assert!(!vs.is_empty());
    assert!(vs.iter().all(|s| s.mask.is_some()));
    assert!(vs.iter().any(|s| s.targets.contains(&EOS_ID)));
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn parse_chat_example_shapes() {
    let v = parse_json(
        r#"{"messages":[{"role":"user","content":"hi"},{"role":"assistant","content":"hello"}]}"#,
    )
    .unwrap();
    let m = parse_chat_example(&v).unwrap();
    assert_eq!(m.len(), 2);
    assert_eq!(m[0].content, "hi");
    let v = parse_json(r#"{"prompt":"p","response":"r"}"#).unwrap();
    assert_eq!(parse_chat_example(&v).unwrap()[1].content, "r");
    let v = parse_json(r#"{"instruction":"add","input":"1+1","output":"2"}"#).unwrap();
    let m = parse_chat_example(&v).unwrap();
    assert_eq!(m[0].content, "add\n\n1+1");
    assert_eq!(m[1].role, "assistant");

    // Reasoning fields are accepted in messages and top-level shapes.
    let v = parse_json(
            r#"{"messages":[{"role":"user","content":"6*7?"},{"role":"assistant","content":"42","reasoning":"6*7=42"}]}"#,
        )
        .unwrap();
    let m = parse_chat_example(&v).unwrap();
    assert_eq!(m[1].content, "42");
    assert_eq!(m[1].reasoning.as_deref(), Some("6*7=42"));
    let v = parse_json(
            r#"{"prompt":"6*7?","response":"42","reasoning_content":"6*7=42","thinking":"ignored fallback"}"#,
        )
        .unwrap();
    let m = parse_chat_example(&v).unwrap();
    assert_eq!(m[1].reasoning.as_deref(), Some("6*7=42"));
    let v = parse_json(r#"{"instruction":"add","output":"3","thinking":"1+2=3"}"#).unwrap();
    assert_eq!(
        parse_chat_example(&v).unwrap()[1].reasoning.as_deref(),
        Some("1+2=3")
    );
}

#[test]
fn parse_epochs_device_and_overwrite_flags() {
    let a = parse(&[
        "--config".into(),
        "x.toml".into(),
        "--epochs".into(),
        "3".into(),
        "--device".into(),
        "cpu".into(),
        "--overwrite".into(),
    ])
    .unwrap();
    assert_eq!(a.epochs, Some(3));
    assert_eq!(a.device_kind, DeviceKind::Cpu);
    assert!(a.device_explicit);
    assert!(a.overwrite);

    let g = parse(&[
        "--config".into(),
        "x.toml".into(),
        "--device".into(),
        "cuda:1".into(),
    ])
    .unwrap();
    assert_eq!(g.device_kind, DeviceKind::Cuda);
    assert_eq!(g.device, 1);
    let legacy = parse(&[
        "--config".into(),
        "x.toml".into(),
        "--device".into(),
        "0".into(),
    ])
    .unwrap();
    assert_eq!(legacy.device_kind, DeviceKind::Cuda);
    assert_eq!(legacy.device, 0);
    assert!(parse(&[
        "--config".into(),
        "x.toml".into(),
        "--device".into(),
        "tpu".into()
    ])
    .is_err());
    assert!(parse(&[
        "--config".into(),
        "x.toml".into(),
        "--epochs".into(),
        "0".into()
    ])
    .is_err());
}

#[test]
fn epoch_step_count_rounds_up_per_epoch() {
    assert_eq!(steps_for_epochs(2, 199, 2).unwrap(), 200);
    assert_eq!(steps_for_epochs(1, 5, 2).unwrap(), 3);
    assert_eq!(steps_for_epochs(3, 1, 8).unwrap(), 3);
    assert!(steps_for_epochs(0, 10, 2).is_err());
    assert!(steps_for_epochs(u64::MAX, 10, 1).is_err());
}

#[test]
fn checkpoint_overwrite_guard_and_sidecars() {
    let stamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("0z-ckpt-{}-{stamp}", std::process::id()));
    let model = dir.join("model.0z");
    let model_s = model.to_string_lossy().to_string();
    assert!(check_checkpoint_overwrite(&model_s, true, true, false).is_ok());
    atomic_write(&model_s, b"existing").unwrap();
    assert!(check_checkpoint_overwrite(&model_s, true, true, false).is_err());
    assert!(check_checkpoint_overwrite(&model_s, true, true, true).is_ok());

    let cfg =
        ModelConfig::from_toml_str(include_str!("../../../../configs/model/0z-tiny.toml")).unwrap();
    let vocab = BpeVocab::base();
    write_checkpoint_sidecars(&cfg, &model_s, Some(&vocab)).unwrap();
    for target in checkpoint_targets(&model_s, true, true) {
        if target.ends_with(".config.toml") || target.ends_with(".0ztok") {
            assert!(Path::new(&target).exists(), "missing sidecar {target}");
        }
    }
    let loaded = BpeVocab::load(format!("{model_s}.0ztok")).unwrap();
    assert_eq!(loaded.len(), vocab.len());

    assert!(check_device_memory(&cfg, 2, 128, 1, "mock-gpu").is_err());
    assert!(check_device_memory(&cfg, 2, 128, 1 << 40, "mock-gpu").is_ok());
    let estimate = estimate_training_memory_bytes(&cfg, 2, 128);
    assert!(estimate > cfg.param_count().total * 4);
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn periodic_checkpoint_paths_are_unique_and_preserve_final_path() {
    let a = parse(&[
        "--config".into(),
        "x.toml".into(),
        "--save".into(),
        "run/final.0z".into(),
        "--save-every".into(),
        "10".into(),
    ])
    .unwrap();
    assert_eq!(
        periodic_save_path(&a, 20).as_deref(),
        Some("run/final.step0000020.0z")
    );
    assert_eq!(final_save_path(&a).as_deref(), Some("run/final.0z"));

    let b = parse(&[
        "--config".into(),
        "x.toml".into(),
        "--checkpoint-dir".into(),
        "ckpt".into(),
        "--run-name".into(),
        "run".into(),
        "--save-every".into(),
        "10".into(),
    ])
    .unwrap();
    assert_eq!(
        periodic_save_path(&b, 20).as_deref(),
        Some("ckpt/run-step0000020.0z")
    );
    assert_eq!(final_save_path(&b).as_deref(), Some("ckpt/run-final.0z"));
}
