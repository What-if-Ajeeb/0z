use super::*;

#[test]
fn parses_repo_pretrain_recipe() {
    let src = include_str!("../../../../configs/train/pretrain-cpu-tiny.toml");
    let r = parse_recipe(src).expect("recipe parses");
    assert_eq!(
        r.model_config.as_deref(),
        Some("configs/model/0z-tiny.toml")
    );
    assert_eq!(r.shards, vec!["data/tokenized/v0-tiny".to_string()]);
    assert_eq!(r.seq_len, Some(128));
    assert_eq!(r.batch_size, Some(4));
    assert_eq!(r.grad_accum, Some(1));
    assert_eq!(r.lr, Some(3e-4));
    assert_eq!(r.min_lr, Some(3e-5));
    assert_eq!(r.warmup_steps, Some(100));
    assert_eq!(r.max_steps, Some(1000));
    assert_eq!(r.log_every, Some(10));
    assert_eq!(r.checkpoint_every, Some(200));
    assert_eq!(
        r.checkpoint_dir.as_deref(),
        Some("checkpoints/0z-tiny-debug")
    );
}

#[test]
fn parses_stage_aliases_and_rejects_unknown() {
    assert_eq!(Stage::parse("pretrain").unwrap(), Stage::Pretrain);
    assert_eq!(Stage::parse("MID-TRAIN").unwrap(), Stage::Midtrain);
    assert_eq!(Stage::parse("sft").unwrap(), Stage::Posttrain);
    assert_eq!(Stage::parse("fine-tune").unwrap(), Stage::Finetune);
    assert!(Stage::parse("dpo").is_err());
}

#[test]
fn parses_string_arrays_with_comments_and_empty_list() {
    let src = r#"
model_config = "m.toml"
[data]
shards = ["a.0zdata", "b.0zdata"] # trailing comment
val_shards = []
"#;
    let r = parse_recipe(src).unwrap();
    assert_eq!(r.shards, vec!["a.0zdata", "b.0zdata"]);
    assert!(r.val_shards.is_empty());
}
