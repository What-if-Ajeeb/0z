use super::*;

#[test]
fn sharding_splits_at_token_boundaries() {
    let vocab = BpeVocab::base();
    let docs = vec!["hello world".repeat(10), "another document here".repeat(10)];
    let cfg = TokenizeConfig {
        tokens_per_shard: 7,
        val_permille: 0,
        add_specials: true,
    };
    let res = tokenize_documents(&docs, &vocab, &cfg).unwrap();
    assert_eq!(res.train_docs, 2);
    assert_eq!(res.val_docs, 0);
    let mut all = Vec::new();
    for (i, bytes) in res.train.iter().enumerate() {
        let shard = DataShard::parse(bytes).unwrap();
        assert_eq!(shard.vocab_size, vocab.len());
        if i + 1 < res.train.len() {
            assert_eq!(shard.token_count as usize, 7);
        } else {
            assert!((1..=7).contains(&(shard.token_count as usize)));
        }
        all.extend(shard.tokens());
    }
    assert_eq!(all.len() as u64, res.train_tokens);
}

#[test]
fn val_split_is_deterministic_and_pack_roundtrips() {
    let vocab = BpeVocab::base();
    let docs: Vec<String> = (0..50)
        .map(|i| format!("document number {i} with some words"))
        .collect();
    let cfg = TokenizeConfig {
        tokens_per_shard: 100,
        val_permille: 200,
        add_specials: true,
    };
    let a = tokenize_documents(&docs, &vocab, &cfg).unwrap();
    let b = tokenize_documents(&docs, &vocab, &cfg).unwrap();
    assert_eq!(a.val_docs, b.val_docs);
    assert_eq!(a.train_docs + a.val_docs, 50);
    assert!(a.val_docs > 0 && a.train_docs > 0);
    let repacked = pack_shards(&a.train, 64).unwrap();
    let total: u64 = repacked
        .iter()
        .map(|b| DataShard::parse(b).unwrap().token_count)
        .sum();
    assert_eq!(total, a.train_tokens);
}
