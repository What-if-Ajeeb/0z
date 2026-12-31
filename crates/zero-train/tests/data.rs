use zero_format::DataShardWriter;
use zero_train::TokenData;

#[test]
fn token_data_reads_shard_and_slices_batches() {
    let mut w = DataShardWriter::new(512);
    w.extend(&[1, 2, 3, 4, 5, 6, 7, 8, 9]);
    let bytes = w.finish().unwrap();
    let data = TokenData::from_shard_bytes(&bytes).unwrap();
    assert_eq!(data.len(), 9);
    assert!(!data.is_empty());

    let (input, targets) = data.batch(2, 4).unwrap();
    assert_eq!(input, vec![3, 4, 5, 6]);
    assert_eq!(targets, vec![4, 5, 6, 7]);
    assert!(
        data.batch(5, 4).is_none(),
        "window needs seq_len + 1 tokens"
    );
    assert!(data.batch(0, 0).is_none());
}

#[test]
fn token_data_rejects_corrupt_shard() {
    assert!(TokenData::from_shard_bytes(b"not a shard").is_err());
}
