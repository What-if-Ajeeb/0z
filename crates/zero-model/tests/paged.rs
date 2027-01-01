use std::path::PathBuf;

use zero_core::{ModelConfig, Rng};
use zero_model::{
    decode_kv_batch, encode_kv_batch, kv_block_size_for_model, try_encode_kv_batch, KvBlock,
    KvCache, KvError, KvStore, Model, PagedKvCache, Weights,
};

fn load_tiny() -> ModelConfig {
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../configs/model/0z-tiny.toml");
    ModelConfig::from_toml_str(&std::fs::read_to_string(p).unwrap()).unwrap()
}

fn tiny_model(seed: u64) -> Model {
    let cfg = load_tiny();
    let mut rng = Rng::new(seed);
    let weights = Weights::random(&cfg, &mut rng);
    Model::new(cfg, weights)
}

#[test]
fn paged_forward_matches_contiguous_logits() {
    let model = tiny_model(13);
    let tokens = [5u32, 9, 11, 2, 7, 1, 4, 8, 3];
    for block_size in [1usize, 2, 3, 4, 8] {
        let mut flat = KvCache::with_capacity(&model.cfg, 16);
        let mut paged = PagedKvCache::with_capacity(&model.cfg, 16, block_size);
        for (pos, &tok) in tokens.iter().enumerate() {
            let l1 = model.forward_token(tok, &mut flat, pos).unwrap();
            let l2 = model.forward_token(tok, &mut paged, pos).unwrap();
            assert_eq!(l1, l2, "logits mismatch block_size={block_size} pos={pos}");
        }
        assert_eq!(
            paged.cached_len(),
            0,
            "model forward expects caller to advance len"
        );
        assert_eq!(
            paged.num_logical_blocks(),
            tokens.len().div_ceil(block_size)
        );
    }
}

#[test]
fn paged_export_import_roundtrip_matches_continuous_decode() {
    let model = tiny_model(21);
    let prompt = [6u32, 2, 8, 1, 9, 4, 3];
    let next_tokens = [5u32, 0, 7];

    // Reference: single contiguous cache continues over prompt + decode.
    let mut flat = KvCache::with_capacity(&model.cfg, 32);
    let mut pos = 0;
    for &tok in prompt.iter().chain(next_tokens.iter()) {
        let _ = model.forward_token(tok, &mut flat, pos).unwrap();
        pos += 1;
    }
    let ref_logits = model.forward_token(11, &mut flat, pos).unwrap();

    // Prefill on paged cache, export the prompt blocks.
    let mut prefill_cache = PagedKvCache::with_capacity(&model.cfg, 32, 3);
    for (i, &tok) in prompt.iter().enumerate() {
        let _ = model.forward_token(tok, &mut prefill_cache, i).unwrap();
        prefill_cache.try_set_cached_len(i + 1).unwrap();
    }
    let exported = prefill_cache.export_blocks(prompt.len()).unwrap();
    assert_eq!(exported.len(), 3); // 7 tokens, block_size 3 -> 3 blocks
    assert_eq!(
        exported.iter().map(|b| b.filled).collect::<Vec<_>>(),
        vec![3, 3, 1]
    );

    // Transfer via batch envelope (what a real KV transport would ship).
    let wire = encode_kv_batch(&exported);
    let received = decode_kv_batch(&wire).unwrap();
    assert_eq!(received, exported);

    // Decode worker imports the blocks and continues.
    let mut decode_cache = PagedKvCache::with_capacity(&model.cfg, 32, 3);
    decode_cache.import_blocks(&received).unwrap();
    assert_eq!(decode_cache.cached_len(), prompt.len());
    for (i, &tok) in next_tokens.iter().enumerate() {
        let p = prompt.len() + i;
        let _ = model.forward_token(tok, &mut decode_cache, p).unwrap();
        decode_cache.try_set_cached_len(p + 1).unwrap();
    }
    let got_logits = model.forward_token(11, &mut decode_cache, pos).unwrap();
    assert_eq!(got_logits, ref_logits);
}

#[test]
fn kv_block_serialization_roundtrip_and_validation() {
    let mut block = KvBlock::new(2, 2, 4, 3);
    let kv_dim = block.kv_dim();
    for slot in 0..3 {
        for u in 0..2 {
            let k: Vec<f32> = (0..kv_dim)
                .map(|i| (slot * 100 + u * 10 + i) as f32 * 0.25)
                .collect();
            let v: Vec<f32> = k.iter().map(|x| -x).collect();
            block.write_position(u, slot, &k, &v);
        }
    }
    block.filled = 2;
    block.normalize_tail();
    assert!(block.key_at(0, 2).iter().all(|&x| x == 0.0));

    let bytes = block.to_bytes();
    assert_eq!(bytes.len(), KvBlock::estimated_bytes(2, 2, 4, 3));
    let tiny = load_tiny();
    assert_eq!(
        kv_block_size_for_model(&tiny, 3),
        KvBlock::estimated_bytes(tiny.effective_depth(), 2, 16, 3)
    );
    let back = KvBlock::from_bytes(&bytes).unwrap();
    assert_eq!(back, block);

    // Corrupt payload -> checksum mismatch.
    let mut bad = bytes.clone();
    let last = bad.len() - 1;
    bad[last] ^= 0xff;
    assert!(matches!(
        KvBlock::from_bytes(&bad),
        Err(KvError::Corrupt(_))
    ));

    // Wrong magic / truncated / trailing bytes.
    let mut bad_magic = bytes.clone();
    bad_magic[0] = b'X';
    assert_eq!(KvBlock::from_bytes(&bad_magic), Err(KvError::BadMagic));
    assert!(matches!(
        KvBlock::from_bytes(&bytes[..10]),
        Err(KvError::Truncated { .. })
    ));
    let mut trailing = bytes.clone();
    trailing.push(0);
    assert!(matches!(
        KvBlock::from_bytes(&trailing),
        Err(KvError::Corrupt(_))
    ));

    // Batch roundtrip + dims validation.
    let batch = encode_kv_batch(&[block.clone(), block.clone()]);
    let decoded = decode_kv_batch(&batch).unwrap();
    assert_eq!(decoded.len(), 2);
    let wrong = KvBlock::new(2, 2, 4, 4);
    assert!(matches!(
        decode_kv_batch(&encode_kv_batch(&[decoded[0].clone(), wrong])),
        Err(KvError::ShapeMismatch(_))
    ));
}

#[test]
fn kv_block_try_serialization_reports_invalid_blocks() {
    let mut bad_filled = KvBlock::new(1, 1, 1, 2);
    bad_filled.filled = 3;
    assert!(bad_filled.try_to_bytes().is_err());
    assert!(try_encode_kv_batch(&[bad_filled]).is_err());

    let mut bad_shape = KvBlock::new(1, 1, 1, 2);
    bad_shape.keys.pop();
    assert!(bad_shape.validate().is_err());
    assert!(try_encode_kv_batch(&[bad_shape]).is_err());
}

#[test]
fn decode_kv_batch_rejects_huge_count_without_panicking() {
    let mut bytes = Vec::new();
    bytes.extend_from_slice(&zero_model::paged::KV_BATCH_MAGIC);
    bytes.extend_from_slice(&1u32.to_le_bytes()); // version
    bytes.extend_from_slice(&u32::MAX.to_le_bytes()); // bogus block count
    assert!(decode_kv_batch(&bytes).is_err());
    // Bad magic and truncated header are also errors.
    assert!(decode_kv_batch(b"short").is_err());
    let mut bad_magic = bytes.clone();
    bad_magic[0] = b'X';
    assert_eq!(decode_kv_batch(&bad_magic), Err(KvError::BadMagic));
}

#[test]
fn paged_cache_reset_import_errors_and_capacity() {
    let cfg = load_tiny();
    let mut cache = PagedKvCache::with_capacity(&cfg, 8, 4);
    // max 2 blocks; storing positions 0..8 fills exactly 2 blocks.
    let kv_dim = cache.kv_dim();
    let k = vec![1.0f32; kv_dim];
    for pos in 0..8 {
        cache.try_store(0, pos, &k, &k).unwrap();
    }
    assert_eq!(cache.try_key_at(0, 7).unwrap(), &k[..]);
    // 9th token would need a 3rd block beyond max_seq=8.
    assert_eq!(cache.num_logical_blocks(), 2);
    assert!(cache.export_blocks(8).unwrap()[1].filled == 4);
    cache.reset();
    assert_eq!(cache.cached_len(), 0);
    assert_eq!(cache.num_logical_blocks(), 0);

    // Import validates dims and fill ordering.
    let mut b1 = KvBlock::new(cfg.effective_depth(), cfg.n_kv_heads, cfg.head_dim, 4);
    b1.filled = 4;
    let mut b2 = KvBlock::new(cfg.effective_depth(), cfg.n_kv_heads, cfg.head_dim, 4);
    b2.filled = 2;
    cache.import_blocks(&[b1.clone(), b2.clone()]).unwrap();
    assert_eq!(cache.cached_len(), 6);
    // Non-final block must be completely filled.
    let mut b_half = b1.clone();
    b_half.filled = 2;
    assert!(matches!(
        cache.import_blocks(&[b_half, b2.clone()]),
        Err(KvError::Corrupt(_))
    ));
    // Shape mismatch: different block size.
    let mut b_wrong = b1.clone();
    b_wrong.block_size = 3;
    let per = 3 * cfg.n_kv_heads * cfg.head_dim;
    b_wrong.keys = vec![0.0; cfg.effective_depth() * per];
    b_wrong.values = vec![0.0; cfg.effective_depth() * per];
    b_wrong.filled = 3;
    assert!(matches!(
        cache.import_blocks(&[b_wrong]),
        Err(KvError::ShapeMismatch(_))
    ));
    // Export/import with partial trailing block.
    cache.import_blocks(&[b1, b2]).unwrap();
    let exported = cache.export_blocks(6).unwrap();
    assert_eq!(
        exported.iter().map(|b| b.filled).collect::<Vec<_>>(),
        vec![4, 2]
    );
    assert!(cache.export_blocks(0).unwrap().is_empty());
    assert!(matches!(
        cache.export_blocks(9),
        Err(KvError::CapacityExceeded { .. })
    ));
}

fn assert_fallible_read_contract<C: KvStore>(cache: &mut C, kv_layers: usize) {
    let kv_dim = cache.kv_dim();
    let k = vec![1.25f32; kv_dim];
    let v = vec![-2.5f32; kv_dim];
    cache.try_store(0, 0, &k, &v).unwrap();

    // Valid reads preserve slice width and contents.
    assert_eq!(cache.try_key_at(0, 0).unwrap(), &k[..]);
    assert_eq!(cache.try_value_at(0, 0).unwrap(), &v[..]);
    assert_eq!(cache.try_key_at(0, 0).unwrap().len(), kv_dim);
    assert_eq!(cache.try_value_at(0, 0).unwrap().len(), kv_dim);

    // Invalid layer returns Err (B10).
    assert!(matches!(
        cache.try_key_at(kv_layers, 0),
        Err(KvError::ShapeMismatch(_))
    ));
    assert!(matches!(
        cache.try_value_at(kv_layers, 0),
        Err(KvError::ShapeMismatch(_))
    ));

    // Position beyond max_seq capacity returns Err (B10).
    let max_seq = cache.max_seq();
    assert!(matches!(
        cache.try_key_at(0, max_seq),
        Err(KvError::CapacityExceeded { requested, max })
            if requested == max_seq.saturating_add(1) && max == max_seq
    ));
    assert!(matches!(
        cache.try_value_at(0, max_seq),
        Err(KvError::CapacityExceeded { requested, max })
            if requested == max_seq.saturating_add(1) && max == max_seq
    ));

    // Valid position inside capacity but not yet written returns Unwritten (B10).
    assert!(matches!(
        cache.try_key_at(0, 1),
        Err(KvError::Unwritten { layer: 0, pos: 1 })
    ));
    assert!(matches!(
        cache.try_value_at(0, 1),
        Err(KvError::Unwritten { layer: 0, pos: 1 })
    ));

    // Read after reset: old token data must be logically inaccessible (B10).
    cache.reset();
    assert_eq!(cache.written_len(), 0);
    assert_eq!(cache.cached_len(), 0);
    assert!(matches!(
        cache.try_key_at(0, 0),
        Err(KvError::Unwritten { layer: 0, pos: 0 })
    ));
    assert!(matches!(
        cache.try_value_at(0, 0),
        Err(KvError::Unwritten { layer: 0, pos: 0 })
    ));

    // Cache remains usable after reset.
    cache.try_store(0, 0, &k, &v).unwrap();
    assert_eq!(cache.try_key_at(0, 0).unwrap(), &k[..]);
    assert_eq!(cache.try_value_at(0, 0).unwrap(), &v[..]);
}

#[test]
fn fallible_reads_reject_invalid_access_for_both_caches() {
    let cfg = load_tiny();
    let kv_layers = cfg.effective_depth();

    let mut flat = KvCache::with_capacity(&cfg, 4);
    assert_fallible_read_contract(&mut flat, kv_layers);

    let mut paged = PagedKvCache::with_capacity(&cfg, 4, 2);
    assert_fallible_read_contract(&mut paged, kv_layers);
}
