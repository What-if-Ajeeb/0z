use zero_format::{
    DataShard, DataShardWriter, Dtype, FormatError, ModelFile, ModelWriter, ShardDtype,
};

fn sample_model() -> Vec<u8> {
    let mut w = ModelWriter::new("[model]\nname = \"test\"\n");
    let a: Vec<u8> = (0..64u8).collect();
    let b: Vec<u8> = (0..32u8).map(|i| i * 3).collect();
    w.add_tensor("embed.weight", Dtype::F32, &[4, 4], 0, a);
    w.add_tensor("block.0.norm", Dtype::Bf16, &[2, 4], 0, b);
    w.finish().unwrap()
}

#[test]
fn model_roundtrip() {
    let bytes = sample_model();
    let f = ModelFile::parse(&bytes).unwrap();
    assert_eq!(f.version, 1);
    assert!(f.config.contains("name = \"test\""));
    assert_eq!(f.tensors.len(), 2);

    let emb = f.tensor_desc("embed.weight").unwrap();
    assert_eq!(emb.dtype, Dtype::F32);
    assert_eq!(emb.shape, vec![4, 4]);
    assert_eq!(emb.numel(), 16);
    assert_eq!(
        f.tensor_bytes("embed.weight").unwrap(),
        &(0..64u8).collect::<Vec<_>>()[..]
    );

    let norm = f.tensor_bytes("block.0.norm").unwrap();
    assert_eq!(norm.len(), 32);
    assert_eq!(norm[1], 3);

    assert!(matches!(
        f.tensor_bytes("missing"),
        Err(FormatError::TensorNotFound(_))
    ));
}

#[test]
fn bad_magic_rejected() {
    let mut bytes = sample_model();
    bytes[0] = b'X';
    assert!(matches!(
        ModelFile::parse(&bytes),
        Err(FormatError::BadMagic { .. })
    ));
}

#[test]
fn truncated_file_rejected() {
    let bytes = sample_model();
    assert!(ModelFile::parse(&bytes[..20]).is_err());
    let cut = &bytes[..bytes.len() - 5];
    assert!(ModelFile::parse(cut).is_err());
}

#[test]
fn malformed_tensor_count_rejected_without_huge_allocation() {
    let mut bytes = sample_model();
    // tensor_count sits at byte offset 16 in the fixed header.
    bytes[16..20].copy_from_slice(&u32::MAX.to_le_bytes());
    assert!(matches!(
        ModelFile::parse(&bytes),
        Err(FormatError::InvalidHeader(_))
    ));
}

#[test]
fn open_keeps_data_offset_without_duplicating_data() {
    let bytes = sample_model();
    let path = std::env::temp_dir().join(format!("0z-format-test-{}.0z", std::process::id()));
    std::fs::write(&path, &bytes).unwrap();
    let f = ModelFile::open(&path).unwrap();
    let _ = std::fs::remove_file(&path);
    let parsed = ModelFile::parse(&bytes).unwrap();
    assert_eq!(f.data_len(), parsed.data_len());
    assert_eq!(
        f.tensor_bytes("embed.weight").unwrap(),
        parsed.tensor_bytes("embed.weight").unwrap()
    );
    assert_eq!(
        f.tensor_bytes("block.0.norm").unwrap(),
        parsed.tensor_bytes("block.0.norm").unwrap()
    );
}

fn first_descriptor_field_offsets(bytes: &[u8]) -> (usize, usize, usize, usize) {
    let config_len = u32::from_le_bytes(bytes[20..24].try_into().unwrap()) as usize;
    let mut off = 28 + config_len;
    let name_len = u16::from_le_bytes(bytes[off..off + 2].try_into().unwrap()) as usize;
    off += 2 + name_len;
    let dtype_off = off;
    let ndim = bytes[off + 1] as usize;
    off += 2 + ndim * 4;
    let offset_off = off;
    off += 8;
    let nbytes_off = off;
    off += 8;
    let group_size_off = off;
    (dtype_off, offset_off, nbytes_off, group_size_off)
}

#[test]
fn writer_rejects_truncating_or_inconsistent_descriptors() {
    let mut w = ModelWriter::new("cfg");
    w.add_tensor("big.rank", Dtype::F32, &vec![1u32; 256], 0, vec![0; 4]);
    assert!(matches!(w.finish(), Err(FormatError::InvalidHeader(_))));

    let mut w = ModelWriter::new("cfg");
    w.add_tensor("dup", Dtype::F32, &[1], 0, vec![0; 4]);
    w.add_tensor("dup", Dtype::F32, &[1], 0, vec![0; 4]);
    assert!(matches!(w.finish(), Err(FormatError::DuplicateTensor(_))));

    let mut w = ModelWriter::new("cfg");
    w.add_tensor("bad-len", Dtype::F32, &[2, 2], 0, vec![0; 3]);
    assert!(matches!(w.finish(), Err(FormatError::InvalidHeader(_))));

    let mut w = ModelWriter::new("cfg");
    w.add_tensor("bad-group", Dtype::Q4_0, &[32], 0, vec![0; 32]);
    assert!(matches!(w.finish(), Err(FormatError::InvalidHeader(_))));
}

#[test]
fn parser_rejects_inconsistent_descriptors() {
    let valid = sample_model();
    let (dtype_off, _offset_off, nbytes_off, group_size_off) =
        first_descriptor_field_offsets(&valid);

    let mut bytes = valid.clone();
    bytes[group_size_off..group_size_off + 4].copy_from_slice(&8u32.to_le_bytes());
    assert!(matches!(
        ModelFile::parse(&bytes),
        Err(FormatError::InvalidHeader(_))
    ));

    let mut bytes = valid.clone();
    bytes[dtype_off] = Dtype::Q4_0.code();
    // group_size is still zero from the valid F32 descriptor.
    assert!(matches!(
        ModelFile::parse(&bytes),
        Err(FormatError::InvalidHeader(_))
    ));

    let mut bytes = valid;
    bytes[nbytes_off..nbytes_off + 8].copy_from_slice(&63u64.to_le_bytes());
    assert!(matches!(
        ModelFile::parse(&bytes),
        Err(FormatError::InvalidHeader(_))
    ));
}

#[test]
fn shard_u16_roundtrip() {
    let mut w = DataShardWriter::new(48000);
    assert_eq!(w.dtype(), ShardDtype::U16);
    w.extend(&[1, 2, 3, 48000 - 1, 0]);
    let bytes = w.finish().unwrap();
    let s = DataShard::parse(&bytes).unwrap();
    assert_eq!(s.vocab_size, 48000);
    assert_eq!(s.token_count, 5);
    assert_eq!(s.tokens(), vec![1, 2, 3, 47999, 0]);
}

#[test]
fn shard_rejects_out_of_vocab() {
    let mut w = DataShardWriter::new(300);
    w.push(300);
    assert!(w.finish().is_err());
}
