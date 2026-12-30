//! `.0z` weight format and `.0zdata` token shard format.
//!
//! See `docs/format-0z.md` for the byte layout. Everything is little-endian.

pub mod data;
pub mod error;
pub mod header;
pub mod tensor;

pub use data::{DataShard, DataShardWriter, ShardDtype};
pub use error::FormatError;
pub use header::{ModelFile, ModelWriter};
pub use tensor::{Dtype, TensorDesc};

/// Magic bytes at the start of every `.0z` model file.
pub const MODEL_MAGIC: [u8; 8] = *b"0ZMODEL\0";
/// Magic bytes at the start of every `.0zdata` shard file.
pub const DATA_MAGIC: [u8; 8] = *b"0ZDATA\0\0";

pub const FORMAT_VERSION: u32 = 1;
pub const DATA_VERSION: u32 = 1;
/// Payload alignment in bytes.
pub const ALIGNMENT: usize = 64;

pub(crate) fn align_up(n: usize, align: usize) -> usize {
    (n + align - 1) / align * align
}

pub(crate) fn read_u16(buf: &[u8], off: &mut usize) -> Result<u16, FormatError> {
    if *off + 2 > buf.len() {
        return Err(FormatError::InvalidHeader("unexpected end (u16)".into()));
    }
    let v = u16::from_le_bytes([buf[*off], buf[*off + 1]]);
    *off += 2;
    Ok(v)
}

pub(crate) fn read_u32(buf: &[u8], off: &mut usize) -> Result<u32, FormatError> {
    if *off + 4 > buf.len() {
        return Err(FormatError::InvalidHeader("unexpected end (u32)".into()));
    }
    let v = u32::from_le_bytes(buf[*off..*off + 4].try_into().unwrap());
    *off += 4;
    Ok(v)
}

pub(crate) fn read_u64(buf: &[u8], off: &mut usize) -> Result<u64, FormatError> {
    if *off + 8 > buf.len() {
        return Err(FormatError::InvalidHeader("unexpected end (u64)".into()));
    }
    let v = u64::from_le_bytes(buf[*off..*off + 8].try_into().unwrap());
    *off += 8;
    Ok(v)
}
