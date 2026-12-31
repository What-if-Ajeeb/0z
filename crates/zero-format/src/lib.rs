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
    n.div_ceil(align) * align
}

pub(crate) fn read_u16(buf: &[u8], off: &mut usize) -> Result<u16, FormatError> {
    let end = off
        .checked_add(2)
        .ok_or_else(|| FormatError::InvalidHeader("u16 offset overflow".into()))?;
    let slice = buf
        .get(*off..end)
        .ok_or_else(|| FormatError::InvalidHeader("unexpected end (u16)".into()))?;
    let bytes: [u8; 2] = slice
        .try_into()
        .map_err(|_| FormatError::InvalidHeader("unexpected end (u16)".into()))?;
    *off = end;
    Ok(u16::from_le_bytes(bytes))
}

pub(crate) fn read_u32(buf: &[u8], off: &mut usize) -> Result<u32, FormatError> {
    let end = off
        .checked_add(4)
        .ok_or_else(|| FormatError::InvalidHeader("u32 offset overflow".into()))?;
    let slice = buf
        .get(*off..end)
        .ok_or_else(|| FormatError::InvalidHeader("unexpected end (u32)".into()))?;
    let bytes: [u8; 4] = slice
        .try_into()
        .map_err(|_| FormatError::InvalidHeader("unexpected end (u32)".into()))?;
    *off = end;
    Ok(u32::from_le_bytes(bytes))
}

pub(crate) fn read_u64(buf: &[u8], off: &mut usize) -> Result<u64, FormatError> {
    let end = off
        .checked_add(8)
        .ok_or_else(|| FormatError::InvalidHeader("u64 offset overflow".into()))?;
    let slice = buf
        .get(*off..end)
        .ok_or_else(|| FormatError::InvalidHeader("unexpected end (u64)".into()))?;
    let bytes: [u8; 8] = slice
        .try_into()
        .map_err(|_| FormatError::InvalidHeader("unexpected end (u64)".into()))?;
    *off = end;
    Ok(u64::from_le_bytes(bytes))
}
