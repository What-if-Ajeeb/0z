//! `.0z` model file reader and writer.

use std::collections::{HashMap, HashSet};
use std::io::Write;

use crate::error::FormatError;
use crate::tensor::{Dtype, TensorDesc};
use crate::{align_up, read_u16, read_u32, read_u64, ALIGNMENT, FORMAT_VERSION, MODEL_MAGIC};

const FIXED_HEADER_LEN: usize = 28;

fn validate_tensor_desc(t: &TensorDesc) -> Result<(), FormatError> {
    if t.name.is_empty() {
        return Err(FormatError::InvalidHeader(
            "tensor name must not be empty".into(),
        ));
    }
    if t.dtype.is_quantized() {
        if t.group_size == 0 {
            return Err(FormatError::InvalidHeader(format!(
                "quantized tensor '{}' has zero group_size",
                t.name
            )));
        }
    } else if t.group_size != 0 {
        return Err(FormatError::InvalidHeader(format!(
            "non-quantized tensor '{}' has group_size {}",
            t.name, t.group_size
        )));
    }
    let numel = t
        .shape
        .iter()
        .try_fold(1u64, |acc, &d| acc.checked_mul(d as u64))
        .ok_or_else(|| {
            FormatError::InvalidHeader(format!("tensor '{}' shape element count overflow", t.name))
        })?;
    if numel > 0 && t.nbytes == 0 {
        return Err(FormatError::InvalidHeader(format!(
            "tensor '{}' has zero bytes for non-empty shape",
            t.name
        )));
    }
    match t.dtype {
        Dtype::F32 => {
            let expected = numel.checked_mul(4).ok_or_else(|| {
                FormatError::InvalidHeader(format!("tensor '{}' byte size overflow", t.name))
            })?;
            if t.nbytes != expected {
                return Err(FormatError::InvalidHeader(format!(
                    "tensor '{}' has {} bytes, expected {expected} for f32",
                    t.name, t.nbytes
                )));
            }
        }
        Dtype::F16 | Dtype::Bf16 => {
            let expected = numel.checked_mul(2).ok_or_else(|| {
                FormatError::InvalidHeader(format!("tensor '{}' byte size overflow", t.name))
            })?;
            if t.nbytes < expected {
                return Err(FormatError::InvalidHeader(format!(
                    "tensor '{}' has {} bytes, expected at least {expected}",
                    t.name, t.nbytes
                )));
            }
        }
        Dtype::I8 | Dtype::Q4_0 => {}
    }
    Ok(())
}

struct ParsedHeader {
    version: u32,
    header_len: usize,
    tensor_count: u32,
    config_len: u32,
    config: String,
    tensors: Vec<TensorDesc>,
}

fn parse_header(bytes: &[u8]) -> Result<ParsedHeader, FormatError> {
    if bytes.len() < FIXED_HEADER_LEN {
        return Err(FormatError::InvalidHeader(
            "file smaller than header".into(),
        ));
    }
    let magic: [u8; 8] = bytes[0..8].try_into().unwrap();
    if magic != MODEL_MAGIC {
        return Err(FormatError::BadMagic {
            expected: "0ZMODEL\0",
            got: magic,
        });
    }
    let mut off = 8;
    let version = read_u32(bytes, &mut off)?;
    if version != FORMAT_VERSION {
        return Err(FormatError::UnsupportedVersion(version));
    }
    let header_len = read_u32(bytes, &mut off)? as usize;
    let tensor_count = read_u32(bytes, &mut off)?;
    let config_len = read_u32(bytes, &mut off)?;
    let _reserved = read_u32(bytes, &mut off)?;

    if header_len < FIXED_HEADER_LEN || header_len > bytes.len() {
        return Err(FormatError::InvalidHeader(format!(
            "bad header_len {header_len}"
        )));
    }
    let config_len = config_len as usize;
    let config_end = off
        .checked_add(config_len)
        .ok_or_else(|| FormatError::InvalidHeader("config length overflow".into()))?;
    if config_end > header_len {
        return Err(FormatError::InvalidHeader("config overflows header".into()));
    }
    let config = std::str::from_utf8(&bytes[off..config_end])
        .map_err(|_| FormatError::InvalidUtf8)?
        .to_string();
    off = config_end;

    // Minimum descriptor size is 24 bytes (2 name_len + 1 dtype + 1 ndim +
    // 8 offset + 8 nbytes + 4 group_size), so cap pre-allocation by header
    // size before validating the untrusted tensor_count.
    let max_tensors = header_len.saturating_sub(off) / 24;
    if tensor_count as usize > max_tensors {
        return Err(FormatError::InvalidHeader(
            "tensor count exceeds header capacity".into(),
        ));
    }
    let mut tensors = Vec::with_capacity(tensor_count as usize);
    for _ in 0..tensor_count {
        if off.checked_add(2).is_none_or(|end| end > header_len) {
            return Err(FormatError::InvalidHeader(
                "truncated tensor descriptor".into(),
            ));
        }
        let name_len = read_u16(bytes, &mut off)? as usize;
        let name_end = off
            .checked_add(name_len)
            .ok_or_else(|| FormatError::InvalidHeader("tensor name length overflow".into()))?;
        if name_end > header_len {
            return Err(FormatError::InvalidHeader(
                "tensor name overflows header".into(),
            ));
        }
        let name = std::str::from_utf8(&bytes[off..name_end])
            .map_err(|_| FormatError::InvalidUtf8)?
            .to_string();
        off = name_end;

        if off.checked_add(2).is_none_or(|end| end > header_len) {
            return Err(FormatError::InvalidHeader(
                "truncated tensor descriptor".into(),
            ));
        }
        let dtype = Dtype::from_code(bytes[off])?;
        let ndim = bytes[off + 1] as usize;
        off += 2;
        let trailing = ndim
            .checked_mul(4)
            .and_then(|v| v.checked_add(20))
            .ok_or_else(|| FormatError::InvalidHeader("tensor shape overflow".into()))?;
        if off.checked_add(trailing).is_none_or(|end| end > header_len) {
            return Err(FormatError::InvalidHeader(
                "tensor shape overflows header".into(),
            ));
        }
        let mut shape = Vec::with_capacity(ndim);
        for _ in 0..ndim {
            shape.push(read_u32(bytes, &mut off)?);
        }
        let offset = read_u64(bytes, &mut off)?;
        let nbytes = read_u64(bytes, &mut off)?;
        let group_size = read_u32(bytes, &mut off)?;
        tensors.push(TensorDesc {
            name,
            dtype,
            shape,
            offset,
            nbytes,
            group_size,
        });
    }

    if off > header_len {
        return Err(FormatError::InvalidHeader(
            "descriptors overflow header".into(),
        ));
    }
    Ok(ParsedHeader {
        version,
        header_len,
        tensor_count,
        config_len: config_len as u32,
        config,
        tensors,
    })
}

/// A parsed `.0z` file (payload kept in memory for now; mmap comes later).
#[derive(Debug, Clone)]
pub struct ModelFile {
    pub version: u32,
    pub config: String,
    pub tensors: Vec<TensorDesc>,
    data: Vec<u8>,
    /// Byte offset of the data section inside `data` (0 for `parse(&[u8])`,
    /// the aligned header length for `open`/`parse_owned`).
    data_offset: usize,
    index: HashMap<String, usize>,
}

impl ModelFile {
    pub fn parse(bytes: &[u8]) -> Result<Self, FormatError> {
        let h = parse_header(bytes)?;
        // Keep validation fields used at parse time.
        let _ = (h.tensor_count, h.config_len);
        let data_start = align_up(h.header_len, ALIGNMENT);
        if data_start > bytes.len() {
            return Err(FormatError::InvalidHeader("data section missing".into()));
        }
        let payload_len = bytes.len() - data_start;
        let mut data = Vec::new();
        data.try_reserve_exact(payload_len).map_err(|_| {
            FormatError::InvalidHeader("out of memory while parsing model".into())
        })?;
        data.extend_from_slice(&bytes[data_start..]);
        Self::from_parts(h, data, 0)
    }

    /// Parse an owned file buffer without copying the data section again.
    fn parse_owned(bytes: Vec<u8>) -> Result<Self, FormatError> {
        let h = parse_header(&bytes)?;
        let _ = (h.tensor_count, h.config_len);
        let data_start = align_up(h.header_len, ALIGNMENT);
        if data_start > bytes.len() {
            return Err(FormatError::InvalidHeader("data section missing".into()));
        }
        Self::from_parts(h, bytes, data_start)
    }

    fn from_parts(h: ParsedHeader, data: Vec<u8>, data_offset: usize) -> Result<Self, FormatError> {
        let data_len = data
            .len()
            .checked_sub(data_offset)
            .ok_or_else(|| FormatError::InvalidHeader("data offset out of bounds".into()))?
            as u64;
        let mut index = HashMap::with_capacity(h.tensors.len());
        for (i, t) in h.tensors.iter().enumerate() {
            validate_tensor_desc(t)?;
            let end = t
                .offset
                .checked_add(t.nbytes)
                .ok_or_else(|| FormatError::InvalidHeader("offset overflow".into()))?;
            if end > data_len {
                return Err(FormatError::OutOfBounds {
                    name: t.name.clone(),
                    offset: t.offset,
                    len: t.nbytes,
                    data_len,
                });
            }
            if index.insert(t.name.clone(), i).is_some() {
                return Err(FormatError::DuplicateTensor(t.name.clone()));
            }
        }
        Ok(ModelFile {
            version: h.version,
            config: h.config,
            tensors: h.tensors,
            data,
            data_offset,
            index,
        })
    }

    pub fn open<P: AsRef<std::path::Path>>(path: P) -> Result<Self, FormatError> {
        let bytes = std::fs::read(path)?;
        Self::parse_owned(bytes)
    }

    pub fn tensor_desc(&self, name: &str) -> Result<&TensorDesc, FormatError> {
        let &i = self
            .index
            .get(name)
            .ok_or_else(|| FormatError::TensorNotFound(name.to_string()))?;
        Ok(&self.tensors[i])
    }

    /// Raw bytes of a tensor as stored on disk.
    pub fn tensor_bytes(&self, name: &str) -> Result<&[u8], FormatError> {
        let d = self.tensor_desc(name)?;
        let offset = usize::try_from(d.offset)
            .map_err(|_| FormatError::InvalidHeader("tensor offset overflow".into()))?;
        let len = usize::try_from(d.nbytes)
            .map_err(|_| FormatError::InvalidHeader("tensor length overflow".into()))?;
        let start = self
            .data_offset
            .checked_add(offset)
            .ok_or_else(|| FormatError::InvalidHeader("tensor offset overflow".into()))?;
        let end = start
            .checked_add(len)
            .ok_or_else(|| FormatError::InvalidHeader("tensor length overflow".into()))?;
        self.data
            .get(start..end)
            .ok_or_else(|| FormatError::InvalidHeader("tensor slice out of bounds".into()))
    }

    pub fn data_len(&self) -> usize {
        self.data.len() - self.data_offset
    }
}

/// Builder for `.0z` files.
#[derive(Debug, Default)]
pub struct ModelWriter {
    config: String,
    entries: Vec<(TensorDesc, Vec<u8>)>,
}

impl ModelWriter {
    pub fn new(config: impl Into<String>) -> Self {
        ModelWriter {
            config: config.into(),
            entries: Vec::new(),
        }
    }

    pub fn add_tensor(
        &mut self,
        name: impl Into<String>,
        dtype: Dtype,
        shape: &[u32],
        group_size: u32,
        bytes: Vec<u8>,
    ) {
        self.entries.push((
            TensorDesc {
                name: name.into(),
                dtype,
                shape: shape.to_vec(),
                offset: 0,
                nbytes: bytes.len() as u64,
                group_size,
            },
            bytes,
        ));
    }

    /// Serialize the file to bytes.
    pub fn finish(mut self) -> Result<Vec<u8>, FormatError> {
        // Validate descriptors and assign offsets.
        let mut offset = 0u64;
        let mut seen = HashSet::with_capacity(self.entries.len());
        for (desc, bytes) in self.entries.iter_mut() {
            if !seen.insert(desc.name.clone()) {
                return Err(FormatError::DuplicateTensor(desc.name.clone()));
            }
            desc.offset = offset;
            desc.nbytes = u64::try_from(bytes.len())
                .map_err(|_| FormatError::InvalidHeader("tensor size overflow".into()))?;
            validate_tensor_desc(desc)?;
            offset = offset
                .checked_add(desc.nbytes)
                .ok_or_else(|| FormatError::InvalidHeader("tensor data size overflow".into()))?;
        }

        let config_bytes = self.config.as_bytes();
        if config_bytes.len() > u32::MAX as usize {
            return Err(FormatError::InvalidHeader("config too large".into()));
        }
        if self.entries.len() > u32::MAX as usize {
            return Err(FormatError::InvalidHeader("too many tensors".into()));
        }
        let mut descriptors = Vec::new();
        for (desc, _) in &self.entries {
            if desc.name.len() > u16::MAX as usize {
                return Err(FormatError::InvalidHeader("tensor name too long".into()));
            }
            if desc.shape.len() > u8::MAX as usize {
                return Err(FormatError::InvalidHeader(
                    "tensor rank exceeds format limit".into(),
                ));
            }
            descriptors.extend_from_slice(&(desc.name.len() as u16).to_le_bytes());
            descriptors.extend_from_slice(desc.name.as_bytes());
            descriptors.push(desc.dtype.code());
            descriptors.push(desc.shape.len() as u8);
            for &d in &desc.shape {
                descriptors.extend_from_slice(&d.to_le_bytes());
            }
            descriptors.extend_from_slice(&desc.offset.to_le_bytes());
            descriptors.extend_from_slice(&desc.nbytes.to_le_bytes());
            descriptors.extend_from_slice(&desc.group_size.to_le_bytes());
        }

        let header_len = FIXED_HEADER_LEN
            .checked_add(config_bytes.len())
            .and_then(|v| v.checked_add(descriptors.len()))
            .ok_or_else(|| FormatError::InvalidHeader("header length overflow".into()))?;
        let header_len_u32 = u32::try_from(header_len)
            .map_err(|_| FormatError::InvalidHeader("header too large".into()))?;
        let data_start = align_up(header_len, ALIGNMENT);
        let payload_len = usize::try_from(offset)
            .map_err(|_| FormatError::InvalidHeader("tensor data size overflow".into()))?;
        let total = data_start
            .checked_add(payload_len)
            .ok_or_else(|| FormatError::InvalidHeader("file size overflow".into()))?;

        let mut out = Vec::new();
        out.try_reserve_exact(total).map_err(|_| {
            FormatError::InvalidHeader("out of memory while serializing model".into())
        })?;
        out.extend_from_slice(&MODEL_MAGIC);
        out.extend_from_slice(&FORMAT_VERSION.to_le_bytes());
        out.extend_from_slice(&header_len_u32.to_le_bytes());
        out.extend_from_slice(&(self.entries.len() as u32).to_le_bytes());
        out.extend_from_slice(&(config_bytes.len() as u32).to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(config_bytes);
        out.extend_from_slice(&descriptors);
        out.resize(data_start, 0);
        for (_, bytes) in &self.entries {
            out.extend_from_slice(bytes);
        }
        Ok(out)
    }

    pub fn write_to<W: Write>(self, mut w: W) -> Result<(), FormatError> {
        let bytes = self.finish()?;
        w.write_all(&bytes)?;
        Ok(())
    }
}
