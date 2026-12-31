use crate::error::FormatError;

/// Storage dtype of a tensor. Numeric values match the on-disk `dtype` byte.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum Dtype {
    F32 = 0,
    F16 = 1,
    Bf16 = 2,
    I8 = 3,
    Q4_0 = 4,
}

impl Dtype {
    pub fn from_code(code: u8) -> Result<Self, FormatError> {
        match code {
            0 => Ok(Dtype::F32),
            1 => Ok(Dtype::F16),
            2 => Ok(Dtype::Bf16),
            3 => Ok(Dtype::I8),
            4 => Ok(Dtype::Q4_0),
            other => Err(FormatError::InvalidHeader(format!("unknown dtype {other}"))),
        }
    }

    pub fn code(self) -> u8 {
        self as u8
    }

    pub fn name(self) -> &'static str {
        match self {
            Dtype::F32 => "f32",
            Dtype::F16 => "f16",
            Dtype::Bf16 => "bf16",
            Dtype::I8 => "i8",
            Dtype::Q4_0 => "q4_0",
        }
    }

    pub fn is_quantized(self) -> bool {
        matches!(self, Dtype::I8 | Dtype::Q4_0)
    }
}

/// Metadata for one tensor stored in a `.0z` file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorDesc {
    pub name: String,
    pub dtype: Dtype,
    pub shape: Vec<u32>,
    /// Byte offset from the start of the data section.
    pub offset: u64,
    pub nbytes: u64,
    /// Quantization group size (0 for non-quantized dtypes).
    pub group_size: u32,
}

impl TensorDesc {
    pub fn numel(&self) -> u64 {
        self.shape
            .iter()
            .try_fold(1u64, |acc, &d| acc.checked_mul(d as u64))
            .unwrap_or(u64::MAX)
    }
}
