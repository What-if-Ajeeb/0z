use std::fmt;

#[derive(Debug)]
pub enum FormatError {
    Io(std::io::Error),
    BadMagic {
        expected: &'static str,
        got: [u8; 8],
    },
    UnsupportedVersion(u32),
    InvalidHeader(String),
    InvalidUtf8,
    DuplicateTensor(String),
    TensorNotFound(String),
    OutOfBounds {
        name: String,
        offset: u64,
        len: u64,
        data_len: u64,
    },
}

impl fmt::Display for FormatError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            FormatError::Io(e) => write!(f, "io error: {e}"),
            FormatError::BadMagic { expected, got } => {
                write!(f, "bad magic: expected {expected:?}, got {got:?}")
            }
            FormatError::UnsupportedVersion(v) => write!(f, "unsupported format version {v}"),
            FormatError::InvalidHeader(msg) => write!(f, "invalid header: {msg}"),
            FormatError::InvalidUtf8 => write!(f, "invalid utf-8 in config"),
            FormatError::DuplicateTensor(n) => write!(f, "duplicate tensor '{n}'"),
            FormatError::TensorNotFound(n) => write!(f, "tensor '{n}' not found"),
            FormatError::OutOfBounds {
                name,
                offset,
                len,
                data_len,
            } => write!(
                f,
                "tensor '{name}' out of bounds: offset={offset} len={len} data_len={data_len}"
            ),
        }
    }
}

impl std::error::Error for FormatError {}

impl From<std::io::Error> for FormatError {
    fn from(e: std::io::Error) -> Self {
        FormatError::Io(e)
    }
}
