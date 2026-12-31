//! Intermediate document stream format (`.0zdocs`).
//!
//! Layout (little-endian):
//! ```text
//! magic:  b"0ZDOCS\0\x01"   (8 bytes)
//! repeat:
//!   len:   u32              (UTF-8 byte length of document)
//!   text:  [u8; len]
//! ```
//!
//! Documents are plain UTF-8 strings; metadata (language, source) is derived
//! or tracked separately by the pipeline stage.

use std::io::{self, Read, Write};

pub const DOCS_MAGIC: [u8; 8] = *b"0ZDOCS\0\x01";
/// Upper bound accepted by the reader (64 MiB) to reject corrupt lengths
/// before allocating.
pub const MAX_DOC_BYTES: usize = 64 * 1024 * 1024;

/// Streaming writer for `.0zdocs` files.
pub struct DocWriter<W: Write> {
    w: W,
    count: u64,
}

impl<W: Write> DocWriter<W> {
    pub fn new(mut w: W) -> io::Result<Self> {
        w.write_all(&DOCS_MAGIC)?;
        Ok(DocWriter { w, count: 0 })
    }

    pub fn write(&mut self, text: &str) -> io::Result<()> {
        let bytes = text.as_bytes();
        if bytes.len() > u32::MAX as usize {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "document too large",
            ));
        }
        self.w.write_all(&(bytes.len() as u32).to_le_bytes())?;
        self.w.write_all(bytes)?;
        self.count += 1;
        Ok(())
    }

    pub fn docs_written(&self) -> u64 {
        self.count
    }

    pub fn finish(mut self) -> io::Result<u64> {
        self.w.flush()?;
        Ok(self.count)
    }
}

/// Streaming reader / iterator over documents in a `.0zdocs` file.
pub struct DocReader<R: Read> {
    r: R,
    done: bool,
}

impl<R: Read> DocReader<R> {
    pub fn new(mut r: R) -> io::Result<Self> {
        let mut magic = [0u8; 8];
        r.read_exact(&mut magic)?;
        if magic != DOCS_MAGIC {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "bad .0zdocs magic (expected 0ZDOCS v1)",
            ));
        }
        Ok(DocReader { r, done: false })
    }

    fn next_doc(&mut self) -> io::Result<Option<String>> {
        if self.done {
            return Ok(None);
        }
        let mut len_buf = [0u8; 4];
        let mut got = 0usize;
        while got < 4 {
            match self.r.read(&mut len_buf[got..])? {
                0 => {
                    if got == 0 {
                        self.done = true;
                        return Ok(None);
                    }
                    return Err(io::Error::new(
                        io::ErrorKind::UnexpectedEof,
                        "truncated document length",
                    ));
                }
                n => got += n,
            }
        }
        let len = u32::from_le_bytes(len_buf) as usize;
        if len > MAX_DOC_BYTES {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("document length {len} exceeds limit {MAX_DOC_BYTES}"),
            ));
        }
        let mut buf = vec![0u8; len];
        self.r.read_exact(&mut buf)?;
        let text =
            String::from_utf8(buf).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        Ok(Some(text))
    }
}

impl<R: Read> Iterator for DocReader<R> {
    type Item = io::Result<String>;

    fn next(&mut self) -> Option<Self::Item> {
        self.next_doc().transpose()
    }
}

/// Write a list of documents to a `.0zdocs` byte vector (tests / small stages).
pub fn encode_docs(docs: &[String]) -> io::Result<Vec<u8>> {
    let mut out = Vec::new();
    let mut w = DocWriter::new(&mut out)?;
    for d in docs {
        w.write(d)?;
    }
    w.finish()?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_empty_and_unicode() {
        for docs in [
            vec![],
            vec!["hello".to_string()],
            vec!["বাংলা".into(), "हिन्दी".into(), "".into()],
        ] {
            let bytes = encode_docs(&docs).unwrap();
            let got: Vec<String> = DocReader::new(bytes.as_slice())
                .unwrap()
                .map(|r| r.unwrap())
                .collect();
            assert_eq!(got, docs);
        }
    }

    #[test]
    fn rejects_bad_magic_and_truncation() {
        assert!(DocReader::new(&b"not a docs file"[..]).is_err());
        let mut bytes = encode_docs(&["hello".to_string()]).unwrap();
        bytes.pop();
        let mut r = DocReader::new(bytes.as_slice()).unwrap();
        assert!(r.next().unwrap().is_err());
    }
}
