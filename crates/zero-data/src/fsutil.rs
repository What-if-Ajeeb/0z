//! Small filesystem helpers shared by pipeline stages.

use std::fs::{self, File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use crate::{DResult, DataError};

static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

/// A temporary file created beside `target` that is atomically renamed on
/// [`PendingFile::commit`] and removed on drop if not committed.
pub struct PendingFile {
    target: PathBuf,
    temp: PathBuf,
    committed: bool,
}

impl PendingFile {
    pub fn create(target: &Path) -> DResult<(Self, File)> {
        let dir = target
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        let name = target
            .file_name()
            .ok_or_else(|| DataError::Invalid("output path has no file name".into()))?
            .to_string_lossy();
        let mut last_err = None;
        for _ in 0..16 {
            let temp = dir.join(format!(
                ".{name}.tmp.{}.{}",
                std::process::id(),
                TEMP_COUNTER.fetch_add(1, Ordering::Relaxed)
            ));
            match OpenOptions::new().write(true).create_new(true).open(&temp) {
                Ok(file) => {
                    return Ok((
                        PendingFile {
                            target: target.to_path_buf(),
                            temp,
                            committed: false,
                        },
                        file,
                    ))
                }
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => last_err = Some(e),
                Err(e) => return Err(e.into()),
            }
        }
        Err(last_err
            .map(Into::into)
            .unwrap_or_else(|| DataError::Invalid("could not allocate temporary output file".into())))
    }

    /// Flush metadata, then atomically replace the destination with the
    /// completed temporary file.
    pub fn commit(mut self, file: File) -> DResult<()> {
        file.sync_all()?;
        drop(file);
        fs::rename(&self.temp, &self.target)?;
        self.committed = true;
        Ok(())
    }
}

impl Drop for PendingFile {
    fn drop(&mut self) {
        if !self.committed {
            let _ = fs::remove_file(&self.temp);
        }
    }
}

/// Atomically write all bytes to `path` via a temporary sibling and rename.
pub fn write_atomic(path: &Path, bytes: &[u8]) -> DResult<()> {
    let (pending, mut file) = PendingFile::create(path)?;
    file.write_all(bytes)?;
    pending.commit(file)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn atomic_write_replaces_and_cleans_temp_files() {
        let dir = std::env::temp_dir().join(format!(
            "0z-data-atomic-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(&dir).unwrap();
        let path = dir.join("out.bin");
        write_atomic(&path, b"first").unwrap();
        write_atomic(&path, b"second").unwrap();
        assert_eq!(fs::read(&path).unwrap(), b"second");
        let leftovers = fs::read_dir(&dir)
            .unwrap()
            .filter_map(|e| e.ok())
            .filter(|e| e.file_name() != "out.bin")
            .count();
        assert_eq!(leftovers, 0);
        // An uncommitted handle must not clobber the target and removes its temp.
        {
            let (pending, mut file) = PendingFile::create(&path).unwrap();
            file.write_all(b"partial").unwrap();
            drop(file);
            drop(pending);
        }
        assert_eq!(fs::read(&path).unwrap(), b"second");
        fs::remove_dir_all(&dir).unwrap();
    }
}
