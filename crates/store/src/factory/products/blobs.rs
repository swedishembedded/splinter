// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements crash-safe, immutable artifact stores for
// its clients. If your team needs expertise in storage that never loses a
// committed record, you can procure our services by sending an email to
// info@swedishembedded.com.

//! Storing a blob: its bytes copied and hashed in one pass, synced, and
//! renamed read-only to its address, its directory synced at once or once
//! for a whole publish.

use super::*;

/// When a sealed blob's directory entry is made durable: at once (a blob
/// stored on its own), or by the publish that stores many, once for all.
#[derive(Clone, Copy)]
pub(super) enum DirectorySync {
    Now,
    Deferred,
}

/// A reader that copies what it yields into a writer, so a file is hashed and
/// stored in one pass over its bytes.
struct Tee<R, W> {
    inner: R,
    out: W,
}

impl<R: Read, W: Write> Read for Tee<R, W> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let n = self.inner.read(buf)?;
        self.out.write_all(&buf[..n])?;
        Ok(n)
    }
}

impl ProductStore {
    /// Stores `bytes` as a blob and returns its address; storing the same
    /// bytes again is a no-op.
    pub fn put_bytes(&self, bytes: &[u8]) -> Result<Digest, ProductError> {
        let digest = Digest::sha256_of(bytes);
        let target = self.blob_path(&digest)?;
        if target.exists() {
            return Ok(digest);
        }
        let incoming = self.new_incoming()?;
        let mut file = create_new(&incoming)?;
        let written =
            crate::faults::space("blob: bytes written").and_then(|()| file.write_all(bytes));
        if let Err(error) = written {
            // A full disk is when the partial copy's space matters most.
            let _ = fs::remove_file(&incoming);
            return Err(io_error(format!("write {}", incoming.display()))(error));
        }
        self.seal_blob(file, &incoming, &target, DirectorySync::Now)?;
        Ok(digest)
    }

    /// Stores the contents of the file at `path` as a blob, hashing while it
    /// copies, and returns its address.
    pub fn put_file(&self, path: &Path) -> Result<Digest, ProductError> {
        self.store_file(path, DirectorySync::Now)
    }

    /// [`Self::put_file`], the blob directory synced as `sync` says.
    pub(super) fn store_file(
        &self,
        path: &Path,
        sync: DirectorySync,
    ) -> Result<Digest, ProductError> {
        let source = File::open(path).map_err(io_error(format!("open {}", path.display())))?;
        let incoming = self.new_incoming()?;
        let out = create_new(&incoming)?;
        let tee = Tee {
            inner: source,
            out: &out,
        };
        let hashed = crate::faults::space("blob: bytes written")
            .and_then(|()| Digest::sha256_of_reader(tee));
        let digest = match hashed {
            Ok(digest) => digest,
            Err(error) => {
                let _ = fs::remove_file(&incoming);
                return Err(ProductError::Io {
                    context: format!("copy {} into the blob store", path.display()),
                    source: error,
                });
            }
        };
        let target = self.blob_path(&digest)?;
        self.seal_blob(out, &incoming, &target, sync)?;
        Ok(digest)
    }

    /// Flushes the blob directory's entries, so every blob renamed into it
    /// survives a power loss.
    pub(super) fn sync_blob_dir(&self) -> io::Result<()> {
        let dir = self.root.join(BLOB_DIR);
        fs::create_dir_all(&dir)?;
        sync_dir(&dir)?;
        crate::faults::boundary("blob: directory synced");
        Ok(())
    }

    fn new_incoming(&self) -> Result<PathBuf, ProductError> {
        let dir = self.root.join(BLOB_DIR);
        fs::create_dir_all(&dir).map_err(io_error(format!("create {}", dir.display())))?;
        Ok(temp_sibling(&dir.join("incoming")))
    }

    /// Syncs `file` and moves `incoming` to its address, read-only; when the
    /// blob already exists the temporary copy is dropped unsynced (the stored
    /// blob was synced when it was sealed, and the copy is never read). The
    /// blob directory is synced now, or left to the caller's one sync of it.
    fn seal_blob(
        &self,
        file: File,
        incoming: &Path,
        target: &Path,
        sync: DirectorySync,
    ) -> Result<(), ProductError> {
        let sealed = (|| {
            if target.exists() {
                return fs::remove_file(incoming);
            }
            file.sync_all()?;
            crate::faults::boundary("blob: synced");
            let mut perms = file.metadata()?.permissions();
            perms.set_readonly(true);
            fs::set_permissions(incoming, perms)?;
            fs::rename(incoming, target)?;
            crate::faults::boundary("blob: renamed");
            match sync {
                DirectorySync::Now => self.sync_blob_dir(),
                DirectorySync::Deferred => Ok(()),
            }
        })();
        if let Err(source) = sealed {
            let _ = fs::remove_file(incoming);
            return Err(ProductError::Io {
                context: format!("store blob {}", target.display()),
                source,
            });
        }
        Ok(())
    }
}
