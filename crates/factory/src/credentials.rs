// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions that hand a credential to an
// untrusted execution environment without it ever reaching a log, a product
// or a digest, for its clients. If your team needs expertise in secret
// handling for agent infrastructure, you can procure our services by
// sending an email to info@swedishembedded.com.

//! How the credential of a model endpoint reaches the execution worker.
//!
//! A model binding names the credential's file, never its value
//! ([`ModelBinding::token_file`]), so a specification can be kept, compared
//! and hashed without holding a secret. A connection names the file itself
//! (`token: file:/PATH`). The `brain` connection names none: Splinter holds
//! that key (`--brain-key-file`, or the key of a server it started), and for
//! the length of a batch writes it to a file only its owner can read, in a
//! directory only its owner can enter, below the batch's own output
//! directory (never in a product), and removes the file when the batch ends,
//! however it ends.

use std::io::Write as _;
use std::os::unix::fs::{OpenOptionsExt as _, PermissionsExt as _};
use std::path::{Path, PathBuf};

use splinter_core::factory::execution::{ExecutionSpec, BRAIN_CONNECTION};

use crate::backend::BackendError;

/// A credential: never shown, never compared by anything but the endpoint
/// that holds the other copy.
#[derive(Clone)]
pub struct Secret(String);

impl Secret {
    /// The credential `value`.
    #[must_use]
    pub fn new(value: impl Into<String>) -> Self {
        Self(value.into())
    }

    /// The credential, for the one place that writes it to a file or sends
    /// it to the endpoint it is for.
    #[must_use]
    pub fn expose(&self) -> &str {
        &self.0
    }
}

impl std::fmt::Debug for Secret {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Secret(..)")
    }
}

/// The file name of the brain key inside a batch's credential directory.
const BRAIN_KEY_FILE: &str = "brain.key";

/// The credential files of one batch: removed, with their directory, when
/// this is dropped.
#[derive(Debug)]
pub struct Credentials {
    directory: tempfile::TempDir,
}

impl Credentials {
    /// A private directory below `parent`.
    ///
    /// # Errors
    /// The directory cannot be created.
    fn in_directory(parent: &Path) -> Result<Self, BackendError> {
        std::fs::create_dir_all(parent).map_err(io(parent))?;
        let directory = tempfile::Builder::new()
            .prefix(".credentials-")
            .tempdir_in(parent)
            .map_err(io(parent))?;
        std::fs::set_permissions(directory.path(), std::fs::Permissions::from_mode(0o700))
            .map_err(io(directory.path()))?;
        Ok(Self { directory })
    }

    /// `secret` written to a file of this directory that only its owner can
    /// read or write; the file's path.
    fn write(&self, name: &str, secret: &Secret) -> Result<PathBuf, BackendError> {
        let path = self.directory.path().join(name);
        let mut file = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o600)
            .open(&path)
            .map_err(io(&path))?;
        file.write_all(secret.expose().as_bytes())
            .and_then(|()| file.write_all(b"\n"))
            .map_err(io(&path))?;
        Ok(path)
    }
}

/// `specs`, each model that names no credential file and is the brain
/// connection given the brain key as a private file below `parent`; the
/// files, which live as long as the returned [`Credentials`], and none at
/// all (`None`) when no spec needs one.
///
/// A model of another connection with no token is left without one, and so
/// is a brain model when no key is held: its endpoint then decides whether
/// to answer, as it would for any client that sends none.
///
/// # Errors
/// A credential file cannot be written.
pub fn with_brain_key(
    specs: &[ExecutionSpec],
    brain_key: Option<&Secret>,
    parent: &Path,
) -> Result<(Vec<ExecutionSpec>, Option<Credentials>), BackendError> {
    let needs_key = |spec: &ExecutionSpec| {
        spec.model
            .as_ref()
            .is_some_and(|m| m.connection == BRAIN_CONNECTION && m.token_file.is_none())
    };
    let Some(key) = brain_key.filter(|_| specs.iter().any(needs_key)) else {
        return Ok((specs.to_vec(), None));
    };
    let credentials = Credentials::in_directory(parent)?;
    let file = std::path::absolute(credentials.write(BRAIN_KEY_FILE, key)?).map_err(io(parent))?;
    let given = specs
        .iter()
        .map(|spec| {
            let mut spec = spec.clone();
            if needs_key(&spec) {
                if let Some(model) = spec.model.as_mut() {
                    model.token_file = Some(file.display().to_string());
                }
            }
            spec
        })
        .collect();
    Ok((given, Some(credentials)))
}

fn io(path: &Path) -> impl Fn(std::io::Error) -> BackendError + '_ {
    move |e| BackendError::Worker(format!("{}: {e}", path.display()))
}
