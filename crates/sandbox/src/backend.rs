// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements bounded execution of model-written code for
// its clients. If your team needs expertise in agent sandboxing, you can
// procure our services by sending an email to info@swedishembedded.com.

//! The sandbox seam: where one code call runs, and what it reports.
//!
//! A [`Sandbox`] resolves a runtime to the exact program it will run and
//! runs code calls with it. [`crate::ProcessSandbox`] runs the runtime
//! directly on the host and is not isolation; [`crate::ContainerSandbox`]
//! runs it in a container with no network and a read-only root. What a
//! backend is - its isolation, limits and environment - is its
//! [`SandboxSpec`], part of every environment snapshot it produces. Besides
//! code calls a sandbox runs commands in a directory tree
//! ([`Sandbox::run_command`]), which is how a workspace is worked in.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use splinter_core::digest::Digest;

use crate::limits::Limits;
use crate::process::{ProcessError, ProcessOutput};
use crate::runtime::{ResolvedRuntime, RuntimeError, RuntimeSpec};

/// A container image pinned by digest: `repository@sha256:<hex>`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(try_from = "String", into = "String")]
pub struct ImageRef {
    /// The repository, with its registry when it has one.
    pub repository: String,
    /// The image's content digest.
    pub digest: Digest,
}

/// Why a string is not a digest-pinned image reference.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
#[error("{value:?} is not an image pinned by digest (repository@sha256:<64 hex>, no tag)")]
pub struct ImageRefError {
    /// The rejected text.
    pub value: String,
}

impl ImageRef {
    /// Parses `repository@sha256:<hex>`, refusing a reference with no
    /// digest, and one with a tag (which a digest makes meaningless and a
    /// reader could mistake for what ran).
    pub fn parse(text: &str) -> Result<Self, ImageRefError> {
        let refused = || ImageRefError {
            value: text.to_string(),
        };
        let (repository, digest) = text.rsplit_once('@').ok_or_else(refused)?;
        let last_component = repository.rsplit('/').next().unwrap_or(repository);
        if repository.is_empty() || last_component.is_empty() || last_component.contains(':') {
            return Err(refused());
        }
        Ok(Self {
            repository: repository.to_string(),
            digest: Digest::parse(digest).map_err(|_| refused())?,
        })
    }
}

impl std::fmt::Display for ImageRef {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}@{}", self.repository, self.digest)
    }
}

impl TryFrom<String> for ImageRef {
    type Error = ImageRefError;
    fn try_from(value: String) -> Result<Self, Self::Error> {
        Self::parse(&value)
    }
}

impl From<ImageRef> for String {
    fn from(image: ImageRef) -> Self {
        image.to_string()
    }
}

/// The name of the file a call's code is written to, before the runtime's
/// extension.
pub const CODE_FILE_STEM: &str = "main";

/// How far a sandbox confines what runs in it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Isolation {
    /// None: the code runs as the calling user, with its filesystem and
    /// network. Bounded by limits, not confined.
    None,
    /// A container: no network, a read-only root, its own process and
    /// memory limits.
    Container,
}

/// One code call, as the solver's tool receives it.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CodeCall {
    /// The program text.
    pub code: String,
    /// What the program reads on standard input; absent closes it.
    pub stdin: Option<String>,
}

/// One command run in a directory tree, as the solver's shell tool
/// receives it: a program and its arguments, run directly (no shell unless
/// the argv names one).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CommandCall {
    /// The program and its arguments; the program is looked up on the
    /// sandbox's search path when it has no `/`.
    pub argv: Vec<String>,
    /// What the program reads on standard input; absent closes it.
    pub stdin: Option<String>,
}

/// How a code call or a command ended. The output streams are decoded as UTF-8, an
/// invalid sequence replaced by U+FFFD.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CodeResult {
    /// Standard output, up to the cap.
    pub stdout: String,
    /// Standard error, up to the cap.
    pub stderr: String,
    /// The exit code, when the program exited rather than being killed.
    pub exit_code: Option<i32>,
    /// The signal that ended the program, when one did.
    pub signal: Option<i32>,
    /// Whether the call was stopped by a limit rather than ending on its own:
    /// its wall-clock, CPU-time or memory limit (`memory_exceeded` says which).
    pub timed_out: bool,
    /// Whether the memory the call held passed its bound and it was killed
    /// for that; a resource failure of the environment, not a verdict of the
    /// program. Implies `timed_out`.
    #[serde(default)]
    pub memory_exceeded: bool,
    /// Whether standard output was cut at the cap.
    pub stdout_truncated: bool,
    /// Whether standard error was cut at the cap.
    pub stderr_truncated: bool,
}

impl CodeResult {
    /// The result of a run that ended as `output`, where `timed_out` says
    /// whether a limit, not the program, ended it.
    pub(crate) fn from_output(output: &ProcessOutput, timed_out: bool) -> Self {
        Self {
            stdout: String::from_utf8_lossy(&output.stdout.bytes).into_owned(),
            stderr: String::from_utf8_lossy(&output.stderr.bytes).into_owned(),
            exit_code: output.exit_code,
            signal: output.signal,
            timed_out: timed_out || output.memory_exceeded,
            memory_exceeded: output.memory_exceeded,
            stdout_truncated: output.stdout.truncated,
            stderr_truncated: output.stderr.truncated,
        }
    }
}

/// Which backend a sandbox is, with what only that backend has.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "backend", rename_all = "kebab-case")]
pub enum Backend {
    /// The runtime runs directly on the host.
    Process,
    /// The runtime runs in a container of a pinned image.
    Container {
        /// The image, pinned by digest.
        image: ImageRef,
        /// CPU share of the container, in thousandths of a CPU.
        cpu_millis: u32,
    },
}

/// Everything about a sandbox that determines how a call in it behaves.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SandboxSpec {
    /// The backend and its own settings.
    #[serde(flatten)]
    pub backend: Backend,
    /// How far it confines a call.
    pub isolation: Isolation,
    /// The limits every call runs under.
    pub limits: Limits,
    /// The environment variables of every call, except `HOME` and
    /// `TMPDIR`, which name the call's own working directory.
    pub env: BTreeMap<String, String>,
    /// Set only where commands were explicitly allowed to run with the
    /// caller's whole filesystem; absent otherwise, so the record of a
    /// confined sandbox is the one it always had.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub unconfined_commands: bool,
    /// Set only where commands were explicitly allowed to use the network;
    /// absent otherwise (a command's network is denied by default).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub network_allowed: bool,
    /// Set only where commands were explicitly allowed to see the host's
    /// `/proc`; absent otherwise (a command's process view is private).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub host_proc_visible: bool,
}

/// Where code calls run.
pub trait Sandbox: Send + Sync + std::fmt::Debug {
    /// How far this sandbox confines a call.
    fn isolation(&self) -> Isolation;

    /// Everything about this sandbox that determines how a call behaves.
    fn spec(&self) -> SandboxSpec;

    /// Resolves `runtime` to the exact program this sandbox would run for
    /// it, with its version and, where the sandbox can see it, the digest
    /// of its executable.
    fn resolve(&self, runtime: &RuntimeSpec) -> Result<ResolvedRuntime, SandboxError>;

    /// Runs one call of `runtime`. A program that fails or is stopped by a
    /// limit is a [`CodeResult`]; an error means the call could not be
    /// carried out.
    fn run(&self, runtime: &ResolvedRuntime, call: &CodeCall) -> Result<CodeResult, SandboxError>;

    /// Runs one command with `dir` as its working directory, so that what
    /// it writes there persists. The sandbox's environment, limits and
    /// confinement apply as to a code call; `dir` is the one place the
    /// command may keep files, and is neither created nor removed here. A
    /// program that fails or is stopped by a limit is a [`CodeResult`].
    fn run_command(&self, dir: &Path, call: &CommandCall) -> Result<CodeResult, SandboxError>;

    /// [`Sandbox::run_command`] with `scratch`, a directory outside `dir`, as
    /// the command's `HOME` and `TMPDIR`: made when missing, writable, kept
    /// between commands and left for the caller to remove. A sandbox whose
    /// commands already have a writable `/tmp` of their own (a container's)
    /// runs the command as [`Sandbox::run_command`] does.
    fn run_command_with_scratch(
        &self,
        dir: &Path,
        call: &CommandCall,
        _scratch: &Path,
    ) -> Result<CodeResult, SandboxError> {
        self.run_command(dir, call)
    }
}

/// Why a sandbox could not resolve a runtime or carry out a call.
#[derive(Debug, thiserror::Error)]
pub enum SandboxError {
    /// The runtime could not be resolved.
    #[error(transparent)]
    Runtime(#[from] RuntimeError),
    /// The program could not be run.
    #[error(transparent)]
    Process(#[from] ProcessError),
    /// A file operation on a call's directory failed.
    #[error("{path}: {source}")]
    Io {
        /// The file or directory.
        path: PathBuf,
        /// The underlying error.
        source: std::io::Error,
    },
    /// The container engine refused or failed the call.
    #[error("the container engine failed ({what}): {detail}")]
    Container {
        /// What was being done.
        what: &'static str,
        /// What the engine reported.
        detail: String,
    },
    /// A workspace operation (extracting an archive, reading a tree's
    /// changes, applying a patch) failed.
    #[error("workspace: {what} failed: {detail}")]
    Workspace {
        /// What was being done, with the input it was done to.
        what: String,
        /// What went wrong.
        detail: String,
    },
    /// A command was refused because it cannot be confined to its tree: the
    /// kernel has no Landlock, and running it unconfined was not allowed.
    #[error(
        "this kernel cannot confine a workspace command to its tree (Landlock is unavailable); \
         refusing to run it unconfined without --allow-unconfined-workspace"
    )]
    Unconfined,
    /// A process budget was asked for where it cannot bind: the kernel exempts
    /// root of the initial user namespace from the task limit, and no user
    /// namespace can run the command as another user here.
    #[error(
        "this sandbox was asked to bound a command's processes, which cannot bind here: the command would run \
         as root without a user namespace, and the kernel does not hold root to a task limit"
    )]
    UnboundedProcesses,
    /// The environment record cannot be serialized.
    #[error("cannot serialize the environment: {0}")]
    Serialize(#[from] serde_json::Error),
}

/// `|source| SandboxError::Io { path, source }` for `path`.
pub(crate) fn io(path: &Path) -> impl FnOnce(std::io::Error) -> SandboxError + '_ {
    move |source| SandboxError::Io {
        path: path.to_path_buf(),
        source,
    }
}

/// A call's own directory under a scratch root, holding its code file;
/// created fresh for the call and removed with [`CallDir::remove`].
pub(crate) struct CallDir {
    path: PathBuf,
}

impl CallDir {
    /// A new, empty directory under `root`, readable only by this user. A
    /// root that does not exist yet is made: the scratch space is the
    /// sandbox's own.
    pub(crate) fn create(root: &Path) -> Result<Self, SandboxError> {
        std::fs::create_dir_all(root).map_err(io(root))?;
        let dir = tempfile::Builder::new()
            .prefix("splinter-call-")
            .tempdir_in(root)
            .map_err(io(root))?;
        Ok(Self { path: dir.keep() })
    }

    /// The directory.
    pub(crate) fn path(&self) -> &Path {
        &self.path
    }

    /// Writes `code` to the call's code file, named for `runtime`'s
    /// extension, and returns its path.
    pub(crate) fn write_code(
        &self,
        runtime: &ResolvedRuntime,
        code: &str,
    ) -> Result<PathBuf, SandboxError> {
        let file = self
            .path
            .join(format!("{CODE_FILE_STEM}.{}", runtime.spec.extension));
        std::fs::write(&file, code).map_err(io(&file))?;
        Ok(file)
    }

    /// Removes the directory and everything the call left in it. A call
    /// may have taken away its own permissions on what it created, so a
    /// failed removal restores owner access throughout and tries again.
    pub(crate) fn remove(self) -> Result<(), SandboxError> {
        if std::fs::remove_dir_all(&self.path).is_ok() {
            return Ok(());
        }
        restore_access(&self.path);
        std::fs::remove_dir_all(&self.path).map_err(io(&self.path))
    }
}

/// Gives the owner full access to `path` and every directory below it, so
/// their entries can be removed. Best effort: what cannot be changed is
/// reported by the removal that follows.
fn restore_access(path: &Path) {
    use std::os::unix::fs::PermissionsExt;
    let Ok(meta) = std::fs::symlink_metadata(path) else {
        return;
    };
    if !meta.is_dir() {
        return;
    }
    let _ = std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o700));
    if let Ok(entries) = std::fs::read_dir(path) {
        for entry in entries.flatten() {
            restore_access(&entry.path());
        }
    }
}
