// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements data and learning pipelines whose steps are
// plain computations the controller can retry, reuse and fan out, for its
// clients. If your team needs expertise in reproducible machine-learning data
// factories, you can procure our services by sending an email to
// info@swedishembedded.com.

//! How an operation computes: frozen inputs in, one staged product out.
//!
//! An implementation only computes. It reads the products bound to its
//! input ports (and, run once per item, the one item) and writes its
//! product into `out`; the controller keeps the identity, the run state,
//! leases, retries, concurrency, publication and reuse. The same
//! implementation runs a whole stage or one item of a fan-out.

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::OnceLock;
use std::time::Duration;

use serde_json::Value;
use splinter_agent::abort::Abort;
use splinter_agent::judge::JudgeVerifier;
use splinter_agent::solve::Model;
use splinter_core::factory::execution::ModelBinding;

pub use crate::connections::Thinking;

/// One computation of an operation.
pub struct Call<'a> {
    /// Each input port's products (or the item), read-only, in the order
    /// bound.
    pub inputs: BTreeMap<String, Vec<PathBuf>>,
    /// The id of the item of the stage's `foreach` collection this call
    /// computes; none for a stage that runs once.
    pub item: Option<String>,
    /// The stage's parameters, already checked against the operation's.
    pub params: &'a Value,
    /// The repository files the parameters name, by path, as the lock
    /// pinned them.
    pub files: &'a BTreeMap<String, String>,
    /// The model each role the parameters name is bound to.
    pub models: &'a BTreeMap<String, Model>,
    /// The runtime the stage's models are asked on, the stage's own and the
    /// same for every item: a model's client keeps connections open across
    /// requests, and a connection is driven by the runtime that opened it, so
    /// a call must not be asked on a runtime that ends before the model does.
    pub runtime: &'a ModelRuntime,
    /// The controller's environment variables, by name, as the host reads
    /// them: what an external operator's grant passes through.
    pub variables: Option<&'a Variables>,
    /// The run's trainer, for an operation that runs a served model's job
    /// (`model.fit`); none when the run has no training engine.
    pub trainer: Option<&'a dyn crate::training::Trainer>,
    /// Where the product is written: an empty directory.
    pub out: PathBuf,
    /// Whether the run was asked to stop. A computation that waits for a
    /// model stops waiting once it is true ([`Call::abortable`]). An item it
    /// still produced whole is committed; a rejection or a failure after the
    /// stop is the stop's, and nothing of it is committed.
    pub cancelled: &'a (dyn Fn() -> bool + Send + Sync),
}

/// Write `value` as pretty JSON to `path`, its directory made first: how an
/// implementation writes a JSON file of its product. An error names the file.
pub(crate) fn write_json(
    path: &std::path::Path,
    value: &impl serde::Serialize,
) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).map_err(|e| format!("{}: {e}", parent.display()))?;
    }
    let text = serde_json::to_string_pretty(value).map_err(|e| e.to_string())?;
    std::fs::write(path, text + "\n").map_err(|e| format!("{}: {e}", path.display()))
}

/// A scratch directory under `parent`, a stage's staging directory: where a
/// computation keeps working copies of the documents it reads, so that they are
/// removed with the staging directory when the run stops or is killed and
/// never outlive the run in the system's temporary directory. It is removed
/// when dropped, before the product is published.
pub(crate) fn scratch_in(parent: &std::path::Path) -> std::io::Result<tempfile::TempDir> {
    tempfile::Builder::new()
        .prefix("scratch-")
        .tempdir_in(parent)
}

impl Call<'_> {
    /// Runs `work` with an [`Abort`] that is set once the run is asked to
    /// stop, within [`CANCEL_POLL`]; `work` guards its model calls with it.
    pub fn abortable<R>(&self, work: impl FnOnce(&Abort) -> R) -> R {
        let abort = Abort::new();
        let finished = AtomicBool::new(false);
        std::thread::scope(|scope| {
            let watcher = scope.spawn(|| {
                while !finished.load(Ordering::SeqCst) {
                    if (self.cancelled)() {
                        abort.trigger();
                        return;
                    }
                    std::thread::park_timeout(CANCEL_POLL);
                }
            });
            let result = work(&abort);
            finished.store(true, Ordering::SeqCst);
            watcher.thread().unpark();
            result
        })
    }
}

/// The runtime a stage asks its models on, built on first use and shared by
/// every call and judge of the stage; it lives as long as the stage's models
/// do. It is multi-threaded because a judge blocks on it from the threads
/// that grade, while the computation blocks on it from its own.
#[derive(Default)]
pub struct ModelRuntime {
    runtime: OnceLock<tokio::runtime::Runtime>,
}

impl ModelRuntime {
    /// The runtime, built when first asked for.
    ///
    /// # Errors
    /// The runtime cannot be built.
    pub fn get(&self) -> Result<&tokio::runtime::Runtime, String> {
        if let Some(runtime) = self.runtime.get() {
            return Ok(runtime);
        }
        let built = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(1)
            .enable_all()
            .build()
            .map_err(|e| e.to_string())?;
        Ok(self.runtime.get_or_init(|| built))
    }

    /// The judged verifier on `model`, its solves dropped where they wait
    /// once `abort` is set.
    ///
    /// # Errors
    /// The runtime cannot be built.
    pub fn verifier(
        &self,
        model: &Model,
        deadline_seconds: u64,
        abort: &Abort,
    ) -> Result<JudgeVerifier, String> {
        Ok(JudgeVerifier::new(
            model.clone(),
            self.get()?.handle().clone(),
            Duration::from_secs(deadline_seconds),
        )
        .with_abort(abort.clone()))
    }
}

/// How often a computation waiting for a model looks whether the run was
/// asked to stop.
pub const CANCEL_POLL: std::time::Duration = std::time::Duration::from_millis(100);

/// Why a computation that was asked to stop gives nothing.
pub(crate) const STOPPED: &str = "the run was asked to stop";

/// How the host reads a variable of the controller's environment (only the
/// host reads its environment).
pub type Variables = dyn Fn(&str) -> Option<String> + Send + Sync;

/// How the run reaches a model in process: a binding (a connection's
/// endpoint and model, a champion served) made a model to call. The host
/// supplies it, since only the host reads the credentials a connection
/// names.
pub trait Models: Send + Sync {
    /// The model `binding` names, asked with its reasoning block open when
    /// `thinking.on` and closed otherwise, on every request it makes, and
    /// recorded as asked so ([`Model::thinks`]).
    ///
    /// # Errors
    /// It cannot be reached (no credential, an endpoint that refuses).
    fn model(&self, binding: &ModelBinding, thinking: Thinking) -> Result<Model, String>;
}

/// What a computation came to.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Outcome {
    /// `out` holds the product.
    Produced,
    /// The input is not one the operation produces anything for; a
    /// fan-out records the item as rejected, a whole stage fails.
    Rejected(String),
}

/// An operation's implementation.
pub trait Execute: Send + Sync {
    /// What implements it, in the stage identity: a change here is a
    /// change of every product it made.
    fn implementation(&self) -> String;

    /// Compute `call`.
    ///
    /// # Errors
    /// Why it could not: the stage (or the item) fails and is computed again
    /// when the run resumes.
    fn execute(&self, call: &Call<'_>) -> Result<Outcome, String>;
}
