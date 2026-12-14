// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements reproducible training datasets curated
// across many agent runs, each snapshot immutable and checked before it is
// trusted, for its clients. If your team needs expertise in building
// auditable fine-tuning data from agent trajectories, you can procure our
// services by sending an email to info@swedishembedded.com.

//! Datasets defined once and built across a project's runs: what
//! `splinter dataset spec` and `splinter dataset snapshot` and the
//! workbench's dataset builder call. The specification, the projection,
//! the checks and the snapshot store are the learning factory's
//! ([`splinter_factory::dataset_spec`]); this module adds what needs this
//! machine: each source run resolved again with this machine's
//! connections, and the configured brain service that checks the records
//! with the target's tokenizer and chat template.
//!
//! - [`load`] reads a specification (`splinter.dataset-spec/v1`), and
//!   [`DatasetSpec::problems`] checks it on its own.
//! - [`preview`] shows what a build would make; nothing is kept.
//! - [`build`] commits an immutable snapshot when every mandatory check
//!   passes, or finds the one the same inputs already made.
//! - [`snapshots`] and [`snapshot`] read snapshots back, verified, and
//!   [`snapshot_records`] pages through one's records, each with the trial
//!   it was made from.
//! - [`export`] writes a snapshot for brain and other readers, after
//!   brain's dataset check read every record.

use std::path::Path;

pub use splinter_factory::dataset_spec::{
    compatible, projections_of, Built, CheckResult, CurationSource, DatasetPreview, DatasetSpec,
    PinnedFile, Snapshot, SnapshotExport, SnapshotRecord, SnapshotSource, SourceSummary, SpecError,
    SpecSource, TokenTotals, CHECKS, EXPORT_FILE, PORTABLE_DIR, SNAPSHOTS_DIR, SNAPSHOT_FILE,
    SPECS_DIR, SPEC_SCHEMA,
};

use splinter_factory::dataset_spec::{self as spec, BuildContext};
use splinter_factory::query::{Page, Paged, Record, Split};
use splinter_factory::resolve::Resolved;
use splinter_factory::training::Trainer;

use crate::{Config, Error};

/// The number of records a preview shows when its caller names none.
pub const DEFAULT_SAMPLES: usize = 3;

fn refused(e: impl ToString) -> Error {
    Error::Refused(e.to_string())
}

/// The specification in the file `path` of the project of `config` (its
/// working directory), or at an absolute path.
///
/// # Errors
/// It cannot be read or parsed.
pub fn load(config: &Config, path: &Path) -> Result<DatasetSpec, Error> {
    DatasetSpec::load(&config.working_dir, path).map_err(refused)
}

/// Calls `then` with the build context of the project of `config`: its
/// runs resolved again with this machine's connections, its records
/// checked by the configured brain service.
fn with_context<T>(
    config: &Config,
    then: impl FnOnce(&BuildContext<'_>) -> Result<T, SpecError>,
) -> Result<T, Error> {
    let trainer = crate::factory::trainer(config);
    let resolve = |run: &Path| -> Result<Resolved, String> {
        crate::factory::resolve_run(config, run).map_err(|e| e.to_string())
    };
    let ctx = BuildContext {
        project: &config.working_dir,
        resolve: &resolve,
        trainer: trainer.as_ref().map(|t| t as &dyn Trainer),
    };
    then(&ctx).map_err(refused)
}

/// What a build of `spec` would make, with `samples` records shown;
/// nothing is kept.
///
/// # Errors
/// The specification is refused, a source cannot be read, no brain service
/// is configured, or the projection fails (every problem, together).
pub fn preview(
    config: &Config,
    spec: &DatasetSpec,
    samples: usize,
) -> Result<DatasetPreview, Error> {
    with_context(config, |ctx| spec::preview(ctx, spec, samples))
}

/// Builds `spec`: a new immutable snapshot when every mandatory check
/// passes, or the one the same inputs already made.
///
/// # Errors
/// As [`preview`]; and a check failed, with every problem (nothing is
/// committed).
pub fn build(config: &Config, spec: &DatasetSpec) -> Result<Built, Error> {
    with_context(config, |ctx| spec::build(ctx, spec))
}

/// Every snapshot of the project of `config`, oldest first, verified.
///
/// # Errors
/// The store cannot be read, or a snapshot does not verify.
pub fn snapshots(config: &Config) -> Result<Vec<Snapshot>, Error> {
    spec::snapshots(&config.working_dir).map_err(refused)
}

/// The snapshot `id` (its id or identity, or a unique prefix) of the
/// project of `config`, verified.
///
/// # Errors
/// None or several match, or it does not verify.
pub fn snapshot(config: &Config, id: &str) -> Result<Snapshot, Error> {
    spec::snapshot(&config.working_dir, id).map_err(refused)
}

/// A page of the records of `split` of the snapshot `id` (its id or
/// identity, or a unique prefix) of the project of `config`, each with the
/// trial it was made from. The snapshot is verified first.
///
/// # Errors
/// As [`snapshot`]; and a record file cannot be read.
pub fn snapshot_records(
    config: &Config,
    id: &str,
    split: Split,
    page: Page,
) -> Result<Paged<Record>, Error> {
    let found = spec::snapshot(&config.working_dir, id).map_err(refused)?;
    spec::records(&found, split, page).map_err(refused)
}

/// Exports the snapshot `id` into `out` (new or empty), after the
/// configured brain service read every record for the snapshot's target.
///
/// # Errors
/// As [`splinter_factory::dataset_spec::export`].
pub fn export(config: &Config, id: &str, out: &Path) -> Result<SnapshotExport, Error> {
    let trainer = crate::factory::trainer(config);
    spec::export(
        &config.working_dir,
        id,
        out,
        trainer.as_ref().map(|t| t as &dyn Trainer),
    )
    .map_err(refused)
}
