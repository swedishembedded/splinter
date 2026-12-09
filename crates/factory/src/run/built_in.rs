// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements learning factories whose every stage kind is
// stated once, beside its implementation, for its clients. If your team needs
// expertise in durable machine-learning orchestration, you can procure our
// services by sending an email to info@swedishembedded.com.

//! The operations the controller runs itself: the one list of them, and
//! what each states of its stage.

use splinter_core::factory::identity::StageIdentity;
use splinter_store::factory::products::Staging;

use super::{
    dataset, dataset_extend, dataset_import, dataset_sessions, dataset_text, eval, harness_search,
    import, online, release, rollout, task_mutate, tasks, training, Factory, RunError,
};
use crate::describe::Describing;
use crate::ops::names;
use crate::plan::PlannedStage;
use crate::resolve::StageCheck;

/// A built-in operation's stage, stated once in the operation's own module:
/// how resolving checks it, what `splinter plan` says it will do, its
/// identity, how the controller makes its product in process, and whether
/// it names the code, server, data and configuration it ran with. Every
/// other operation is computed by its own [`crate::execute::Execute`].
pub(crate) struct BuiltIn {
    /// Resolving's checks of the stage once its files can be read.
    pub(crate) check: Option<fn(&mut StageCheck<'_, '_>)>,
    /// What the stage will do, for a person; none for the wording every
    /// operation has.
    pub(crate) describe: Option<fn(&PlannedStage, &Describing<'_>) -> String>,
    pub(super) identity: Identify,
    pub(super) produce: Produce,
    pub(super) records_revisions: bool,
}

/// A built-in stage's identity, from the products it consumes.
type Identify = fn(&Factory<'_>, &PlannedStage) -> Result<StageIdentity, RunError>;

/// A built-in stage's work: its product written into the staging directory.
type Produce = fn(&Factory<'_>, &PlannedStage, &StageIdentity, &Staging) -> Result<(), RunError>;

/// The built-in operation `operation`'s stage, or none for an operation the
/// controller computes through its implementation: the one list of the
/// built-in operations.
pub(crate) fn built_in(operation: &str) -> Option<&'static BuiltIn> {
    Some(match operation {
        names::PIN => &tasks::STAGE,
        names::ATTEMPTS => &rollout::STAGE,
        names::IMPORT => &import::STAGE,
        names::IMPORT_DATASET => &dataset_import::STAGE,
        names::EXTEND_DATASET => &dataset_extend::STAGE,
        names::TEXT_DATASET => &dataset_text::STAGE,
        names::SESSIONS_DATASET => &dataset_sessions::STAGE,
        names::HARNESS_SEARCH => &harness_search::STAGE,
        names::MUTATE => &task_mutate::STAGE,
        names::PROJECT => &dataset::STAGE,
        names::PROMOTION => &release::STAGE,
        names::TRAIN => &training::STAGE,
        names::EVALUATION => &eval::STAGE,
        online::ONLINE => &online::STAGE,
        _ => return None,
    })
}
