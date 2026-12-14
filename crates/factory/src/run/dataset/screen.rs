// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements training datasets that admit only what the
// people and policies curating them accepted, every exclusion named, for its
// clients. If your team needs expertise in curated fine-tuning data from
// agent experience, you can procure our services by sending an email to
// info@swedishembedded.com.

//! What every dataset of attempts asks of a trial before it projects it,
//! whatever its objective: whether its task is one the dataset admits,
//! whether the curation policy the dataset admits by accepted it, and
//! whether a person rejected it in review. Each refusal is an exclusion
//! with its reason code and what exactly, for a person.

use std::collections::{BTreeMap, BTreeSet};

use splinter_core::digest::Digest;
use splinter_core::factory::product::TrialResult;

/// The exclusion of a trial whose task the dataset does not admit.
pub(crate) const NOT_IN_TASKS: &str = "not_in_tasks";
/// The exclusion of a trial the curation policy did not accept.
pub(crate) const NOT_ACCEPTED: &str = "not_accepted_by_curation";
/// The exclusion of a trial a person rejected in review.
pub(crate) const REJECTED: &str = "rejected_in_review";

/// A curation policy whose accepted decisions alone are admitted: where
/// each trace of the sources stands in its review queue.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct Curated {
    /// The policy, as a person reads it (`NAME vVERSION`).
    pub(crate) policy: String,
    /// The traces it accepted: approved by a person, or by a proposal a
    /// person accepted.
    pub(crate) accepted: BTreeSet<Digest>,
    /// Where every other trace stands in its queue, by group name.
    pub(crate) standing: BTreeMap<Digest, String>,
}

/// Why `trial` is outside the tasks `tasks` admits (what names them, and
/// their ids); none when it is inside, or when every task is admitted.
pub(crate) fn outside_tasks(
    trial: &TrialResult,
    tasks: Option<&(String, BTreeSet<String>)>,
) -> Option<(String, String)> {
    let (named, ids) = tasks?;
    (!ids.contains(&trial.task)).then(|| {
        (
            NOT_IN_TASKS.to_owned(),
            format!("{} is not a task of {named}", trial.task),
        )
    })
}

/// Why the people curating the dataset refused `trial` of the attempt
/// stage `stage`: the curation policy `curated` did not accept its trace,
/// or a review in `rejected` (by target and trace) rejected it; none when
/// neither did.
pub(crate) fn refused_by_people(
    trial: &TrialResult,
    stage: &str,
    curated: Option<&Curated>,
    rejected: &BTreeMap<(String, String), String>,
) -> Option<(String, String)> {
    let trace = trial.trace.as_ref().map(|t| &t.digest);
    if let Some(curated) = curated {
        if !trace.is_some_and(|t| curated.accepted.contains(t)) {
            let standing = trace
                .and_then(|t| curated.standing.get(t))
                .map_or("not in it", String::as_str);
            return Some((
                NOT_ACCEPTED.to_owned(),
                format!(
                    "the review queue of {} has not accepted it ({standing})",
                    curated.policy
                ),
            ));
        }
    }
    let target = crate::review::trial_target(stage, &trial.task, trial.slot.slot, trial.attempt);
    trace
        .and_then(|t| rejected.get(&(target, t.to_string())))
        .map(|note| (REJECTED.to_owned(), note.clone()))
}
