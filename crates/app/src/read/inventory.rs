// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements research workbenches that show what a
// project teaches beside what its runs did with it, for its clients. If your
// team needs expertise in authoring agent tasks and their evaluation, you
// can procure our services by sending an email to info@swedishembedded.com.

//! The project's inventory: every collection file of the project (as the
//! SDK's authoring lists them) loaded as a run loads it (its tasks, each with its family, split and the
//! digest of its content), each task's attempts across every run the
//! project lists (an attempt stage's trials and an evaluation arm's; a
//! sealed stage's are never read), and the attempt trajectories no decision
//! stands on yet.
//!
//! A run's attempts are read again only when its event trail or the
//! project's review file changed since they were last read.

use std::collections::BTreeMap;
use std::path::Path;
use std::time::SystemTime;

use splinter_sdk::authoring;
use splinter_sdk::factory::collection::{self, LoadError};
use splinter_sdk::review::PROJECT_REVIEWS;
use splinter_sdk::vocabulary::digest::Digest;
use splinter_sdk::vocabulary::factory::task::CollectionError;

use super::{arm_of, event_mark, EventMark, ProjectSource, RunDirectories};
use crate::model::{
    CollectionRow, Inventory, ProposalRow, ProposalStanding, RunId, StageState, TaskAttempt,
    TaskRow, ValidationMark, MAX_TASK_ATTEMPTS,
};
use crate::sanitize::clean_line;
use crate::value::Reading;

/// How much of a task's digest its revision shows.
const REVISION_CHARS: usize = 12;

/// What a run's attempts were read at: its event trail and the review file.
type Marks = (EventMark, Option<SystemTime>);

/// Each run's attempts as last read, with what they were read at.
pub(super) type Read = BTreeMap<RunId, (Marks, Vec<TaskAttempt>)>;

/// The collection files of the project in `root` (those that read as one),
/// each with its tasks.
fn collections(root: &Path) -> (Vec<CollectionRow>, Vec<TaskRow>) {
    let files = match authoring::collection_files(root) {
        Ok(files) => files,
        Err(e) => {
            let row = CollectionRow {
                file: String::new(),
                name: None,
                tasks: 0,
                error: Some(clean_line(&e.to_string())),
            };
            return (vec![row], Vec::new());
        }
    };
    // Each task's last validation; a record that cannot be read leaves
    // every task without one.
    let mut last = BTreeMap::new();
    for v in authoring::validations(root).unwrap_or_default() {
        last.insert((v.collection.clone(), v.task.clone()), v);
    }
    let mut rows = Vec::new();
    let mut tasks = Vec::new();
    for file in files {
        let shown = clean_line(&file);
        match collection::load(root, &file) {
            Ok(loaded) => {
                let name = clean_line(&loaded.collection.name);
                rows.push(CollectionRow {
                    file: shown.clone(),
                    name: Some(name.clone()),
                    tasks: loaded.collection.tasks.len(),
                    error: None,
                });
                let written = |id: &str| {
                    let manifest = loaded.root.join(format!("{id}.yaml"));
                    manifest.is_file().then(|| {
                        clean_line(
                            &manifest
                                .strip_prefix(root)
                                .unwrap_or(&manifest)
                                .display()
                                .to_string(),
                        )
                    })
                };
                tasks.extend(loaded.collection.tasks.iter().map(|t| {
                    TaskRow {
                        collection: name.clone(),
                        collection_file: shown.clone(),
                        manifest: written(&t.id),
                        id: clean_line(&t.id),
                        name: clean_line(&t.name),
                        family: t.family.as_deref().map(clean_line),
                        split: t.split.as_deref().map(clean_line),
                        revision: t.digest.hex().chars().take(REVISION_CHARS).collect(),
                        validation: last
                            .get(&(file.clone(), t.id.clone()))
                            .map(|v| mark(v, &t.digest)),
                        attempts: Reading::Unmeasured,
                        passes: Reading::Unmeasured,
                    }
                }));
            }
            // A collection a first task has not joined yet.
            Err(LoadError::Collection(CollectionError::Empty(name))) => rows.push(CollectionRow {
                file: shown,
                name: Some(clean_line(&name)),
                tasks: 0,
                error: None,
            }),
            Err(e) => rows.push(CollectionRow {
                file: shown,
                name: None,
                tasks: 0,
                error: Some(clean_line(&e.to_string())),
            }),
        }
    }
    (rows, tasks)
}

/// What the validation `v` of a task whose revision is now `revision` found.
fn mark(v: &authoring::Validation, revision: &Digest) -> ValidationMark {
    ValidationMark {
        valid: v.valid,
        // A validation that could not read the task read it as it was then.
        current: v.revision.as_ref().is_none_or(|r| r == revision),
        at: clean_line(&v.at),
        failed: v
            .checks
            .iter()
            .filter(|c| c.outcome != authoring::CheckOutcome::Passed)
            .map(|c| clean_line(&format!("{}: {}", c.name, c.detail)))
            .collect(),
    }
}

/// The attempts of every attempt stage and evaluation arm of `run` that is
/// not sealed.
fn attempts_of(dirs: &RunDirectories, run: &RunId) -> Result<Vec<TaskAttempt>, String> {
    let stages = dirs.stages(run)?;
    let sealed = |key: &str| stages.iter().any(|s| s.key == key && s.sealed);
    let mut parts: Vec<(String, bool)> = stages
        .iter()
        .filter(|s| s.has_trials && !s.sealed)
        .map(|s| (s.key.clone(), s.interactive))
        .collect();
    if stages
        .iter()
        .any(|s| !s.has_trials && s.state == StageState::Completed)
    {
        for evaluation in dirs.observation(run)?.evaluations {
            if !sealed(&evaluation.stage) {
                parts.extend(evaluation.arms.into_iter().map(|arm| (arm, false)));
            }
        }
    }
    let mut found = Vec::new();
    for (part, interactive) in parts {
        found.extend(dirs.trials(run, &part)?.into_iter().map(|t| TaskAttempt {
            review: t.standing(),
            status: t.status,
            passed: t.passed,
            has_trace: t.has_trace,
            interactive,
            trial: t.key,
        }));
    }
    Ok(found)
}

/// The tasks proposed to the project in `root`, those waiting for a
/// decision first, or why its records cannot be read.
fn proposals(root: &Path) -> Result<Vec<ProposalRow>, String> {
    use splinter_sdk::authoring::proposals::{self, Origin, Standing};
    let mut rows: Vec<ProposalRow> = proposals::proposals(root)
        .map_err(|e| clean_line(&e.to_string()))?
        .into_iter()
        .map(|listed| ProposalRow {
            proposal: listed.proposal.proposal.hex().to_owned(),
            id: clean_line(&listed.proposal.id),
            family: listed.proposal.family.as_deref().map(clean_line),
            origin: clean_line(&match &listed.proposal.origin {
                Origin::Directory { path } => path.clone(),
                Origin::Stage { run, stage } => {
                    let run = Path::new(run);
                    format!(
                        "{} {stage}",
                        run.strip_prefix(root).unwrap_or(run).display()
                    )
                }
            }),
            standing: match listed.standing {
                Standing::Proposed => ProposalStanding::Proposed,
                Standing::Admitted { collection, task } => {
                    ProposalStanding::Admitted(clean_line(&format!("{collection}:{task}")))
                }
                Standing::Rejected { reason } => ProposalStanding::Rejected(clean_line(&reason)),
            },
            path: clean_line(
                &listed
                    .path
                    .strip_prefix(root)
                    .unwrap_or(&listed.path)
                    .display()
                    .to_string(),
            ),
        })
        .collect();
    rows.sort_by_key(|r| r.standing != ProposalStanding::Proposed);
    Ok(rows)
}

/// The project's inventory, as `dirs` reads it.
pub(super) fn inventory(dirs: &RunDirectories) -> Result<Inventory, String> {
    let (collections, mut tasks) = collections(&dirs.root);
    let reviews = std::fs::metadata(dirs.root.join(PROJECT_REVIEWS))
        .and_then(|m| m.modified())
        .ok();
    let mut attempts: Vec<TaskAttempt> = Vec::new();
    let mut unread = Vec::new();
    let mut held = dirs
        .inventoried
        .lock()
        .map_err(|_| "the inventory's reader failed before".to_owned())?;
    let listed = dirs.listed()?;
    held.retain(|run, _| listed.iter().any(|(id, _)| id == run));
    for (run, dir) in listed {
        let marks: Marks = (event_mark(&dir), reviews);
        match held.get(&run) {
            Some((at, read)) if marks.0.is_some() && *at == marks => {
                attempts.extend(read.iter().cloned());
            }
            _ => match attempts_of(dirs, &run) {
                Ok(read) => {
                    attempts.extend(read.iter().cloned());
                    held.insert(run, (marks, read));
                }
                Err(e) => unread.push((run, e)),
            },
        }
    }
    drop(held);
    // Partial counts are no counts: a run that could not be read may hold
    // more attempts.
    let count = |n: u64| {
        if unread.is_empty() {
            Reading::Measured(n)
        } else {
            Reading::Unknown("a run's attempts could not be read".into())
        }
    };
    let mut by_task: BTreeMap<String, Vec<TaskAttempt>> = BTreeMap::new();
    for attempt in &attempts {
        by_task
            .entry(attempt.trial.task.clone())
            .or_default()
            .push(attempt.clone());
    }
    for task in &mut tasks {
        let of = by_task.get(&task.id).map_or(&[][..], Vec::as_slice);
        task.attempts = count(of.len() as u64);
        task.passes = count(of.iter().filter(|a| a.passed == Some(true)).count() as u64);
    }
    for kept in by_task.values_mut() {
        let over = kept.len().saturating_sub(MAX_TASK_ATTEMPTS);
        kept.drain(..over);
    }
    // An evaluation arm's trials measure a candidate; they are no training
    // material to decide on.
    let awaiting = attempts
        .iter()
        .filter(|a| a.has_trace && a.review.is_none() && arm_of(&a.trial.stage).is_none())
        .count();
    let (proposals, proposals_unread) = match proposals(&dirs.root) {
        Ok(rows) => (rows, None),
        Err(why) => (Vec::new(), Some(why)),
    };
    Ok(Inventory {
        collections,
        tasks,
        attempts: by_task,
        awaiting_review: if unread.is_empty() {
            Reading::Measured(awaiting)
        } else {
            Reading::Unknown("a run's attempts could not be read".into())
        },
        unread,
        proposals,
        proposals_unread,
    })
}
