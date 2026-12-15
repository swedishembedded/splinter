// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements task intake where every imported or
// generated task is inspected and admitted by a person before a model ever
// learns from it, for its clients. If your team needs expertise in curating
// agent tasks for training and evaluation, you can procure our services by
// sending an email to info@swedishembedded.com.

//! Tasks proposed to a project before they join one of its collections:
//! imported from Harbor task directories, or made by a generator stage of a
//! run (a repository's history made into tasks, practice written from
//! documents or sessions, variants of a task), each inspected, then
//! admitted or rejected.
//!
//! - [`propose_directories`] and [`propose_stage`] read every task under
//!   their directories (a Harbor task folder, or a `splinter.task/v1`
//!   manifest) and keep each one that compiles as a **proposal**: a copy
//!   under `records/proposals/HEX/`, named by the digest a collection would
//!   pin for it, so the same task proposed twice is one proposal. A task
//!   that does not compile, or is a task of a collection already, is refused
//!   with why.
//! - [`admit`] copies a proposal into a collection under the id it is given
//!   (its proposed id when none is), never over a task, and records its
//!   revision and the collection's new snapshot as every authored task does
//!   ([`crate::authoring`]); [`reject`] records the reason. A proposal is
//!   decided once it is admitted; a rejected one may still be admitted.
//!
//! - [`propose_on_completion`] asks that a run's stage be proposed when the
//!   run commits: the run keeps the request, and [`settle`], called by
//!   whatever carries the run out once it finished, proposes the stage and
//!   keeps what it found beside the request ([`settled`]). Proposing is
//!   idempotent, so a controller that dies between the run's last commit
//!   and the proposal is restarted and proposes then.
//!
//! The records are the project's append-only `records/task-proposals.jsonl`
//! (each proposal with its origin) and `records/task-proposal-decisions.jsonl`
//! (each admission and rejection), beside the copies they name.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use splinter_core::digest::Digest;

use crate::authoring::{self, AuthoringError, Revision, Snapshot};
use crate::collection::{self, TaskSource};
use crate::project_records;

/// The record file of proposals.
pub const PROPOSALS: &str = "task-proposals.jsonl";

/// The record file of decisions about proposals.
pub const DECISIONS: &str = "task-proposal-decisions.jsonl";

/// The directory of `records/` each proposal's copy is kept in.
pub const PROPOSAL_DIR: &str = "proposals";

/// The schema of a [`Proposal`].
pub const PROPOSAL_SCHEMA: &str = "splinter.task-proposal/v1";

/// The schema of a [`Decision`].
pub const DECISION_SCHEMA: &str = "splinter.task-proposal-decision/v1";

/// Where a proposal came from.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Origin {
    /// A directory of Harbor tasks or manifests on the host.
    Directory {
        /// The directory, as given.
        path: String,
    },
    /// The committed product of a run's stage.
    Stage {
        /// The run directory, as given.
        run: String,
        /// The stage.
        stage: String,
    },
}

/// One task proposed to the project.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Proposal {
    /// Always [`PROPOSAL_SCHEMA`].
    pub schema: String,
    /// The digest a collection pins for the task, which names its copy.
    pub proposal: Digest,
    /// Its id where it was found, the id it is admitted under unless
    /// another is given.
    pub id: String,
    /// Its name.
    pub name: String,
    /// Its family, when it states one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub family: Option<String>,
    /// Whether it is a `splinter.task/v1` manifest (else a Harbor task
    /// folder).
    pub manifest: bool,
    /// Where it came from.
    pub origin: Origin,
    /// When it was proposed (UTC).
    pub at: String,
}

/// What was decided about a proposal.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Verdict {
    /// It joined a collection.
    Admitted,
    /// It was turned down.
    Rejected,
}

/// One decision about a proposal.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Decision {
    /// Always [`DECISION_SCHEMA`].
    pub schema: String,
    /// The proposal.
    pub proposal: Digest,
    /// What was decided.
    pub verdict: Verdict,
    /// The collection file it joined.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub collection: Option<String>,
    /// Its id there.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub task: Option<String>,
    /// Its revision there.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub revision: Option<Digest>,
    /// The collection's snapshot that holds it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub snapshot: Option<Digest>,
    /// Why it was rejected.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// When it was decided (UTC).
    pub at: String,
}

/// Whether a proposing call keeps what it finds, or only says what it
/// would propose.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Keep {
    /// Copy and record each proposal.
    Record,
    /// Copy and record nothing: what a form shows before it imports.
    Preview,
}

/// A task that was not proposed, and why.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Refused {
    /// The task's file or folder.
    pub path: PathBuf,
    /// Why.
    pub reason: String,
}

/// What a proposing call found.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Proposed {
    /// The proposals it recorded now.
    pub proposed: Vec<Proposal>,
    /// The tasks it found proposed already, as they were.
    pub known: Vec<Proposal>,
    /// The tasks it did not propose.
    pub refused: Vec<Refused>,
}

/// Where a proposal stands.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
#[serde(tag = "state", rename_all = "snake_case")]
pub enum Standing {
    /// Waiting for a decision.
    Proposed,
    /// A task of a collection.
    Admitted {
        /// The collection file.
        collection: String,
        /// Its id there.
        task: String,
    },
    /// Turned down.
    Rejected {
        /// Why.
        reason: String,
    },
}

/// A proposal, where it stands and where its copy is.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct Listed {
    /// The proposal.
    #[serde(flatten)]
    pub proposal: Proposal,
    /// Where it stands.
    pub standing: Standing,
    /// Its copy: the manifest file, or the Harbor task folder.
    pub path: PathBuf,
}

/// What [`admit`] did.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct Admitted {
    /// The decision recorded.
    pub decision: Decision,
    /// The task's file or folder in its collection.
    pub path: PathBuf,
    /// Its revision.
    pub revision: Revision,
    /// The collection's snapshot now.
    pub snapshot: Snapshot,
}

/// Proposes every task under each of `dirs` (a Harbor task folder, a
/// manifest, or a directory holding them), each by its path relative to
/// the directory it was found under (a folder given itself, by its name);
/// with [`Keep::Preview`], nothing is kept.
///
/// # Errors
/// A directory cannot be read, or a record or copy cannot be written.
pub fn propose_directories(
    project: &Path,
    dirs: &[PathBuf],
    keep: Keep,
) -> Result<Proposed, AuthoringError> {
    let mut found = Vec::new();
    for dir in dirs {
        let origin = Origin::Directory {
            path: dir.display().to_string(),
        };
        let given = dir.join("task.toml").is_file()
            || crate::task_manifest::is_manifest(dir)
            || !dir.exists();
        if given {
            let name = dir.file_stem().map_or_else(
                || dir.display().to_string(),
                |n| n.to_string_lossy().into_owned(),
            );
            found.push((
                TaskSource {
                    id: name,
                    path: dir.clone(),
                    manifest: dir.is_file(),
                },
                origin,
            ));
        } else {
            for source in collection::sources_under(dir, &[])? {
                found.push((source, origin.clone()));
            }
        }
    }
    propose(project, found, keep)
}

/// Proposes every task the committed product of the stage `stage` of the
/// run in `run` holds (a generator's Harbor task folders or manifests,
/// below its split directories), each by its id in the product; with
/// [`Keep::Preview`], nothing is kept.
///
/// # Errors
/// The stage has no committed product, or a record or copy cannot be
/// written.
pub fn propose_stage(
    project: &Path,
    run: &Path,
    stage: &str,
    keep: Keep,
) -> Result<Proposed, AuthoringError> {
    let view = run.join(stage);
    if !committed(run, stage) || !view.is_dir() {
        return Err(AuthoringError::Missing(format!(
            "the stage {stage} of {} has no committed product to propose tasks from",
            run.display()
        )));
    }
    let origin = Origin::Stage {
        run: run.display().to_string(),
        stage: stage.to_owned(),
    };
    let found = collection::sources_under(&view, &[])?
        .into_iter()
        .map(|source| (source, origin.clone()))
        .collect();
    propose(project, found, keep)
}

/// The file of a run that asks for its stage to be proposed once it
/// commits.
pub const ON_COMPLETION: &str = "propose-on-completion.json";

/// The file of a run that keeps what [`settle`] proposed.
pub const SETTLED: &str = "proposed-on-completion.json";

/// The schema of a run's request to be proposed.
pub const ON_COMPLETION_SCHEMA: &str = "splinter.propose-on-completion/v1";

/// A run's request that its stage be proposed to a project once it commits.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct OnCompletion {
    schema: String,
    /// The project the tasks are proposed to.
    project: PathBuf,
    /// The stage whose product holds them.
    stage: String,
}

/// Asks that once the run in `run` (made here when it is not there yet)
/// commits its stage `stage`, the tasks it holds be proposed to the project
/// in `project` ([`settle`]).
///
/// # Errors
/// The request cannot be written.
pub fn propose_on_completion(
    project: &Path,
    run: &Path,
    stage: &str,
) -> Result<(), AuthoringError> {
    let request = OnCompletion {
        schema: ON_COMPLETION_SCHEMA.into(),
        project: project.to_path_buf(),
        stage: stage.to_owned(),
    };
    std::fs::create_dir_all(run).map_err(|e| io(run, &e))?;
    write_json(&run.join(ON_COMPLETION), &request)
}

/// Proposes the stage the run in `run` asked for ([`propose_on_completion`])
/// once that stage committed, and keeps what was found in the run
/// ([`settled`]); `None` when the run asked for nothing or the stage has not
/// committed yet. Settling again proposes nothing twice.
///
/// # Errors
/// The request cannot be read, or the proposals cannot be recorded.
pub fn settle(run: &Path) -> Result<Option<Proposed>, AuthoringError> {
    let file = run.join(ON_COMPLETION);
    let text = match std::fs::read_to_string(&file) {
        Ok(text) => text,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(io(&file, &e)),
    };
    let request: OnCompletion = serde_json::from_str(&text).map_err(|e| io(&file, &e))?;
    if !committed(run, &request.stage) {
        return Ok(None);
    }
    let found = propose_stage(&request.project, run, &request.stage, Keep::Record)?;
    write_json(&run.join(SETTLED), &found)?;
    Ok(Some(found))
}

/// What [`settle`] proposed from the run in `run`, when it did.
#[must_use]
pub fn settled(run: &Path) -> Option<Proposed> {
    let text = std::fs::read_to_string(run.join(SETTLED)).ok()?;
    serde_json::from_str(&text).ok()
}

fn io(path: &Path, e: &dyn std::fmt::Display) -> AuthoringError {
    AuthoringError::Io {
        path: path.to_path_buf(),
        message: e.to_string(),
    }
}

/// Writes `value` to `path` as JSON, whole or not at all.
fn write_json(path: &Path, value: &impl Serialize) -> Result<(), AuthoringError> {
    let text = serde_json::to_vec_pretty(value).map_err(|e| io(path, &e))?;
    splinter_store::factory::write_atomic(path, &text).map_err(|e| io(path, &e))
}

/// Whether the stage `stage` of the run in `run` committed its product, as
/// the run's plain files record it.
fn committed(run: &Path, stage: &str) -> bool {
    let Ok(Some(status)) = splinter_store::factory::observed::read(run) else {
        return false;
    };
    status.stages.iter().any(|s| {
        s.record.name == stage
            && s.record.product.is_some()
            && run
                .join("products")
                .join(format!("{}.json", s.record.stage_id.hex()))
                .is_file()
    })
}

/// Every proposal of the project, oldest first, with where it stands.
///
/// # Errors
/// A record file cannot be read.
pub fn list(project: &Path) -> Result<Vec<Listed>, AuthoringError> {
    let proposals: Vec<Proposal> = project_records::read(project, PROPOSALS)?;
    let decisions: Vec<Decision> = project_records::read(project, DECISIONS)?;
    let mut standing: BTreeMap<Digest, Standing> = BTreeMap::new();
    for decision in decisions {
        let now = match decision.verdict {
            Verdict::Admitted => Standing::Admitted {
                collection: decision.collection.unwrap_or_default(),
                task: decision.task.unwrap_or_default(),
            },
            Verdict::Rejected => Standing::Rejected {
                reason: decision.reason.unwrap_or_default(),
            },
        };
        // An admission stands: a later rejection of a task already admitted
        // is never recorded.
        let entry = standing
            .entry(decision.proposal)
            .or_insert(Standing::Proposed);
        if !matches!(entry, Standing::Admitted { .. }) {
            *entry = now;
        }
    }
    Ok(proposals
        .into_iter()
        .map(|proposal| Listed {
            standing: standing
                .get(&proposal.proposal)
                .cloned()
                .unwrap_or(Standing::Proposed),
            path: copy_path(project, &proposal),
            proposal,
        })
        .collect())
}

/// The proposal `reference` names: a unique prefix of its digest's hex.
///
/// # Errors
/// No proposal, or more than one, matches.
pub fn find(project: &Path, reference: &str) -> Result<Listed, AuthoringError> {
    let reference = reference.trim();
    let wanted = reference.split_once(':').map_or(reference, |(_, hex)| hex);
    if wanted.is_empty() {
        return Err(AuthoringError::Invalid(
            "name a proposal by its digest or a unique prefix of it".into(),
        ));
    }
    let mut matching: Vec<Listed> = list(project)?
        .into_iter()
        .filter(|l| l.proposal.proposal.hex().starts_with(wanted))
        .collect();
    match matching.len() {
        1 => Ok(matching.remove(0)),
        0 => Err(AuthoringError::Missing(format!(
            "no proposal of the project is {wanted}"
        ))),
        n => Err(AuthoringError::Invalid(format!(
            "{n} proposals start with {wanted}; give more of the digest"
        ))),
    }
}

/// Admits the proposal `reference` names into the collection file
/// `collection` as the task `id` (its proposed id when `None`): copied
/// there, never over a task, its revision and the collection's new snapshot
/// recorded, then the decision.
///
/// # Errors
/// No such proposal, it was admitted already, the id is taken or not one a
/// collection can hold, or a file cannot be written.
pub fn admit(
    project: &Path,
    reference: &str,
    collection: &str,
    id: Option<&str>,
) -> Result<Admitted, AuthoringError> {
    let listed = find(project, reference)?;
    if let Standing::Admitted { collection, task } = &listed.standing {
        return Err(AuthoringError::Exists(format!(
            "proposal {} is the task {task} of {collection} already",
            short(&listed.proposal.proposal)
        )));
    }
    let id = id.unwrap_or(&listed.proposal.id);
    let (path, revision) = if listed.proposal.manifest {
        let manifest = crate::task_manifest::read(&listed.path).map_err(AuthoringError::Invalid)?;
        let authored = authoring::create(project, collection, id, &manifest)?;
        (authored.path, authored.revision)
    } else {
        let folder = authoring::folder_place(project, collection, id)?;
        copy_writable(&listed.path, &folder)?;
        (folder, authoring::record_new(project, collection, id)?)
    };
    let snapshot = authoring::snapshot(project, collection)?;
    let decision = Decision {
        schema: DECISION_SCHEMA.into(),
        proposal: listed.proposal.proposal,
        verdict: Verdict::Admitted,
        collection: Some(collection.to_owned()),
        task: Some(id.to_owned()),
        revision: Some(revision.revision.clone()),
        snapshot: Some(snapshot.snapshot.clone()),
        reason: None,
        at: splinter_core::clock::utc_now(),
    };
    project_records::append(project, DECISIONS, &decision)?;
    Ok(Admitted {
        decision,
        path,
        revision,
        snapshot,
    })
}

/// Rejects the proposal `reference` names, for `reason`.
///
/// # Errors
/// No such proposal, it was admitted already, no reason is given, or the
/// record cannot be written.
pub fn reject(project: &Path, reference: &str, reason: &str) -> Result<Decision, AuthoringError> {
    let listed = find(project, reference)?;
    if let Standing::Admitted { collection, task } = &listed.standing {
        return Err(AuthoringError::Exists(format!(
            "proposal {} is the task {task} of {collection} already; change the task instead",
            short(&listed.proposal.proposal)
        )));
    }
    if reason.trim().is_empty() {
        return Err(AuthoringError::Invalid(
            "a rejection says why the task is turned down".into(),
        ));
    }
    let decision = Decision {
        schema: DECISION_SCHEMA.into(),
        proposal: listed.proposal.proposal,
        verdict: Verdict::Rejected,
        collection: None,
        task: None,
        revision: None,
        snapshot: None,
        reason: Some(reason.trim().to_owned()),
        at: splinter_core::clock::utc_now(),
    };
    project_records::append(project, DECISIONS, &decision)?;
    Ok(decision)
}

/// The first twelve hex digits of a digest, as proposals are shown.
#[must_use]
pub fn short(digest: &Digest) -> String {
    digest.hex().chars().take(12).collect()
}

/// Where the copy of `proposal` is kept.
#[must_use]
pub fn copy_path(project: &Path, proposal: &Proposal) -> PathBuf {
    let dir = project_records::path(project, PROPOSAL_DIR).join(proposal.proposal.hex());
    if proposal.manifest {
        dir.join("task.yaml")
    } else {
        dir.join("task")
    }
}

/// Reads, copies and records each found task.
fn propose(
    project: &Path,
    found: Vec<(TaskSource, Origin)>,
    keep: Keep,
) -> Result<Proposed, AuthoringError> {
    let scratch = tempfile::tempdir().map_err(|e| AuthoringError::Io {
        path: std::env::temp_dir(),
        message: e.to_string(),
    })?;
    let pinned = pinned_tasks(project);
    let mut known: BTreeMap<Digest, Proposal> =
        project_records::read::<Proposal>(project, PROPOSALS)?
            .into_iter()
            .map(|p| (p.proposal.clone(), p))
            .collect();
    let mut out = Proposed::default();
    for (n, (source, origin)) in found.into_iter().enumerate() {
        let read = collection::read_task(project, &source, &scratch.path().join(n.to_string()));
        let task = match read {
            Ok((task, _)) => task,
            Err(e) => {
                out.refused.push(Refused {
                    path: source.path,
                    reason: format!("it does not compile into a task: {e}"),
                });
                continue;
            }
        };
        if let Some((collection, id)) = pinned.get(&task.digest) {
            out.refused.push(Refused {
                path: source.path,
                reason: format!("it is the task {id} of {collection} already"),
            });
            continue;
        }
        if let Some(earlier) = known.get(&task.digest) {
            out.known.push(earlier.clone());
            continue;
        }
        let proposal = Proposal {
            schema: PROPOSAL_SCHEMA.into(),
            proposal: task.digest.clone(),
            id: source.id.clone(),
            name: task.name,
            family: task.family,
            manifest: source.manifest,
            origin,
            at: splinter_core::clock::utc_now(),
        };
        if keep == Keep::Preview {
            known.insert(proposal.proposal.clone(), proposal.clone());
            out.proposed.push(proposal);
            continue;
        }
        let copy = copy_path(project, &proposal);
        if !copy.exists() {
            if source.manifest {
                let parent = copy.parent().unwrap_or(project);
                std::fs::create_dir_all(parent)
                    .and_then(|()| std::fs::copy(&source.path, &copy).map(|_| ()))
                    .map_err(|e| AuthoringError::Io {
                        path: copy.clone(),
                        message: e.to_string(),
                    })?;
            } else {
                copy_writable(&source.path, &copy)?;
            }
        }
        project_records::append(project, PROPOSALS, &proposal)?;
        known.insert(proposal.proposal.clone(), proposal.clone());
        out.proposed.push(proposal);
    }
    Ok(out)
}

/// Every task the project's collections pin now, by digest: its collection
/// file and id. A collection that cannot be read pins nothing here.
fn pinned_tasks(project: &Path) -> BTreeMap<Digest, (String, String)> {
    let mut pinned = BTreeMap::new();
    for file in authoring::collection_files(project).unwrap_or_default() {
        if let Ok(loaded) = collection::load(project, &file) {
            for task in loaded.collection.tasks {
                pinned.insert(task.digest, (file.clone(), task.id));
            }
        }
    }
    pinned
}

/// Copies the Harbor task folder `from` to `to` (which must not be there),
/// every file writable by its owner, as the digest ignores all but the
/// executable bit.
fn copy_writable(from: &Path, to: &Path) -> Result<(), AuthoringError> {
    let fail = |path: &Path, message: String| AuthoringError::Io {
        path: path.to_path_buf(),
        message,
    };
    if to.exists() {
        return Err(AuthoringError::Exists(to.display().to_string()));
    }
    crate::tree::copy_input(from, to).map_err(|e| fail(to, e.to_string()))?;
    writable(to).map_err(|e| fail(to, e.to_string()))
}

fn writable(path: &Path) -> std::io::Result<()> {
    use std::os::unix::fs::PermissionsExt as _;
    let meta = std::fs::symlink_metadata(path)?;
    let mut permissions = meta.permissions();
    permissions.set_mode(permissions.mode() | 0o200);
    std::fs::set_permissions(path, permissions)?;
    if meta.is_dir() {
        for entry in std::fs::read_dir(path)? {
            writable(&entry?.path())?;
        }
    }
    Ok(())
}
