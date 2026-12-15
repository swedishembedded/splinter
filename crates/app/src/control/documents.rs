// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements operator tools that change a project's
// configuration only through the code that reads it, for its clients. If
// your team needs expertise in operating learning pipelines, you can procure
// our services by sending an email to info@swedishembedded.com.

//! The documents a person edits from the workbench, each read, checked and
//! saved by the SDK operation that owns it: the project's configuration is
//! read from `splinter.yaml` (the starter document when the project has
//! none), checked by the project file's own problems and the project it
//! resolves to, and saved by `Project::save`, whole or not at all; a task's
//! through the SDK's authoring.

use std::path::Path;

use splinter_sdk::project::{self, Project, PROJECT_FIELDS, PROJECT_FILE, PROJECT_STARTER};
use splinter_sdk::Config;

use super::Outcome;
use crate::document::{DocField, DocumentKind};
use crate::sanitize::{clean, clean_line};

/// The fields of the project's configuration form.
fn project_fields() -> Vec<DocField> {
    PROJECT_FIELDS
        .iter()
        .map(|f| {
            DocField::new(
                &[f.name],
                if f.list { "list of paths" } else { "path" },
                f.about,
                f.list,
            )
        })
        .collect()
}

/// `kind`, read with the fields its form shows.
pub(super) fn open(config: &Config, kind: &DocumentKind) -> Outcome {
    let root = config.working_dir.as_path();
    match kind {
        DocumentKind::TaskRun { tasks } => Outcome::DocumentOpened {
            kind: kind.clone(),
            text: Ok(super::tasks::run_starter(tasks)),
            fields: super::tasks::run_fields(),
            origin: "a run of the project's tasks, as `splinter tasks run` starts one".into(),
        },
        DocumentKind::Training { dataset, .. } => Outcome::DocumentOpened {
            kind: kind.clone(),
            text: Ok(super::training::starter(dataset)),
            fields: super::training::fields(),
            origin: "a fork of the run with one more training stage, as `splinter dataset train` \
                     starts one"
                .into(),
        },
        DocumentKind::ImportTasks => Outcome::DocumentOpened {
            kind: kind.clone(),
            text: Ok(super::proposals::import_starter(root)),
            fields: super::proposals::import_fields(),
            origin: "tasks proposed to the project, as `splinter tasks import` proposes them"
                .into(),
        },
        DocumentKind::TaskVariants { .. } => Outcome::DocumentOpened {
            kind: kind.clone(),
            text: Ok(super::proposals::variants_starter()),
            fields: super::proposals::variants_fields(),
            origin: "a run generating variants, as `splinter tasks vary` starts one".into(),
        },
        DocumentKind::Proposal { id, .. } => Outcome::DocumentOpened {
            kind: kind.clone(),
            text: Ok(super::proposals::decision_starter(id)),
            fields: super::proposals::decision_fields(),
            origin: "a decision recorded in records/task-proposal-decisions.jsonl".into(),
        },
        DocumentKind::CurationDecision { proposal, .. } => Outcome::DocumentOpened {
            kind: kind.clone(),
            text: super::curation::decision_starter(root, proposal),
            fields: super::curation::decision_fields(),
            origin: "a verdict recorded in curation/decisions.jsonl, written through the review \
                     and annotation files"
                .into(),
        },
        DocumentKind::Policy { file } => Outcome::DocumentOpened {
            kind: kind.clone(),
            text: super::curation::policy_read(root, file),
            fields: super::curation::policy_fields(),
            origin: clean_line(file),
        },
        DocumentKind::PersonGrade { .. } => Outcome::DocumentOpened {
            kind: kind.clone(),
            text: Ok(super::curation::grade_starter(root)),
            fields: super::curation::grade_fields(),
            origin: "a person's grade appended to curation/grades.jsonl".into(),
        },
        DocumentKind::CurationBatch(scope) => Outcome::DocumentOpened {
            kind: kind.clone(),
            text: super::curation::batch_starter(
                root,
                scope.policy.as_deref(),
                scope.run.as_deref(),
                scope.stage.as_deref(),
                &scope.trials,
            ),
            fields: super::curation::batch_fields(),
            origin: "a batch run under runs/curation/, as `splinter curation propose` runs one"
                .into(),
        },
        DocumentKind::DatasetSpec { file, sources } => Outcome::DocumentOpened {
            kind: kind.clone(),
            text: match file {
                Some(file) => super::datasets::read(root, file),
                None => Ok(super::datasets::starter(sources)),
            },
            fields: super::datasets::fields(),
            origin: match file {
                Some(file) => clean_line(file),
                None => "a dataset across runs, saved in datasets/ when it is built, as \
                         `splinter dataset spec build` builds one"
                    .into(),
            },
        },
        DocumentKind::Message {
            trial,
            step,
            insert,
        } => Outcome::DocumentOpened {
            kind: kind.clone(),
            text: super::refine::message_starter(root, trial, *step, *insert),
            fields: super::refine::message_fields(),
            origin: "a message of a derived trajectory, committed as `splinter trajectories \
                     commit --edits` commits it; the recorded trajectory is unchanged"
                .into(),
        },
        DocumentKind::Written {
            trial,
            step,
            kind: transformation,
            ..
        } => Outcome::DocumentOpened {
            kind: kind.clone(),
            text: super::written::starter(root, trial, *step, *transformation),
            fields: Vec::new(),
            origin: "what takes the recorded message's place in a counterfactual, as `splinter \
                     trajectories transform --message FILE` reads it; the recorded trajectory is \
                     unchanged"
                .into(),
        },
        DocumentKind::NewTask(_) => Outcome::DocumentOpened {
            kind: kind.clone(),
            text: Ok(super::tasks::starter()),
            fields: super::tasks::fields(),
            origin: super::tasks::NEW_ORIGIN.to_owned(),
        },
        DocumentKind::Task { manifest, .. } => Outcome::DocumentOpened {
            kind: kind.clone(),
            text: super::tasks::read(root, manifest),
            fields: super::tasks::fields(),
            origin: clean_line(manifest),
        },
        DocumentKind::ProjectConfig => {
            let file = root.join(PROJECT_FILE);
            let (text, origin) = match std::fs::read_to_string(&file) {
                Ok(text) => (Ok(clean(&text)), PROJECT_FILE.to_owned()),
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => (
                    Ok(PROJECT_STARTER.to_owned()),
                    format!("{PROJECT_FILE}, not written yet"),
                ),
                Err(e) => (
                    Err(clean_line(&format!("{}: {e}", file.display()))),
                    PROJECT_FILE.to_owned(),
                ),
            };
            Outcome::DocumentOpened {
                kind: kind.clone(),
                text,
                fields: project_fields(),
                origin,
            }
        }
    }
}

/// What the project `project` resolves to, in lines.
fn resolved(project: &Project) -> Vec<String> {
    let path = |p: &Path| clean_line(&p.display().to_string());
    let pinned = |what: &str, p: Option<&Path>, default: &str| match p {
        Some(p) => format!("{what}: {}", path(p)),
        None => format!("{what}: {default}"),
    };
    let roots: Vec<String> = project.runs.iter().map(|r| path(r)).collect();
    let mut lines = vec![
        format!("run roots: {}", roots.join(", ")),
        pinned(
            "state root",
            project.state.as_deref(),
            "this machine's (not pinned)",
        ),
        pinned(
            "job attempt root",
            project.job_attempt_root.as_deref(),
            "this machine's (not pinned)",
        ),
    ];
    lines.push(match &project.bindings {
        Some(file) if file.is_file() => format!("default bindings: {}", path(file)),
        Some(file) => format!("default bindings: {} (no such file yet)", path(file)),
        None => "default bindings: none".to_owned(),
    });
    lines
}

/// `text` checked as `kind`: every problem, or what saving it makes.
pub(super) fn check(config: &Config, kind: &DocumentKind, text: &str, generation: u64) -> Outcome {
    let root = config.working_dir.as_path();
    let (problems, preview) = match kind {
        DocumentKind::TaskRun { .. } => super::tasks::run_check(config, text),
        DocumentKind::ImportTasks => super::proposals::import_check(root, text),
        DocumentKind::Training { run, .. } => super::training::check(config, run, text),
        DocumentKind::DatasetSpec { .. } => super::datasets::check(config, text),
        DocumentKind::TaskVariants { task } => super::proposals::variants_check(config, task, text),
        DocumentKind::Proposal { proposal, .. } => {
            super::proposals::decision_check(root, proposal, text)
        }
        DocumentKind::CurationDecision { proposal, .. } => {
            super::curation::decision_check(root, proposal, text)
        }
        DocumentKind::Policy { .. } => super::curation::policy_check(text),
        DocumentKind::PersonGrade { run, stage, slot } => {
            super::curation::grade_check(root, run, stage, slot, text)
        }
        DocumentKind::CurationBatch(_) => super::curation::batch_check(config, text),
        DocumentKind::Message {
            trial,
            step,
            insert,
        } => super::refine::message_check(root, trial, *step, *insert, text),
        DocumentKind::Written { .. } => super::written::check(config, kind, text),
        DocumentKind::NewTask(reference) => {
            let (collection, id) = super::tasks::named(reference);
            super::tasks::check(root, collection, id, text, false)
        }
        DocumentKind::Task { collection, id, .. } => {
            super::tasks::check(root, collection, id, text, true)
        }
        DocumentKind::ProjectConfig => match Project::parse(root, &root.join(PROJECT_FILE), text) {
            Ok(resolved_project) => (Vec::new(), resolved(&resolved_project)),
            Err(_) => (
                project::problems(text)
                    .iter()
                    .map(|p| clean_line(p))
                    .collect(),
                Vec::new(),
            ),
        },
    };
    Outcome::DocumentChecked {
        generation,
        problems,
        preview,
    }
}

/// `text` saved as `kind` once it checks.
pub(super) fn save(config: &Config, kind: &DocumentKind, text: &str) -> Result<Outcome, String> {
    let root = config.working_dir.as_path();
    let written = |notice| {
        Ok(Outcome::DocumentSaved {
            kind: kind.clone(),
            notice,
        })
    };
    match kind {
        // A run is started by the control that holds the controller.
        DocumentKind::TaskRun { .. }
        | DocumentKind::TaskVariants { .. }
        | DocumentKind::CurationBatch(_)
        | DocumentKind::Written { .. }
        | DocumentKind::Training { .. } => {
            Err("a run is started as a detached job, not saved".into())
        }
        DocumentKind::DatasetSpec { file, .. } => {
            written(super::datasets::save(config, file.as_deref(), text)?)
        }
        DocumentKind::ImportTasks => written(super::proposals::import_save(root, text)?),
        DocumentKind::Proposal { proposal, .. } => {
            written(super::proposals::decision_save(root, proposal, text)?)
        }
        DocumentKind::CurationDecision { proposal, .. } => {
            written(super::curation::decision_save(config, proposal, text)?)
        }
        DocumentKind::Policy { file } => written(super::curation::policy_save(root, file, text)?),
        DocumentKind::PersonGrade { run, stage, slot } => {
            written(super::curation::grade_save(config, run, stage, slot, text)?)
        }
        DocumentKind::Message {
            trial,
            step,
            insert,
        } => written(super::refine::message_save(
            config, trial, *step, *insert, text,
        )?),
        DocumentKind::NewTask(reference) => {
            let (collection, id) = super::tasks::named(reference);
            written(super::tasks::write(root, collection, id, text, false)?)
        }
        DocumentKind::Task { collection, id, .. } => {
            written(super::tasks::write(root, collection, id, text, true)?)
        }
        DocumentKind::ProjectConfig => {
            Project::save(root, text).map_err(|problems| clean_line(&problems.join("; ")))?;
            Ok(Outcome::DocumentSaved {
                kind: kind.clone(),
                notice: format!(
                    "saved {PROJECT_FILE}; a state root or job attempt root it pins applies \
                     when the workbench is opened again"
                ),
            })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_project_without_a_file_starts_from_the_starter_and_saves_one() {
        let dir = tempfile::tempdir().unwrap();
        let mut config = Config::from_vars(|_| None, &dir.path().join("home"));
        config.working_dir = dir.path().to_path_buf();
        let kind = DocumentKind::ProjectConfig;
        let Outcome::DocumentOpened { text, origin, .. } = open(&config, &kind) else {
            panic!("not opened");
        };
        assert_eq!(text.unwrap(), PROJECT_STARTER);
        assert!(origin.contains("not written yet"), "{origin}");
        let Outcome::DocumentChecked { problems, .. } =
            check(&config, &kind, "schema: x\nruns: []\nmodels: 1\n", 7)
        else {
            panic!("not checked");
        };
        assert_eq!(problems.len(), 3, "{problems:?}");
        let text = "schema: splinter.project/v1\nruns: [runs]\n";
        let Outcome::DocumentChecked {
            generation,
            problems,
            preview,
        } = check(&config, &kind, text, 8)
        else {
            panic!("not checked");
        };
        assert_eq!((generation, problems.len()), (8, 0));
        assert!(preview[0].ends_with("/runs"), "{preview:?}");
        assert!(save(&config, &kind, "runs: [runs]\n").is_err());
        save(&config, &kind, text).unwrap();
        assert_eq!(
            std::fs::read_to_string(dir.path().join(PROJECT_FILE)).unwrap(),
            text
        );
    }
}
