// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements semi-autonomous curation of agent
// trajectories, where a model proposes and a person decides only where the
// model was not measured good enough, for its clients. If your team needs
// expertise in curating training data at scale, you can procure our services
// by sending an email to info@swedishembedded.com.

//! Spec: the Curation view's forms are read, checked and saved by the
//! operations `splinter curation` performs, over the demo project. A policy
//! is checked as `curation check` checks it, every problem named, and saved
//! whole or not at all, never outside `policies/`; a person's grade is
//! checked against its grading policy and recorded apart from a model's;
//! a batch over a stage shows how many trajectories it asks about and
//! writes nothing until it starts; the reader lists the policies with their
//! problems.

use std::sync::Arc;

use splinter_app::control::{Outcome, ProjectControl, Request, SdkControl};
use splinter_app::demo;
use splinter_app::document::{BatchScope, DocumentKind};
use splinter_app::model::{PolicyKind, RunId, TrialKey};
use splinter_app::read::{CurationSource, RunDirectories};
use splinter_sdk::project::ControllerCommand;
use splinter_sdk::{Config, Splinter};

const GRADING: &str = "schema: splinter.grading-policy/v1
name: careful
version: 1
criteria:
  - { criterion: correctness, by: verifier }
  - { criterion: output-quality, by: model }
model: grader
";

const CURATION: &str = "schema: splinter.curation-policy/v1
name: vim-sft
version: 1
objectives: [sft]
model: curator
calibration: { min_labelled: 20, max_false_acceptance: 0.2, max_false_rejection: 0.3, min_admission_agreement: 0.7 }
";

fn checked(control: &SdkControl, kind: &DocumentKind, text: &str) -> (Vec<String>, Vec<String>) {
    match control.perform(&Request::CheckDocument {
        kind: kind.clone(),
        text: text.into(),
        generation: 1,
    }) {
        Outcome::DocumentChecked {
            problems, preview, ..
        } => (problems, preview),
        other => panic!("not checked: {other:?}"),
    }
}

fn saved(control: &SdkControl, kind: &DocumentKind, text: &str) -> Outcome {
    control.perform(&Request::SaveDocument {
        kind: kind.clone(),
        text: text.into(),
    })
}

#[test]
fn policies_grades_and_batches_are_checked_and_saved_by_the_curation_operations() {
    let dir = tempfile::tempdir().unwrap();
    let project = demo::build(&dir.path().join("demo")).unwrap();
    let root = project.root.clone();
    std::fs::create_dir_all(root.join("policies")).unwrap();
    std::fs::write(root.join("policies/careful.yaml"), GRADING).unwrap();
    std::fs::write(root.join("policies/vim-sft.yaml"), CURATION).unwrap();
    std::fs::write(root.join("policies/broken.yaml"), "schema: other/v1\n").unwrap();
    let mut config = Config::from_vars(|_| None, &dir.path().join("home"));
    config.working_dir = root.clone();
    let controller = ControllerCommand {
        program: "/bin/true".into(),
        flags: Vec::new(),
    }
    .rooted(&config);
    let control = SdkControl::new(
        Arc::new(Splinter::builder(config).build().unwrap()),
        Some(controller),
    );

    // The reader lists every policy with its problems.
    let curation = RunDirectories::discover(&root).curation().unwrap();
    let kinds: Vec<(String, PolicyKind, usize)> = curation
        .policies
        .iter()
        .map(|p| (p.name.clone(), p.kind, p.problems.len()))
        .collect();
    assert_eq!(
        kinds,
        [
            ("broken".to_owned(), PolicyKind::Unknown, 1),
            ("careful".to_owned(), PolicyKind::Grading, 0),
            ("vim-sft".to_owned(), PolicyKind::Curation, 0),
        ]
    );
    assert!(curation.queues["vim-sft"].is_empty());

    // A policy: read, every problem named, saved whole or not at all.
    let policy = DocumentKind::Policy {
        file: "policies/vim-sft.yaml".into(),
    };
    let Outcome::DocumentOpened { text, .. } =
        control.perform(&Request::OpenDocument(policy.clone()))
    else {
        panic!("not opened");
    };
    assert_eq!(text.unwrap(), CURATION);
    let broken = CURATION.replace("version: 1", "version: 0");
    let (problems, _) = checked(&control, &policy, &broken);
    assert!(!problems.is_empty());
    assert!(matches!(
        saved(&control, &policy, &broken),
        Outcome::Failed { .. }
    ));
    let changed = CURATION.replace("version: 1", "version: 2");
    let (problems, preview) = checked(&control, &policy, &changed);
    assert!(problems.is_empty(), "{problems:?}");
    assert!(preview[0].starts_with("a valid policy"), "{preview:?}");
    assert!(matches!(
        saved(&control, &policy, &changed),
        Outcome::DocumentSaved { .. }
    ));
    assert_eq!(
        std::fs::read_to_string(root.join("policies/vim-sft.yaml")).unwrap(),
        changed
    );
    let outside = DocumentKind::Policy {
        file: "splinter.yaml".into(),
    };
    assert!(matches!(
        saved(&control, &outside, CURATION),
        Outcome::Failed { .. }
    ));

    // A batch over the demo run's attempt stage: how many it asks about,
    // nothing written until it starts.
    let batch = DocumentKind::CurationBatch(Box::new(BatchScope {
        policy: Some("vim-sft".into()),
        run: Some(demo::RUN.into()),
        stage: Some("local".into()),
        trials: Vec::new(),
    }));
    let Outcome::DocumentOpened { text, .. } =
        control.perform(&Request::OpenDocument(batch.clone()))
    else {
        panic!("not opened");
    };
    let starter = text.unwrap();
    let (problems, _) = checked(&control, &batch, &starter);
    assert!(
        problems[0].contains("released no decision model"),
        "{problems:?}"
    );
    let with_model = starter.replace("model: \"\"", "model: brain:Qwen/Qwen3-4B");
    let (problems, preview) = checked(&control, &batch, &with_model);
    assert!(problems.is_empty(), "{problems:?}");
    assert!(preview[0].starts_with("asks about "), "{preview:?}");
    assert!(
        !root.join("curation/batches").exists(),
        "a check writes nothing"
    );

    // A person's grade, checked against its policy and recorded apart.
    let grade = DocumentKind::PersonGrade {
        run: demo::RUN.into(),
        stage: "local".into(),
        slot: "local/train/001-first/0".into(),
    };
    let Outcome::DocumentOpened { text, .. } =
        control.perform(&Request::OpenDocument(grade.clone()))
    else {
        panic!("not opened");
    };
    assert!(text.unwrap().contains("output-quality"));
    let (problems, _) = checked(&control, &grade, "policy: careful\nscores: {}\n");
    assert_eq!(problems, ["score at least one criterion"]);
    let scored =
        "policy: careful\nscores:\n  output-quality: { score: 2, evidence: it never checked }\n";
    let (problems, _) = checked(&control, &grade, scored);
    assert!(problems.is_empty(), "{problems:?}");
    let outcome = saved(&control, &grade, scored);
    assert!(
        matches!(outcome, Outcome::DocumentSaved { .. }),
        "{outcome:?}"
    );
    let grades = std::fs::read_to_string(root.join("curation/grades.jsonl")).unwrap();
    assert!(
        grades.contains("\"person\"") && grades.contains("it never checked"),
        "{grades}"
    );
}

/// The marked trials of a stage whose passes number their slots alike open
/// a batch over the slots their own passes recorded them in, never over the
/// stage's name.
#[test]
fn a_batch_over_trials_of_a_stage_with_two_passes_names_each_trials_own_slot() {
    let dir = tempfile::tempdir().unwrap();
    let project = demo::build(&dir.path().join("demo")).unwrap();
    let root = project.root.clone();
    let trials = root.join(demo::RUN).join("local/trials.jsonl");
    // The stage's last slots were run by a second pass.
    let text = std::fs::read_to_string(&trials).unwrap();
    let second = text
        .lines()
        .map(|line| {
            let mut trial: serde_json::Value = serde_json::from_str(line).unwrap();
            if trial["slot"]["slot"] == 2 {
                trial["slot"]["pass"] = "second".into();
            }
            trial.to_string()
        })
        .collect::<Vec<_>>()
        .join("\n");
    std::fs::write(&trials, second).unwrap();
    let mut config = Config::from_vars(|_| None, &dir.path().join("home"));
    config.working_dir = root;
    let control = SdkControl::new(Arc::new(Splinter::builder(config).build().unwrap()), None);
    let trial = |pass: &str, slot: u32| TrialKey {
        run: RunId(demo::RUN.into()),
        stage: "local".into(),
        pass: pass.into(),
        task: "train/001-first".into(),
        slot,
        attempt: 0,
    };
    let open = |trials: Vec<TrialKey>| {
        control.perform(&Request::OpenDocument(DocumentKind::CurationBatch(
            Box::new(BatchScope {
                policy: Some("vim-sft".into()),
                run: Some(demo::RUN.into()),
                stage: Some("local".into()),
                trials,
            }),
        )))
    };
    let Outcome::DocumentOpened { text, .. } = open(vec![trial("local", 0), trial("second", 2)])
    else {
        panic!("not opened");
    };
    let starter = text.unwrap();
    assert!(
        starter.contains("- local/train/001-first/0")
            && starter.contains("- second/train/001-first/2"),
        "{starter}"
    );
    // A trial no pass recorded is named, not guessed at.
    let Outcome::DocumentOpened { text, .. } = open(vec![trial("local", 2)]) else {
        panic!("not opened");
    };
    assert!(text.unwrap_err().contains("local/train/001-first#2.0"));
}
