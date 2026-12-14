// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements review workflows whose every decision about
// training data is seen again where the data is, for its clients. If your
// team needs expertise in human review of machine-learning datasets, you can
// procure our services by sending an email to info@swedishembedded.com.

//! Spec: the decisions of the project's review file, whether the workbench
//! or `splinter view` wrote them, appear on the trials, tasks and records
//! they concern (a later decision about the same target standing over an
//! earlier one, a trial's own over its task's, another run's on none), and
//! a filter term selects rows by the decision that stands.

use splinter_app::demo;
use splinter_app::ids::Pane;
use splinter_app::model::{RecordSplit, RecordsAt, RunId};
use splinter_app::project::{datasets, fields, tables};
use splinter_app::read::{ProjectSource, RunDirectories};
use splinter_app::state::PaneState;
use splinter_sdk::review::{append, Decision, Review, PROJECT_REVIEWS};

fn decide(file: &std::path::Path, run: &str, target: String, decision: Decision, note: &str) {
    append(
        file,
        &Review {
            run: Some(run.into()),
            target,
            decision,
            note: note.into(),
            reviewer: "reviewer".into(),
        },
    )
    .unwrap();
}

#[test]
fn decisions_in_the_review_file_appear_on_the_trials_tasks_and_records_they_concern() {
    let dir = tempfile::tempdir().unwrap();
    let project = demo::build(dir.path()).unwrap();
    let source = RunDirectories::discover(&project.root);
    let run = RunId(demo::RUN.into());
    let trials = source.trials(&run, "local").unwrap();
    assert!(trials.iter().all(|t| t.reviews.is_empty()));
    let mut tasks: Vec<&str> = trials.iter().map(|t| t.key.task.as_str()).collect();
    tasks.dedup();
    assert!(tasks.len() >= 3, "{tasks:?}");
    let first = trials.iter().find(|t| t.key.task == tasks[0]).unwrap();
    // A trial of the second task as `splinter view` names it: a file in
    // the trial's own directory.
    let viewed =
        splinter_sdk::factory::view::trials_of(&project.root.join(demo::RUN).join("local"))
            .unwrap()
            .into_iter()
            .find(|t| t.task == tasks[1] && !t.native_dir.is_empty())
            .expect("a trial with a directory");

    let file = project.root.join(PROJECT_REVIEWS);
    let label = |t: &splinter_app::model::TrialRow| format!("trial:local:{}", t.key.label());
    decide(&file, "vim", label(first), Decision::Rejected, "wrong file");
    decide(&file, "vim", label(first), Decision::Note, "looked again");
    decide(
        &file,
        "vim",
        format!("task:{}", tasks[0]),
        Decision::Approved,
        "",
    );
    decide(
        &file,
        "vim",
        format!(
            "local/{}/result.json",
            viewed.native_dir.trim_end_matches('/')
        ),
        Decision::Rejected,
        "seen in the browser",
    );
    decide(
        &file,
        "vim",
        format!("task:{}", tasks[2]),
        Decision::Approved,
        "",
    );
    decide(
        &file,
        "vim",
        format!("task:{}", tasks[2]),
        Decision::Rejected,
        "too easy",
    );
    // Another run's decision concerns that run's trials, not these.
    decide(
        &file,
        "fork-r16",
        format!("task:{}", tasks[1]),
        Decision::Approved,
        "",
    );
    decide(
        &file,
        "vim",
        "record:sft:train:0".into(),
        Decision::Approved,
        "clean",
    );

    let trials = source.trials(&run, "local").unwrap();
    let standing = |task: &str, slot: u32, attempt: u32| {
        let t = trials
            .iter()
            .find(|t| t.key.task == task && t.key.slot == slot && t.key.attempt == attempt)
            .unwrap();
        (t.standing(), t.reviews.len())
    };
    let own = (first.key.slot, first.key.attempt);
    assert_eq!(
        standing(tasks[0], own.0, own.1),
        (Some(Decision::Rejected), 3),
        "its own rejection stands over its task's approval, the note decides nothing"
    );
    let marked = trials
        .iter()
        .find(|t| t.key == first.key)
        .unwrap()
        .reviews
        .iter()
        .find(|m| m.decision == Decision::Rejected)
        .unwrap();
    assert_eq!(
        (marked.note.as_str(), marked.reviewer.as_str()),
        ("wrong file", "reviewer")
    );
    for t in trials
        .iter()
        .filter(|t| t.key.task == tasks[0] && t.key != first.key)
    {
        assert_eq!(t.standing(), Some(Decision::Approved), "{:?}", t.key);
    }
    assert_eq!(
        standing(&viewed.task, viewed.slot.slot, viewed.attempt),
        (Some(Decision::Rejected), 1)
    );
    for t in trials.iter().filter(|t| t.key.task == tasks[1]) {
        assert!(
            t.reviews.len() <= 1,
            "another run's decision is not shown: {:?}",
            t.reviews
        );
    }
    for t in trials.iter().filter(|t| t.key.task == tasks[2]) {
        assert_eq!(
            t.standing(),
            Some(Decision::Rejected),
            "the later decision stands"
        );
    }

    // A filter term selects by the decision that stands.
    let filter = |text: &str| splinter_app::filter::parse(text, fields(Pane::Trials)).unwrap();
    let rejected: Vec<_> = trials
        .iter()
        .filter(|t| filter("review=rejected").matches(*t))
        .collect();
    assert!(rejected
        .iter()
        .all(|t| t.standing() == Some(Decision::Rejected)));
    assert!(rejected.iter().any(|t| t.key == first.key));
    let none = trials
        .iter()
        .filter(|t| filter("review=none").matches(*t))
        .count();
    assert_eq!(
        none,
        trials.iter().filter(|t| t.standing().is_none()).count()
    );
    assert!(none > 0);

    // A record's decision, and the records filter.
    let page = source
        .records(&RecordsAt {
            run,
            dataset: "sft".into(),
            split: RecordSplit::Train,
            offset: 0,
        })
        .unwrap();
    let record = &page.records[0];
    assert_eq!(record.line, 0);
    assert_eq!(record.standing(), Some(Decision::Approved));
    assert_eq!(record.reviews[0].note, "clean");
    let state = PaneState {
        filter: Some("review=approved".into()),
        ..PaneState::default()
    };
    let kept = tables::rows(&datasets::RECORDS, &page.records, &state);
    assert_eq!(kept.len(), 1);
    assert_eq!(kept[0].line, 0);
}

#[test]
fn a_trial_rejected_in_the_workbench_is_excluded_by_its_trace_from_later_datasets() {
    use splinter_app::control::{Outcome, Request};

    let dir = tempfile::tempdir().unwrap();
    let project = demo::build(dir.path()).unwrap();
    let source = RunDirectories::discover(&project.root);
    let run = RunId(demo::RUN.into());
    let trial = source
        .trials(&run, "local")
        .unwrap()
        .into_iter()
        .find(|t| t.has_trace)
        .unwrap();
    let base = splinter_sdk::Config::from_vars(|_| None, &project.root.join(".home"));
    // seed: the comparisons' seed; nothing here compares.
    let control = demo::control(&project.root, &base, None, 1).unwrap();
    let outcome = control.perform(&Request::Exclude {
        trial: Box::new(trial.key.clone()),
        reason: "edits the wrong file".into(),
    });
    assert!(matches!(outcome, Outcome::Done(_)), "{outcome:?}");

    // The line names the trial's trace, as dataset.project's reviews read it.
    let lines = splinter_sdk::review::decisions(&project.root.join(PROJECT_REVIEWS));
    assert_eq!(lines.len(), 1, "{lines:?}");
    assert_eq!(lines[0]["decision"], "rejected");
    assert!(
        lines[0]["trace"].as_str().is_some_and(|t| !t.is_empty()),
        "{lines:?}"
    );
    let shown = source
        .trials(&run, "local")
        .unwrap()
        .into_iter()
        .find(|t| t.key == trial.key)
        .unwrap();
    assert_eq!(shown.standing(), Some(Decision::Rejected));
    assert_eq!(shown.reviews[0].note, "edits the wrong file");
}
