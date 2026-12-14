// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! Spec: the readers fill the model from real run directories, made by the
//! demo project's real recipes on its scripted worker and trainer: runs
//! with their recipe and progress, stages with state and reuse origin (one
//! run forked from another), trials with grades and the unmeasured left
//! unmeasured, a passing trial's conversation with its tool calls and
//! results, the event trail with what would drive a terminal removed;
//! nothing outside a run is read.

use splinter_app::demo;
use splinter_app::model::{Origin, Role, RunProgress, StageState, TrialKey};
use splinter_app::read::{ProjectSource, RunDirectories};
use splinter_app::value::Reading;

#[test]
fn the_demo_project_reads_as_runs_stages_trials_conversations_and_events() {
    let dir = tempfile::tempdir().unwrap();
    let project = demo::build(dir.path()).unwrap();
    let source = RunDirectories::discover(&project.root);

    let runs = source.runs().unwrap();
    let names: Vec<&str> = runs.iter().map(|r| r.id.0.as_str()).collect();
    assert_eq!(
        names,
        [
            demo::FORKED_RUN,
            demo::FAILED_RUN,
            demo::PLAYED_RUN,
            demo::RUN
        ]
    );
    let first = runs.iter().find(|r| r.id.0 == demo::RUN).unwrap();
    assert_eq!(
        first.recipe,
        Reading::Measured(demo::RECIPE_NAME.to_owned())
    );
    assert_eq!(first.progress, RunProgress::Finished);
    assert_eq!(first.stages.completed, first.stages.total);
    let failed = runs.iter().find(|r| r.id.0 == demo::FAILED_RUN).unwrap();
    assert_eq!(failed.progress, RunProgress::Failed);

    // Stages: computed in the run, reused or forked in its fork.
    let stages = source.stages(&first.id).unwrap();
    assert!(
        stages
            .iter()
            .all(|s| s.state == StageState::Completed && s.origin == Origin::Computed),
        "{stages:#?}"
    );
    let forked = runs.iter().find(|r| r.id.0 == demo::FORKED_RUN).unwrap();
    let fork_stages = source.stages(&forked.id).unwrap();
    assert!(
        fork_stages
            .iter()
            .any(|s| matches!(&s.origin, Origin::Forked(from) if from.contains(demo::RUN))),
        "{fork_stages:?}"
    );
    assert!(fork_stages.iter().any(|s| s.origin == Origin::Computed));
    let failed_stages = source.stages(&failed.id).unwrap();
    assert!(failed_stages
        .iter()
        .any(|s| s.state == StageState::Failed && s.error.is_some()));

    // Trials of the attempt stage: passes and failures, tokens unmeasured
    // where the worker reported none.
    let attempts = stages.iter().find(|s| s.has_trials).unwrap();
    let trials = source.trials(&first.id, &attempts.key).unwrap();
    assert!(trials.iter().any(|t| t.passed == Some(true)));
    assert!(trials.iter().any(|t| t.passed == Some(false)));
    assert!(trials
        .iter()
        .all(|t| matches!(t.seconds, Reading::Measured(s) if s > 0.0)));

    // A passing trial's conversation, part by part.
    let passing = trials.iter().find(|t| t.passed == Some(true)).unwrap();
    let first_part = source.conversation(&passing.key, 0, 2).unwrap();
    assert_eq!(first_part.steps.len(), 2);
    assert!(first_part.total > 2);
    assert_eq!(first_part.steps[0].role, Role::User);
    let rest = source.conversation(&passing.key, 2, 1000).unwrap();
    assert_eq!(rest.steps.len() + 2, first_part.total);
    let call = rest.steps.iter().flat_map(|s| &s.calls).next().unwrap();
    assert!(!call.name.is_empty() && call.result.is_some(), "{call:?}");
    assert!(rest.steps[0].raw_json.contains("step_id"));

    let events = source.events(&first.id, 50).unwrap();
    assert!(!events.is_empty() && events.len() <= 50);
    // A line that would drive the terminal is read as plain text.
    let trail = project.root.join(demo::RUN).join("state/events.jsonl");
    let mut text = std::fs::read_to_string(&trail).unwrap();
    text.push_str("{\"at\":1,\"kind\":\"x\\u001b[2J\",\"subject\":\"\\u001b]0;title\\u0007s\",\"detail\":{}}\n");
    std::fs::write(&trail, text).unwrap();
    let last = source.events(&first.id, 1).unwrap().remove(0);
    assert_eq!((last.kind.as_str(), last.subject.as_str()), ("x", "s"));

    // Nothing outside the run is read.
    let escape = TrialKey {
        stage: "../..".into(),
        ..passing.key.clone()
    };
    assert!(source.trials(&first.id, "../..").is_err());
    assert!(source.conversation(&escape, 0, 10).is_err());
    let unknown = splinter_app::model::RunId("../elsewhere".into());
    assert!(source.stages(&unknown).is_err());
}

#[test]
fn the_runs_listed_are_those_under_the_run_roots_the_project_file_names() {
    let dir = tempfile::tempdir().unwrap();
    let project = demo::build(dir.path()).unwrap();
    // A copy of a run outside the named roots is not the project's.
    let outside = project.root.join("scratch/vim");
    std::fs::create_dir_all(&outside).unwrap();
    std::fs::copy(
        project.root.join(demo::RUN).join("recipe.lock.json"),
        outside.join("recipe.lock.json"),
    )
    .unwrap();
    let source = RunDirectories::discover(&project.root);
    let all: Vec<String> = source.runs().unwrap().into_iter().map(|r| r.id.0).collect();
    assert!(all.contains(&"scratch/vim".to_owned()), "{all:?}");

    std::fs::write(
        project.root.join("splinter.yaml"),
        "schema: splinter.project/v1\nruns: [runs]\n",
    )
    .unwrap();
    let named: Vec<String> = source.runs().unwrap().into_iter().map(|r| r.id.0).collect();
    assert_eq!(
        named,
        [
            demo::FORKED_RUN,
            demo::FAILED_RUN,
            demo::PLAYED_RUN,
            demo::RUN
        ]
    );

    std::fs::write(project.root.join("splinter.yaml"), "schema: other/v9\n").unwrap();
    let refused = source.runs().unwrap_err();
    assert!(refused.contains("splinter.yaml"), "{refused}");
}

#[test]
fn the_demo_has_an_interactive_stage_with_a_session_played() {
    let dir = tempfile::tempdir().unwrap();
    let project = demo::build(dir.path()).unwrap();
    let source = RunDirectories::discover(&project.root);
    let run = splinter_app::model::RunId(demo::PLAYED_RUN.into());
    let stages = source.stages(&run).unwrap();
    let played = stages
        .iter()
        .find(|s| s.key == demo::PLAYED_STAGE)
        .expect("the interactive stage");
    assert!(played.interactive && !played.sealed, "{played:?}");
    assert_eq!(played.state, StageState::Completed);
    assert!(stages
        .iter()
        .all(|s| s.key == demo::PLAYED_STAGE || !s.interactive));
    let sessions = source.trials(&run, demo::PLAYED_STAGE).unwrap();
    assert_eq!(sessions.len(), 1, "{sessions:?}");
    assert_eq!(sessions[0].key.slot, 0);
    assert_eq!(sessions[0].passed, Some(true));
}
