// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements agent training data corrected where the
// agent went wrong, for its clients. If your team needs expertise in
// learning from failed agent trajectories, you can procure our services by
// sending an email to info@swedishembedded.com.

//! Spec: trials marked in the trials table (`c`, or the selected one) are
//! corrected by `:correct TEACHER INSTRUCTION SCHEMA`: a fork of their run
//! continues each from where the teacher locates its mistake
//! (`derive::corrections`), handed to a detached job as `run --detach`
//! hands a run; a read-only session refuses it.

use splinter_app::control::{CorrectionAsk, Outcome, Request};
use splinter_app::demo;
use splinter_app::ids::{Pane, RowId};
use splinter_app::input::Key;
use splinter_app::model::{RunId, TrialKey};
use splinter_app::Effect;

use crate::fixture::{self, run_id, Session, ENTER, STAGE};

fn command(s: &mut Session, line: &str) {
    s.keys(&[Key::ch(':')]);
    s.typed(line);
    s.keys(&[ENTER]);
}

#[test]
fn marked_trials_are_asked_to_be_corrected_in_a_fork() {
    let mut s = Session::new(fixture::model());
    s.keys(&[Key::ch('2')]);
    s.state.focus = Pane::Trials;
    s.event(splinter_app::Event::Data);
    let before = s.effects.len();
    command(
        &mut s,
        "correct teacher prompts/locate.md schemas/fork.json",
    );
    assert!(s.effects[before..]
        .iter()
        .all(|e| !matches!(e, Effect::Control(_))));
    assert!(s.state.notice.as_ref().unwrap().text.contains("read-only"));

    s.state.read_only = false;
    let first = match s.selected(Pane::Trials) {
        Some(RowId::Trial(key)) => key,
        other => panic!("{other:?}"),
    };
    s.keys(&[Key::ch('c'), Key::ch('j'), Key::ch('c')]);
    let second = match s.selected(Pane::Trials) {
        Some(RowId::Trial(key)) => key,
        other => panic!("{other:?}"),
    };
    command(
        &mut s,
        "correct teacher prompts/locate.md schemas/fork.json",
    );
    let asked = s.effects.iter().rev().find_map(|e| match e {
        Effect::Control(Request::Correct(ask)) => Some(ask.clone()),
        _ => None,
    });
    assert_eq!(
        asked.as_deref(),
        Some(&CorrectionAsk {
            run: run_id(),
            stage: STAGE.into(),
            trials: vec![first, second],
            teacher: "teacher".into(),
            instruction: "prompts/locate.md".into(),
            output_schema: "schemas/fork.json".into(),
            out: format!("{}-corrected", run_id().0),
        })
    );
}

#[test]
fn a_correction_forks_the_run_and_is_carried_out_by_a_controller_job() {
    let dir = tempfile::tempdir().unwrap();
    let project = demo::build(dir.path()).unwrap();
    for (file, text) in [
        ("prompts/locate.md", "Say where the attempt went wrong.\n"),
        (
            "schemas/fork.json",
            r#"{"type":"object","properties":{"keep_through":{"type":"integer"},"guidance":{"type":"string"}},"required":["keep_through","guidance"]}"#,
        ),
    ] {
        let path = project.root.join(file);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, text).unwrap();
    }
    let base = splinter_sdk::Config::from_vars(|_| None, &project.root.join(".home"));
    // seed: the comparisons' seed; nothing here compares.
    // A controller that ends at once: the job is submitted, nothing runs.
    let controller = splinter_sdk::project::ControllerCommand {
        program: "/bin/true".into(),
        flags: Vec::new(),
    };
    let control = demo::control(&project.root, &base, Some(&controller), 1).unwrap();
    let run = RunId(demo::RUN.into());
    // The student's last failed attempt of the first task.
    let failed = TrialKey {
        run: run.clone(),
        stage: "local".into(),
        pass: "local".into(),
        task: "train/001-first".into(),
        slot: 2,
        attempt: 0,
    };
    let outcome = control.perform(&Request::Correct(Box::new(CorrectionAsk {
        run,
        stage: "local".into(),
        trials: vec![failed],
        teacher: "teacher".into(),
        instruction: "prompts/locate.md".into(),
        output_schema: "schemas/fork.json".into(),
        out: "runs/vim-corrected".into(),
    })));
    // The fork is made and handed to be carried out as a job, which checks
    // the run as `run --detach` does: the demo machine names no brain for
    // the recipe's training, and that is what refuses it.
    match outcome {
        Outcome::Failed { error, .. } => assert!(error.contains("brain"), "{error}"),
        other => panic!("{other:?}"),
    }
    let derivation: serde_json::Value = serde_json::from_slice(
        &std::fs::read(project.root.join("runs/vim-corrected/derivation.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(derivation["kind"], "corrections");
    assert_eq!(derivation["trials"][0]["task"], "train/001-first");
}
