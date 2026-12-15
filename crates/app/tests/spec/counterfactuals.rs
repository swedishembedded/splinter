// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements counterfactual agent trajectories, each
// derived from a recorded one at a branch point and verified by running it,
// for its clients. If your team needs expertise in turning agent failures
// and detours into verified training data, you can procure our services by
// sending an email to info@swedishembedded.com.

//! Spec: the conversation viewer makes counterfactuals of a trajectory.
//!
//! * `>` branches at the selected message and `!` generates a correction of
//!   it, each after a reason is typed: a request the SDK performs (made,
//!   then run as a detached job), a generated correction naming the
//!   teacher role.
//! * `:transform KIND REASON` transforms the marked messages (else the
//!   selected one); a transformation that names no message takes none, and
//!   one given the wrong messages is refused before anything is asked.
//! * `:cf-compare`, `:train SIDE REASON`, `:propose-transforms MODEL` and
//!   `:accept-transform [PROPOSAL] [N]` ask for the comparison, the choice,
//!   the proposals and their acceptance.
//! * The projected record lists the trial's counterfactuals (transformation,
//!   branch point, run, evidence, what trains) and proposals.
//! * A read-only session refuses every change and says which command does
//!   it; a comparison is no change.
//! * Against the demo project, the SDK compares a counterfactual with its
//!   source, refuses to train a derived side that never ran, and refuses
//!   to start a run without a controller, the recorded run left as it was.

use splinter_app::control::counterfactual::{CounterfactualAct, TEACHER_ROLE};
use splinter_app::control::{Outcome, Request};
use splinter_app::ids::View;
use splinter_app::input::Key;
use splinter_app::model::{CounterfactualLine, ProposalLine, Refinement, TrialKey};
use splinter_app::project::conversation_view;
use splinter_app::state::Mode;
use splinter_app::value::Slot;
use splinter_app::Effect;
use splinter_sdk::counterfactuals::{Trains, Transformation};

use crate::fixture::{key, model, Session, ENTER};

const TRACE: &str = "sha256:abababababababababababababababababababababababababababababababab";

fn trial() -> TrialKey {
    key("train/b", 0)
}

fn refinement() -> Refinement {
    Refinement {
        trace: TRACE.into(),
        effective: std::collections::BTreeMap::new(),
        history: Vec::new(),
        revision: None,
        revisions: Vec::new(),
        committed: None,
        committed_current: false,
        replays: Vec::new(),
        record: Err("not projected in this spec".into()),
        counterfactuals: vec![CounterfactualLine {
            id: "sha256:cdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcd".into(),
            transformation: "branch".into(),
            branch_point: Some(2),
            run: Some(("runs/vim-cf-cdcdcdcd".into(), true)),
            evidence: "verified-derived".into(),
            trains: Some("derived".into()),
        }],
        proposals: vec![ProposalLine {
            id: "sha256:efefefefefefefefefefefefefefefefefefefefefefefefefefefefefefefef".into(),
            model: "scripted/proposer-1".into(),
            transformations: vec!["0: inject-fault at [2]: the agent never recovers".into()],
            problems: Vec::new(),
        }],
    }
}

fn session(read_only: bool) -> Session {
    let mut model = model();
    model.refinements.insert(trial(), Slot::Ready(refinement()));
    let mut s = Session::new(model);
    s.state.read_only = read_only;
    s.keys(&[
        Key::ch('l'),
        Key::ch('j'),
        ENTER,
        Key::ch('j'),
        Key::ch('j'),
        ENTER,
    ]);
    assert_eq!(s.state.view(), View::Conversation);
    s
}

fn requests(s: &mut Session) -> Vec<Request> {
    s.effects
        .drain(..)
        .filter_map(|e| match e {
            Effect::Control(r) => Some(r),
            _ => None,
        })
        .collect()
}

fn command(s: &mut Session, line: &str) {
    s.keys(&[Key::ch(':')]);
    s.typed(line);
    s.keys(&[ENTER]);
}

fn act(request: &Request) -> &CounterfactualAct {
    match request {
        Request::Counterfactual(act) => act,
        other => panic!("{other:?}"),
    }
}

#[test]
fn a_branch_and_a_generated_correction_are_asked_with_a_reason() {
    let mut s = session(false);
    s.keys(&[Key::ch('j'), Key::ch('>')]);
    assert!(matches!(s.state.mode, Mode::Reason(_)));
    s.typed("the second action is where it went wrong");
    s.keys(&[ENTER]);
    let asked = requests(&mut s);
    assert_eq!(
        act(&asked[0]),
        &CounterfactualAct::Make {
            trial: trial(),
            transformation: Transformation::Branch { at: 2 },
            reason: "the second action is where it went wrong".into(),
            teacher: None,
        }
    );
    s.keys(&[Key::ch('!')]);
    s.typed("a teacher's correction");
    s.keys(&[ENTER]);
    let asked = requests(&mut s);
    assert_eq!(
        act(&asked[0]),
        &CounterfactualAct::Make {
            trial: trial(),
            transformation: Transformation::GenerateCorrection { at: 2 },
            reason: "a teacher's correction".into(),
            teacher: Some(TEACHER_ROLE.into()),
        }
    );
}

#[test]
fn transformations_comparisons_choices_and_proposals_are_asked_by_command() {
    let mut s = session(false);
    s.keys(&[Key::ch('j'), Key::ch('c'), Key::ch('j'), Key::ch('c')]);
    command(&mut s, "transform remove-redundant they repeat a check");
    let asked = requests(&mut s);
    let CounterfactualAct::Make { transformation, .. } = act(&asked[0]) else {
        panic!("{asked:?}");
    };
    assert!(
        matches!(transformation, Transformation::RemoveRedundant { steps } if steps.len() == 2),
        "{transformation:?}"
    );
    command(
        &mut s,
        "transform alternative-solution solve it another way",
    );
    assert_eq!(
        act(&requests(&mut s)[0]),
        &CounterfactualAct::Make {
            trial: trial(),
            transformation: Transformation::AlternativeSolution,
            reason: "solve it another way".into(),
            teacher: None,
        }
    );
    // A branch names one message: two marked are refused before any ask.
    s.keys(&[Key::ch('c'), Key::ch('k'), Key::ch('c')]);
    command(&mut s, "transform branch two points");
    assert!(requests(&mut s).is_empty());
    assert!(s.state.notice.as_ref().unwrap().text.contains("one step"));
    s.state.marked_messages.clear();

    command(&mut s, "cf-compare");
    assert_eq!(
        act(&requests(&mut s)[0]),
        &CounterfactualAct::Compare {
            trial: trial(),
            id: None
        }
    );
    command(&mut s, "train derived cdcdcdcdcdcd the branch solved it");
    assert_eq!(
        act(&requests(&mut s)[0]),
        &CounterfactualAct::Choose {
            trial: trial(),
            id: Some("cdcdcdcdcdcd".into()),
            trains: Trains::Derived,
            reason: "the branch solved it".into(),
        }
    );
    command(&mut s, "propose-transforms hosted:org/proposer");
    assert_eq!(
        act(&requests(&mut s)[0]),
        &CounterfactualAct::Propose {
            trial: trial(),
            model: "hosted:org/proposer".into(),
        }
    );
    command(&mut s, "accept-transform efefefef 0");
    assert_eq!(
        act(&requests(&mut s)[0]),
        &CounterfactualAct::Accept {
            trial: trial(),
            proposal: Some("efefefef".into()),
            index: Some(0),
        }
    );
}

#[test]
fn the_projected_record_lists_the_counterfactuals_and_proposals() {
    let mut s = session(false);
    s.keys(&[Key::ch('P')]);
    let lines: Vec<String> = conversation_view(&s.state, &s.model)
        .into_iter()
        .map(|l| l.text)
        .collect();
    // A long line wraps: read the words as they follow each other.
    let shown = lines
        .join(" ")
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ");
    assert!(
        shown.contains("counterfactual cdcdcdcdcdcd branch at step 2: ran in runs/vim-cf-cdcdcdcd, passed; evidence verified-derived; trains derived"),
        "{shown}"
    );
    assert!(
        shown.contains("proposal efefefefefef by scripted/proposer-1"),
        "{shown}"
    );
    assert!(shown.contains("0: inject-fault at [2]"), "{shown}");
}

#[test]
fn a_read_only_session_refuses_every_change_and_names_the_command() {
    let mut s = session(true);
    s.keys(&[Key::ch('j')]);
    for keys in [&[Key::ch('>')][..], &[Key::ch('!')][..]] {
        s.keys(keys);
        assert!(requests(&mut s).is_empty());
        let said = &s.state.notice.as_ref().unwrap().text;
        assert!(said.contains("read-only"), "{said}");
    }
    for line in [
        "transform branch why",
        "train derived why",
        "accept-transform",
    ] {
        command(&mut s, line);
        assert!(requests(&mut s).is_empty(), "{line}");
        let said = &s.state.notice.as_ref().unwrap().text;
        assert!(
            said.contains("read-only") && said.contains("splinter trajectories"),
            "{said}"
        );
    }
    command(&mut s, "cf-compare");
    assert_eq!(requests(&mut s).len(), 1, "looking is not changing");
}

#[test]
fn the_demo_counterfactual_is_compared_and_refused_where_it_cannot_go_through_the_sdk() {
    use splinter_app::demo;
    use splinter_sdk::counterfactuals::{self, CounterfactualRequest};
    use splinter_sdk::trajectories::TrialName;

    let dir = tempfile::tempdir().unwrap();
    let project = demo::build(dir.path()).unwrap();
    let run = project.root.join(demo::RUN);
    let before = crate::fixture::files(&run);
    let config = splinter_sdk::Config::from_vars(|_| None, &project.root.join(".home"));
    let control = demo::control(&project.root, &config, None, 3).unwrap();
    // The demo's failed student attempt.
    let trial = TrialKey {
        run: splinter_app::model::RunId(demo::RUN.into()),
        stage: "local".into(),
        pass: "local".into(),
        task: "train/001-first".into(),
        slot: 2,
        attempt: 0,
    };
    // Without a controller no run starts, and nothing is made.
    let Outcome::Failed { error, .. } = control.perform(&Request::Counterfactual(Box::new(
        CounterfactualAct::Make {
            trial: trial.clone(),
            transformation: Transformation::Branch { at: 2 },
            reason: "spec".into(),
            teacher: None,
        },
    ))) else {
        panic!("refused");
    };
    assert!(error.contains("cannot name itself"), "{error}");
    counterfactuals::derive(
        &project.root,
        &CounterfactualRequest {
            trial: TrialName {
                run: run.clone(),
                stage: "local".into(),
                slot: "local/train/001-first/2".into(),
            },
            transformation: Transformation::Branch { at: 2 },
            reason: "spec".into(),
            author: "reviewer".into(),
            proposal: None,
        },
    )
    .unwrap();
    let Outcome::Report { lines, .. } = control.perform(&Request::Counterfactual(Box::new(
        CounterfactualAct::Compare {
            trial: trial.clone(),
            id: None,
        },
    ))) else {
        panic!("compared");
    };
    assert!(
        lines.iter().any(|l| l.starts_with("original:")),
        "{lines:#?}"
    );
    assert!(
        lines.iter().any(|l| l == "derived: not run yet"),
        "{lines:#?}"
    );
    let Outcome::Failed { error, .. } = control.perform(&Request::Counterfactual(Box::new(
        CounterfactualAct::Choose {
            trial,
            id: None,
            trains: Trains::Derived,
            reason: "spec".into(),
        },
    ))) else {
        panic!("refused");
    };
    assert!(error.contains("run it first"), "{error}");
    assert_eq!(
        crate::fixture::files(&run),
        before,
        "the run is left as it was"
    );
}
