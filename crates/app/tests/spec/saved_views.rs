// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements research projects whose questions are
// kept as named, reviewable queries, for its clients. If your team needs
// expertise in reproducible machine-learning analysis, you can procure our
// services by sending an email to info@swedishembedded.com.

//! Spec: the trials filter in force is saved as a project view
//! (`splinter.view/v1`, `:save NAME`) in the trial filter grammar, a term
//! with no saved form refused by name; `:saved` lists the project's views
//! and `:saved NAME` runs one, also in a read-only session.

use splinter_app::control::{Outcome, Request, ViewToSave};
use splinter_app::demo;
use splinter_app::ids::Pane;
use splinter_app::input::Key;
use splinter_app::model::RunId;
use splinter_app::Effect;

use crate::fixture::{self, run_id, Session, ENTER, STAGE};

fn command(s: &mut Session, line: &str) {
    s.keys(&[Key::ch(':')]);
    s.typed(line);
    s.keys(&[ENTER]);
}

fn last_request(s: &Session) -> Option<Request> {
    s.effects.iter().rev().find_map(|e| match e {
        Effect::Control(r) => Some(r.clone()),
        _ => None,
    })
}

#[test]
fn the_filter_in_force_is_saved_as_a_view_and_views_are_listed_and_run() {
    let mut s = Session::new(fixture::model());
    s.keys(&[Key::ch('2')]);
    s.state.focus = Pane::Trials;
    command(
        &mut s,
        "filter passed:no status:graded duration>1m task:train",
    );
    command(&mut s, "sort time desc");
    command(&mut s, "save failing");
    assert_eq!(
        last_request(&s),
        Some(Request::SaveView(Box::new(ViewToSave {
            name: "failing".into(),
            run: run_id(),
            stage: STAGE.into(),
            filter: Some("grade=failed status=graded duration>1m task~train".into()),
            sort: vec!["-duration".into()],
        })))
    );
    let before = s.effects.len();
    command(&mut s, "filter reward>0.5");
    command(&mut s, "save rewarded");
    assert!(s.effects[before..]
        .iter()
        .all(|e| !matches!(e, Effect::Control(_))));
    assert!(
        s.state.notice.as_ref().unwrap().text.contains("reward"),
        "{:?}",
        s.state.notice
    );
    command(&mut s, "saved");
    assert_eq!(last_request(&s), Some(Request::ListViews));
    command(&mut s, "saved failing");
    assert_eq!(
        last_request(&s),
        Some(Request::RunView {
            name: "failing".into()
        })
    );
}

#[test]
fn a_saved_view_is_written_to_the_project_listed_and_run() {
    let dir = tempfile::tempdir().unwrap();
    let project = demo::build(dir.path()).unwrap();
    let base = splinter_sdk::Config::from_vars(|_| None, &project.root.join(".home"));
    // seed: the comparisons' seed; nothing here compares.
    let control = demo::control(&project.root, &base, None, 1).unwrap();
    let saved = control.perform(&Request::SaveView(Box::new(ViewToSave {
        name: "failing".into(),
        run: RunId(demo::RUN.into()),
        stage: "local".into(),
        filter: Some("grade=failed".into()),
        sort: vec!["task".into()],
    })));
    assert!(matches!(saved, Outcome::Done(_)), "{saved:?}");
    assert!(project.root.join("views/failing.yaml").is_file());
    let lines = |outcome: Outcome| match outcome {
        Outcome::Report { lines, failed, .. } => {
            assert!(!failed, "{lines:?}");
            lines
        }
        other => panic!("{other:?}"),
    };
    let listed = lines(control.perform(&Request::ListViews)).join("\n");
    assert!(
        listed.contains("failing") && listed.contains("grade=failed"),
        "{listed}"
    );
    let rows = lines(control.perform(&Request::RunView {
        name: "failing".into(),
    }));
    assert!(rows.len() >= 2, "a header and the failed trials: {rows:?}");
    assert!(rows[1..].iter().all(|r| r.contains("failed")), "{rows:?}");
    let missing = control.perform(&Request::RunView {
        name: "absent".into(),
    });
    assert!(matches!(missing, Outcome::Failed { .. }), "{missing:?}");
}
