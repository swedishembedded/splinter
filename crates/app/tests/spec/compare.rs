// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements experiment comparisons that refuse to put
// incomparable numbers side by side, for its clients. If your team needs
// expertise in honest evaluation of machine-learning runs, you can procure
// our services by sending an email to info@swedishembedded.com.

//! Spec: runs marked in the runs list are compared evaluation by
//! evaluation, also in a read-only session; a comparable pair shows its
//! candidates' pass rates and the interval of their difference, an
//! incomparable one every aspect that differs and no number side by side.

use splinter_app::control::{Outcome, Request};
use splinter_app::demo;
use splinter_app::input::Key;
use splinter_app::model::RunId;
use splinter_app::Effect;

use crate::fixture::{self, run_id, Session};

#[test]
fn marked_runs_are_compared_and_one_run_is_not_enough() {
    let mut s = Session::new(fixture::model());
    assert!(s.state.read_only, "comparing changes nothing");
    s.keys(&[Key::ch('c')]);
    assert!(s.state.marked.contains(&run_id()));
    let before = s.effects.len();
    s.keys(&[Key::ch('C')]);
    assert!(s.effects[before..].is_empty());
    assert!(s.state.notice.as_ref().unwrap().text.contains("two runs"));
    s.keys(&[Key::ch('j'), Key::ch('c'), Key::ch('C')]);
    assert_eq!(
        s.effects.last(),
        Some(&Effect::Control(Request::Compare {
            runs: vec![run_id(), RunId("runs/beta".into())],
        }))
    );
    // A second mark takes it back.
    s.keys(&[Key::ch('c')]);
    assert!(!s.state.marked.contains(&RunId("runs/beta".into())));
}

/// Copies the directory `from` to `to`, links as links.
fn copy(from: &std::path::Path, to: &std::path::Path) {
    std::fs::create_dir_all(to).unwrap();
    for entry in std::fs::read_dir(from).unwrap().flatten() {
        let (path, target) = (entry.path(), to.join(entry.file_name()));
        let kind = entry.file_type().unwrap();
        if kind.is_symlink() {
            std::os::unix::fs::symlink(std::fs::read_link(&path).unwrap(), &target).unwrap();
        } else if kind.is_dir() {
            copy(&path, &target);
        } else {
            std::fs::copy(&path, &target).unwrap();
        }
    }
}

fn report(outcome: Outcome) -> Vec<String> {
    match outcome {
        Outcome::Report { lines, failed, .. } => {
            assert!(!failed, "{lines:?}");
            lines
        }
        other => panic!("{other:?}"),
    }
}

#[test]
fn comparable_runs_show_their_numbers_and_incomparable_ones_every_difference() {
    let dir = tempfile::tempdir().unwrap();
    let project = demo::build(dir.path()).unwrap();
    let base = splinter_sdk::Config::from_vars(|_| None, &project.root.join(".home"));
    // seed: the intervals' seed, which the report's first line names.
    let control = demo::control(&project.root, &base, None, 5).unwrap();
    let run = |name: &str| RunId(name.into());

    let lines = report(control.perform(&Request::Compare {
        runs: vec![run(demo::RUN), run(demo::FORKED_RUN)],
    }));
    let text = lines.join("\n");
    // The command line's report, line for line: the seed, each run by its
    // index, then each evaluation. The fork evaluates its own candidate
    // under another stage id: nothing pairs.
    assert_eq!(lines[0], "intervals bootstrapped from seed 5", "{text}");
    assert_eq!(lines[1], format!("  [0] {}", demo::RUN), "{text}");
    assert!(
        lines.iter().any(|l| l == "eval-lora-r8") && lines.iter().any(|l| l == "eval-lora-r16"),
        "{text}"
    );
    assert!(
        lines
            .iter()
            .any(|l| l == "  [0] vs [1]: incomparable (evaluation)"),
        "{text}"
    );
    assert!(!text.contains(": comparable"), "{text}");

    // A copy of the run pairs with it.
    copy(
        &project.root.join(demo::RUN),
        &project.root.join("runs/vim-copy"),
    );
    let lines = report(control.perform(&Request::Compare {
        runs: vec![run(demo::RUN), run("runs/vim-copy")],
    }));
    let text = lines.join("\n");
    assert!(
        text.contains("  [0] vs [1]: comparable, difference +0.0000 ["),
        "{text}"
    );
    assert!(text.contains("  [0] candidate 1.000 ["), "{text}");

    let lines = report(control.perform(&Request::Compare {
        runs: vec![run(demo::RUN), run(demo::PLAYED_RUN)],
    }));
    let text = lines.join("\n");
    assert!(
        text.contains("  [0] vs [1]: incomparable (") && text.contains("evaluation"),
        "the aspect that differs: {text}"
    );
    assert!(
        !text.contains("difference"),
        "no numbers side by side: {text}"
    );
}
