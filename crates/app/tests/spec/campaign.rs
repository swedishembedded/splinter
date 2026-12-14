// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements learning campaigns whose generations,
// arms and probes can be read back at a glance, for its clients. If your
// team needs expertise in running and reading machine-learning campaigns,
// you can procure our services by sending an email to
// info@swedishembedded.com.

//! Spec: `:loop DIR`, `:study STUDY DIR` and `:probe RUN` read what a loop,
//! a study and a probe left behind (`query::campaign`) into a report, also
//! in a read-only session; a path out of the project is refused. `:compute`
//! reads the run in focus's compute from its records, each kind it has no
//! record of saying why.

use splinter_app::control::{CampaignRead, Outcome, Request};
use splinter_app::demo;
use splinter_app::input::Key;
use splinter_app::Effect;

use crate::fixture::{self, Session, ENTER};

fn command(s: &mut Session, line: &str) -> Option<Request> {
    s.keys(&[Key::ch(':')]);
    s.typed(line);
    s.keys(&[ENTER]);
    s.effects.iter().rev().find_map(|e| match e {
        Effect::Control(r) => Some(r.clone()),
        _ => None,
    })
}

#[test]
fn campaign_commands_ask_for_their_reads() {
    let mut s = Session::new(fixture::model());
    assert_eq!(
        command(&mut s, "loop loops/vim"),
        Some(Request::Campaign(CampaignRead::Loop {
            dir: "loops/vim".into()
        }))
    );
    assert_eq!(
        command(&mut s, "study studies/rank.yaml studies/out"),
        Some(Request::Campaign(CampaignRead::Study {
            study: "studies/rank.yaml".into(),
            out: "studies/out".into(),
        }))
    );
    assert_eq!(
        command(&mut s, "probe runs/p"),
        Some(Request::Campaign(CampaignRead::Probe {
            run: "runs/p".into()
        }))
    );
}

#[test]
fn a_loops_generations_are_read_with_their_releases() {
    let dir = tempfile::tempdir().unwrap();
    let project = demo::build(dir.path()).unwrap();
    // A loop of one generation: the demo's finished run as g1.
    let looped = project.root.join("loops/vim");
    std::fs::create_dir_all(&looped).unwrap();
    std::os::unix::fs::symlink(project.root.join(demo::RUN), looped.join("g1")).unwrap();
    let base = splinter_sdk::Config::from_vars(|_| None, &project.root.join(".home"));
    // seed: the intervals' seed, which the report's first line names.
    let control = demo::control(&project.root, &base, None, 2).unwrap();
    match control.perform(&Request::Campaign(CampaignRead::Loop {
        dir: "loops/vim".into(),
    })) {
        Outcome::Report { lines, failed, .. } => {
            assert!(!failed);
            // The command line's report, line for line.
            assert_eq!(lines[0], "intervals bootstrapped from seed 2", "{lines:?}");
            assert!(lines[1].starts_with("g1    "), "{lines:?}");
            assert!(lines[1].contains("promoted"), "{lines:?}");
        }
        other => panic!("{other:?}"),
    }
    let outside = control.perform(&Request::Campaign(CampaignRead::Probe {
        run: "../elsewhere".into(),
    }));
    assert!(matches!(outside, Outcome::Failed { .. }), "{outside:?}");
    let missing = control.perform(&Request::Campaign(CampaignRead::Study {
        study: "studies/none.yaml".into(),
        out: "studies/out".into(),
    }));
    match missing {
        Outcome::Failed { error, .. } => assert!(error.contains("none.yaml"), "{error}"),
        other => panic!("{other:?}"),
    }
}

#[test]
fn a_runs_compute_is_read_from_its_records_and_says_what_it_has_none_of() {
    let mut s = Session::new(fixture::model());
    s.event(splinter_app::Event::Data);
    assert_eq!(
        command(&mut s, "compute"),
        Some(Request::Compute {
            run: crate::fixture::run_id()
        })
    );

    let dir = tempfile::tempdir().unwrap();
    let project = demo::build(dir.path()).unwrap();
    let base = splinter_sdk::Config::from_vars(|_| None, &project.root.join(".home"));
    // seed: the comparisons' seed; nothing here compares.
    let control = demo::control(&project.root, &base, None, 1).unwrap();
    match control.perform(&Request::Compute {
        run: splinter_app::model::RunId(demo::RUN.into()),
    }) {
        Outcome::Report { lines, failed, .. } => {
            assert!(!failed);
            assert_eq!(lines[0], demo::RUN, "the command line's report: {lines:?}");
            for heading in ["jobs", "stages", "servers", "baseline"] {
                assert!(lines.iter().any(|l| l == heading), "{heading}: {lines:?}");
            }
            // No job ran the demo's controller: that is said, not zero.
            let jobs = lines.iter().position(|l| l == "jobs").unwrap();
            assert!(lines[jobs + 1].starts_with("  not recorded: "), "{lines:?}");
        }
        other => panic!("{other:?}"),
    }
}
