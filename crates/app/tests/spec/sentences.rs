// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements research tools that take plain-language
// requests as readily as commands, for its clients. If your team needs
// expertise in natural-language front ends to learning pipelines, you can
// procure our services by sending an email to info@swedishembedded.com.

//! Spec: the `:` line takes a sentence as `splinter "SENTENCE"` does. A
//! line of several words whose first is no workbench command is a
//! sentence; the router reads it, a command it settles on runs as a
//! detached job of the state root, a reading it is unsure of is asked back
//! with every candidate's command, and a refusal says why. A read-only
//! session routes nothing.

use std::sync::Arc;

use splinter_app::control::{Outcome, ProjectControl, Request, SdkControl};
use splinter_app::input::Key;
use splinter_app::Effect;
use splinter_sdk::project::ControllerCommand;
use splinter_sdk::router::{Candidate, Classification, Intent, IntentClassifier};
use splinter_sdk::{Config, Context, Splinter};

use crate::fixture::{self, Session, ENTER};

fn typed(s: &mut Session, line: &str) -> Option<Request> {
    let before = s.effects.len();
    s.keys(&[Key::ch(':')]);
    s.typed(line);
    s.keys(&[ENTER]);
    s.effects[before..].iter().rev().find_map(|e| match e {
        Effect::Control(r) => Some(r.clone()),
        _ => None,
    })
}

#[test]
fn a_line_of_words_that_names_no_command_is_a_sentence() {
    let mut s = Session::new(fixture::model());
    s.state.read_only = false;
    assert_eq!(
        typed(&mut s, "show me the status"),
        Some(Request::Sentence {
            text: "show me the status".into()
        })
    );
    // One unknown word is a mistyped command, not a sentence.
    assert_eq!(typed(&mut s, "stauts"), None);
    assert!(s.state.notice.as_ref().unwrap().text.contains("no command"));
    // A read-only session routes nothing, and says how to.
    s.state.read_only = true;
    assert_eq!(typed(&mut s, "show me the status"), None);
    let notice = &s.state.notice.as_ref().unwrap().text;
    assert!(notice.contains("read-only"), "{notice}");
    assert!(
        notice.contains("splinter \"show me the status\""),
        "{notice}"
    );
}

/// A classifier that reads every sentence as `candidates`.
struct Scripted(Vec<Candidate>);

impl IntentClassifier for Scripted {
    fn classify(&self, _: &Context, _: &str) -> Result<Classification, splinter_sdk::Error> {
        Ok(Classification {
            candidates: self.0.clone(),
        })
    }
}

fn control(home: &std::path::Path, root: &std::path::Path, reads: Vec<Candidate>) -> SdkControl {
    let mut config = Config::from_vars(|_| None, home);
    config.working_dir = root.to_path_buf();
    let controller = ControllerCommand {
        program: "/bin/true".into(),
        flags: Vec::new(),
    }
    .rooted(&config);
    let splinter = Arc::new(Splinter::builder(config).build().unwrap());
    SdkControl::new(splinter, Some(controller)).with_classifier(Arc::new(Scripted(reads)))
}

#[test]
fn a_sentence_runs_as_a_job_is_asked_back_or_is_refused() {
    let dir = tempfile::tempdir().unwrap();
    let (home, root) = (dir.path().join("home"), dir.path().join("bench"));
    std::fs::create_dir_all(&root).unwrap();
    let sentence = Request::Sentence {
        text: "how is the project".into(),
    };
    let sure = Candidate {
        intent: Intent::Status,
        confidence: 0.99,
    };

    let settled = control(&home, &root, vec![sure.clone()]);
    match settled.perform(&sentence) {
        Outcome::Done(text) => assert!(text.contains("splinter status"), "{text}"),
        other => panic!("{other:?}"),
    }
    let config = Config::from_vars(|_| None, &home);
    let splinter = Splinter::builder(config).build().unwrap();
    let jobs = splinter.jobs().list().unwrap();
    assert_eq!(jobs.len(), 1, "the command runs as one detached job");
    let spec = splinter.jobs().spec(&jobs[0].spec).unwrap().unwrap();
    assert_eq!(spec.command.last().map(String::as_str), Some("status"));

    // Two readings close together: asked back, each as its command.
    let unsure = control(
        &home,
        &root,
        vec![
            Candidate {
                confidence: 0.5,
                ..sure.clone()
            },
            Candidate {
                intent: Intent::ListRuns,
                confidence: 0.48,
            },
        ],
    );
    match unsure.perform(&sentence) {
        Outcome::Report { lines, failed, .. } => {
            assert!(!failed);
            let text = lines.join("\n");
            assert!(
                text.contains("splinter status") && text.contains("splinter runs list"),
                "{text}"
            );
        }
        other => panic!("{other:?}"),
    }
    assert_eq!(splinter.jobs().list().unwrap().len(), 1, "nothing more ran");

    // No reading at all is asked back too, with nothing to run.
    match control(&home, &root, Vec::new()).perform(&sentence) {
        Outcome::Report { lines, .. } => assert!(!lines.is_empty()),
        other => panic!("{other:?}"),
    }
}
