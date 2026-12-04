// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for learning from the work
// developers already do with coding agents, for its clients. If your team
// needs expertise in turning recorded agent sessions into training data, you
// can procure our services by sending an email to info@swedishembedded.com.

//! Spec: a developer's recorded session is learned from as what it was. Each
//! stretch of it between context compactions is a conversation of its own
//! (after a compaction the agent saw the summary, not what came before); an
//! action whose tool call failed, or that the person's next words correct, is
//! not worth imitating; and which side of the evaluation a session falls on is
//! decided by its project and its time alone, so a project never straddles
//! training and examination and a later import never moves an earlier one.

use atif::{ContextManagement, StepOrigin, TraceStep};
use serde_json::json;
use splinter_core::annotation::Label;
use splinter_data::observed::{judge_steps, segments, side, Reason, Side, SidePolicy};

use crate::common::{any_seed, call, say, trajectory, user};

fn compaction(step: u64) -> TraceStep {
    let mut s = TraceStep::new(step, StepOrigin::System, "context_compaction");
    ContextManagement::new("compaction", "replace").insert_into_extra(&mut s.extra);
    s
}

fn person(step: u64, text: &str) -> TraceStep {
    let mut s = user(step, text);
    s.extra = Some(json!({"sven": {"origin": "human"}}));
    s
}

fn notice(step: u64, text: &str) -> TraceStep {
    let mut s = user(step, text);
    s.extra = Some(json!({"sven": {"origin": "notice"}}));
    s
}

fn failed(mut step: TraceStep) -> TraceStep {
    for result in step.observation.iter_mut().flat_map(|o| &mut o.results) {
        result.extra = Some(json!({"is_error": true}));
    }
    step
}

#[test]
fn a_compaction_starts_a_new_conversation() {
    let session = trajectory(vec![
        person(1, "Fix the scheduler"),
        call(2, "c1", "read", json!({"path": "s.rs"}), "fn cancel() {}"),
        say(3, "Fixed."),
        compaction(4),
        notice(5, "Summary: the scheduler was fixed."),
        person(6, "Now add a test"),
        say(7, "Added."),
    ]);
    let parts = segments(&session);
    assert_eq!(parts.len(), 2);
    let texts = |t: &atif::Trajectory| {
        t.steps
            .iter()
            .map(|s| s.message.as_text().unwrap_or("").to_string())
            .collect::<Vec<_>>()
    };
    assert_eq!(texts(&parts[0]), ["Fix the scheduler", "", "Fixed."]);
    assert_eq!(
        texts(&parts[1]),
        [
            "Summary: the scheduler was fixed.",
            "Now add a test",
            "Added."
        ]
    );
    for part in &parts {
        let ids: Vec<u64> = part.steps.iter().map(|s| s.step_id).collect();
        assert_eq!(ids, (1..=part.steps.len() as u64).collect::<Vec<_>>());
        assert!(atif::validate_trajectory(part).is_ok());
    }
    assert_eq!(
        parts[1].extra.as_ref().map(|e| e["segment"].clone()),
        Some(json!(1))
    );
}

#[test]
fn a_session_without_compaction_is_one_conversation() {
    let session = trajectory(vec![person(1, "Hi"), say(2, "Hello")]);
    assert_eq!(
        segments(&session),
        vec![{
            let mut whole = session.clone();
            whole.extra = Some(json!({"segment": 0}));
            whole
        }]
    );
}

#[test]
fn failed_and_corrected_actions_are_bad_the_rest_good() {
    let session = trajectory(vec![
        person(1, "Fix the scheduler"),
        failed(call(
            2,
            "c1",
            "read",
            json!({"path": "nope.rs"}),
            "no such file",
        )),
        call(3, "c2", "read", json!({"path": "s.rs"}), "fn cancel() {}"),
        say(4, "The original patch is sufficient."),
        person(5, "No, the regression test still hangs."),
        say(6, "Lock order differs between cancel and complete; fixed."),
        notice(7, "No, background task finished."),
        say(8, "Noted."),
    ]);
    let judged: Vec<(u64, Label, Reason)> = judge_steps(&session)
        .into_iter()
        .map(|j| (j.step, j.label, j.reason))
        .collect();
    assert_eq!(
        judged,
        [
            (2, Label::Bad, Reason::ToolFailed),
            (3, Label::Good, Reason::Kept),
            (4, Label::Bad, Reason::Corrected),
            // A harness notice is nobody's correction.
            (6, Label::Good, Reason::Kept),
            (8, Label::Good, Reason::Kept),
        ]
    );
}

#[test]
fn a_project_lands_on_one_side_whatever_else_is_imported() {
    let policy = SidePolicy {
        seed: any_seed(),
        development_percent: 20,
        exam_percent: 20,
        exam_from: None,
    };
    let projects: Vec<String> = (0..400).map(|i| format!("/work/project-{i}")).collect();
    let sides: Vec<Side> = projects.iter().map(|p| side(p, None, &policy)).collect();
    // The same project, asked again or among others, gets the same side.
    for (project, first) in projects.iter().zip(&sides) {
        assert_eq!(side(project, Some("2026-01-01T00:00:00Z"), &policy), *first);
    }
    let count = |s: Side| sides.iter().filter(|x| **x == s).count();
    for (s, expected) in [
        (Side::Train, 240),
        (Side::Development, 80),
        (Side::Exam, 80),
    ] {
        assert!(
            count(s).abs_diff(expected) < 40,
            "{s:?}: {} of 400",
            count(s)
        );
    }
}

#[test]
fn work_after_the_exam_date_is_exam_material() {
    let policy = SidePolicy {
        seed: any_seed(),
        development_percent: 0,
        exam_percent: 0,
        exam_from: Some("2026-12-01T00:00:00Z".into()),
    };
    assert_eq!(
        side("/work/a", Some("2026-11-30T23:59:59Z"), &policy),
        Side::Train
    );
    assert_eq!(
        side("/work/a", Some("2026-12-01T00:00:00Z"), &policy),
        Side::Exam
    );
    // A session with no time cannot be shown to predate the exam.
    assert_eq!(side("/work/a", None, &policy), Side::Exam);
}
