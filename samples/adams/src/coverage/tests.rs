// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! The scores of the reconstruction's replies and the comparison of two arms.

use splinter_sdk::measure::verifiers::quotation::TextIndex;

use super::*;
use crate::reconstruct::tests::{briefing, out, LETTER};
use crate::testkit::helper;

fn corpus() -> TextIndex {
    TextIndex::new([LETTER])
}

fn reply(id: &str, arm: &str, text: &str) -> Reply {
    Reply {
        briefing_id: id.into(),
        arm: arm.into(),
        text: text.into(),
        tokens: 5,
        truncated: false,
    }
}

fn judging(covered: &[bool]) -> Helper {
    let v = serde_json::json!({"covered": covered}).to_string();
    crate::testkit::responding(move |_| v.clone()).0
}

#[test]
fn a_reply_is_scored_by_the_judge_and_by_code() {
    let b = [briefing("b1")];
    let quote = "As I wrote, \"Let each Town choose a Committee to write to the rest\" always.";
    let invented = "As I wrote, \"liberty is the first gift of nature to every citizen of the commonwealth\" always, and I would use the internet.";
    let path = out();
    score_all(
        &judging(&[true, false, true]),
        &b,
        &[reply("b1", "base", invented)],
        &corpus(),
        &path,
        None,
    )
    .unwrap();
    let s = &read_scores(&path).unwrap()[0];
    assert_eq!(s.covered, [true, false, true]);
    assert_eq!((s.fabricated, s.quotations), (1, 1));
    assert_eq!(s.anachronism.as_deref(), Some("internet"));
    let real = out();
    score_all(
        &judging(&[true, true, true]),
        &b,
        &[reply("b1", "base", quote)],
        &corpus(),
        &real,
        None,
    )
    .unwrap();
    assert_eq!(
        read_scores(&real).unwrap()[0].fabricated,
        0,
        "a quotation that is in the letter is not fabricated"
    );
}

#[test]
fn an_empty_reply_scores_nothing_without_asking_the_judge() {
    let (h, provider) = helper(&["not used"]);
    let path = out();
    score_all(
        &h,
        &[briefing("b1")],
        &[reply("b1", "base", "  ")],
        &corpus(),
        &path,
        None,
    )
    .unwrap();
    assert_eq!(
        read_scores(&path).unwrap()[0].covered,
        [false, false, false]
    );
    assert_eq!(provider.requests(), 0);
}

#[test]
fn a_judge_that_fails_on_a_reply_is_recorded_retried_twice_and_then_given_up_on() {
    let (h, _) = helper(&["not json"]);
    let path = out();
    let replies = [reply("b1", "base", "Dear Sir, a reply.")];
    for _ in 0..3 {
        score_all(&h, &[briefing("b1")], &replies, &corpus(), &path, None).unwrap();
    }
    let scores = read_scores(&path).unwrap();
    assert_eq!(scores.len(), 2, "two attempts and no more");
    assert!(scores.iter().all(|s| s.error.is_some()));
}

#[test]
fn a_scored_reply_is_not_scored_again() {
    let path = out();
    let replies = [reply("b1", "base", "Dear Sir, a reply.")];
    let h = judging(&[true, true, false]);
    assert_eq!(
        score_all(&h, &[briefing("b1")], &replies, &corpus(), &path, None).unwrap(),
        1
    );
    assert_eq!(
        score_all(&h, &[briefing("b1")], &replies, &corpus(), &path, None).unwrap(),
        0
    );
}

fn scored(id: &str, covered: &[bool], fabricated: usize, anachronism: bool) -> Scored {
    Scored {
        briefing_id: id.into(),
        arm: "x".into(),
        covered: covered.to_vec(),
        fabricated,
        quotations: fabricated,
        anachronism: anachronism.then(|| "internet".to_string()),
        error: None,
    }
}

#[test]
fn two_arms_are_compared_on_the_briefings_both_were_scored_on() {
    let before = [
        scored("b1", &[true, false, false], 1, true),
        scored("b2", &[false, false, false], 0, false),
        scored("only-before", &[true, true, true], 0, false),
    ];
    let after = [
        scored("b1", &[true, true, true], 0, false),
        scored("b2", &[false, false, false], 0, false),
        Scored {
            error: Some("x".into()),
            covered: vec![],
            ..scored("b3", &[], 0, false)
        },
    ];
    let s = summarize(&before, &after);
    assert_eq!(s.n, 2);
    assert!((s.coverage_before - 1.0 / 6.0).abs() < 1e-9 && (s.coverage_after - 0.5).abs() < 1e-9);
    assert_eq!((s.gained, s.lost), (1, 0));
    assert!((s.fabricated_before - 0.5).abs() < 1e-9 && s.fabricated_after == 0.0);
    assert!((s.anachronism_before - 0.5).abs() < 1e-9 && s.anachronism_after == 0.0);
}

#[test]
fn a_judge_that_failed_its_controls_leaves_no_claim_about_coverage_but_the_code_measures_stand() {
    let s = summarize(
        &[scored("b1", &[true, false, false], 1, true)],
        &[scored("b1", &[true, true, true], 0, false)],
    );
    let failed = crate::judge::Calibration {
        real_letter: 0.4,
        other_letter: 0.6,
        generic_reply: Some(0.2),
        briefings: 10,
    };
    let text = render(&s, &failed, "base", "tuned");
    assert!(
        text.contains("no claim is made about coverage")
            && !text.contains("Coverage of what the real letter does"),
        "{text}"
    );
    assert!(text.contains("fabricated quotation") && text.contains("after his death"));
    let passed = crate::judge::Calibration {
        real_letter: 0.9,
        other_letter: 0.1,
        generic_reply: Some(0.2),
        briefings: 10,
    };
    let text = render(&s, &passed, "base", "tuned");
    assert!(
        text.contains("Coverage of what the real letter does") && !text.contains("no claim"),
        "{text}"
    );
}
