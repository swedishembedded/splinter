// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements model releases whose every refusal says why,
// for its clients. If your team needs expertise in release gates a reader can
// audit, you can procure our services by sending an email to
// info@swedishembedded.com.

//! Specs of what a release says of its gates: each gate of each candidate
//! with its decision and the reason, so that a reader of the run's report is
//! not left to infer from an evaluation's `Inconclusive` that its gate failed.

use serde_json::json;
use splinter_core::digest::Digest;
use splinter_core::factory::product::{Decision, EvalResult, EVAL_SCHEMA};

use super::reasons::reason;
use super::report::report;
use super::Gate;
use crate::ops::Purpose;

fn result(decision: Decision, statistics: serde_json::Value) -> EvalResult {
    EvalResult {
        schema: EVAL_SCHEMA.into(),
        plan: Digest::of(b"plan"),
        protected: false,
        name: "sft_train".into(),
        baseline: None,
        candidate: None,
        decision,
        statistics,
        signature: None,
    }
}

/// The third complete run's target evaluation: inconclusive as a sign test
/// because 29 of 162 tasks were unpaired, and improved as a gate because that
/// share is within the bound the release holds it to.
fn third_run_target() -> serde_json::Value {
    json!({ "pairs": 133, "unpaired_slots": 29, "wins": 78, "losses": 7,
            "p": 1e-15, "alpha": 0.025, "difference": 0.53, "min_difference": 0.0,
            "unpaired_attempt_share": 0.18 })
}

#[test]
fn a_gate_improved_on_the_tasks_both_arms_counted_says_how_much_was_unpaired_and_against_what() {
    let said = reason(
        Purpose::Target,
        &result(Decision::Inconclusive, third_run_target()),
        Gate::Improved,
        0.05,
        Some(0.2),
    );
    for part in [
        "78 wins and 7 losses over 133 paired tasks",
        "29 of 162 tasks (17.9%)",
        "18.0% of attempts",
        "within max_unpaired_share 0.2",
    ] {
        assert!(said.contains(part), "{part:?} is not in {said:?}");
    }
    let over = reason(
        Purpose::Target,
        &result(Decision::Inconclusive, third_run_target()),
        Gate::Inconclusive,
        0.05,
        Some(0.1),
    );
    assert!(over.contains("over max_unpaired_share 0.1"), "{over}");
    let unbounded = reason(
        Purpose::Target,
        &result(Decision::Inconclusive, third_run_target()),
        Gate::Inconclusive,
        0.05,
        None,
    );
    assert!(
        unbounded.contains("no max_unpaired_share is set"),
        "{unbounded}"
    );
}

#[test]
fn a_retention_gate_names_the_margin_and_what_was_lost() {
    let stats = json!({ "pairs": 100, "unpaired_slots": 0, "wins": 2, "losses": 9,
                        "p": 0.97, "alpha": 0.025, "difference": -0.31, "pass_rate_difference": -0.31,
                        "min_difference": 0.0 });
    let said = reason(
        Purpose::Retention,
        &result(Decision::NotImproved, stats),
        Gate::Regressed,
        0.05,
        Some(0.2),
    );
    for part in [
        "it lost",
        "2 wins and 9 losses over 100 paired tasks",
        "-0.310",
        "-0.05",
    ] {
        assert!(said.contains(part), "{part:?} is not in {said:?}");
    }
}

/// The third run's record: the target improved, retention regressed, transfer
/// was not asked of the release.
#[test]
fn the_report_lists_each_gate_with_its_decision_and_reason_from_the_record() {
    let release = json!({
        "schema": "splinter.release/1", "promote": true, "promoted": null,
        "candidates": [
            { "candidate": "sft_train", "purpose": "target", "eligible": false, "divergence": "steady",
              "gates": { "target": "improved", "transfer": "missing", "retention": "regressed" },
              "gate_reasons": { "target": "the sign test found it better: 78 wins and 7 losses | over 133 paired tasks",
                                "transfer": "no evaluation of this purpose reached the release",
                                "retention": "it lost: format fell" } },
            { "candidate": "sft_train", "purpose": "retention", "eligible": false, "divergence": "steady",
              "gates": { "target": "improved", "transfer": "missing", "retention": "regressed" },
              "gate_reasons": { "target": "x", "transfer": "y", "retention": "z" } },
        ],
    });
    let text = report(&release);
    assert!(text.starts_with("# Release\n"), "{text}");
    assert!(
        text.contains("Nothing was promoted: no candidate met every gate it needs."),
        "{text}"
    );
    assert_eq!(text.matches("## sft_train").count(), 1, "{text}");
    assert!(text.contains("Eligible: no."), "{text}");
    for row in [
        "| target | improved | the sign test found it better: 78 wins and 7 losses \\| over 133 paired tasks |",
        "| transfer | missing | no evaluation of this purpose reached the release |",
        "| retention | regressed | it lost: format fell |",
    ] {
        assert!(text.contains(row), "{row:?} is not in\n{text}");
    }
    let promoted = report(&json!({ "promote": true, "promoted": "sft_train", "candidates": [] }));
    assert!(promoted.contains("Promoted: sft_train."), "{promoted}");
}
