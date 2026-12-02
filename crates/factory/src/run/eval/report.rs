// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements evaluations that cannot be flattered by trials that never
// finished, for its clients. If your team needs expertise in measuring agents fairly, you can
// procure our services by sending an email to info@swedishembedded.com.

//! The evaluation's decision written for a person.

use super::*;

/// A statistic of an evaluation, when it states one.
fn number(statistics: &serde_json::Value, key: &str) -> Option<f64> {
    statistics.get(key).and_then(serde_json::Value::as_f64)
}

/// How much of an evaluation was left unpaired, as a phrase, and the larger
/// of its two shares: the tasks neither arm decided, and the attempts left
/// out of tasks that stayed paired. `None` where it states no pairing.
pub(in crate::run) fn unpaired(statistics: &serde_json::Value) -> Option<(String, f64)> {
    let pairs = number(statistics, "pairs")?;
    let tasks = number(statistics, "unpaired_slots")?;
    let task_share = if pairs + tasks > 0.0 {
        tasks / (pairs + tasks)
    } else {
        0.0
    };
    let attempt_share = number(statistics, "unpaired_attempt_share").unwrap_or(0.0);
    Some((
        format!(
            "{tasks:.0} of {:.0} tasks ({:.1}%) and {:.1}% of attempts unpaired",
            pairs + tasks,
            100.0 * task_share,
            100.0 * attempt_share
        ),
        task_share.max(attempt_share),
    ))
}

/// How an unpaired `share` stands against the release's `bound`.
pub(in crate::run) fn standing(share: f64, bound: f64) -> String {
    let side = if share <= bound { "within" } else { "over" };
    format!(
        "the larger share, {:.1}%, is {side} max_unpaired_share {bound}",
        100.0 * share
    )
}

/// What the unpaired shares mean for the release, for the reader of an
/// `Inconclusive`: the sign test calls any unpaired task inconclusive, and the
/// release decides on the tasks both arms counted when the shares are within
/// its bound.
fn unpaired_note(statistics: &serde_json::Value) -> Option<String> {
    let (said, share) = unpaired(statistics)?;
    if share == 0.0 {
        return None;
    }
    let bound = number(statistics, "max_unpaired_share");
    let meaning = match bound {
        Some(bound) if share <= bound => format!(
            "{}: the release decides this evaluation on the tasks both arms counted, so the `Inconclusive` above, which any unpaired task gives, is not the release's decision",
            standing(share, bound)
        ),
        Some(bound) => format!(
            "{}: the release treats this evaluation as undecided",
            standing(share, bound)
        ),
        None => "no max_unpaired_share was given to this evaluation: the release holds it to its own bound".to_owned(),
    };
    Some(format!("Unpaired: {said}; {meaning}.\n\n"))
}

/// The decision for a person.
pub(in crate::run) fn report(result: &EvalResult) -> String {
    let mut out = format!("# Evaluation of {}\n\n", result.name);
    if let (Some(baseline), Some(candidate)) = (&result.baseline, &result.candidate) {
        out.push_str(
            "| arm | model | trials | counted | passed | pass rate (counted) | pass rate (all trials) |\n|---|---|---|---|---|---|---|\n",
        );
        for (arm, a) in [("baseline", baseline), ("candidate", candidate)] {
            let rate = |r: Option<f64>| r.map_or_else(|| "-".into(), |r| format!("{r:.3}"));
            out.push_str(&format!(
                "| {arm} | {} | {} | {} | {} | {} | {} |\n",
                a.model,
                a.trials,
                a.counted,
                a.passed,
                rate(a.pass_rate),
                rate(a.pass_rate_of_trials)
            ));
        }
        out.push('\n');
    } else {
        out.push_str(
            "A protected evaluation: the examiner's signed verdict is `verdict.json`.\n\n",
        );
    }
    if let Some(kinds) = result.statistics.get("by_kind").and_then(|k| k.as_object()) {
        out.push_str("| kind | tasks | unpaired | attempts | baseline | candidate | difference |\n|---|---|---|---|---|---|---|\n");
        for (kind, tally) in kinds {
            let rate = |key: &str| {
                tally[key]
                    .as_f64()
                    .map_or_else(|| "-".into(), |r| format!("{r:.3}"))
            };
            out.push_str(&format!(
                "| {kind} | {} | {} | {} | {} | {} | {} |\n",
                tally["tasks"],
                tally["unpaired_tasks"],
                tally["paired_attempts"],
                rate("baseline_pass_rate"),
                rate("candidate_pass_rate"),
                rate("pass_rate_difference"),
            ));
        }
        out.push('\n');
    }
    out.push_str(&format!("**Decision: {:?}**\n\n", result.decision));
    out.push_str(&unpaired_note(&result.statistics).unwrap_or_default());
    out.push_str(&format!(
        "```json\n{}\n```\n",
        serde_json::to_string_pretty(&result.statistics).unwrap_or_default()
    ));
    out
}

#[cfg(test)]
mod tests {
    use serde_json::json;
    use splinter_core::digest::Digest;
    use splinter_core::factory::product::{Decision, EvalResult, EVAL_SCHEMA};

    use super::report;

    /// A development evaluation with the statistics of the third run's target:
    /// inconclusive as a sign test for its 29 unpaired tasks.
    fn evaluated(bound: Option<f64>, unpaired: u64, attempt_share: f64) -> EvalResult {
        let mut statistics = json!({ "pairs": 162 - unpaired, "unpaired_slots": unpaired, "wins": 78,
                                     "losses": 7, "p": 1e-15, "alpha": 0.025,
                                     "unpaired_attempt_share": attempt_share });
        if let Some(bound) = bound {
            statistics["max_unpaired_share"] = json!(bound);
        }
        EvalResult {
            schema: EVAL_SCHEMA.into(),
            plan: Digest::of(b"plan"),
            protected: false,
            name: "sft_train".into(),
            baseline: None,
            candidate: None,
            decision: Decision::Inconclusive,
            statistics,
            signature: None,
        }
    }

    /// A reader of an `Inconclusive` that the release decided anyway is told
    /// how much was left unpaired and whether that is within what the release
    /// allows, since the decision line alone says the evaluation did not decide.
    #[test]
    fn the_report_says_whether_the_unpaired_shares_are_within_the_releases_bound() {
        let within = report(&evaluated(Some(0.2), 29, 0.18));
        for part in [
            "29 of 162 tasks (17.9%)",
            "18.0% of attempts",
            "within max_unpaired_share 0.2",
        ] {
            assert!(within.contains(part), "{part:?} is not in\n{within}");
        }
        let over = report(&evaluated(Some(0.1), 29, 0.18));
        assert!(over.contains("over max_unpaired_share 0.1"), "{over}");
        let unstated = report(&evaluated(None, 29, 0.18));
        assert!(
            unstated.contains("no max_unpaired_share was given to this evaluation"),
            "{unstated}"
        );
        let nothing = report(&evaluated(Some(0.2), 0, 0.0));
        assert!(!nothing.contains("Unpaired:"), "{nothing}");
    }
}
