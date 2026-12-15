// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements model releases whose every refusal says why,
// for its clients. If your team needs expertise in release gates a reader can
// audit, you can procure our services by sending an email to
// info@swedishembedded.com.

//! Why a release gate decided as it did, in the words of the evidence it was
//! decided on: the counts of the paired sign test, the share of tasks and
//! attempts left unpaired against the bound the release holds an evaluation
//! to, and the margin a retention evaluation may fall by.

use serde_json::Value;
use splinter_core::factory::product::{Decision, EvalResult};

use super::Gate;
use crate::ops::Purpose;
use crate::run::eval::report::{standing, unpaired};

/// A statistic of an evaluation, when it states one.
fn number(statistics: &Value, key: &str) -> Option<f64> {
    statistics.get(key).and_then(Value::as_f64)
}

/// The paired counts an evaluation states, as a phrase.
fn counts(statistics: &Value) -> Option<String> {
    let count = |key: &str| statistics.get(key).and_then(Value::as_u64);
    Some(format!(
        "{} wins and {} losses over {} paired tasks",
        count("wins")?,
        count("losses")?,
        count("pairs")?
    ))
}

/// How the unpaired share stands against the release's bound.
fn against(share: f64, bound: Option<f64>) -> String {
    match bound {
        Some(bound) => standing(share, bound),
        None => "no max_unpaired_share is set, so any unpaired task or attempt leaves it undecided"
            .to_owned(),
    }
}

/// Why `result` met `gate` for `purpose`.
pub(super) fn reason(
    purpose: Purpose,
    result: &EvalResult,
    gate: Gate,
    margin: f64,
    max_unpaired_share: Option<f64>,
) -> String {
    let statistics = &result.statistics;
    if gate == Gate::Unsigned {
        return if result.protected {
            "a protected evaluation without the examiner's signature".to_owned()
        } else {
            "the promotion requires an examiner-signed verdict (require_signed), and this \
             evaluation's plan is not protected"
                .to_owned()
        };
    }
    let Some(counted) = counts(statistics) else {
        return examiner_reason(statistics, gate, margin);
    };
    let left_out =
        unpaired(statistics).map(|(said, share)| (said, against(share, max_unpaired_share)));
    let left_out = left_out.map_or_else(String::new, |(said, standing)| {
        format!("; {said}, {standing}")
    });
    let p = match (number(statistics, "p"), number(statistics, "alpha")) {
        (Some(p), Some(alpha)) => format!("p {p:.4} against alpha {alpha:.4}"),
        _ => String::new(),
    };
    if purpose == Purpose::Retention {
        let difference =
            number(statistics, "pass_rate_difference").or_else(|| number(statistics, "difference"));
        let moved =
            difference.map_or_else(String::new, |d| format!(", pass rate difference {d:+.3}"));
        return match gate {
            Gate::Regressed => {
                format!("it lost: {counted}{moved} against a margin of -{margin}{left_out}")
            }
            Gate::Retained => {
                format!("nothing lost beyond the margin of -{margin}: {counted}{moved}{left_out}")
            }
            _ if statistics.get("pairs").and_then(Value::as_u64) == Some(0) => {
                "no task was paired, so nothing was measured".to_owned()
            }
            _ => format!("undecided: {counted}{moved}{left_out}"),
        };
    }
    match gate {
        Gate::Improved if result.decision == Decision::Improved => {
            format!("the sign test found it better: {counted}, {p}{left_out}")
        }
        Gate::Improved => format!(
            "better on the tasks both arms counted, though the evaluation is inconclusive for its unpaired ones: {counted}, {p}{left_out}"
        ),
        Gate::NotImproved => format!("no better than the baseline: {counted}"),
        _ if result.decision == Decision::Improved => {
            format!("improved on the tasks both arms counted, but too many attempts were left out{left_out}")
        }
        _ => format!("not shown better: {counted}, {p}{left_out}"),
    }
}

/// An examiner's aggregate verdict, or an evaluation that measured nothing.
fn examiner_reason(statistics: &Value, gate: Gate, margin: f64) -> String {
    match (
        number(statistics, "gain"),
        number(statistics, "one_sided_lower"),
    ) {
        (_, Some(lower)) if gate == Gate::Retained => {
            format!("the one-sided lower bound {lower:+.3} clears the margin of -{margin}")
        }
        (Some(gain), Some(lower)) if gate == Gate::Regressed => {
            format!("the gain {gain:+.3} is past the margin of -{margin} (lower bound {lower:+.3})")
        }
        (_, Some(lower)) => {
            format!("the one-sided lower bound {lower:+.3} does not clear the margin of -{margin}")
        }
        _ => "the evaluation states no measurement to decide on".to_owned(),
    }
}
