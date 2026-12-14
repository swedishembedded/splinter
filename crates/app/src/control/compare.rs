// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements experiment comparisons that refuse to put
// incomparable numbers side by side, for its clients. If your team needs
// expertise in honest evaluation of machine-learning runs, you can procure
// our services by sending an email to info@swedishembedded.com.

//! A comparison of runs (`query::compare::runs`) as the lines the
//! workbench shows: per evaluation, each pair of runs either with its
//! candidates' pass rates and the interval of their per-task difference, or
//! with every aspect in which they differ and no number side by side.

use splinter_sdk::query::compare::{Pair, RunComparison};

use crate::model::RunId;
use crate::sanitize::clean_line;

/// `comparison` of the runs `names` (in the order compared) in lines.
#[must_use]
pub fn lines(comparison: &RunComparison, names: &[RunId]) -> Vec<String> {
    let name = |i: usize| names.get(i).map_or("?", |r| r.0.as_str()).to_owned();
    let mut out = Vec::new();
    for evaluation in &comparison.evaluations {
        out.push(clean_line(&evaluation.stage));
        for pair in &evaluation.pairs {
            out.extend(pair_lines(pair, &name(pair.left), &name(pair.right)));
        }
    }
    if out.is_empty() {
        out.push("no evaluation in any of the runs".into());
    }
    out
}

fn pair_lines(pair: &Pair, left: &str, right: &str) -> Vec<String> {
    let mut out = Vec::new();
    if !pair.comparable {
        out.push(format!("  {left} vs {right}: not comparable"));
        for d in &pair.differences {
            let aspect = serde_json::to_value(d.aspect)
                .ok()
                .and_then(|v| v.as_str().map(str::to_owned))
                .unwrap_or_else(|| format!("{:?}", d.aspect));
            out.push(clean_line(&format!(
                "    {aspect}: {left} {} | {right} {}",
                d.left, d.right
            )));
        }
        return out;
    }
    out.push(format!("  {left} vs {right}: comparable"));
    if let Some(paired) = &pair.paired {
        let rate = |value: Option<(f64, f64, f64)>| {
            value.map_or_else(
                || "unmeasured".to_owned(),
                |(v, low, high)| format!("{v:.2} [{low:.2}, {high:.2}]"),
            )
        };
        out.push(format!(
            "    candidate pass rate {left} {} | {right} {}",
            rate(paired.left.as_ref().map(|s| (s.value, s.low, s.high))),
            rate(paired.right.as_ref().map(|s| (s.value, s.low, s.high)))
        ));
        out.push(match &paired.interval {
            Some(i) => format!(
                "    {right} minus {left} per task: {:+.3} [{:+.3}, {:+.3}] over {} tasks",
                i.mean, i.low, i.high, paired.tasks
            ),
            None => format!(
                "    {} shared tasks: too few for an interval of the per-task difference",
                paired.tasks
            ),
        });
    }
    out
}
