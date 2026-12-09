// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements historical-behavior reconstruction tests for
// language models for its clients. If your team needs expertise in measuring
// whether a model reproduces what a person actually did, from what they were
// shown and not from what they wrote, you can procure our services by sending
// an email to info@swedishembedded.com.

//! The reconstruction's replies scored: how much of each briefing's rubric
//! the judge says a reply does ([`crate::judge`]), the two checks code makes
//! (a fabricated quotation, a word from after his death), and two arms
//! compared on the briefings both were scored on.

use crate::helper::Helper;
use crate::reconstruct::{Briefing, Reply};

/// A reply, scored.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Scored {
    pub briefing_id: String,
    pub arm: String,
    /// Which rubric items the judge says the reply does; empty on an error.
    pub covered: Vec<bool>,
    /// Quotations of eight words or more in the reply that are in no document,
    /// and how many quotations there are.
    pub fabricated: usize,
    pub quotations: usize,
    /// A word from after his death the reply uses, if any.
    pub anachronism: Option<String>,
    /// Set when the judge failed; the reply is retried until it has failed twice.
    pub error: Option<String>,
}

/// Attempts a reply gets from the judge before the run stops asking.
const MAX_JUDGE_ATTEMPTS: usize = 2;

/// Score every reply not yet scored, at most `limit`: the judge's coverage of
/// the rubric, and the two checks code makes. Returns how many were scored.
///
/// # Errors
/// `out` cannot be written.
pub fn score_all(
    helper: &Helper,
    briefings: &[Briefing],
    replies: &[Reply],
    corpus: &splinter_sdk::measure::verifiers::quotation::TextIndex,
    out: &std::path::Path,
    limit: Option<usize>,
) -> anyhow::Result<usize> {
    let existing: Vec<Scored> = splinter_sdk::store::jsonl::read(out)?;
    let todo: Vec<&Reply> = replies
        .iter()
        .filter(|r| {
            let mine = existing
                .iter()
                .filter(|s| s.briefing_id == r.briefing_id && s.arm == r.arm);
            !mine.clone().any(|s| s.error.is_none())
                && mine.filter(|s| s.error.is_some()).count() < MAX_JUDGE_ATTEMPTS
        })
        .collect();
    let todo = &todo[..limit.map_or(todo.len(), |n| n.min(todo.len()))];
    let log = splinter_sdk::store::jsonl::Log::open(out)?;
    for reply in todo {
        let Some(briefing) = briefings.iter().find(|b| b.id == reply.briefing_id) else {
            continue;
        };
        let (fabricated, quotations) =
            splinter_sdk::measure::verifiers::answer::fabricated(&reply.text, corpus);
        let judged = if reply.text.trim().is_empty() {
            Ok(vec![false; briefing.key_points.len()])
        } else {
            crate::judge::cover(helper, briefing, &reply.text)
        };
        let (covered, error) = match judged {
            Ok(covered) => (covered, None),
            Err(e) => (Vec::new(), Some(format!("{e:#}"))),
        };
        let scored = Scored {
            briefing_id: reply.briefing_id.clone(),
            arm: reply.arm.clone(),
            covered,
            fabricated,
            quotations,
            anachronism: crate::grounding::anachronism(&reply.text),
            error,
        };
        log.append(&scored)?;
    }
    Ok(todo.len())
}

/// The scored replies in `path`.
///
/// # Errors
/// The file exists and a line is not a scored reply.
pub fn read_scores(path: &std::path::Path) -> anyhow::Result<Vec<Scored>> {
    Ok(splinter_sdk::store::jsonl::read(path)?)
}

/// Two arms compared on the briefings both were scored on.
#[derive(Clone, Debug, PartialEq)]
pub struct Summary {
    pub n: usize,
    /// Mean share of rubric items done, per arm.
    pub coverage_before: f64,
    pub coverage_after: f64,
    /// Briefings where only the second arm covered more, and only the first.
    pub gained: usize,
    pub lost: usize,
    pub p_value: f64,
    /// Share of replies with a fabricated quotation, and with an anachronism.
    pub fabricated_before: f64,
    pub fabricated_after: f64,
    pub anachronism_before: f64,
    pub anachronism_after: f64,
}

/// Compare two arms' scores on the briefings both were scored on.
pub fn summarize(before: &[Scored], after: &[Scored]) -> Summary {
    let ok = |s: &&Scored| s.error.is_none();
    let after_by: std::collections::HashMap<&str, &Scored> = after
        .iter()
        .filter(ok)
        .map(|s| (s.briefing_id.as_str(), s))
        .collect();
    let pairs: Vec<(&Scored, &Scored)> = before
        .iter()
        .filter(ok)
        .filter_map(|b| after_by.get(b.briefing_id.as_str()).map(|a| (b, *a)))
        .collect();
    let n = pairs.len().max(1) as f64;
    let mean = |pick: &dyn Fn(&(&Scored, &Scored)) -> f64| pairs.iter().map(pick).sum::<f64>() / n;
    let rate = |pick: &dyn Fn(&(&Scored, &Scored)) -> bool| {
        pairs.iter().filter(|p| pick(p)).count() as f64 / n
    };
    let outcomes: Vec<(bool, bool)> = pairs
        .iter()
        .map(|(b, a)| {
            (
                crate::judge::share(&a.covered) > crate::judge::share(&b.covered),
                crate::judge::share(&b.covered) > crate::judge::share(&a.covered),
            )
        })
        .collect();
    Summary {
        n: pairs.len(),
        coverage_before: mean(&|(b, _)| crate::judge::share(&b.covered)),
        coverage_after: mean(&|(_, a)| crate::judge::share(&a.covered)),
        gained: outcomes.iter().filter(|o| o.0).count(),
        lost: outcomes.iter().filter(|o| o.1).count(),
        p_value: splinter_sdk::model::stats::sign_test(&outcomes).p_value,
        fabricated_before: rate(&|(b, _)| b.fabricated > 0),
        fabricated_after: rate(&|(_, a)| a.fabricated > 0),
        anachronism_before: rate(&|(b, _)| b.anachronism.is_some()),
        anachronism_after: rate(&|(_, a)| a.anachronism.is_some()),
    }
}

/// The comparison as text. When the judge did not pass its controls no claim is
/// made about coverage, and only what code measured is reported.
pub fn render(
    summary: &Summary,
    calibration: &crate::judge::Calibration,
    before: &str,
    after: &str,
) -> String {
    use std::fmt::Write;
    let mut out = String::new();
    let _ = writeln!(
        out,
        "Replies to {} briefings of held-out letters, {before} against {after}.",
        summary.n
    );
    let _ = writeln!(out, "Judge controls on {} briefings: the real letter is credited with {:.0}% of the items, another letter with {:.0}%, a fluent generic reply with {}.", calibration.briefings, 100.0 * calibration.real_letter, 100.0 * calibration.other_letter, calibration.generic_reply.map_or("no control run".to_string(), |g| format!("{:.0}%", 100.0 * g)));
    if calibration.passes() {
        let _ = writeln!(out, "Coverage of what the real letter does: {:.0}% against {:.0}% (gained {}, lost {}, p {:.4} that {after} covers more).", 100.0 * summary.coverage_before, 100.0 * summary.coverage_after, summary.gained, summary.lost, summary.p_value);
    } else {
        let _ = writeln!(out, "The judge did not tell the real letter from another well enough: no claim is made about coverage.");
    }
    let _ = writeln!(
        out,
        "Replies with a fabricated quotation: {:.0}% against {:.0}%.",
        100.0 * summary.fabricated_before,
        100.0 * summary.fabricated_after
    );
    let _ = writeln!(
        out,
        "Replies with a word from after his death: {:.0}% against {:.0}%.",
        100.0 * summary.anachronism_before,
        100.0 * summary.anachronism_after
    );
    out
}

#[cfg(test)]
mod tests;
