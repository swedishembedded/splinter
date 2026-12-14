// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements read models over durable experiment
// records that never trust what they read, for its clients. If your team
// needs expertise in auditable machine-learning tooling, you can procure our
// services by sending an email to info@swedishembedded.com.

//! One trial as the trials table shows it, from the result its run
//! recorded: every string sanitised, a duration or a token count nobody
//! measured absent.

use splinter_sdk::vocabulary::clock::parse_utc;
use splinter_sdk::vocabulary::factory::product::TrialResult;

use crate::model::{RunId, TrialKey, TrialRow};
use crate::sanitize::clean_line;
use crate::value::Reading;

/// The row of the trial `t` of `stage` in `run`.
pub(super) fn trial_row(run: &RunId, stage: &str, t: TrialResult) -> TrialRow {
    let seconds = match (
        t.started_at.as_deref().and_then(parse_utc),
        t.finished_at.as_deref().and_then(parse_utc),
    ) {
        (Some(start), Some(end)) if end >= start => Reading::Measured(end - start),
        (Some(_), Some(_)) => Reading::Unknown("it finished before it started".into()),
        _ => Reading::Unmeasured,
    };
    let tokens = match (t.usage.prompt_tokens, t.usage.completion_tokens) {
        (None, None) => Reading::Unmeasured,
        (p, c) => Reading::Measured(p.unwrap_or(0) + c.unwrap_or(0)),
    };
    let status = serde_json::to_value(t.grade.status)
        .ok()
        .and_then(|v| v.as_str().map(str::to_owned))
        .unwrap_or_else(|| format!("{:?}", t.grade.status));
    TrialRow {
        key: TrialKey {
            run: run.clone(),
            stage: stage.to_owned(),
            pass: clean_line(&t.slot.pass),
            task: clean_line(&t.task),
            slot: t.slot.slot,
            attempt: t.attempt,
        },
        status: clean_line(&status),
        passed: t.grade.passed,
        score: Reading::from_option(t.grade.score),
        seconds,
        tokens,
        model: t.model.map(|m| clean_line(&m)),
        agent: clean_line(&match &t.agent.version {
            Some(v) => format!("{} {v}", t.agent.name),
            None => t.agent.name.clone(),
        }),
        started: t.started_at.map(|s| clean_line(&s)),
        vetoes: t.grade.vetoes.iter().map(|v| clean_line(v)).collect(),
        files: [
            Some(t.native_dir.as_str()).filter(|d| !d.is_empty()),
            t.trace.as_ref().map(|trace| trace.path.as_str()),
        ]
        .into_iter()
        .flatten()
        .map(|file| clean_line(&format!("{stage}/{}", file.trim_end_matches('/'))))
        .collect(),
        has_trace: t.trace.is_some(),
        reviews: Vec::new(),
    }
}
