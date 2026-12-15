// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements model releases whose every candidate can be
// traced to the data, the settings and the evidence behind it, for its
// clients. If your team needs expertise in auditable fine-tuning pipelines,
// you can procure our services by sending an email to info@swedishembedded.com.

//! The Models view's detail of a selected candidate: what it continued, the
//! training configuration as resolved (a setting nobody stated or resolved
//! is left out, never shown as a default), the datasets it trained on, its
//! evaluations and the release's decision with each capability requirement
//! judged.

use super::cells::{Cell, Tone};
use crate::model::{
    CandidateDetail, EvaluationRow, Judgement, ModelRow, Parent, ReleaseDecision, Requirement,
    TrainingConfiguration,
};

fn parent_line(parent: &Parent) -> String {
    match parent {
        Parent::Base => "parent: the base, a fresh adapter (nothing continued)".to_owned(),
        Parent::Candidate(stage) => format!("parent: candidate {stage} of this run, continued"),
        Parent::Champion {
            adapter,
            release: Some(release),
        } => format!("parent: the champion adapter {adapter}, from release {release} of this run"),
        Parent::Champion {
            adapter,
            release: None,
        } => format!("parent: the champion adapter {adapter}, from a release outside this run"),
    }
}

/// The settings of `c` that are there, in a line; `None` when none is.
fn configuration_line(c: &TrainingConfiguration) -> Option<String> {
    let mut parts: Vec<String> = Vec::new();
    match (&c.method, &c.base) {
        (Some(method), Some(base)) => parts.push(format!("{method} on {base}")),
        (Some(method), None) => parts.push(method.clone()),
        (None, Some(base)) => parts.push(format!("on {base}")),
        (None, None) => {}
    }
    let mut put = |text: Option<String>| parts.extend(text);
    put(c.rank.map(|v| format!("rank {v}")));
    put(c.steps.map(|v| format!("{v} steps")));
    put(c.epochs.map(|v| format!("{v} epochs")));
    put(c.learning_rate.map(|v| format!("learning rate {v}")));
    put(c.precision.as_ref().map(|v| format!("precision {v}")));
    put(c.max_block.map(|v| format!("rows of {v} tokens")));
    put(c.grad_accum.map(|v| format!("accumulation {v}")));
    put(c.seed.map(|v| format!("seed {v}")));
    (!parts.is_empty()).then(|| parts.join(", "))
}

fn judgement_line(j: &Judgement) -> Cell {
    let (state, tone) = match j.state {
        Requirement::Met => ("met", Tone::Good),
        Requirement::Failed => ("failed", Tone::Bad),
        Requirement::Unmeasured => ("unmeasured", Tone::Missing),
    };
    let measured = j.measured.map_or(String::new(), |m| {
        format!(
            ", measured {m:.4}{}",
            j.evaluation
                .as_ref()
                .map_or(String::new(), |e| format!(" by {e}"))
        )
    });
    Cell::new(
        format!(
            "  {} (limit {:.4}): {state}{measured}: {}",
            j.requirement, j.limit, j.why
        ),
        tone,
    )
}

fn decision_lines(candidate: &str, d: &ReleaseDecision) -> Vec<Cell> {
    let outcome = if d.promoted {
        ("promoted it", Tone::Good)
    } else {
        ("did not promote it", Tone::Warn)
    };
    let eligible = match d.eligible {
        Some(true) => ", eligible",
        Some(false) => ", not eligible",
        None => "",
    };
    let gates: Vec<String> = d.gates.iter().map(|(p, s)| format!("{p} {s}")).collect();
    let mut out = vec![Cell::new(
        format!(
            "release {} {}{eligible}; gates {}",
            d.release,
            outcome.0,
            if gates.is_empty() {
                "not recorded".to_owned()
            } else {
                gates.join(", ")
            }
        ),
        outcome.1,
    )];
    if let Some(capability) = &d.capability {
        out.push(Cell::new(
            format!("capability {capability} judged {candidate}:"),
            Tone::Plain,
        ));
        out.extend(d.requirements.iter().map(judgement_line));
    }
    out
}

fn evaluation_line(e: &EvaluationRow) -> Cell {
    Cell::new(
        format!(
            "evaluation {} ({}): {}, difference {}",
            e.stage,
            e.purpose.as_deref().unwrap_or("purpose not recorded"),
            e.decision.as_deref().unwrap_or("no decision"),
            e.difference.map_or_else(
                || super::cells::UNMEASURED.to_owned(),
                |d| format!("{d:+.4}")
            )
        ),
        Tone::Plain,
    )
}

/// The detail of the row `m`: a candidate's parent, configuration,
/// datasets, evaluations (of `evaluations`, the run's) and release
/// decision; the chain a release or a stored release came from otherwise.
#[must_use]
pub fn detail(m: &ModelRow, evaluations: &[EvaluationRow]) -> Vec<Cell> {
    let mut out = vec![Cell::new(
        format!("{}: {}", m.stage, m.summary),
        Tone::Accent,
    )];
    let Some(CandidateDetail {
        parent,
        configuration,
        datasets,
        decisions,
    }) = &m.candidate
    else {
        out.extend(m.lineage.iter().map(|l| Cell::new(l.clone(), Tone::Plain)));
        return out;
    };
    out.push(Cell::new(parent_line(parent), Tone::Plain));
    out.push(match configuration_line(configuration) {
        Some(line) => Cell::new(format!("training: {line}"), Tone::Plain),
        None => Cell::new("training: no setting recorded", Tone::Missing),
    });
    let trained = match datasets.split_first() {
        Some((dataset, [])) => format!("trained on {dataset}"),
        Some((dataset, replay)) => {
            format!("trained on {dataset}, replaying {}", replay.join(", "))
        }
        None => "trained on no recorded dataset".to_owned(),
    };
    out.push(Cell::new(trained, Tone::Plain));
    // What the dataset is made of, after the chain's own first line.
    out.extend(
        m.lineage
            .iter()
            .skip(1)
            .map(|l| Cell::new(l.clone(), Tone::Dim)),
    );
    out.extend(
        evaluations
            .iter()
            .filter(|e| e.candidate == m.stage)
            .map(evaluation_line),
    );
    if decisions.is_empty() {
        out.push(Cell::new("no release read it", Tone::Missing));
    }
    for d in decisions {
        out.extend(decision_lines(&m.stage, d));
    }
    out
}
