// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements learning goals stated as capabilities a
// model is held to by evaluations, never by its training loss, for its
// clients. If your team needs expertise in capability-oriented evaluation of
// fine-tuned models, you can procure our services by sending an email to
// info@swedishembedded.com.

//! A capability of the project, as `splinter capability status` judges it,
//! turned into the read model's row: its status and reason, and its
//! evidence (each candidate with its evaluations, each baseline, each
//! candidate not evaluated yet, each run that could not be read), every run
//! named as the project names it and every string sanitised.

use std::path::Path;

use splinter_sdk::capabilities::{stage_reference, Capability, CapabilityStatus, Listed};

use crate::model::{CapabilityEvidence, CapabilityRow, EvidenceKind, RunId};
use crate::sanitize::clean_line;

/// `run` as the project in `root` names it.
fn named(root: &Path, run: &Path) -> RunId {
    let root = root.canonicalize().unwrap_or_else(|_| root.to_path_buf());
    let run = run.canonicalize().unwrap_or_else(|_| run.to_path_buf());
    RunId(clean_line(
        &run.strip_prefix(&root)
            .unwrap_or(&run)
            .display()
            .to_string(),
    ))
}

/// A share, as a percentage.
fn percent(share: Option<f64>) -> String {
    share.map_or_else(|| "n/m".to_owned(), |s| format!("{:.0}%", s * 100.0))
}

/// The evidence `status` rests on, runs named against `root`.
fn evidence(root: &Path, status: &CapabilityStatus) -> Vec<CapabilityEvidence> {
    let mut found = Vec::new();
    for candidate in &status.candidates {
        let run = named(root, &candidate.run);
        found.push(CapabilityEvidence {
            kind: EvidenceKind::Candidate,
            run: Some(run.clone()),
            stage: clean_line(&candidate.candidate),
            text: clean_line(&format!(
                "{}: {}{}",
                serde_json::to_value(candidate.verdict)
                    .ok()
                    .and_then(|v| v.as_str().map(str::to_owned))
                    .unwrap_or_default(),
                candidate.why,
                candidate
                    .baseline_configuration
                    .as_ref()
                    .map(|check| if check.matches {
                        format!(
                            "; baseline {} ran under {}'s configuration",
                            check.baseline.as_deref().unwrap_or_default(),
                            check.evaluation
                        )
                    } else {
                        format!(
                            "; no baseline ran under {}'s configuration ({}): measure the base again under it",
                            check.evaluation,
                            check.differences.join("; ")
                        )
                    })
                    .unwrap_or_default()
            )),
        });
        found.extend(candidate.evaluations.iter().map(|e| CapabilityEvidence {
            kind: EvidenceKind::Evaluation,
            run: Some(run.clone()),
            stage: clean_line(&e.stage),
            text: clean_line(&format!(
                "{} on {} tasks: {}, {} against {}{}",
                e.purpose,
                e.tasks,
                e.decision.as_deref().unwrap_or("no decision"),
                percent(e.candidate_pass_rate),
                percent(e.baseline_pass_rate),
                e.difference
                    .map(|d| format!(", difference {d:+.3}"))
                    .unwrap_or_default()
            )),
        }));
        found.extend(candidate.requirements.iter().map(|r| CapabilityEvidence {
            kind: EvidenceKind::Requirement { met: r.met() },
            run: Some(run.clone()),
            stage: clean_line(&candidate.candidate),
            text: clean_line(&format!(
                "{} {}: {}{}",
                r.requirement,
                serde_json::to_value(r.state)
                    .ok()
                    .and_then(|v| v.as_str().map(str::to_owned))
                    .unwrap_or_default(),
                r.why,
                r.next
                    .map(|n| format!("; next: {}", n.describe()))
                    .unwrap_or_default()
            )),
        }));
    }
    found.extend(status.baselines.iter().map(|b| CapabilityEvidence {
        kind: EvidenceKind::Baseline,
        run: Some(named(root, &b.run)),
        stage: clean_line(&b.stage),
        text: clean_line(&format!(
            "{} passed {} of {} counted attempts at {} tasks",
            b.models.join(", "),
            b.passed,
            b.counted,
            b.tasks
        )),
    }));
    found.extend(status.in_development.iter().map(|t| CapabilityEvidence {
        kind: EvidenceKind::Training,
        run: Some(named(root, &t.run)),
        stage: clean_line(&t.candidate),
        text: "trained for it, not evaluated on it yet".to_owned(),
    }));
    found.extend(status.releases.iter().map(|r| {
        let measured: Vec<String> = r
            .evaluations
            .iter()
            .map(|e| {
                format!(
                    "{} {} against {}",
                    e.purpose,
                    percent(e.candidate_pass_rate),
                    percent(e.baseline_pass_rate)
                )
            })
            .collect();
        CapabilityEvidence {
            kind: EvidenceKind::Release,
            run: Some(named(root, &r.run)),
            stage: clean_line(&r.release),
            text: clean_line(&format!(
                "{}: {}{}",
                r.promoted
                    .as_deref()
                    .map_or_else(|| "promoted none".to_owned(), |p| format!("promoted {p}")),
                r.verdict
                    .and_then(|v| serde_json::to_value(v).ok())
                    .and_then(|v| v.as_str().map(str::to_owned))
                    .map_or_else(|| r.why.clone(), |v| format!("{v}, {}", r.why)),
                if measured.is_empty() {
                    String::new()
                } else {
                    format!(" ({})", measured.join("; "))
                }
            )),
        }
    }));
    found.extend(status.unread.iter().map(|why| CapabilityEvidence {
        kind: EvidenceKind::Unread,
        run: None,
        stage: String::new(),
        text: clean_line(why),
    }));
    found
}

/// The datasets `capability` refers to, each in its run.
fn datasets(root: &Path, capability: &Capability) -> Vec<CapabilityEvidence> {
    capability
        .file
        .datasets
        .iter()
        .filter_map(|reference| stage_reference(reference))
        .map(|(run, stage)| CapabilityEvidence {
            kind: EvidenceKind::Dataset,
            run: Some(named(root, &root.join(run))),
            stage: clean_line(stage),
            text: "a dataset that teaches it, referred to".to_owned(),
        })
        .collect()
}

/// The row of the capability `listed` of the project in `root`, with where
/// it stands when it was judged.
#[must_use]
pub fn row(root: &Path, listed: &Listed, status: Option<&CapabilityStatus>) -> CapabilityRow {
    let capability = listed.capability.as_ref();
    CapabilityRow {
        name: clean_line(&listed.name),
        description: capability.map(|c| clean_line(&c.file.description)),
        evaluations: capability
            .map(|c| c.file.evaluations.iter().map(|e| clean_line(e)).collect())
            .unwrap_or_default(),
        status: status.and_then(|s| {
            serde_json::to_value(s.status)
                .ok()
                .and_then(|v| v.as_str().map(str::to_owned))
        }),
        why: match (status, &listed.error) {
            (Some(s), _) => clean_line(&s.reason),
            (None, Some(error)) => clean_line(error),
            (None, None) => "not judged".to_owned(),
        },
        evidence: {
            let mut found = status.map(|s| evidence(root, s)).unwrap_or_default();
            found.extend(capability.into_iter().flat_map(|c| datasets(root, c)));
            found
        },
    }
}
