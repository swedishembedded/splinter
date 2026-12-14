// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements learning loops whose every claim points at
// the record that supports it, for its clients. If your team needs expertise
// in auditable training pipelines, you can procure our services by sending
// an email to info@swedishembedded.com.

//! What an observation finds worth a person's attention, by fixed rules over
//! what it measured, each finding naming the stage whose records are its
//! evidence.
//!
//! Every rule reads a field the observation already holds and states it; no
//! rule estimates, ranks or guesses, so the same run always gives the same
//! findings in the same order (by severity, then the recipe's order). A rule
//! whose field is unmeasured finds nothing.

use serde::Serialize;

use super::capability::Evaluation;
use super::conduct::FailureClass;
use super::RunObservation;

/// How much a finding asks of a person.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Severity {
    /// A measurement says something went wrong.
    Problem,
    /// A measurement weakens what the run can conclude.
    Warning,
    /// A conclusion the run reached.
    Note,
}

impl Severity {
    /// The severity as it is serialized.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Severity::Problem => "problem",
            Severity::Warning => "warning",
            Severity::Note => "note",
        }
    }
}

/// The records a finding rests on.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize)]
#[serde(rename_all = "snake_case", tag = "kind", content = "stage")]
pub enum Evidence {
    /// An evaluation stage: its arms and their paired outcomes.
    Evaluation(String),
    /// A release stage and its decision.
    Release(String),
    /// A training stage: its curve and checkpoints.
    Training(String),
    /// An attempt stage: its trials.
    Attempts(String),
}

impl Evidence {
    /// The stage the evidence is in.
    #[must_use]
    pub fn stage(&self) -> &str {
        match self {
            Evidence::Evaluation(s)
            | Evidence::Release(s)
            | Evidence::Training(s)
            | Evidence::Attempts(s) => s,
        }
    }
}

/// One finding.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Finding {
    /// The rule that made it, a stable name.
    pub rule: &'static str,
    /// How much it asks of a person.
    pub severity: Severity,
    /// What it says.
    pub text: String,
    /// Where its evidence is.
    pub evidence: Evidence,
}

/// The findings of `observation`, by severity, then in the recipe's order.
#[must_use]
pub fn findings(observation: &RunObservation) -> Vec<Finding> {
    let mut out = Vec::new();
    for stage in &observation.attempts {
        attempts(&mut out, stage);
    }
    for generation in &observation.generations {
        for candidate in &generation.candidates {
            if let Some(training) = &candidate.training {
                training_findings(&mut out, training);
            }
        }
        for evaluation in &generation.evaluations {
            evaluation_findings(&mut out, evaluation);
        }
        let release = &generation.release;
        out.push(match &release.promoted {
            Some(candidate) => Finding {
                rule: "release_promoted",
                severity: Severity::Note,
                text: format!("{} promoted {candidate}", release.stage),
                evidence: Evidence::Release(release.stage.clone()),
            },
            None => Finding {
                rule: "release_promoted_none",
                severity: Severity::Warning,
                text: format!("{} promoted no candidate", release.stage),
                evidence: Evidence::Release(release.stage.clone()),
            },
        });
    }
    // Stable: equal severities keep the order they were found in.
    out.sort_by_key(|f| f.severity);
    out
}

fn attempts(out: &mut Vec<Finding>, stage: &super::AttemptStage) {
    let evidence = || Evidence::Attempts(stage.stage.clone());
    if stage.reference && stage.solvability.refuted > 0 {
        out.push(Finding {
            rule: "reference_solution_failed",
            severity: Severity::Problem,
            text: format!(
                "{} tasks' reference solutions failed their own verifier in {}",
                stage.solvability.refuted, stage.stage
            ),
            evidence: evidence(),
        });
    }
    let conduct = &stage.conduct;
    if let Some(&n) = conduct
        .attribution
        .get(&FailureClass::Infrastructure)
        .filter(|n| **n > 0)
    {
        out.push(Finding {
            rule: "infrastructure_decided",
            severity: Severity::Warning,
            text: format!(
                "{n} of {} attempts of {} were decided by the infrastructure and not counted",
                conduct.trials, stage.stage
            ),
            evidence: evidence(),
        });
    }
    let undetected = conduct.self_verification.undetected_failures;
    if undetected > 0 {
        out.push(Finding {
            rule: "claimed_success_refused",
            severity: Severity::Warning,
            text: format!(
                "{undetected} attempts of {} claimed success the grader refused",
                stage.stage
            ),
            evidence: evidence(),
        });
    }
}

fn training_findings(out: &mut Vec<Finding>, training: &super::training::Training) {
    let evidence = || Evidence::Training(training.stage.clone());
    if training.train_fit_loss_selected.is_some() || training.train_fit_loss_base.is_some() {
        out.push(Finding {
            rule: "scored_on_training_records",
            severity: Severity::Warning,
            text: format!(
                "{} had no validation records: its losses are a fit to what it trained on, not held-out evidence",
                training.stage
            ),
            evidence: evidence(),
        });
    }
    if let (Some(selected), Some(base)) = (
        training.validation_loss_selected,
        training.validation_loss_base,
    ) {
        if selected > base {
            out.push(Finding {
                rule: "validation_above_base",
                severity: Severity::Warning,
                text: format!(
                    "{}'s selected checkpoint has a validation loss of {selected:.4}, above the base's {base:.4}",
                    training.stage
                ),
                evidence: evidence(),
            });
        }
    }
    if training.stopped_early == Some(true) {
        let at = training
            .steps_completed
            .zip(training.steps)
            .map_or(String::new(), |(done, of)| {
                format!(" after {done} of {of} steps")
            });
        out.push(Finding {
            rule: "stopped_early",
            severity: Severity::Note,
            text: format!(
                "{} stopped early{at}: its validation loss stopped improving",
                training.stage
            ),
            evidence: evidence(),
        });
    }
}

fn evaluation_findings(out: &mut Vec<Finding>, evaluation: &Evaluation) {
    let evidence = || Evidence::Evaluation(evaluation.stage.clone());
    if let Some(decision) = &evaluation.decision {
        let mut parts = Vec::new();
        if let Some(d) = evaluation.difference {
            parts.push(format!("difference {d:+.3}"));
        }
        if let Some(i) = &evaluation.interval {
            parts.push(format!(
                "interval [{:+.3}, {:+.3}] over {} tasks",
                i.low, i.high, evaluation.interval_tasks
            ));
        }
        if let (Some(w), Some(l), Some(n)) = (evaluation.wins, evaluation.losses, evaluation.pairs)
        {
            parts.push(format!("{w} won and {l} lost of {n} pairs"));
        }
        let detail = if parts.is_empty() {
            String::new()
        } else {
            format!(": {}", parts.join(", "))
        };
        let (rule, severity) = match decision.as_str() {
            "regressed" => ("evaluation_regressed", Severity::Problem),
            "improved" => ("evaluation_improved", Severity::Note),
            _ => ("evaluation_decided", Severity::Note),
        };
        out.push(Finding {
            rule,
            severity,
            text: format!(
                "{} {decision} on {} in {}{detail}",
                evaluation.candidate, evaluation.task_set.label, evaluation.stage
            ),
            evidence: evidence(),
        });
    }
    if let Some(share) = evaluation.uncounted_share.filter(|s| *s > 0.0) {
        out.push(Finding {
            rule: "uncounted_slots",
            severity: Severity::Warning,
            text: format!(
                "{:.0}% of {}'s slots were not counted by one arm; its decision rests on the rest",
                share * 100.0,
                evaluation.stage
            ),
            evidence: evidence(),
        });
    }
}
