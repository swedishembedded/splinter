// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements editors that refine agent trajectories into
// training records one message at a time, with every decision recorded and
// the original untouched, for its clients. If your team needs expertise in
// curating agent trajectories for fine-tuning, you can procure our services
// by sending an email to info@swedishembedded.com.

//! A trial's refinement read through the SDK (`splinter trajectories
//! annotations` and `preview`): its annotations, and its current record as
//! the run's own dataset projects it (the latest commit when it holds every
//! disposition since, the draft otherwise). Every string is sanitised.

use splinter_sdk::trajectories::{
    Annotation, CausalFinding, FindingKind, Origin, Preview, PreviewDataset, Subject,
    TrajectoryAnnotations,
};

use crate::model::{
    marking_word, CounterfactualLine, HistoryLine, ProjectedMessage, ProjectedRecord, ProposalLine,
    Refinement, RenderedRun, ReplayLine, Tokens, TrialKey,
};
use crate::sanitize::{clean, clean_line};

/// What the subject a reader previews is, given the annotations: the
/// latest commit when it holds every disposition and note since, the draft
/// otherwise.
#[must_use]
pub(crate) fn current_subject(annotations: &TrajectoryAnnotations) -> Subject {
    match &annotations.committed {
        Some((derived, revision)) if Some(revision) == annotations.revision.as_ref() => {
            Subject::Derived(derived.clone())
        }
        _ => Subject::Draft,
    }
}

fn steps_text(messages: &[splinter_sdk::trajectories::MessageId]) -> String {
    let steps: Vec<String> = messages.iter().map(|m| m.step.to_string()).collect();
    match steps.as_slice() {
        [one] => format!("step {one}"),
        many => format!("steps {}", many.join(", ")),
    }
}

/// The first hex digits of `digest`, enough to tell revisions apart.
fn short(digest: &str) -> String {
    let hex = digest.split_once(':').map_or(digest, |(_, hex)| hex);
    hex.chars().take(12).collect()
}

fn history_line(annotation: &Annotation) -> String {
    match annotation {
        Annotation::Disposition {
            messages,
            disposition,
            reason,
        } => format!(
            "{} set to {}: {}",
            steps_text(messages),
            marking_word(*disposition),
            clean_line(reason)
        ),
        Annotation::Note { messages, text } => {
            format!("note on {}: {}", steps_text(messages), clean_line(text))
        }
        Annotation::Commit { derived, .. } => {
            format!("committed as {}", short(&derived.to_string()))
        }
        Annotation::Replay {
            derived,
            run,
            passed,
            detail,
            ..
        } => format!(
            "replay of {} in {}: {} ({})",
            short(&derived.to_string()),
            clean_line(run),
            if *passed { "passed" } else { "failed" },
            clean_line(detail)
        ),
        Annotation::Counterfactual {
            derived,
            transformation,
            branch_point,
            reason,
        } => format!(
            "counterfactual {} ({transformation}{}): {}",
            short(&derived.to_string()),
            branch_point
                .map(|s| format!(" at step {s}"))
                .unwrap_or_default(),
            clean_line(reason)
        ),
    }
}

fn finding_line(finding: &CausalFinding) -> String {
    let what = match finding.kind {
        FindingKind::ChangesEnvironment => "changes the environment",
        FindingKind::ReadsWrittenPath => "may have written a path",
        FindingKind::RefersToExitStatus => "reported an exit status",
        FindingKind::QuotesOutput => "printed output",
        FindingKind::SyntheticAction => "is an action a person wrote, never executed",
    };
    let later = finding
        .later
        .map(|l| format!("; step {l} depends on it"))
        .unwrap_or_default();
    format!(
        "step {} {what}{later}: {}",
        finding.step,
        clean_line(&finding.detail)
    )
}

/// The record of `preview` under `dataset`, sanitised.
fn record(dataset: &PreviewDataset, preview: &Preview) -> ProjectedRecord {
    let (subject, derived) = match &preview.subject {
        Subject::Original => ("original".to_owned(), None),
        Subject::Draft => ("draft".to_owned(), None),
        Subject::Derived(id) => (id.to_string(), Some(id.to_string())),
    };
    let validation = &preview.validation;
    ProjectedRecord {
        subject,
        derived,
        dataset: match dataset {
            PreviewDataset::Stage(stage) => format!("the dataset {}", clean_line(stage)),
            PreviewDataset::Target { target, .. } => {
                format!("a dataset for {}", clean_line(target))
            }
        },
        target: clean_line(&preview.settings.target.to_string()),
        messages: preview
            .messages
            .iter()
            .map(|m| ProjectedMessage {
                index: m.index,
                role: clean_line(&m.role),
                step: m.message_id.as_ref().map(|id| id.step),
                origin: match m.origin {
                    Origin::Step(step) => format!("step {step}"),
                    Origin::Edit(edit) => format!("edit {}", edit + 1),
                    Origin::Projection => "the projection".to_owned(),
                },
                supervised: m.supervised,
                disposition: m.disposition,
                content: clean(&m.content),
                calls: m
                    .tool_calls
                    .iter()
                    .map(|c| clean_line(&format!("{} {}", c.name, c.arguments)))
                    .collect(),
            })
            .collect(),
        omitted: preview.omitted.iter().map(|m| m.step).collect(),
        original_messages: preview.original_messages,
        omitted_messages: preview.omitted_messages,
        supervised_messages: preview.supervised_messages,
        context_messages: preview.context_messages,
        tokens: preview.tokens.map(|t| Tokens {
            original: t.original,
            projected: t.projected,
            supervised: t.supervised,
            context: t.context,
        }),
        tokens_unavailable: preview.tokens_unavailable.as_deref().map(clean_line),
        line: clean_line(&preview.line),
        loss_mask: preview.loss_mask.clone(),
        rendered: preview
            .rendered
            .iter()
            .flat_map(|r| &r.examples)
            .map(|example| {
                example
                    .segments
                    .iter()
                    .map(|s| RenderedRun {
                        text: clean_line(&s.text),
                        tokens: s.tokens,
                        trained: s.trained,
                    })
                    .collect()
            })
            .collect(),
        template_unavailable: preview.template_unavailable.as_deref().map(clean_line),
        structural: validation
            .structural
            .iter()
            .map(|p| match p.message {
                Some(i) => clean_line(&format!("message {i}: {}", p.problem)),
                None => clean_line(&p.problem),
            })
            .collect(),
        causal: validation
            .causal
            .findings
            .iter()
            .map(finding_line)
            .collect(),
        replay_required: validation.causal.replay_required,
        evidence: validation.evidence.as_str().to_owned(),
        replayed: validation.replayed,
        exclusions: preview
            .exclusions
            .iter()
            .map(|(reason, detail)| clean_line(&format!("{reason}: {detail}")))
            .collect(),
    }
}

/// `refinement` with the counterfactuals and proposals of `trial` of the
/// project in `project`, sanitised; what detached batches committed is
/// stored first, as the Curation view stores its batches as it reads.
///
/// # Errors
/// The counterfactuals or proposals cannot be read.
pub(crate) fn with_counterfactuals(
    refinement: &mut Refinement,
    project: &std::path::Path,
    trial: &splinter_sdk::trajectories::TrialName,
) -> Result<(), String> {
    use splinter_sdk::counterfactuals;
    let text = |e: splinter_sdk::trajectories::RefineError| clean_line(&e.to_string());
    counterfactuals::import_batches(project).map_err(text)?;
    refinement.counterfactuals = counterfactuals::counterfactuals(project, trial)
        .map_err(text)?
        .iter()
        .map(|status| {
            let made = status.derived.counterfactual.as_ref();
            CounterfactualLine {
                id: status.id.to_string(),
                transformation: made
                    .map(|c| c.transformation.kind().to_string())
                    .unwrap_or_default(),
                branch_point: made.and_then(|c| c.branch_point),
                run: status.execution().map(|e| (clean_line(&e.run), e.verified)),
                evidence: status.evidence.to_string(),
                trains: status.trains.map(|t| t.as_str().to_owned()),
            }
        })
        .collect();
    refinement.proposals = counterfactuals::proposals(project, Some(trial))
        .map_err(text)?
        .iter()
        .map(|status| {
            let p = &status.proposal;
            ProposalLine {
                id: p.id.to_string(),
                model: clean_line(&p.model),
                transformations: p
                    .transformations
                    .iter()
                    .zip(&status.accepted)
                    .enumerate()
                    .map(|(index, (t, made))| {
                        let steps: Vec<String> =
                            t.messages.iter().map(|m| m.step.to_string()).collect();
                        let accepted = made
                            .as_ref()
                            .map(|id| format!(" (accepted as {})", short(&id.to_string())))
                            .unwrap_or_default();
                        clean_line(&format!(
                            "{index}: {} at [{}]: {}{accepted}",
                            t.kind,
                            steps.join(", "),
                            t.reason
                        ))
                    })
                    .collect(),
                problems: p.problems.iter().map(|w| clean_line(w)).collect(),
            }
        })
        .collect();
    Ok(())
}

/// The refinement of `annotations`, with the record its current subject
/// projects to, or why it does not.
#[must_use]
pub(crate) fn refinement(
    annotations: &TrajectoryAnnotations,
    projected: Result<(PreviewDataset, Preview), String>,
) -> Refinement {
    let mut revisions: Vec<String> = Vec::new();
    let mut replays = Vec::new();
    for event in &annotations.history {
        match &event.annotation {
            Annotation::Commit { derived, .. } => {
                let id = derived.to_string();
                if !revisions.contains(&id) {
                    revisions.push(id);
                }
            }
            Annotation::Replay {
                derived,
                run,
                passed,
                detail,
                ..
            } => replays.push(ReplayLine {
                derived: derived.to_string(),
                run: clean_line(run),
                passed: *passed,
                detail: clean_line(detail),
            }),
            _ => {}
        }
    }
    let committed = annotations.committed.as_ref();
    Refinement {
        trace: annotations.trace.to_string(),
        effective: annotations
            .effective
            .iter()
            .map(|(id, d)| (id.step, *d))
            .collect(),
        history: annotations
            .history
            .iter()
            .map(|e| HistoryLine {
                at: e.at,
                author: clean_line(&e.author),
                what: history_line(&e.annotation),
            })
            .collect(),
        revision: annotations.revision.as_ref().map(ToString::to_string),
        revisions,
        committed: committed.map(|(d, _)| d.to_string()),
        committed_current: committed.is_some_and(|(_, r)| Some(r) == annotations.revision.as_ref()),
        replays,
        record: projected
            .map(|(dataset, preview)| Box::new(record(&dataset, &preview)))
            .map_err(|e| clean_line(&e)),
        counterfactuals: Vec::new(),
        proposals: Vec::new(),
    }
}

/// What reads a trial's refinement.
pub trait RefinementSource {
    /// One trial's refinement and its record as the run's dataset projects
    /// it (`splinter trajectories annotations` and `preview`).
    ///
    /// # Errors
    /// No machine configuration is at hand, the run is not the project's,
    /// or the trial or the annotation file cannot be read.
    fn refinement(&self, key: &TrialKey) -> Result<Refinement, String>;
}

impl RefinementSource for super::RunDirectories {
    fn refinement(&self, key: &TrialKey) -> Result<Refinement, String> {
        let services = self.services.as_ref().ok_or_else(|| {
            "no machine configuration is at hand to refine the trajectory".to_owned()
        })?;
        let dir = self.dir(&key.run)?;
        let slot = crate::slots::slot_of(&dir, key)?;
        services.refinement(&splinter_sdk::trajectories::TrialName {
            run: dir,
            stage: key.stage.clone(),
            slot,
        })
    }
}
