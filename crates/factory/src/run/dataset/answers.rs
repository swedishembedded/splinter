// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements training data built from what agents
// actually did, every record traceable to the attempt it came from, for its
// clients. If your team needs expertise in preference and reinforcement
// learning from agent experience, you can procure our services by sending an
// email to info@swedishembedded.com.

//! The answers a dataset stage reads: the experiences `answer.collect` made,
//! with their verdicts, added to the corpus a view projects, and what each
//! came from ([`Member`]). Documented with the views in [`super`].

use std::collections::BTreeMap;

use splinter_core::annotation::{Annotation, AnnotationBody, Strength};
use splinter_core::digest::Digest;
use splinter_core::experience::ExperienceId;
use splinter_core::factory::items::{ItemIndex, ITEMS_FILE};
use splinter_core::terms::UsagePolicy;
use splinter_data::{Corpus, TrialSource};
use splinter_eval::verifiers::calibration::CALIBRATED_SUFFIX;
use splinter_knowledge::corpus::item_terms;
use splinter_store::decision::decide;
use splinter_store::sources::SourceStore;
use splinter_store::workspace::Workspace;
use splinter_store::StateRoot;

use super::Excluded;

/// Where an experience of the corpus came from.
pub(super) struct Member {
    /// The stage that holds it.
    pub(super) source: String,
    /// The trial's slot, or the answer's item and attempt.
    pub(super) name: String,
    /// The task it attempted: what it is held out with.
    pub(super) task: String,
    pub(super) agent: String,
    pub(super) model: Option<String>,
    pub(super) guided: bool,
    /// A solve shown the evidence: a teacher's, or a student's open-book.
    pub(super) teacher: bool,
    /// The calibration of the judge whose verdict is among the answer's.
    pub(super) calibration: Option<Digest>,
    /// The usage policy of the document an answer's task was made from.
    pub(super) policy: Option<UsagePolicy>,
}

impl Member {
    /// Where an answer's record came from: the answer stage and item, what
    /// the target was produced with that the record leaves out (a teacher's
    /// material), and the calibration a judge's verdict stood under.
    pub(super) fn trial(&self) -> TrialSource {
        TrialSource {
            pass: self.source.clone(),
            slot: self.name.clone(),
            agent: self.agent.clone(),
            model: self.model.clone(),
            withheld: if self.teacher {
                vec!["material".to_owned()]
            } else {
                Vec::new()
            },
            guided: false,
            imported: None,
            calibration: self.calibration.clone(),
        }
    }
}

pub(super) fn read_json<T: serde::de::DeserializeOwned>(
    path: &std::path::Path,
) -> Result<T, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))
}

/// What [`add_answers`] took from an `answer.collect` product.
pub(super) struct Answered {
    /// The experiences it held.
    pub(super) held: usize,
    /// The teacher's solves left out, for a view that learns from attempts
    /// of the policy alone.
    pub(super) teacher_solves: Vec<Excluded>,
}

/// The calibration the verdict that decides `notes` was gated by: only a
/// record decided by a judge rests on one, whatever calibrated verdict it
/// also holds beside a stronger one.
pub(super) fn calibration_of(notes: &[Annotation]) -> Option<Digest> {
    if decide(notes)?.strength != Strength::Judged {
        return None;
    }
    notes.iter().find_map(|note| match &note.body {
        AnnotationBody::Verdict { evidence, .. }
            if note.producer.name.ends_with(CALIBRATED_SUFFIX) =>
        {
            serde_json::from_value(evidence.get("calibration")?.clone()).ok()
        }
        _ => None,
    })
}

/// Adds the experiences of the `answer.collect` product `source` at `view`
/// to `corpus`, each with its verdicts, and copies its items' sources into
/// `store`. A teacher's solve is added only where `teacher_solves` says a
/// view may learn from one.
pub(super) fn add_answers(
    source: &str,
    view: &std::path::Path,
    corpus: &mut Corpus,
    members: &mut BTreeMap<ExperienceId, Member>,
    store: &SourceStore,
    teacher_solves: bool,
) -> Result<Answered, String> {
    let index: ItemIndex = read_json(&view.join(ITEMS_FILE))?;
    let mut answered = Answered {
        held: 0,
        teacher_solves: Vec::new(),
    };
    for item in &index.items {
        let dir = view.join(&item.path);
        let sources = dir.join("sources");
        if sources.is_dir() {
            let theirs = SourceStore::new(&Workspace::at(&StateRoot::new(sources)));
            for id in theirs.list().map_err(|e| e.to_string())? {
                store.copy_from(&theirs, &id).map_err(|e| e.to_string())?;
                corpus.add_source(id);
            }
        }
        for crate::task_ops::Attempt {
            number: attempt,
            experience,
            notes,
        } in crate::task_ops::read_attempts(&dir)?
        {
            let id = experience.id().map_err(|e| e.to_string())?;
            answered.held += 1;
            if members.contains_key(&id) {
                continue;
            }
            let teacher = experience.provenance.shown_material();
            if teacher && !teacher_solves {
                answered.teacher_solves.push(Excluded {
                    pass: source.to_owned(),
                    slot: format!("{}#{attempt}", item.id),
                    task: item.id.clone(),
                    reason: if experience.provenance.teacher {
                        "teacher_solve"
                    } else {
                        "open_book"
                    }
                    .into(),
                    detail: "shown the evidence, it is no attempt of the policy".into(),
                });
                continue;
            }
            let model = Some(experience.provenance.solver.clone());
            let calibration = calibration_of(&notes);
            let policy = item_terms(&dir).map_err(|e| e.to_string())?;
            corpus
                .insert(experience, notes)
                .map_err(|e| e.to_string())?;
            members.insert(
                id,
                Member {
                    source: source.to_owned(),
                    name: format!("{}#{attempt}", item.id),
                    task: item.id.clone(),
                    agent: crate::task_ops::ANSWER.into(),
                    model,
                    guided: false,
                    teacher,
                    calibration,
                    policy,
                },
            );
        }
    }
    Ok(answered)
}

#[cfg(test)]
mod tests {
    use serde_json::json;
    use splinter_core::annotation::{Outcome, Producer};

    use super::*;

    fn verdict(producer: &str, strength: Strength, calibration: Option<&str>) -> Annotation {
        Annotation {
            experience: ExperienceId(Digest::of(b"an answer")),
            producer: Producer {
                name: producer.into(),
                version: "1".into(),
            },
            body: AnnotationBody::Verdict {
                outcome: Outcome::Pass,
                strength,
                evidence: calibration.map_or(
                    json!({}),
                    |c| json!({ "calibration": Digest::of(c.as_bytes()) }),
                ),
            },
        }
    }

    /// A record names the calibration of the judge that decided it, and none
    /// when a stronger verdict decided it, though a calibrated judge also
    /// passed it.
    #[test]
    fn only_a_record_decided_by_a_judge_names_a_calibration() {
        let judge = verdict("judge+calibrated", Strength::Judged, Some("measured"));
        assert_eq!(
            calibration_of(std::slice::from_ref(&judge)),
            Some(Digest::of(b"measured"))
        );
        let formal = verdict("formal", Strength::Formal, None);
        assert_eq!(calibration_of(&[judge, formal]), None);
    }
}
