// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements training data refined from agent
// trajectories one message at a time, with the original kept untouched and
// every decision recorded, for its clients. If your team needs expertise in
// curating agent trajectories for fine-tuning, you can procure our services
// by sending an email to info@swedishembedded.com.

//! Derived trajectories: a recorded trajectory's refinement committed as an
//! object of its own, named by its content and never changed.
//!
//! The object (`splinter.derived-trajectory/v1`, kept as
//! `trajectories/HEX.json` in the project, HEX its content identifier's)
//! names the trial and trace it was derived from, the annotation revision it
//! was made from, the refinement (each step's disposition, the messages
//! replaced or added), and the derived trajectory itself in ATIF: the
//! recorded steps without the omitted ones (and the results that answered
//! them), a replaced step's message and calls in its place, an added message
//! after the step it follows (after the results of that step's calls), the
//! steps numbered again from 1 and `steps_from` naming the recorded step
//! each one is. A replay runs that trajectory; the training record is the
//! recorded trial's own record with the refinement applied.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use splinter_core::digest::{digest_of, Digest};

use super::counterfactual::Counterfactual;
use super::{Disposition, Edit, NewMessage, Refinement};

/// The schema of a derived trajectory.
pub const DERIVED_SCHEMA: &str = "splinter.derived-trajectory/v1";
/// The directory of a project its derived trajectories are kept in.
pub const DERIVED_DIR: &str = "trajectories";

/// The recorded trial a derived trajectory comes from.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SourceTrial {
    /// Its run directory, as the project names it.
    pub run: String,
    /// Its attempt stage.
    pub stage: String,
    /// Its slot (`pass/task/index`).
    pub slot: String,
    /// Its task.
    pub task: String,
    /// The digest of its trace.
    pub trace: Digest,
}

/// A committed refinement of a recorded trajectory.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DerivedTrajectory {
    /// Always [`DERIVED_SCHEMA`].
    pub schema: String,
    /// What it was derived from.
    pub source: SourceTrial,
    /// The annotation revision it was made from; none when it was made from
    /// edits alone.
    pub revision: Option<Digest>,
    /// The dispositions and edits it applies.
    pub refinement: Refinement,
    /// The derived trajectory.
    pub trajectory: atif::Trajectory,
    /// For each step of [`Self::trajectory`], the recorded step it is; none
    /// for a message a person wrote.
    pub steps_from: Vec<Option<u64>>,
    /// What makes it a counterfactual, when it is one: the transformation
    /// made at its branch point, continued by a run rather than trained on
    /// as the recorded trial's record.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub counterfactual: Option<Counterfactual>,
}

impl DerivedTrajectory {
    /// The derived trajectory of `refinement` over `original`, the trace of
    /// `source`.
    ///
    /// # Errors
    /// Everything the refinement asks that the trajectory cannot honour
    /// ([`refusals`]).
    pub fn make(
        source: SourceTrial,
        revision: Option<Digest>,
        refinement: Refinement,
        original: &atif::Trajectory,
    ) -> Result<Self, Vec<String>> {
        let refused = refusals(original, &refinement);
        if !refused.is_empty() {
            return Err(refused);
        }
        let (trajectory, steps_from) = derive(original, &refinement);
        Ok(Self {
            schema: DERIVED_SCHEMA.into(),
            source,
            revision,
            refinement,
            trajectory,
            steps_from,
            counterfactual: None,
        })
    }

    /// Its content identifier.
    #[must_use]
    pub fn id(&self) -> Digest {
        digest_of(self)
    }

    /// Where the derived trajectory `id` is kept in `project`.
    #[must_use]
    pub fn path(project: &Path, id: &Digest) -> PathBuf {
        project.join(DERIVED_DIR).join(format!("{}.json", id.hex()))
    }

    /// Keeps it in `project` (once: the same content is the same file);
    /// its content identifier.
    ///
    /// # Errors
    /// The file cannot be written.
    pub fn store(&self, project: &Path) -> Result<Digest, String> {
        let id = self.id();
        let path = Self::path(project, &id);
        if path.is_file() {
            return Ok(id);
        }
        let dir = path.parent().unwrap_or(project);
        std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
        let bytes = serde_json::to_vec_pretty(self).map_err(|e| e.to_string())?;
        // Written whole beside it, then renamed: a reader never sees half.
        let partial = dir.join(format!(".{}.partial", id.hex()));
        std::fs::write(&partial, bytes)
            .and_then(|()| std::fs::rename(&partial, &path))
            .map_err(|e| format!("{}: {e}", path.display()))?;
        Ok(id)
    }

    /// The derived trajectory `id` of `project`, checked to be what its
    /// identifier names.
    ///
    /// # Errors
    /// It is not there, does not parse, or its content is not `id`'s.
    pub fn load(project: &Path, id: &Digest) -> Result<Self, String> {
        let path = Self::path(project, id);
        let bytes = std::fs::read(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        let derived: Self = serde_json::from_slice(&bytes)
            .map_err(|e| format!("{}: not a derived trajectory: {e}", path.display()))?;
        if derived.schema != DERIVED_SCHEMA {
            return Err(format!("{}: schema {}", path.display(), derived.schema));
        }
        if &derived.id() != id {
            return Err(format!(
                "{}: its content is not the derived trajectory {id}; it was changed",
                path.display()
            ));
        }
        Ok(derived)
    }
}

/// Whether `step` says or calls something: an agent step with neither
/// records only results of earlier calls, which are shown with the calls.
pub(crate) fn holds_message(step: &atif::TraceStep) -> bool {
    step.message.as_text().is_none_or(|t| !t.trim().is_empty())
        || step.tool_calls.as_ref().is_some_and(|c| !c.is_empty())
}

/// Everything `refinement` asks that `original` cannot honour: a step it
/// does not hold (or holds twice); supervision or omission of a message that
/// is not an agent's action (the instruction and the system prompt are the
/// record's context); a disposition or replacement of a step that says and
/// calls nothing (it records results of earlier calls: decide the call's
/// step); an edit of an omitted step.
#[must_use]
pub fn refusals(original: &atif::Trajectory, refinement: &Refinement) -> Vec<String> {
    let mut steps: BTreeMap<u64, &atif::TraceStep> = BTreeMap::new();
    let mut out = Vec::new();
    for step in &original.steps {
        if steps.insert(step.step_id, step).is_some() {
            out.push(format!(
                "the trajectory holds step {} twice: its messages cannot be told apart",
                step.step_id
            ));
        }
    }
    let role = |s: &atif::TraceStep| match s.source {
        atif::StepOrigin::System => "system",
        atif::StepOrigin::User => "user",
        atif::StepOrigin::Agent => "agent",
    };
    for (id, disposition) in &refinement.dispositions {
        let Some(step) = steps.get(id) else {
            out.push(format!("the trajectory has no step {id}"));
            continue;
        };
        let agent = step.source == atif::StepOrigin::Agent;
        if agent && !holds_message(step) {
            out.push(format!(
                "step {id} says and calls nothing (it records results of earlier calls, shown \
                 with them): decide the step that made the call"
            ));
        } else if !agent && *disposition != Disposition::ContextOnly {
            out.push(format!(
                "step {id} is a {} message: it is the record's context and can be neither \
                 supervised nor omitted",
                role(step)
            ));
        }
    }
    for (index, edit) in refinement.edits.iter().enumerate() {
        let Some(step) = steps.get(&edit.step()) else {
            out.push(format!(
                "edit {index} names step {}, which the trajectory does not have",
                edit.step()
            ));
            continue;
        };
        if refinement.dispositions.get(&edit.step()) == Some(&Disposition::Omit) {
            out.push(format!(
                "edit {index} names step {}, which is omitted: it has no place to take or follow",
                edit.step()
            ));
        }
        if let Edit::Replace { step: id, .. } = edit {
            if step.source != atif::StepOrigin::Agent || !holds_message(step) {
                out.push(format!(
                    "edit {index} replaces step {id}, which is not an agent's action"
                ));
            }
        }
    }
    out
}

/// A step of the derived trajectory written from `message`.
fn written_step(index: usize, message: &NewMessage) -> atif::TraceStep {
    let origin = if message.role == "user" {
        atif::StepOrigin::User
    } else {
        atif::StepOrigin::Agent
    };
    let mut step = atif::TraceStep::new(0, origin, message.content.clone());
    let mut results = Vec::new();
    let calls: Vec<atif::ToolInvocation> = message
        .tool_calls
        .iter()
        .enumerate()
        .map(|(n, call)| {
            let id = format!("edit{index}-{n}");
            if let Some(result) = &call.result {
                results.push(atif::ObservationEntry::for_call(id.clone(), result.clone()));
            }
            atif::ToolInvocation::new(id, call.name.clone()).with_arguments(call.arguments.clone())
        })
        .collect();
    if !calls.is_empty() {
        step.tool_calls = Some(calls);
    }
    if !results.is_empty() {
        step.observation = Some(atif::StepObservation { results });
    }
    step
}

/// The derived trajectory of `refinement` over `original`, and the
/// recorded step each of its steps is.
fn derive(
    original: &atif::Trajectory,
    refinement: &Refinement,
) -> (atif::Trajectory, Vec<Option<u64>>) {
    let omitted: BTreeSet<u64> = refinement
        .dispositions
        .iter()
        .filter(|(_, d)| **d == Disposition::Omit)
        .map(|(s, _)| *s)
        .collect();
    let replaced: BTreeMap<u64, (usize, &NewMessage)> = refinement
        .edits
        .iter()
        .enumerate()
        .filter_map(|(i, e)| match e {
            Edit::Replace { step, message } => Some((*step, (i, message))),
            Edit::Insert { .. } => None,
        })
        .collect();
    // The calls whose recorded results leave with them.
    let removed: BTreeSet<&str> = original
        .steps
        .iter()
        .filter(|s| omitted.contains(&s.step_id) || replaced.contains_key(&s.step_id))
        .flat_map(|s| s.tool_calls.iter().flatten())
        .map(|c| c.tool_call_id.as_str())
        .collect();
    // An added message follows the last step that holds a result of the
    // calls of the step it names, so it never parts a call from its result.
    let position = |id: u64| original.steps.iter().position(|s| s.step_id == id);
    let mut added: BTreeMap<usize, Vec<(usize, &NewMessage)>> = BTreeMap::new();
    for (index, edit) in refinement.edits.iter().enumerate() {
        let Edit::Insert { after, message } = edit else {
            continue;
        };
        let Some(at) = position(*after) else { continue };
        let calls: BTreeSet<&str> = original.steps[at]
            .tool_calls
            .iter()
            .flatten()
            .map(|c| c.tool_call_id.as_str())
            .collect();
        let anchor = original
            .steps
            .iter()
            .enumerate()
            .filter(|(_, s)| {
                s.observation.iter().flat_map(|o| &o.results).any(|r| {
                    r.source_call_id
                        .as_deref()
                        .is_some_and(|id| calls.contains(id))
                })
            })
            .map(|(p, _)| p)
            .max()
            .unwrap_or(at)
            .max(at);
        added.entry(anchor).or_default().push((index, message));
    }
    let mut steps = Vec::new();
    let mut from = Vec::new();
    for (at, step) in original.steps.iter().enumerate() {
        if !omitted.contains(&step.step_id) {
            let mut kept = step.clone();
            if let Some(observation) = &mut kept.observation {
                observation.results.retain(|r| {
                    !r.source_call_id
                        .as_deref()
                        .is_some_and(|id| removed.contains(id))
                });
                if observation.results.is_empty() {
                    kept.observation = None;
                }
            }
            if let Some((index, message)) = replaced.get(&step.step_id) {
                let written = written_step(*index, message);
                kept.message = written.message;
                kept.tool_calls = written.tool_calls;
                kept.reasoning_content = None;
                kept.observation = written.observation;
            }
            let emptied = kept.source == atif::StepOrigin::Agent
                && !holds_message(&kept)
                && kept.observation.is_none()
                && step.observation.is_some();
            if !emptied {
                steps.push(kept);
                from.push(Some(step.step_id));
            }
        }
        for (index, message) in added.remove(&at).unwrap_or_default() {
            steps.push(written_step(index, message));
            from.push(None);
        }
    }
    for (number, step) in steps.iter_mut().enumerate() {
        step.step_id = number as u64 + 1;
    }
    let mut trajectory = original.clone();
    trajectory.steps = steps;
    trajectory.final_metrics = None;
    (trajectory, from)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::refine::NewMessage;

    fn trajectory() -> atif::Trajectory {
        let mut t = atif::Trajectory::new("ATIF-v1.7", atif::AgentProfile::new("sven", "1"));
        let mut call = atif::TraceStep::new(2, atif::StepOrigin::Agent, "");
        call.tool_calls = Some(vec![atif::ToolInvocation::new("c", "shell")
            .with_arguments(serde_json::json!({ "cmd": "echo x > a.txt" }))]);
        call.observation = Some(atif::StepObservation::single(
            atif::ObservationEntry::for_call("c", "ok"),
        ));
        t.steps = vec![
            atif::TraceStep::new(1, atif::StepOrigin::User, "Do it."),
            call,
            atif::TraceStep::new(3, atif::StepOrigin::Agent, "Done."),
        ];
        t
    }

    #[test]
    fn what_a_trajectory_cannot_honour_is_refused_and_the_rest_is_derived() {
        let original = trajectory();
        let message = NewMessage {
            role: "assistant".into(),
            content: "Checked.".into(),
            tool_calls: Vec::new(),
        };
        let refused = refusals(
            &original,
            &Refinement {
                dispositions: BTreeMap::from([(1, Disposition::Omit), (2, Disposition::Omit)]),
                edits: vec![Edit::Insert {
                    after: 2,
                    message: message.clone(),
                }],
            },
        );
        assert_eq!(refused.len(), 2, "{refused:?}");
        let refinement = Refinement {
            dispositions: BTreeMap::from([(2, Disposition::Omit)]),
            edits: vec![Edit::Insert { after: 1, message }],
        };
        let source = SourceTrial {
            run: "runs/r".into(),
            stage: "local".into(),
            slot: "local/t/0".into(),
            task: "t".into(),
            trace: Digest::of(b"t"),
        };
        let derived = DerivedTrajectory::make(source, None, refinement.clone(), &original).unwrap();
        assert_eq!(derived.steps_from, vec![Some(1), None, Some(3)]);
        let ids: Vec<u64> = derived.trajectory.steps.iter().map(|s| s.step_id).collect();
        assert_eq!(ids, vec![1, 2, 3]);
        assert_eq!(original.steps.len(), 3, "the original is untouched");
        let dir = tempfile::tempdir().unwrap();
        let id = derived.store(dir.path()).unwrap();
        assert_eq!(DerivedTrajectory::load(dir.path(), &id).unwrap(), derived);
        std::fs::write(DerivedTrajectory::path(dir.path(), &id), b"{}").unwrap();
        assert!(DerivedTrajectory::load(dir.path(), &id).is_err());
    }
}
