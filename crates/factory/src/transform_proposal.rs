// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements counterfactual agent trajectories proposed
// by a model and applied only once a person accepts them, for its clients.
// If your team needs expertise in turning agent failures and detours into
// verified training data, you can procure our services by sending an email
// to info@swedishembedded.com.

//! What a model may propose about a trajectory's counterfactuals, and the
//! proposal kept of it.
//!
//! The answer is structured data and nothing else: for each proposed
//! transformation, its kind (one a model may propose: none that writes a
//! message, which is a teacher's generated correction), the messages it
//! names by identifier, and a reason. It is checked against
//! [`reply_schema`] (no field beyond these, so no instruction to carry out
//! is ever accepted) and against the trajectory ([`validate`]): a message
//! of another trajectory, a kind that names the wrong number of messages,
//! and a transformation the trajectory cannot take are refused.
//!
//! A proposal (`splinter.counterfactual-proposal/v1`, appended to
//! `trajectories/proposals.jsonl`) keeps the transformations, or why there
//! are none, with the model and the input it was made from. It changes
//! nothing: only a person's acceptance makes a counterfactual of one.

use std::path::Path;

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use splinter_core::digest::{digest_of, Digest};

use crate::curation::item::CurationItem;
use crate::project_records::{self, RecordError};
use crate::refine::derived::{DerivedTrajectory, SourceTrial};
use crate::refine::{MessageId, Transformation, TransformationKind, TrialName};

/// The schema of a proposal.
pub const PROPOSAL_SCHEMA: &str = "splinter.counterfactual-proposal/v1";
/// The project's proposals file, relative to the project.
pub const PROPOSALS_FILE: &str = "trajectories/proposals.jsonl";

/// One proposed transformation.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Proposed {
    /// What it does.
    pub kind: TransformationKind,
    /// The messages it names, as its kind takes them: its branch point, the
    /// first and last of a span, or the messages it removes.
    pub messages: Vec<MessageId>,
    /// Why.
    pub reason: String,
}

impl Proposed {
    /// The transformation it proposes.
    ///
    /// # Errors
    /// Its kind needs a written message, or names other messages than it
    /// takes.
    pub fn transformation(&self) -> Result<Transformation, String> {
        let steps: Vec<u64> = self.messages.iter().map(|m| m.step).collect();
        self.kind.at(&steps)
    }
}

/// A model's proposals about one trajectory.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TransformationProposal {
    /// Always [`PROPOSAL_SCHEMA`].
    pub schema: String,
    /// Its identity: the model asked and the input ([`Self::identity`]).
    pub id: Digest,
    /// The trace it is about.
    pub trace: Digest,
    /// The trial, its run named relative to the project when inside it.
    pub trial: TrialName,
    /// The task.
    pub task: String,
    /// The model role asked.
    pub role: String,
    /// The model that answered.
    pub model: String,
    /// The digest of the input it was shown.
    pub input: Digest,
    /// The transformations it proposes, each checked; none when its answer
    /// was refused.
    pub transformations: Vec<Proposed>,
    /// Why its answer was refused, when it was.
    pub problems: Vec<String>,
    /// When, in Unix seconds.
    pub at: u64,
}

impl TransformationProposal {
    /// The identity of a proposal by the model `binding` (the reference the
    /// role was bound to) about the input `input`: asked again with both
    /// unchanged, it is the same proposal.
    #[must_use]
    pub fn identity(binding: &str, input: &Digest) -> Digest {
        digest_of(&(PROPOSAL_SCHEMA, binding, input))
    }
}

/// The instruction a model proposing counterfactuals is given.
#[must_use]
pub fn instruction() -> String {
    let mut out = String::from(
        "Propose counterfactual versions of the recorded agent trajectory: changes that would \
         make it a better example to learn from once the agent goes on from them and the task's \
         verifier checks the result. Name each change's messages by their ids, as the kind \
         takes them, and say why. Propose nothing when nothing would help. The kinds:\n",
    );
    for (kind, what) in [
        (
            TransformationKind::Branch,
            "one message: the agent goes on again after it",
        ),
        (
            TransformationKind::GenerateCorrection,
            "one message, a failed action: a teacher writes the correction there",
        ),
        (
            TransformationKind::RemoveRedundant,
            "one or more actions that were not needed",
        ),
        (
            TransformationKind::RemoveInstructions,
            "one or more user turns that were not needed (never the request)",
        ),
        (
            TransformationKind::AlternativeSolution,
            "no message: the task solved again from its request",
        ),
        (
            TransformationKind::InjectFault,
            "one action that is made to fail, so the agent shows how it recovers",
        ),
        (
            TransformationKind::Shorten,
            "two messages, the first and last action of a span a long solution can do without",
        ),
    ] {
        out.push_str(&format!("- {kind}: {what}\n"));
    }
    out
}

/// The JSON Schema a proposing model's answer about `item` must satisfy:
/// the fields of a proposal and nothing else, the kinds a model may
/// propose, and the item's own message ids.
#[must_use]
pub fn reply_schema(item: &CurationItem) -> Value {
    let ids: Vec<Value> = item
        .trajectory
        .steps
        .iter()
        .map(|s| Value::from(item.message(s.step_id).to_string()))
        .collect();
    let kinds: Vec<Value> = TransformationKind::PROPOSABLE
        .iter()
        .map(|k| Value::from(k.as_str()))
        .collect();
    json!({
        "type": "object", "additionalProperties": false,
        "required": ["transformations"],
        "properties": {
            "transformations": {
                "type": "array",
                "items": {
                    "type": "object", "additionalProperties": false,
                    "required": ["kind", "messages", "reason"],
                    "properties": {
                        "kind": {"enum": kinds},
                        "messages": {"type": "array", "items": {"enum": ids}},
                        "reason": {"type": "string", "minLength": 1},
                    },
                },
            },
        },
    })
}

/// `answer` as the proposals about `item`, or every reason it is refused: a
/// breach of [`reply_schema`], then each proposal whose messages are of
/// another trajectory or are not what its kind takes, or that the
/// trajectory cannot take.
///
/// # Errors
/// Every reason, in order.
pub fn validate(answer: &Value, item: &CurationItem) -> Result<Vec<Proposed>, Vec<String>> {
    let schema = reply_schema(item);
    let validator = jsonschema::validator_for(&schema).map_err(|e| vec![e.to_string()])?;
    let breaches: Vec<String> = validator
        .iter_errors(answer)
        .map(|e| format!("{}: {e}", e.instance_path()))
        .collect();
    if !breaches.is_empty() {
        return Err(breaches);
    }
    let proposed: Vec<Proposed> = serde_json::from_value(answer["transformations"].clone())
        .map_err(|e| vec![e.to_string()])?;
    let source = SourceTrial {
        run: item.trial.run.to_string_lossy().into_owned(),
        stage: item.trial.stage.clone(),
        slot: item.trial.slot.clone(),
        task: item.task.clone(),
        trace: item.trace.clone(),
    };
    let mut problems = Vec::new();
    for (index, p) in proposed.iter().enumerate() {
        if !TransformationKind::PROPOSABLE.contains(&p.kind) {
            problems.push(format!(
                "proposal {index}: a model does not propose {}",
                p.kind
            ));
            continue;
        }
        if p.messages.iter().any(|m| m.trace != item.trace) {
            problems.push(format!(
                "proposal {index}: it names a message of another trajectory"
            ));
            continue;
        }
        let made = p.transformation().and_then(|t| {
            DerivedTrajectory::counterfactual(source.clone(), t, &p.reason, None, &item.trajectory)
                .map(|_| ())
                .map_err(|e| e.join("; "))
        });
        if let Err(why) = made {
            problems.push(format!("proposal {index} ({}): {why}", p.kind));
        }
    }
    if problems.is_empty() {
        Ok(proposed)
    } else {
        Err(problems)
    }
}

/// Every proposal of the proposals file `file`, in the order written.
///
/// # Errors
/// A line is not a proposal.
pub fn read(file: &Path) -> Result<Vec<TransformationProposal>, RecordError> {
    project_records::read_from(file)
}

/// Appends `proposal` to the proposals file `file`.
///
/// # Errors
/// The file cannot be written.
pub fn append(file: &Path, proposal: &TransformationProposal) -> Result<(), RecordError> {
    project_records::append_to(file, proposal)
}
