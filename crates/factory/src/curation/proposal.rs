// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements semi-autonomous curation of agent
// trajectories, where a model proposes and a person decides only where the
// model was not measured good enough, for its clients. If your team needs
// expertise in curating training data at scale, you can procure our services
// by sending an email to info@swedishembedded.com.

//! What a decision model may answer about a trajectory, and the proposal
//! kept of it.
//!
//! The answer is structured data and nothing else ([`DecisionReply`]):
//! admission (approve or reject, and the objectives it suits), a
//! disposition for each message it changes, named by message id, a reason
//! for each, and whether a person must review. It is checked against
//! [`decision_schema`] (no field beyond these, so no instruction to carry
//! out is ever accepted) and against the trajectory and the policy
//! ([`check`]): an unknown message, a message named twice, an objective the
//! policy does not admit for, supervision an objective cannot take, a
//! disposition the trajectory cannot honour, and an approval of what the
//! policy's admission or grading requirements exclude are refused.
//!
//! A proposal (`splinter.curation-proposal/v1`, appended to
//! `curation/proposals.jsonl`) keeps the answer, or why there is none, with
//! the policy, the examples and the input it was made from. It changes
//! nothing: only a person's acceptance writes a decision.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use splinter_core::digest::{digest_of, Digest};
use splinter_data::Objective;

use super::grading::PolicyRef;
use super::item::CurationItem;
use super::policy::CurationPolicy;
use crate::project_records::{self, RecordError};
use crate::refine::{
    causal, derived, Disposition, EvidenceClass, MessageId, Refinement, TrialName,
};

/// The schema of a proposal.
pub const PROPOSAL_SCHEMA: &str = "splinter.curation-proposal/v1";

/// Whether a trajectory is admitted.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Admit {
    /// Admitted.
    Approve,
    /// Not admitted; it stays in the store and may serve as a negative
    /// example.
    Reject,
}

impl Admit {
    /// The other answer.
    #[must_use]
    pub fn flipped(self) -> Self {
        match self {
            Self::Approve => Self::Reject,
            Self::Reject => Self::Approve,
        }
    }
}

/// Admission and the objectives a trajectory suits.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AdmissionDecision {
    /// Approve or reject.
    pub decision: Admit,
    /// The objectives it suits; none for a rejection.
    #[serde(default)]
    pub objectives: Vec<Objective>,
}

/// One message's disposition.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MessageDecision {
    /// The message.
    pub message: MessageId,
    /// What it becomes.
    pub disposition: Disposition,
    /// Why.
    pub reason: String,
}

/// A decision about a trajectory: what a decision model answers, a person
/// corrects with, and a curation example holds.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DecisionReply {
    /// Admission.
    pub admission: AdmissionDecision,
    /// The messages it changes; a message not named keeps the projection's
    /// own decision.
    #[serde(default)]
    pub messages: Vec<MessageDecision>,
    /// Why, for the trajectory as a whole.
    pub reason: String,
    /// Whether a person must review it.
    #[serde(default)]
    pub needs_person: bool,
}

impl DecisionReply {
    /// The dispositions it sets, by step.
    #[must_use]
    pub fn dispositions(&self) -> BTreeMap<u64, Disposition> {
        self.messages
            .iter()
            .map(|m| (m.message.step, m.disposition))
            .collect()
    }
}

fn names<T: Serialize>(values: &[T]) -> Vec<Value> {
    values
        .iter()
        .filter_map(|v| serde_json::to_value(v).ok())
        .collect()
}

/// The JSON Schema a decision model's answer about `item` under `policy`
/// must satisfy: the decision's fields and nothing else, the objectives the
/// policy admits for, and the item's own message ids.
#[must_use]
pub fn decision_schema(policy: &CurationPolicy, item: &CurationItem) -> Value {
    let ids: Vec<Value> = item
        .trajectory
        .steps
        .iter()
        .map(|s| Value::from(item.message(s.step_id).to_string()))
        .collect();
    let dispositions = names(&[
        Disposition::Supervise,
        Disposition::ContextOnly,
        Disposition::Omit,
    ]);
    json!({
        "type": "object", "additionalProperties": false,
        "required": ["admission", "messages", "reason", "needs_person"],
        "properties": {
            "admission": {
                "type": "object", "additionalProperties": false,
                "required": ["decision", "objectives"],
                "properties": {
                    "decision": {"enum": ["approve", "reject"]},
                    "objectives": {"type": "array", "items": {"enum": names(&policy.objectives)}},
                },
            },
            "messages": {
                "type": "array",
                "items": {
                    "type": "object", "additionalProperties": false,
                    "required": ["message", "disposition", "reason"],
                    "properties": {
                        "message": {"enum": ids},
                        "disposition": {"enum": dispositions},
                        "reason": {"type": "string", "minLength": 1},
                    },
                },
            },
            "reason": {"type": "string", "minLength": 1},
            "needs_person": {"type": "boolean"},
        },
    })
}

/// `answer` as a decision about `item` under `policy`, or every reason it
/// is refused: a breach of [`decision_schema`], then what [`check`] finds.
///
/// # Errors
/// Every reason, in order.
pub fn validate(
    answer: &Value,
    policy: &CurationPolicy,
    item: &CurationItem,
) -> Result<DecisionReply, Vec<String>> {
    let schema = decision_schema(policy, item);
    let validator = jsonschema::validator_for(&schema).map_err(|e| vec![e.to_string()])?;
    let breaches: Vec<String> = validator
        .iter_errors(answer)
        .map(|e| format!("{}: {e}", e.instance_path()))
        .collect();
    if !breaches.is_empty() {
        return Err(breaches);
    }
    let reply: DecisionReply =
        serde_json::from_value(answer.clone()).map_err(|e| vec![e.to_string()])?;
    let problems = check(&reply, policy, item);
    if problems.is_empty() {
        Ok(reply)
    } else {
        Err(problems)
    }
}

/// What is wrong with `decision` about `item` under `policy`, whoever made
/// it: the checks a decision passes before it is proposed or written.
#[must_use]
pub fn check(
    decision: &DecisionReply,
    policy: &CurationPolicy,
    item: &CurationItem,
) -> Vec<String> {
    let mut out = Vec::new();
    let admission = &decision.admission;
    if decision.reason.trim().is_empty() {
        out.push("a decision states its reason".into());
    }
    for objective in &admission.objectives {
        if !policy.objectives.contains(objective) {
            out.push(format!(
                "{} is not an objective policy {} admits for",
                names(std::slice::from_ref(objective))
                    .first()
                    .and_then(Value::as_str)
                    .unwrap_or_default(),
                policy.name
            ));
        }
    }
    let steps: BTreeSet<u64> = item.trajectory.steps.iter().map(|s| s.step_id).collect();
    let mut named = BTreeSet::new();
    for m in &decision.messages {
        if m.message.trace != item.trace || !steps.contains(&m.message.step) {
            out.push(format!("{} is not a message of this trajectory", m.message));
        } else if !named.insert(m.message.step) {
            out.push(format!("{} is decided twice", m.message));
        }
        if m.reason.trim().is_empty() {
            out.push(format!("{}: a disposition states its reason", m.message));
        }
    }
    match admission.decision {
        Admit::Reject => {
            if !admission.objectives.is_empty() {
                out.push("a rejected trajectory suits no objective".into());
            }
            if !decision.messages.is_empty() {
                out.push("a rejected trajectory takes no message dispositions".into());
            }
        }
        Admit::Approve => {
            if admission.objectives.is_empty() {
                out.push("an approval names the objectives the trajectory suits".into());
            }
            out.extend(approval_problems(policy, item));
        }
    }
    if !out.is_empty() {
        return out;
    }
    let refinement = Refinement {
        dispositions: decision.dispositions(),
        edits: Vec::new(),
    };
    if refinement
        .dispositions
        .values()
        .any(|d| *d == Disposition::Supervise)
        && !CurationPolicy::supervises_messages(&admission.objectives)
    {
        out.push("an objective named supervises no message: supervise is refused".into());
    }
    out.extend(derived::refusals(&item.trajectory, &refinement));
    if admission.decision == Admit::Approve {
        let causal = causal::analyse(&item.trajectory, &refinement);
        let class = EvidenceClass::of(true, &causal, false);
        if !policy.admission.evidence.contains(&class) {
            out.push(format!(
                "the dispositions make it {class} evidence, which policy {} does not admit (a replay that passes would)",
                policy.name
            ));
        }
    }
    out
}

/// Why `policy` excludes approving `item`: its admission and grading
/// requirements.
fn approval_problems(policy: &CurationPolicy, item: &CurationItem) -> Vec<String> {
    let mut out = Vec::new();
    if policy.admission.verified && item.verified != Some(true) {
        out.push(format!(
            "policy {} admits only what the verifier passed, and it did not pass this one",
            policy.name
        ));
    }
    if policy.admission.exclude_intervened && item.measures.intervened {
        out.push(format!(
            "policy {} excludes a trajectory a person took part in",
            policy.name
        ));
    }
    let Some(required) = &policy.grading else {
        return out;
    };
    let Some(grade) = item.grade.as_ref().filter(|g| g.policy == required.policy) else {
        out.push(format!(
            "policy {} admits only what grading policy {} graded, and it is not graded",
            policy.name, required.policy
        ));
        return out;
    };
    let score = |criterion: &str| grade.scores.get(criterion).copied().flatten();
    for (criterion, least) in &required.minimum {
        match score(criterion) {
            Some(v) if v >= *least => {}
            Some(v) => out.push(format!("{criterion} {v} is below the {least} admitted")),
            None => out.push(format!(
                "{criterion} is not measured, and admission needs it"
            )),
        }
    }
    for (criterion, most) in &required.at_most {
        match score(criterion) {
            Some(v) if v <= *most => {}
            Some(v) => out.push(format!("{criterion} {v} is above the {most} admitted")),
            None => out.push(format!(
                "{criterion} is not measured, and admission needs it"
            )),
        }
    }
    out
}

/// A proposal: what a decision model answered about a trajectory, or why
/// there is no answer to stand on.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Proposal {
    /// Always [`PROPOSAL_SCHEMA`].
    pub schema: String,
    /// Its identity: the digest of the policy, the examples and the input
    /// ([`Proposal::identity`]); a proposal of the same identity is never
    /// asked for again.
    pub id: Digest,
    /// The trace.
    pub trace: Digest,
    /// Its trial.
    pub trial: TrialName,
    /// The task.
    pub task: String,
    /// The slot's index.
    pub index: u32,
    /// The physical attempt.
    pub attempt: u32,
    /// The policy.
    pub policy: PolicyRef,
    /// The digest of the examples the model was shown.
    pub examples: Digest,
    /// The digest of the item asked about.
    pub input: Digest,
    /// The model reference the role was bound to.
    pub binding: String,
    /// The role.
    pub role: String,
    /// The model that answered.
    pub model: String,
    /// The decision, when the answer passed every check.
    pub decision: Option<DecisionReply>,
    /// Why there is no decision: the checks the answer failed, or why the
    /// model gave none.
    #[serde(default)]
    pub problems: Vec<String>,
    /// When, in Unix seconds.
    pub at: u64,
}

impl Proposal {
    /// The identity of a proposal under the policy digest `policy`, the
    /// examples digest `examples`, about the item digest `input`.
    #[must_use]
    pub fn identity(policy: &Digest, examples: &Digest, input: &Digest) -> Digest {
        digest_of(&(policy, examples, input))
    }
}

/// Appends `proposal` to the proposal file `file`.
///
/// # Errors
/// The file cannot be written.
pub fn append(file: &Path, proposal: &Proposal) -> Result<(), RecordError> {
    project_records::append_to(file, proposal)
}

/// Every proposal of the proposal file `file`, in the order written.
///
/// # Errors
/// The file cannot be read, or a line is not a proposal.
pub fn read(file: &Path) -> Result<Vec<Proposal>, RecordError> {
    project_records::read_from(file)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::curation::item::{GradeSummary, Measures, ITEM_SCHEMA};

    pub(crate) fn item() -> CurationItem {
        let trajectory: atif::Trajectory = serde_json::from_value(json!({
            "schema_version": "ATIF-v1.6",
            "agent": {"name": "sven", "version": "1"},
            "steps": [
                {"step_id": 1, "source": "user", "message": "Do it."},
                {"step_id": 2, "source": "agent", "message": "Trying.",
                 "tool_calls": [{"tool_call_id": "a", "function_name": "read", "arguments": {"path": "x"}}],
                 "observation": {"results": [{"source_call_id": "a", "content": "no", "extra": {"is_error": true}}]}},
                {"step_id": 3, "source": "agent", "message": "Done."},
            ],
        }))
        .unwrap();
        CurationItem {
            schema: ITEM_SCHEMA.into(),
            trial: TrialName {
                run: "runs/a".into(),
                stage: "local".into(),
                slot: "local/t/0".into(),
            },
            task: "t".into(),
            index: 0,
            attempt: 0,
            trace: Digest::of(b"trace"),
            verified: Some(true),
            measures: Measures {
                tool_calls: 1,
                failed_calls: 1,
                repeated_actions: 0,
                tokens: None,
                duration_seconds: None,
                intervened: false,
            },
            grade: None,
            model: None,
            trajectory,
        }
    }

    fn policy(extra: &str) -> CurationPolicy {
        CurationPolicy::parse(&format!(
            "schema: splinter.curation-policy/v1\nname: p\nversion: 1\nobjectives: [sft]\n\
             admission: {{ verified: true }}\nmodel: curator\n\
             calibration: {{ min_labelled: 1, max_false_acceptance: 1, max_false_rejection: 1, min_admission_agreement: 0 }}\n{extra}"
        ))
        .unwrap()
    }

    fn approve(item: &CurationItem, step: u64, disposition: &str) -> Value {
        json!({
            "admission": {"decision": "approve", "objectives": ["sft"]},
            "messages": [{"message": item.message(step).to_string(), "disposition": disposition, "reason": "failed call"}],
            "reason": "it did the task",
            "needs_person": false,
        })
    }

    #[test]
    fn a_decision_within_the_schema_the_trajectory_and_the_policy_is_accepted() {
        let item = item();
        let decided = validate(&approve(&item, 2, "context-only"), &policy(""), &item).unwrap();
        assert_eq!(
            decided.dispositions(),
            BTreeMap::from([(2, Disposition::ContextOnly)])
        );
    }

    #[test]
    fn an_executable_field_an_unknown_message_or_supervising_the_request_is_refused() {
        let item = item();
        let p = policy("");
        let mut command = approve(&item, 2, "context-only");
        command["run"] = json!("rm -rf /");
        assert!(
            validate(&command, &p, &item).is_err(),
            "no field beyond the decision"
        );
        let mut unknown = approve(&item, 2, "context-only");
        unknown["messages"][0]["message"] = json!(format!("{}#9", item.trace));
        assert!(validate(&unknown, &p, &item).is_err());
        let foreign = approve(&item, 2, "context-only")
            .to_string()
            .replace(item.trace.as_str(), Digest::of(b"other").as_str());
        assert!(validate(&serde_json::from_str(&foreign).unwrap(), &p, &item).is_err());
        let request = validate(&approve(&item, 1, "supervise"), &p, &item).unwrap_err();
        assert!(
            !request.is_empty(),
            "the person's request is not the agent's action"
        );
        let mut other = approve(&item, 2, "context-only");
        other["admission"]["objectives"] = json!(["reward"]);
        assert!(
            validate(&other, &p, &item).is_err(),
            "an objective the policy does not admit"
        );
    }

    #[test]
    fn an_approval_the_policy_excludes_is_refused_and_a_rejection_takes_no_dispositions() {
        let mut item = item();
        item.verified = Some(false);
        let p = policy("");
        let refused = validate(&approve(&item, 2, "context-only"), &p, &item).unwrap_err();
        assert!(refused[0].contains("verifier"), "{refused:?}");
        item.verified = Some(true);
        let graded = policy("grading: { policy: careful, at_most: { tool-use: 0 } }\n");
        assert!(
            validate(&approve(&item, 2, "context-only"), &graded, &item).unwrap_err()[0]
                .contains("not graded")
        );
        item.grade = Some(GradeSummary {
            policy: "careful".into(),
            digest: Digest::of(b"g"),
            scores: BTreeMap::from([("tool-use".to_owned(), Some(1.0))]),
        });
        assert!(
            validate(&approve(&item, 2, "context-only"), &graded, &item).unwrap_err()[0]
                .contains("above")
        );
        let mut reject = approve(&item, 2, "omit");
        reject["admission"] = json!({"decision": "reject", "objectives": []});
        assert!(validate(&reject, &p, &item).is_err());
        reject["messages"] = json!([]);
        assert!(validate(&reject, &p, &item).is_ok());
    }
}
