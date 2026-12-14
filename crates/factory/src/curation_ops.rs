// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements semi-autonomous curation of agent
// trajectories, where a model proposes and a person decides only where the
// model was not measured good enough, for its clients. If your team needs
// expertise in curating training data at scale, you can procure our services
// by sending an email to info@swedishembedded.com.

//! The model's part of curation, one trajectory per item (`foreach` over a
//! directory of `splinter.curation-item/v1` files), each committed as it
//! completes so a resumed run asks again for none of them:
//!
//! - `curation.grade`: the grading policy's model criteria asked of the
//!   model role, its answer checked against the policy's output schema; the
//!   product holds `grade.json` (a `splinter.grade/v1` with the verifier
//!   and code criteria beside the model's) and `call.json`. An answer never
//!   corrected into the schema rejects the item.
//! - `curation.propose`: a decision asked of the curation policy's model
//!   role, shown the policy's brief and the examples file; the product
//!   holds `proposal.json` (a `splinter.curation-proposal/v1`) and
//!   `call.json`. An answer that fails a check is still a proposal, with no
//!   decision and the reasons, so it is routed to a person and never asked
//!   again.
//!
//! Both are given the item, the policy and the examples as pinned files, so
//! a changed policy or example set is a changed stage.

use std::collections::BTreeMap;
use std::time::Duration;

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use splinter_agent::schema_call::{SchemaCall, SchemaReply};
use splinter_agent::solve::Model;
use splinter_core::factory::execution::Isolation;
use splinter_core::factory::operation::{ArtifactKind, OperationDescriptor, Port, Reproducibility};

use crate::curation::examples::{self, ExampleInput};
use crate::curation::grading::{Grade, Grader, GradingPolicy, GRADE_SCHEMA};
use crate::curation::item::CurationItem;
use crate::curation::policy::CurationPolicy;
use crate::curation::proposal::{self, Proposal, PROPOSAL_SCHEMA};
use crate::execute::{write_json, Call, Execute, Outcome};
use crate::registry::{params, Contract, OperationSpec};

/// `curation.grade`.
pub const GRADE: &str = "curation.grade";
/// `curation.propose`.
pub const PROPOSE: &str = "curation.propose";

/// The item's input port.
pub const TRAJECTORY_PORT: &str = "trajectory";

fn default_deadline() -> u64 {
    300
}
fn default_repairs() -> u32 {
    2
}

/// The parameters both operations take.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CurationParams {
    /// The policy file (YAML), relative to the task repository: a grading
    /// policy for `curation.grade`, a curation policy for
    /// `curation.propose`.
    pub policy: String,
    /// The examples file (`curation.propose`): one example input per JSON
    /// line, relative to the task repository.
    #[serde(default)]
    pub examples: Option<String>,
    /// The model role; the policy's own.
    pub model: String,
    /// How long one call may take, every correction included, in seconds.
    #[serde(default = "default_deadline")]
    pub deadline_seconds: u64,
    /// Output tokens one call may generate.
    #[serde(default)]
    pub max_output_tokens: Option<u64>,
    /// Replies outside the schema sent back for correction.
    #[serde(default = "default_repairs")]
    pub repairs: u32,
}

/// Which of the two operations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CurationOp {
    /// `curation.grade`.
    Grade,
    /// `curation.propose`.
    Propose,
}

impl CurationOp {
    fn name(self) -> &'static str {
        match self {
            Self::Grade => GRADE,
            Self::Propose => PROPOSE,
        }
    }

    /// The role the policy text `text` names, or why it is not this
    /// operation's policy.
    fn policy_role(self, text: &str) -> Result<Option<String>, Vec<String>> {
        match self {
            Self::Grade => GradingPolicy::parse(text).map(|p| p.model),
            Self::Propose => CurationPolicy::parse(text).map(|p| Some(p.model)),
        }
    }
}

impl OperationSpec for CurationOp {
    fn descriptor(&self) -> OperationDescriptor {
        let (summary, output) = match self {
            Self::Grade => (
                "a trajectory graded by a grading policy's criteria, its model's answer checked against the policy's schema",
                "grade",
            ),
            Self::Propose => (
                "a curation decision proposed for a trajectory by a policy's decision model, checked and kept as a proposal",
                "proposal",
            ),
        };
        Contract {
            name: self.name(),
            revision: 1,
            summary,
            inputs: vec![Port::new(TRAJECTORY_PORT, ArtifactKind::Files)],
            output: Port::new(output, ArtifactKind::Files),
            reproducibility: Reproducibility::Nondeterministic,
            isolation: Isolation::Any,
        }
        .describe::<CurationParams>()
    }

    fn check(&self, value: &Value) -> Result<(), String> {
        let p = params::<CurationParams>(value)?;
        if p.deadline_seconds == 0 {
            return Err("deadline_seconds is at least 1".into());
        }
        if *self == Self::Propose && p.examples.is_none() {
            return Err("curation.propose names its examples file".into());
        }
        Ok(())
    }

    fn sends_document_text(&self) -> bool {
        true
    }

    fn model_roles(&self, value: &Value) -> Vec<String> {
        params::<CurationParams>(value)
            .map(|p| vec![p.model])
            .unwrap_or_default()
    }

    fn files(&self, value: &Value) -> Vec<String> {
        params::<CurationParams>(value)
            .map(|p| std::iter::once(p.policy).chain(p.examples).collect())
            .unwrap_or_default()
    }

    fn check_files(&self, value: &Value, files: &BTreeMap<String, String>) -> Vec<String> {
        let Ok(p) = params::<CurationParams>(value) else {
            return Vec::new();
        };
        let Some(text) = files.get(&p.policy) else {
            return Vec::new();
        };
        match self.policy_role(text) {
            Err(problems) => problems
                .into_iter()
                .map(|why| format!("{}: {why}", p.policy))
                .collect(),
            Ok(role) if role.as_deref() != Some(p.model.as_str()) => vec![format!(
                "{}: the policy's model role is {}, the stage's {}",
                p.policy,
                role.unwrap_or_else(|| "none".into()),
                p.model
            )],
            Ok(_) => Vec::new(),
        }
    }

    fn executor(&self) -> Option<&dyn Execute> {
        Some(self)
    }
}

/// The item a call computes.
fn item_of(call: &Call<'_>) -> Result<CurationItem, String> {
    let paths = call
        .inputs
        .get(TRAJECTORY_PORT)
        .ok_or("no trajectory is bound")?;
    let [path] = paths.as_slice() else {
        return Err(format!("one trajectory per call, not {}", paths.len()));
    };
    let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    serde_json::from_str(&text).map_err(|e| format!("{}: not a curation item: {e}", path.display()))
}

/// What a call came to: the value, or why the model gave none.
struct Asked {
    answer: Result<Value, String>,
    record: Value,
}

fn ask(
    p: &CurationParams,
    model: &Model,
    instruction: String,
    schema: Value,
    input: &Value,
) -> Result<Asked, String> {
    let ran = SchemaCall {
        instruction,
        role: "You judge recorded agent trajectories for a training-data curator. You answer \
               with structured data only."
            .into(),
        schema,
        deadline: Duration::from_secs(p.deadline_seconds),
        max_output_tokens: p.max_output_tokens,
        repairs: p.repairs,
    }
    .run(model, input)?;
    Ok(Asked {
        answer: match ran.reply {
            SchemaReply::Answered(value) => Ok(value),
            SchemaReply::Unanswered(why) => Err(why),
        },
        record: json!({
            "model": model.identity,
            "input_tokens": ran.spent.input_tokens,
            "output_tokens": ran.spent.output_tokens,
            "transient_retries": ran.transient_retries,
        }),
    })
}

impl Execute for CurationOp {
    fn implementation(&self) -> String {
        format!("{} 1", self.name())
    }

    fn execute(&self, call: &Call<'_>) -> Result<Outcome, String> {
        let p = params::<CurationParams>(call.params)?;
        let model = call
            .models
            .get(&p.model)
            .ok_or_else(|| format!("model role {} is not bound", p.model))?;
        let file = |path: &str| {
            call.files
                .get(path)
                .ok_or_else(|| format!("{path} is not pinned"))
        };
        let item = item_of(call)?;
        match self {
            Self::Grade => grade(call, &p, model, &item, file(&p.policy)?),
            Self::Propose => {
                let examples_path = p.examples.clone().ok_or("no examples file")?;
                propose(
                    call,
                    &p,
                    model,
                    &item,
                    file(&p.policy)?,
                    file(&examples_path)?,
                )
            }
        }
    }
}

fn grade(
    call: &Call<'_>,
    p: &CurationParams,
    model: &Model,
    item: &CurationItem,
    policy_text: &str,
) -> Result<Outcome, String> {
    let policy = GradingPolicy::parse(policy_text).map_err(|e| e.join("; "))?;
    let input = json!({ "trajectory": item.view() });
    let asked = ask(p, model, policy.brief(), policy.output_schema(), &input)?;
    let answer = match asked.answer {
        Ok(answer) => answer,
        Err(why) => return Ok(Outcome::Rejected(why)),
    };
    let mut scores = policy.code_scores(item);
    match policy.model_scores(&answer) {
        Ok(model_scores) => scores.extend(model_scores),
        Err(problems) => return Ok(Outcome::Rejected(problems.join("; "))),
    }
    let grade = Grade {
        schema: GRADE_SCHEMA.into(),
        trace: item.trace.clone(),
        trial: item.trial.clone(),
        policy: policy.reference(),
        grader: Grader::Model {
            role: p.model.clone(),
            model: model.identity.clone(),
        },
        input: item.digest(),
        scores,
        at: crate::curation::now(),
    };
    write_json(&call.out.join("grade.json"), &grade)?;
    write_json(&call.out.join("call.json"), &asked.record)?;
    Ok(Outcome::Produced)
}

fn propose(
    call: &Call<'_>,
    p: &CurationParams,
    model: &Model,
    item: &CurationItem,
    policy_text: &str,
    examples_text: &str,
) -> Result<Outcome, String> {
    let policy = CurationPolicy::parse(policy_text).map_err(|e| e.join("; "))?;
    let shown: Vec<ExampleInput> = examples_text
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(serde_json::from_str)
        .collect::<Result<_, _>>()
        .map_err(|e| format!("the examples file: {e}"))?;
    // The examples come first, the trajectory to decide last.
    let input = json!({
        "examples": shown.iter().map(|e| json!({"trajectory": e.view, "decision": e.decision})).collect::<Vec<_>>(),
        "trajectory": item.view(),
    });
    let instruction = format!(
        "{}\n\nThe examples are trajectories a person decided, with their decisions; decide the \
         trajectory the way the person would.",
        policy.brief()
    );
    let schema = proposal::decision_schema(&policy, item);
    let asked = ask(p, model, instruction, schema, &input)?;
    let (decision, problems) = match asked.answer {
        Ok(answer) => match proposal::validate(&answer, &policy, item) {
            Ok(decision) => (Some(decision), Vec::new()),
            Err(problems) => (None, problems),
        },
        Err(why) => (None, vec![why]),
    };
    let policy_ref = policy.reference();
    let examples = examples::digest(&shown);
    let input_digest = item.digest();
    let record = Proposal {
        schema: PROPOSAL_SCHEMA.into(),
        id: Proposal::identity(&policy_ref.digest, &examples, &input_digest),
        trace: item.trace.clone(),
        trial: item.trial.clone(),
        task: item.task.clone(),
        index: item.index,
        attempt: item.attempt,
        policy: policy_ref,
        examples,
        input: input_digest,
        binding: item.model.clone().unwrap_or_default(),
        role: p.model.clone(),
        model: model.identity.clone(),
        decision,
        problems,
        at: crate::curation::now(),
    };
    write_json(&call.out.join("proposal.json"), &record)?;
    write_json(&call.out.join("call.json"), &asked.record)?;
    Ok(Outcome::Produced)
}
