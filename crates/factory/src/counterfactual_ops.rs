// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements counterfactual agent trajectories made in
// batches over many recorded trajectories, resumed where they stopped, for
// its clients. If your team needs expertise in turning agent failures and
// detours into verified training data, you can procure our services by
// sending an email to info@swedishembedded.com.

//! The counterfactual operations, one trajectory per item (`foreach` over a
//! directory of `splinter.curation-item/v1` files), each committed as it
//! completes so a resumed run does none of them again:
//!
//! - `counterfactual.propose`: a model role asked which transformations
//!   would make the trajectory a better example; its answer checked
//!   ([`crate::transform_proposal::validate`]). The product holds
//!   `proposal.json` (a `splinter.counterfactual-proposal/v1`) and
//!   `call.json`. An answer that fails a check is still a proposal, with no
//!   transformation and the reasons, so it is never asked again.
//! - `counterfactual.apply`: a transformation that names no message (an
//!   alternative solution) applied to the trajectory. The product holds
//!   `derived.json` (the counterfactual) and `made.json` (who made it and
//!   why); a trajectory it cannot apply to rejects its item with the reason.

use std::time::Duration;

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use splinter_agent::schema_call::{SchemaCall, SchemaReply};
use splinter_core::factory::execution::Isolation;
use splinter_core::factory::operation::{ArtifactKind, OperationDescriptor, Port, Reproducibility};

use crate::curation::item::CurationItem;
use crate::curation_ops::TRAJECTORY_PORT;
use crate::execute::{write_json, Call, Execute, Outcome};
use crate::refine::derived::{DerivedTrajectory, SourceTrial};
use crate::refine::{Arity, TransformationKind};
use crate::registry::{params, Contract, OperationSpec};
use crate::transform_proposal::{self, TransformationProposal, PROPOSAL_SCHEMA};

/// `counterfactual.propose`.
pub const PROPOSE: &str = "counterfactual.propose";
/// `counterfactual.apply`.
pub const APPLY: &str = "counterfactual.apply";

fn default_deadline() -> u64 {
    300
}
fn default_repairs() -> u32 {
    2
}

/// `counterfactual.propose`'s parameters.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ProposeParams {
    /// The model role asked.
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

/// `counterfactual.apply`'s parameters.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ApplyParams {
    /// The transformation: one that names no message.
    pub transformation: TransformationKind,
    /// Why, recorded with every counterfactual made.
    pub reason: String,
    /// Who decided, recorded with every counterfactual made.
    pub author: String,
}

/// What a `counterfactual.apply` item records beside its counterfactual.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Made {
    /// Who decided.
    pub author: String,
    /// Why.
    pub reason: String,
}

/// Which of the two operations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CounterfactualOp {
    /// `counterfactual.propose`.
    Propose,
    /// `counterfactual.apply`.
    Apply,
}

impl CounterfactualOp {
    fn name(self) -> &'static str {
        match self {
            Self::Propose => PROPOSE,
            Self::Apply => APPLY,
        }
    }
}

impl OperationSpec for CounterfactualOp {
    fn descriptor(&self) -> OperationDescriptor {
        match self {
            Self::Propose => Contract {
                name: PROPOSE,
                revision: 1,
                summary: "counterfactual transformations of a trajectory proposed by a model, \
                          checked and kept as a proposal",
                inputs: vec![Port::new(TRAJECTORY_PORT, ArtifactKind::Files)],
                output: Port::new("proposal", ArtifactKind::Files),
                reproducibility: Reproducibility::Nondeterministic,
                isolation: Isolation::Any,
            }
            .describe::<ProposeParams>(),
            Self::Apply => Contract {
                name: APPLY,
                revision: 1,
                summary: "a transformation that names no message applied to a trajectory, kept \
                          as a counterfactual",
                inputs: vec![Port::new(TRAJECTORY_PORT, ArtifactKind::Files)],
                output: Port::new("counterfactual", ArtifactKind::Files),
                reproducibility: Reproducibility::Deterministic,
                isolation: Isolation::Any,
            }
            .describe::<ApplyParams>(),
        }
    }

    fn check(&self, value: &Value) -> Result<(), String> {
        match self {
            Self::Propose => {
                let p = params::<ProposeParams>(value)?;
                if p.deadline_seconds == 0 {
                    return Err("deadline_seconds is at least 1".into());
                }
            }
            Self::Apply => {
                let p = params::<ApplyParams>(value)?;
                if p.transformation.arity() != Arity::None {
                    return Err(format!(
                        "{} names messages; a batch applies only a transformation that names \
                         none (a model proposes the others)",
                        p.transformation
                    ));
                }
                if p.reason.trim().is_empty() || p.author.trim().is_empty() {
                    return Err("a batch states its reason and its author".into());
                }
            }
        }
        Ok(())
    }

    fn sends_document_text(&self) -> bool {
        *self == Self::Propose
    }

    fn model_roles(&self, value: &Value) -> Vec<String> {
        match self {
            Self::Propose => params::<ProposeParams>(value)
                .map(|p| vec![p.model])
                .unwrap_or_default(),
            Self::Apply => Vec::new(),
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
    serde_json::from_str(&text)
        .map_err(|e| format!("{}: not a trajectory item: {e}", path.display()))
}

impl Execute for CounterfactualOp {
    fn implementation(&self) -> String {
        format!("{} 1", self.name())
    }

    fn execute(&self, call: &Call<'_>) -> Result<Outcome, String> {
        let item = item_of(call)?;
        match self {
            Self::Propose => propose(call, &item),
            Self::Apply => apply(call, &item),
        }
    }
}

fn propose(call: &Call<'_>, item: &CurationItem) -> Result<Outcome, String> {
    let p = params::<ProposeParams>(call.params)?;
    let model = call
        .models
        .get(&p.model)
        .ok_or_else(|| format!("model role {} is not bound", p.model))?;
    let ran = SchemaCall {
        instruction: transform_proposal::instruction(),
        role: "You review recorded agent trajectories for a training-data curator. You answer \
               with structured data only."
            .into(),
        schema: transform_proposal::reply_schema(item),
        deadline: Duration::from_secs(p.deadline_seconds),
        max_output_tokens: p.max_output_tokens,
        repairs: p.repairs,
    }
    .run(model, &json!({ "trajectory": item.view() }))?;
    let (transformations, problems) = match ran.reply {
        SchemaReply::Answered(answer) => match transform_proposal::validate(&answer, item) {
            Ok(proposed) => (proposed, Vec::new()),
            Err(problems) => (Vec::new(), problems),
        },
        SchemaReply::Unanswered(why) => (Vec::new(), vec![why]),
    };
    let input = item.digest();
    let record = TransformationProposal {
        schema: PROPOSAL_SCHEMA.into(),
        id: TransformationProposal::identity(item.model.as_deref().unwrap_or_default(), &input),
        trace: item.trace.clone(),
        trial: item.trial.clone(),
        task: item.task.clone(),
        role: p.model.clone(),
        model: model.identity.clone(),
        input,
        transformations,
        problems,
        at: crate::curation::now(),
    };
    write_json(&call.out.join("proposal.json"), &record)?;
    write_json(
        &call.out.join("call.json"),
        &json!({
            "model": model.identity,
            "input_tokens": ran.spent.input_tokens,
            "output_tokens": ran.spent.output_tokens,
            "transient_retries": ran.transient_retries,
        }),
    )?;
    Ok(Outcome::Produced)
}

fn apply(call: &Call<'_>, item: &CurationItem) -> Result<Outcome, String> {
    let p = params::<ApplyParams>(call.params)?;
    let transformation = p.transformation.at(&[])?;
    let source = SourceTrial {
        run: item.trial.run.to_string_lossy().into_owned(),
        stage: item.trial.stage.clone(),
        slot: item.trial.slot.clone(),
        task: item.task.clone(),
        trace: item.trace.clone(),
    };
    match DerivedTrajectory::counterfactual(
        source,
        transformation,
        &p.reason,
        None,
        &item.trajectory,
    ) {
        Ok(derived) => {
            write_json(&call.out.join("derived.json"), &derived)?;
            write_json(
                &call.out.join("made.json"),
                &Made {
                    author: p.author,
                    reason: p.reason,
                },
            )?;
            Ok(Outcome::Produced)
        }
        Err(why) => Ok(Outcome::Rejected(why.join("; "))),
    }
}
