// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements verified practice tasks generated for any
// executable environment, without domain code, for its clients. If your team
// needs expertise in task generation for agent training, you can procure our
// services by sending an email to info@swedishembedded.com.

//! `practice.propose`: forward practice for an environment whose state is
//! files. Each task a model proposed whole - the request, the files it starts
//! with and the files it must leave (`{ "tasks": [...] }`, the agent products of
//! a proposal stage) - that passes its shape checks and whose request does not
//! quote its answer becomes a task manifest under `train/`, its reference
//! writing the expected files. That a task can be done at all is the next
//! stage's to show: `std:practice.forward@1` has the teacher attempt them and
//! keeps the ones an attempt solved.

use std::collections::{BTreeMap, BTreeSet};

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use splinter_core::factory::execution::Isolation;
use splinter_core::factory::operation::{ArtifactKind, OperationDescriptor, Port, Reproducibility};

use crate::execute::{Call, Execute, Outcome};
use crate::practice_ops::{
    answers, name_of, request_problem, shape_problem, write_json, write_refused, writes_target,
    FinalParams, ProposedOutcome, ReproduceParams, SIDE, TASK_SCHEMA,
};
use crate::registry::{params, Contract, OperationSpec};

/// The operation's name.
pub const PROPOSE: &str = "practice.propose";

fn forward_family() -> String {
    "forward".into()
}

/// The parameters of `practice.propose`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ProposeParams {
    /// The environment file every task runs in, relative to the repository.
    pub environment: String,
    /// The family of the tasks.
    #[serde(default = "forward_family")]
    pub family: String,
}

/// A task as a model proposed it.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct ProposedTask {
    title: String,
    instruction: String,
    files: BTreeMap<String, String>,
    expected: BTreeMap<String, String>,
}

/// `practice.propose`.
pub struct Propose;

impl OperationSpec for Propose {
    fn descriptor(&self) -> OperationDescriptor {
        Contract {
            name: PROPOSE,
            revision: 1,
            summary:
                "task manifests of the tasks a model proposed whole, their requests not quoting \
                their answers",
            inputs: vec![Port::new("proposals", ArtifactKind::Files).many()],
            output: Port::new("tasks", ArtifactKind::Files),
            reproducibility: Reproducibility::Deterministic,
            isolation: Isolation::Any,
        }
        .describe::<ProposeParams>()
    }

    fn check(&self, value: &Value) -> Result<(), String> {
        params::<ProposeParams>(value).map(|_| ())
    }

    fn executor(&self) -> Option<&dyn Execute> {
        Some(self)
    }
}

impl Execute for Propose {
    fn implementation(&self) -> String {
        format!("{PROPOSE} 1")
    }

    fn execute(&self, call: &Call<'_>) -> Result<Outcome, String> {
        let p: ProposeParams = params(call.params)?;
        // The bounds and the request checks outcome-first practice holds its tasks to.
        let shape: ReproduceParams = params(&json!({ "environment": p.environment }))?;
        let request: FinalParams = params(&json!({ "environment": p.environment }))?;
        let (mut kept, mut refused) = (BTreeSet::new(), Vec::new());
        for view in &call.inputs["proposals"] {
            for (item, answer) in answers(view)? {
                let listed = answer.get("tasks").and_then(Value::as_array);
                for (n, raw) in listed.into_iter().flatten().enumerate() {
                    let source = format!("{item}/{n}");
                    let task: ProposedTask = match params(raw) {
                        Ok(task) => task,
                        Err(why) => {
                            refused.push((source, format!("not a task: {why}")));
                            continue;
                        }
                    };
                    let outcome = ProposedOutcome {
                        title: task.title,
                        goal: task.instruction.clone(),
                        files: task.files,
                        target: task.expected,
                        notes: Vec::new(),
                        source: source.clone(),
                    };
                    let problem = shape_problem(&outcome, &shape)
                        .or_else(|| request_problem(&task.instruction, &outcome, &request));
                    if let Some(why) = problem {
                        refused.push((source, why));
                        continue;
                    }
                    let name = name_of(
                        "task",
                        &(&task.instruction, &outcome.files, &outcome.target),
                    );
                    if !kept.insert(name.clone()) {
                        refused.push((source, "the same task was proposed before".into()));
                        continue;
                    }
                    let manifest = json!({
                        "schema": TASK_SCHEMA,
                        "environment": p.environment,
                        "instruction": format!("{}\n", task.instruction.trim_end()),
                        "initial": { "files": outcome.files },
                        "expected": { "files": outcome.target },
                        "solution": { "script": writes_target(&outcome.files, &outcome.target) },
                        "family": p.family,
                        "metadata": { "title": outcome.title, "source": source },
                    });
                    write_json(&call.out.join(SIDE).join(format!("{name}.yaml")), &manifest)?;
                }
            }
        }
        write_refused(&call.out, &refused)?;
        if kept.is_empty() {
            return Ok(Outcome::Rejected(format!(
                "no proposed task could be a task; {} refused",
                refused.len()
            )));
        }
        Ok(Outcome::Produced)
    }
}
