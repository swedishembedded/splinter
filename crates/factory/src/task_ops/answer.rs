// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements model evaluations whose every verdict is
// produced by code that names itself, for its clients. If your team needs
// expertise in rigorous answer verification, you can procure our services
// by sending an email to info@swedishembedded.com.

//! `answer.collect`: a task answered closed-book in process and graded by
//! the verifiers of the kind its item states; see the module documentation
//! of [`super`].

use std::path::Path;
use std::time::Duration;

use schemars::{schema_for, JsonSchema};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use splinter_agent::solve::{solve, SolveOptions};
use splinter_core::clock::{Clock, SystemClock};
use splinter_core::experience::{Provenance, Task};
use splinter_core::factory::execution::Isolation;
use splinter_core::factory::operation::{
    ArtifactKind, OperationDescriptor, Reproducibility, OPERATION_SCHEMA,
};
use splinter_eval::verifiers::Strongest;
use splinter_eval::verifiers::Verifier;
use splinter_knowledge::tasks::verifiers::{evidence_verifier, plain_verifier, runtime_verifier};
use splinter_knowledge::tasks::{SolverEnvironment, TaskKind, VerifierKind};
use splinter_sandbox::environment::{ResolvedEnvironment, RUNTIME_KIND_PREFIX};
use splinter_sandbox::RuntimeEnvironment;
use splinter_store::sources::SourceStore;

use super::{port, runtime, runtimes, source_store, write, KIND_FILE, SOURCES_DIR, TASK_FILE};
use crate::execute::{Call, Execute, Outcome};
use crate::registry::OperationSpec;

/// `answer.collect`.
pub const ANSWER: &str = "answer.collect";

fn one() -> u32 {
    1
}
fn default_deadline() -> u64 {
    300
}

/// `answer.collect`'s parameters.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct AnswerParams {
    /// The answering model's role.
    pub model: String,
    /// Answers per task.
    #[serde(default = "one")]
    pub attempts: u32,
    /// How long one answer may take, in seconds.
    #[serde(default = "default_deadline")]
    pub deadline_seconds: u64,
}

/// The `answer.collect` operation.
pub struct Answer;

fn answer_params(value: &Value) -> Result<AnswerParams, String> {
    serde_json::from_value(value.clone()).map_err(|e| e.to_string())
}

impl OperationSpec for Answer {
    fn descriptor(&self) -> OperationDescriptor {
        OperationDescriptor {
            schema: OPERATION_SCHEMA.into(),
            name: ANSWER.into(),
            revision: 1,
            summary: "a closed-book task answered in process and graded by its kind's verifiers"
                .into(),
            inputs: vec![port("task", ArtifactKind::Files, false)],
            outputs: vec![port("answers", ArtifactKind::Files, false)],
            parameters: serde_json::to_value(schema_for!(AnswerParams)).unwrap_or(Value::Null),
            reproducibility: Reproducibility::Nondeterministic,
            isolation: Isolation::Any,
        }
    }

    fn check(&self, value: &Value) -> Result<(), String> {
        let p = answer_params(value)?;
        if p.attempts == 0 || p.deadline_seconds == 0 {
            return Err("needs at least one attempt and a deadline of 1 second".into());
        }
        Ok(())
    }

    fn sends_document_text(&self) -> bool {
        true
    }

    fn model_roles(&self, value: &Value) -> Vec<String> {
        answer_params(value)
            .map(|p| vec![p.model])
            .unwrap_or_default()
    }

    fn executor(&self) -> Option<&dyn Execute> {
        Some(self)
    }
}

/// Where `task` is answered, and the verifiers its kind grades it with:
/// the evidence read from `sources`, code run in `runtimes`. A reason
/// names what is missing for either.
struct Grading {
    environment: ResolvedEnvironment,
    verifiers: Strongest,
}

fn grading(
    task: &Task,
    kind: &TaskKind,
    sources: Option<&SourceStore>,
    scratch: &Path,
) -> Result<Grading, String> {
    let solved_in = task.environment.kind.strip_prefix(RUNTIME_KIND_PREFIX);
    let found = runtimes(
        scratch,
        kind.runtime.as_deref().into_iter().chain(solved_in),
    );
    let environment = match kind.environment {
        SolverEnvironment::ClosedBook => ResolvedEnvironment::ClosedBook,
        SolverEnvironment::Runtime => {
            let name = solved_in.ok_or("it names no runtime to be solved in")?;
            let env = found
                .iter()
                .find(|env| env.runtime().spec.name == name)
                .ok_or_else(|| format!("runtime {name} is not installed here"))?;
            ResolvedEnvironment::Runtime(env.clone())
        }
        SolverEnvironment::Workspace => {
            return Err(format!("its kind {} is solved in a workspace", kind.name))
        }
    };
    let mut out = Vec::new();
    for verifier in &kind.verifiers {
        // A judge grades only where one is given, as everywhere answers are
        // graded; none is given here.
        if *verifier != VerifierKind::Judged {
            out.push(verifier_of(kind, *verifier, sources, &found)?);
        }
    }
    // A kind graded by a judge alone has nothing here to grade it: its
    // attempts would be kept with no verdict, as if they had been graded.
    if out.is_empty() {
        return Err(format!(
            "its kind {} is graded by a judge alone, and answer.collect is given none",
            kind.name
        ));
    }
    Ok(Grading {
        environment,
        verifiers: Strongest::new(out),
    })
}

fn verifier_of(
    kind: &TaskKind,
    verifier: VerifierKind,
    sources: Option<&SourceStore>,
    runtimes: &[RuntimeEnvironment],
) -> Result<Box<dyn Verifier>, String> {
    let made = plain_verifier(verifier)
        .or_else(|| sources.and_then(|store| evidence_verifier(verifier, store)))
        .or_else(|| {
            (!runtimes.is_empty())
                .then(|| runtime_verifier(verifier, runtimes.to_vec()))
                .flatten()
        });
    made.ok_or_else(|| {
        let missing = match verifier {
            VerifierKind::Quotation | VerifierKind::Grounding => "the sources of its evidence",
            VerifierKind::Executable | VerifierKind::MutationValidated => "its runtime",
            _ => "what only a run has",
        };
        format!(
            "its kind {} is graded by {verifier:?}, which needs {missing}",
            kind.name
        )
    })
}

impl Execute for Answer {
    fn implementation(&self) -> String {
        format!("{ANSWER} 1")
    }

    fn execute(&self, call: &Call<'_>) -> Result<Outcome, String> {
        let p = answer_params(call.params)?;
        let model = call
            .models
            .get(&p.model)
            .ok_or_else(|| format!("model role {} is not bound", p.model))?;
        let dir = call
            .inputs
            .get("task")
            .and_then(|v| v.first())
            .ok_or("no task is bound")?;
        let task: Task = serde_json::from_str(
            &std::fs::read_to_string(dir.join(TASK_FILE)).map_err(|e| e.to_string())?,
        )
        .map_err(|e| e.to_string())?;
        let kind = match item_kind(dir, &task) {
            Ok(kind) => kind,
            Err(why) => return Ok(Outcome::Rejected(why)),
        };
        let stored = dir.join(SOURCES_DIR);
        let sources = stored.is_dir().then(|| source_store(&stored));
        if stored.is_dir() {
            // The answers keep the evidence they are graded against.
            crate::tree::link_tree(&stored, &call.out.join(SOURCES_DIR))
                .map_err(|e| e.to_string())?;
        }
        let scratch = tempfile::tempdir().map_err(|e| e.to_string())?;
        let grading = match grading(&task, &kind, sources.as_ref(), scratch.path()) {
            Ok(grading) => grading,
            Err(why) => return Ok(Outcome::Rejected(why)),
        };
        let runtime = runtime()?;
        for attempt in 0..p.attempts {
            let solution = runtime
                .block_on(solve(
                    &task,
                    &grading.environment,
                    model.provider.clone(),
                    SolveOptions::new(Duration::from_secs(p.deadline_seconds)),
                ))
                .map_err(|e| e.to_string())?;
            let provenance = Provenance {
                solver: model.identity.clone(),
                generator: None,
                policy: None,
                prompt_digests: Vec::new(),
                attempt: (p.attempts > 1).then_some(attempt),
                teacher: false,
                created_at: SystemClock.utc_now(),
            };
            let experience = solution
                .into_experience(task.clone(), provenance)
                .map_err(|e| e.to_string())?;
            let report = grading
                .verifiers
                .run(&task, &experience)
                .map_err(|e| e.to_string())?;
            write(
                &call.out.join(format!("experience-{attempt}.json")),
                &experience,
            )?;
            write(
                &call.out.join(format!("verdicts-{attempt}.json")),
                &report.annotations,
            )?;
        }
        Ok(Outcome::Produced)
    }
}

/// The kind the item at `dir` states for `task`: what it is graded by.
fn item_kind(dir: &Path, task: &Task) -> Result<TaskKind, String> {
    let path = dir.join(KIND_FILE);
    let text = std::fs::read_to_string(&path)
        .map_err(|e| format!("the task states no kind ({}: {e})", path.display()))?;
    let kind: TaskKind =
        serde_json::from_str(&text).map_err(|e| format!("{KIND_FILE} is not a task kind: {e}"))?;
    kind.validate().map_err(|e| e.to_string())?;
    if kind.name != task.task.kind {
        return Err(format!(
            "the task is of kind {:?}, and {KIND_FILE} states {:?}",
            task.task.kind, kind.name
        ));
    }
    Ok(kind)
}
