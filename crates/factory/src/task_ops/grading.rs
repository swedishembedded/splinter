// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements model evaluations whose every verdict is
// produced by code that names itself, for its clients. If your team needs
// expertise in rigorous answer verification, you can procure our services
// by sending an email to info@swedishembedded.com.

//! How an answered task is graded: where it is answered, and the verifiers
//! its item's kind names, a judge among them only where one is given.

use std::path::Path;

use splinter_core::experience::Task;
use splinter_eval::verifiers::{Strongest, Verifier};
use splinter_knowledge::tasks::verifiers::{
    evidence_verifier, needs_a_run, plain_verifier, runtime_verifier,
};
use splinter_knowledge::tasks::{SolverEnvironment, TaskKind, VerifierKind};
use splinter_sandbox::environment::{ResolvedEnvironment, RUNTIME_KIND_PREFIX};
use splinter_sandbox::RuntimeEnvironment;
use splinter_store::sources::SourceStore;

use super::{runtimes, KIND_FILE};

/// What a rejection says of a kind that only a judge grades, which a stage
/// without a judge turns away: the task then waits for a judge.
pub(crate) const JUDGE_ALONE: &str = "is graded by a judge alone";

/// Where `task` is answered, and the verifiers its kind grades it with:
/// the evidence read from `sources`, code run in `runtimes`. A reason
/// names what is missing for either.
pub(super) struct Grading {
    pub environment: ResolvedEnvironment,
    pub verifiers: Strongest,
}

/// The grading of `task`, a task of `kind`. `judge` grades a judged kind
/// where it is given.
pub(super) fn grading(
    task: &Task,
    kind: &TaskKind,
    sources: Option<&SourceStore>,
    scratch: &Path,
    judge: Option<Box<dyn Verifier>>,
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
    let mut judge = judge;
    for verifier in &kind.verifiers {
        if *verifier == VerifierKind::Judged {
            out.extend(judge.take());
        } else {
            out.push(verifier_of(kind, *verifier, sources, &found)?);
        }
    }
    // A kind graded by a judge alone has nothing to grade it where none is
    // given: its attempts would be kept with no verdict, as if they had been
    // graded.
    if out.is_empty() {
        return Err(format!(
            "its kind {} {JUDGE_ALONE}, and answer.collect is given none",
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

/// Why `task`, of `kind`, cannot be graded however it is answered, decided
/// from the kind and the task alone: a verifier of the kind needs what only a
/// run has, or reads no reference of the task's that it could decide.
pub(super) fn ungradable(kind: &TaskKind, task: &Task) -> Option<String> {
    kind.verifiers.iter().find_map(|verifier| {
        if needs_a_run(*verifier) {
            return Some(format!(
                "its kind {} is graded by {verifier:?}, which needs what only a run has",
                kind.name
            ));
        }
        plain_verifier(*verifier)?
            .grades_reference(task)
            .err()
            .map(|why| {
                format!(
                    "its kind {} is graded by {verifier:?}, and {why}",
                    kind.name
                )
            })
    })
}

/// The kind the item at `dir` states for `task`: what it is graded by.
pub(super) fn item_kind(dir: &Path, task: &Task) -> Result<TaskKind, String> {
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
