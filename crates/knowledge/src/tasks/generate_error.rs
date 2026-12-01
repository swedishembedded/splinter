// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements task generation that tells a client why a
// batch of tasks could not be made, for its clients. If your team needs
// expertise in running synthetic data pipelines on modest hardware, you can
// procure our services by sending an email to info@swedishembedded.com.

//! Why a batch of tasks could not be generated.

use splinter_core::digest::Digest;
use splinter_core::experience::ExperienceError;
use splinter_core::source::SourceId;
use splinter_store::error::StoreError;

use super::kind::KindError;
use super::propose::ProposeError;

/// Why a batch could not be generated. A model's bad proposal is a
/// [`super::Rejection`] in the report, never an error.
#[derive(Debug, thiserror::Error)]
pub enum GenerateError {
    /// A generation parameter is out of range.
    #[error("invalid generation parameter {name}: {reason}")]
    Parameter {
        /// The parameter.
        name: &'static str,
        /// Why it is refused.
        reason: String,
    },
    /// A kind is not consistent.
    #[error(transparent)]
    Kind(#[from] KindError),
    /// A kind runs code in a runtime the generator was not offered.
    #[error("task kind {kind:?} needs runtime {runtime:?}, which the generator was not offered")]
    RuntimeNotOffered {
        /// The kind.
        kind: String,
        /// The runtime it names.
        runtime: String,
    },
    /// A task cannot be varied; see [`super::can_vary`].
    #[error("task {task} cannot be varied: {reason}")]
    NotVaryable {
        /// The task.
        task: Digest,
        /// Why not.
        reason: &'static str,
    },
    /// The source part is not UTF-8 text.
    #[error("part {part:?} of {source_id} is not UTF-8 text")]
    NotText {
        /// The source.
        source_id: SourceId,
        /// The part.
        part: String,
    },
    /// A section position past the last section.
    #[error("no section at position {position}; the text has {sections}")]
    NoSection {
        /// The position asked for.
        position: usize,
        /// Sections the text has.
        sections: usize,
    },
    /// The text has no sections to generate from.
    #[error("the text has no sections")]
    NoSections,
    /// The model's context cannot hold the brief, a window of any size and
    /// the reply.
    #[error(
        "the generator model's context ({context_tokens} tokens) is too small for a request: \
         the brief, the reply's schema and the reply of one task need about {needed_tokens}; \
         serve the model with a longer context"
    )]
    ContextTooSmall {
        /// The context the model has.
        context_tokens: usize,
        /// About what the smallest request needs.
        needed_tokens: usize,
    },
    /// The source store failed.
    #[error(transparent)]
    Store(#[from] StoreError),
    /// The request task could not be built.
    #[error(transparent)]
    Task(#[from] ExperienceError),
    /// The generator model could not be run.
    #[error("the generator model could not run: {0}")]
    Model(#[from] ProposeError),
    /// A sandbox or verifier failed while admitting a task.
    #[error("admitting a task failed: {0}")]
    Admission(#[from] splinter_eval::verifiers::VerifyError),
    /// The sandbox could not run a task's material.
    #[error("running a task's material failed: {0}")]
    Runtime(#[from] splinter_sandbox::SandboxError),
    /// The blocking admission step did not complete.
    #[error("the admission step did not complete: {0}")]
    Join(#[from] tokio::task::JoinError),
    /// The requests of some kinds failed while the others were answered:
    /// what those admitted is kept, so that a caller that can ask the failed
    /// kinds again (over a narrower window, say) asks only them.
    #[error("{}", first_failure(.failed))]
    Partial {
        /// The kinds whose requests failed, each with why, in the order of
        /// the kinds.
        failed: Vec<(String, GenerateError)>,
        /// What the kinds that were answered produced.
        answered: Box<super::GenerationReport>,
    },
}

/// Why the first of `failed` failed.
fn first_failure(failed: &[(String, GenerateError)]) -> String {
    failed
        .first()
        .map_or_else(String::new, |(_, error)| error.to_string())
}
