// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements model-driven task generation that turns
// any source into verifiable training tasks, for its clients. If your team
// needs expertise in synthetic task generation or verifier design, you can
// procure our services by sending an email to info@swedishembedded.com.

//! The generator: a source part's sections shown to a generator model,
//! closed-book, and its proposals admitted by code.
//!
//! The model is asked through a [`TaskProposer`] - a typed call with no
//! tools in the adapter that runs it - bounded by a deadline and an optional output-token
//! budget that cover every attempt: the kind's brief and rules are the
//! call's task, followed by [`Reply`]'s schema as the reply's shape
//! (shown in the prompt, since a local model cannot be constrained to
//! it), and its input the source's identity ([`SourceIdentity`]) and the
//! sections. sven reads the reply as that shape and sends one that is not
//! back for correction, up to `repairs` times; a reply still malformed
//! after that is rejected whole.
//!
//! The identity is shown because a question is only worth training on when
//! it names what it is about: the sections of a window often never say
//! which product or document they belong to, and "what baud rate does the
//! console run at?" has a different answer for every board.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Instant;

use futures::stream::{self, StreamExt, TryStreamExt};

use serde::Serialize;
use splinter_core::digest::Digest;
use splinter_core::experience::ExperienceError;
use splinter_core::source::{Origin, PartRef, SourceId};
use splinter_eval::verifiers::mutation::MutationPolicy;
use splinter_sandbox::RuntimeEnvironment;
use splinter_store::error::StoreError;
use splinter_store::sources::SourceStore;

use super::admit::{Admission, Proposal, Refusal};
use super::corrections::write_corrections;
use super::kind::{KindError, Material, SolverEnvironment, TaskKind};
use super::propose::{ProposalRequest, ProposeError, Proposed, TaskProposer};
use super::reply::{Reply, REPLY_EXAMPLE};
use super::{CallOutcome, CallRecord, GenerationPolicy, GenerationReport, Rejection, GENERATOR};
use crate::sections::{sections, title, Section};

/// The name of the typed call a generator model is sent.
pub const GENERATION_METHOD: &str = "generate_tasks";

/// The role the generator model is given.
const ROLE: &str = "You write training tasks from source material, exactly as briefed.";

/// What the generator model is shown: what the source is, and the
/// sections, by position.
#[derive(Serialize)]
pub(super) struct Sections<'a> {
    source: &'a SourceIdentity,
    sections: Vec<ShownSection<'a>>,
}

/// What a source is, as far as it records it: the names a task's subject
/// may come from when the sections do not name one.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct SourceIdentity {
    /// `document`, `repository` or `command`.
    pub kind: &'static str,
    /// A document's file name, a repository's directory name, or the
    /// command line that was run.
    pub name: String,
    /// The part the sections are from: a file's path in the source, or an
    /// output stream.
    pub part: String,
    /// The part's title: its first Markdown heading, when it has one.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub title: Option<String>,
    /// The version the source records: a repository's commit.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub version: Option<String>,
    /// Who wrote the source, when the generation is told: a person whose
    /// letters never say who signed them. A question about the author names
    /// a subject the source gives.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub author: Option<String>,
}

impl SourceIdentity {
    /// `origin`'s identity for its part `part`, whose text is `text` of
    /// media type `media_type`.
    #[must_use]
    pub fn of(origin: &Origin, part: &str, text: &str, media_type: &str) -> Self {
        let file_name = |path: &str| {
            std::path::Path::new(path)
                .file_name()
                .map_or_else(|| path.to_string(), |n| n.to_string_lossy().into_owned())
        };
        let (name, version) = match origin {
            Origin::Document { path } => (file_name(path), None),
            Origin::Repository { path, revision, .. } => (
                file_name(path),
                revision.as_ref().and_then(|r| r.commit.clone()),
            ),
            Origin::Command { argv, .. } => (argv.join(" "), None),
            Origin::Session {
                session_id, agent, ..
            } => (session_id.clone().unwrap_or_else(|| agent.clone()), None),
        };
        Self {
            kind: origin.kind(),
            name,
            part: part.to_string(),
            title: title(text, media_type),
            version,
            author: None,
        }
    }

    /// The identity in one line: the name, the part when it is not the
    /// name, and the version (`manual.md`, `` `tool --help` stdout ``,
    /// `quark-q1 guide/manual.md at 3f2a9c1`).
    #[must_use]
    pub fn label(&self) -> String {
        let mut label = match self.kind {
            "command" => format!("`{}`", self.name),
            _ => self.name.clone(),
        };
        if self.part != self.name {
            label.push(' ');
            label.push_str(&self.part);
        }
        if let Some(version) = &self.version {
            label.push_str(" at ");
            label.push_str(version);
        }
        label
    }

    /// Every name the identity holds: the author's among them.
    pub(crate) fn names(&self) -> impl Iterator<Item = &str> {
        [Some(self.name.as_str()), Some(self.part.as_str())]
            .into_iter()
            .chain([
                self.title.as_deref(),
                self.version.as_deref(),
                self.author.as_deref(),
            ])
            .flatten()
    }
}

#[derive(Serialize)]
struct ShownSection<'a> {
    position: usize,
    text: &'a str,
}

/// One text part of a stored source, split into the sections a generator
/// model is shown.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SourceText {
    pub(crate) part: PartRef,
    pub(crate) identity: SourceIdentity,
    pub(crate) content: Digest,
    pub(crate) text: String,
    pub(crate) sections: Vec<Section>,
}

impl SourceText {
    /// Part `part` of source `source`, read verified from `store` and split
    /// by [`sections`] at its media type.
    pub fn load(store: &SourceStore, source: &SourceId, part: &str) -> Result<Self, GenerateError> {
        let stored = store.get_source(source)?;
        let found = stored.part(part).ok_or_else(|| {
            GenerateError::Store(StoreError::UnknownPart {
                source_id: source.clone(),
                part: part.to_string(),
            })
        })?;
        let bytes = store.read_blob(&found.content)?;
        let text = String::from_utf8(bytes).map_err(|_| GenerateError::NotText {
            source_id: source.clone(),
            part: part.to_string(),
        })?;
        let split = sections(&text, &found.media_type);
        Ok(Self {
            part: PartRef {
                source: source.clone(),
                name: part.to_string(),
            },
            identity: SourceIdentity::of(&stored.origin, part, &text, &found.media_type),
            content: found.content.clone(),
            text,
            sections: split,
        })
    }

    /// The same text, known to be written by `author`: the generator is told,
    /// and a task may name the author as its subject.
    #[must_use]
    pub fn by(mut self, author: &str) -> Self {
        let author = author.trim();
        self.identity.author = (!author.is_empty()).then(|| author.to_string());
        self
    }

    /// The same text under the title its document states, over the first
    /// heading it may have.
    #[must_use]
    pub fn titled(mut self, title: &str) -> Self {
        let title = title.trim();
        if !title.is_empty() {
            self.identity.title = Some(title.to_string());
        }
        self
    }

    /// Only the sections at `positions` (in the order given), so a batch
    /// can cover part of a large source; refused for a position past the
    /// last section.
    pub fn select(mut self, positions: &[usize]) -> Result<Self, GenerateError> {
        let mut chosen = Vec::with_capacity(positions.len());
        for &position in positions {
            let section = self
                .sections
                .get(position)
                .ok_or(GenerateError::NoSection {
                    position,
                    sections: self.sections.len(),
                })?;
            chosen.push(section.clone());
        }
        self.sections = chosen;
        Ok(self)
    }

    /// The part the text is.
    #[must_use]
    pub fn part(&self) -> &PartRef {
        &self.part
    }

    /// What the source is, as the generator model is shown it.
    #[must_use]
    pub fn identity(&self) -> &SourceIdentity {
        &self.identity
    }

    /// The sections the model is shown, by position.
    #[must_use]
    pub fn sections(&self) -> &[Section] {
        &self.sections
    }

    /// The text of the section at `position`.
    pub fn section_text(&self, position: usize) -> Option<&str> {
        self.sections.get(position)?.text(&self.text)
    }
}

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
}

/// Generates tasks from sources with a generator model; see the module
/// documentation.
#[derive(Clone)]
pub struct ModelTaskGenerator {
    pub(super) model: Arc<dyn TaskProposer>,
    pub(super) store: SourceStore,
    runtimes: Vec<RuntimeEnvironment>,
    pub(super) policy: GenerationPolicy,
    pub(super) mutation: MutationPolicy,
    /// The model's context, when known: a request is sized to it.
    pub(super) context_tokens: Option<u32>,
}

impl ModelTaskGenerator {
    /// A generator on `model`, known by its identity (the string an
    /// experience's provenance records for that model), resolving evidence
    /// through `store`, with the default policies and no runtime.
    #[must_use]
    pub fn new(model: Arc<dyn TaskProposer>, store: SourceStore) -> Self {
        Self {
            model,
            store,
            runtimes: Vec::new(),
            policy: GenerationPolicy::default(),
            mutation: MutationPolicy::default(),
            context_tokens: None,
        }
    }

    /// The runtimes code kinds run in: checks, generated tests and shown
    /// code are run only here.
    #[must_use]
    pub fn with_runtimes(mut self, runtimes: Vec<RuntimeEnvironment>) -> Self {
        self.runtimes = runtimes;
        self
    }

    /// The generation parameters.
    #[must_use]
    pub fn with_policy(mut self, policy: GenerationPolicy) -> Self {
        self.policy = policy;
        self
    }

    /// How generated tests are validated by mutation.
    #[must_use]
    pub fn with_mutation(mut self, mutation: MutationPolicy) -> Self {
        self.mutation = mutation;
        self
    }

    /// The name admitted tasks record as their generator.
    #[must_use]
    pub fn generator_name(&self) -> String {
        format!("{GENERATOR}:{}", self.model.identity())
    }

    /// One batch: a request per entry of `kinds`, each for tasks of that
    /// kind from `source`'s sections, and every proposal admitted or
    /// rejected. The requests run in order; admission runs on a blocking
    /// thread, since it runs code.
    pub async fn generate(
        &self,
        source: &SourceText,
        kinds: &[&TaskKind],
    ) -> Result<GenerationReport, GenerateError> {
        self.generate_avoiding(source, kinds, &BTreeMap::new(), &[])
            .await
    }

    /// [`ModelTaskGenerator::generate`], each kind's brief carrying the
    /// correction ([`Rejection::advice`]) for the reasons `avoid` names for it:
    /// what its earlier proposals were refused for. A kind that keeps getting
    /// one thing wrong is told, and not asked the same way again. `written`
    /// are instructions already written for this material: each brief lists
    /// the most recent ones (see [`MAX_LISTED_INSTRUCTIONS`]) as tasks not to
    /// repeat, since a model that is asked again does not remember its answer.
    pub async fn generate_avoiding(
        &self,
        source: &SourceText,
        kinds: &[&TaskKind],
        avoid: &BTreeMap<String, Vec<Rejection>>,
        written: &[String],
    ) -> Result<GenerationReport, GenerateError> {
        self.policy.validate()?;
        match self.context_tokens {
            Some(context) if !source.sections.is_empty() => {
                self.fitted(source, kinds, context as usize)?
                    .0
                    .generate_fitted(source, kinds, avoid, written)
                    .await
            }
            _ => self.generate_fitted(source, kinds, avoid, written).await,
        }
    }

    /// [`Self::generate_avoiding`] with the policy as it is.
    async fn generate_fitted(
        &self,
        source: &SourceText,
        kinds: &[&TaskKind],
        avoid: &BTreeMap<String, Vec<Rejection>>,
        written: &[String],
    ) -> Result<GenerationReport, GenerateError> {
        if self.model.identity().trim().is_empty() {
            return Err(GenerateError::Parameter {
                name: "identity",
                reason: "the generator model needs an identity".into(),
            });
        }
        if source.sections.is_empty() {
            return Err(GenerateError::NoSections);
        }
        let shown = shown(source);
        let mut asks = Vec::with_capacity(kinds.len());
        for kind in kinds {
            kind.validate()?;
            if !kind.model_proposable() {
                return Err(KindError {
                    kind: kind.name.clone(),
                    reason: "its tasks are built by code from a repository; a model is not \
                             asked to propose them"
                        .into(),
                }
                .into());
            }
            let runtime = self.runtime_for(kind)?;
            let refused = avoid.get(&kind.name).map_or(&[][..], Vec::as_slice);
            let brief = brief(
                kind,
                self.policy.tasks_per_request,
                refused,
                source.identity.author.as_deref(),
                written,
            );
            asks.push((*kind, runtime, brief));
        }
        // `buffered` yields the answers in the order of the kinds, so what is
        // admitted does not depend on which request the model finished first.
        let answered: Vec<_> = stream::iter(asks)
            .map(|(kind, runtime, brief)| {
                let shown = &shown;
                async move {
                    let started = Instant::now();
                    let reply = self
                        .request(
                            GENERATION_METHOD,
                            &brief,
                            shown,
                            Some(kind),
                            self.policy.tasks_per_request,
                        )
                        .await?;
                    let text = prompt_text(&brief, shown);
                    let call = CallRecord {
                        kind: kind.name.clone(),
                        prompt: Digest::of(text.as_bytes()),
                        prompt_bytes: text.len(),
                        elapsed: started.elapsed(),
                        outcome: match &reply {
                            Ok(reply) => CallOutcome::Replied {
                                candidates: reply.tasks.len(),
                            },
                            Err((rejection, _)) => CallOutcome::Declined {
                                rejection: *rejection,
                            },
                        },
                    };
                    Ok::<_, GenerateError>((kind, runtime, call, reply))
                }
            })
            .buffered(self.policy.requests_in_flight)
            .try_collect()
            .await?;
        let mut proposals = Vec::with_capacity(answered.len());
        let mut calls = Vec::with_capacity(answered.len());
        for (kind, runtime, call, reply) in answered {
            proposals.push(Proposal {
                kind: kind.clone(),
                runtime,
                prompt: call.prompt.clone(),
                reply,
            });
            calls.push(call);
        }
        let admission = Admission {
            store: self.store.clone(),
            policy: self.policy,
            mutation: self.mutation,
            generator: self.generator_name(),
        };
        let source = source.clone();
        let mut report =
            tokio::task::spawn_blocking(move || admission.admit(&source, proposals)).await??;
        report.calls = calls;
        Ok(report)
    }

    /// The offered runtime `kind` runs its code in, if it runs any.
    fn runtime_for(&self, kind: &TaskKind) -> Result<Option<RuntimeEnvironment>, GenerateError> {
        let runs_code = kind.answer.is_computed()
            || kind.environment == SolverEnvironment::Runtime
            || kind.requires.iter().any(|m| {
                matches!(
                    m,
                    Material::Checks | Material::Tests | Material::ChecksOrTests
                )
            });
        let Some(name) = kind.runtime.as_deref().filter(|_| runs_code) else {
            return Ok(None);
        };
        self.runtimes
            .iter()
            .find(|env| env.runtime().spec.name == name)
            .cloned()
            .map(Some)
            .ok_or_else(|| GenerateError::RuntimeNotOffered {
                kind: kind.name.clone(),
                runtime: name.to_string(),
            })
    }

    /// The model's reply to `brief` over `shown`, asked as the typed call
    /// `method`: the tasks it proposed, or why there are none - no reply
    /// before a bound stopped the call, or a reply still malformed after
    /// correction.
    pub(super) async fn request<I: Serialize + ?Sized>(
        &self,
        method: &str,
        brief: &str,
        shown: &I,
        kind: Option<&TaskKind>,
        count: usize,
    ) -> Result<Result<Reply, Refusal>, GenerateError> {
        let input = serde_json::to_value(shown).unwrap_or_else(|e| {
            // Integers and strings always serialize.
            unreachable!("sections serialize: {e}")
        });
        let request = ProposalRequest {
            method,
            brief,
            role: ROLE,
            input,
            kind: kind.map(|k| k.name.as_str()),
            runtime: kind.and_then(|k| k.runtime.as_deref()),
            count,
            deadline: self.policy.deadline,
            max_output_tokens: Some(self.policy.reply_cap()),
            repairs: self.policy.repairs,
        };
        Ok(match self.model.propose(&request).await? {
            Proposed::Replied(reply) => Ok(reply),
            Proposed::Declined { rejection, detail } => Err((rejection, detail)),
        })
    }
}

/// The identity and sections of `source`, by position, as the model is
/// shown them.
pub(super) fn shown(source: &SourceText) -> Sections<'_> {
    Sections {
        source: &source.identity,
        sections: (0..source.sections.len())
            .map(|position| ShownSection {
                position,
                text: source.section_text(position).unwrap_or_default(),
            })
            .collect(),
    }
}

/// The digest of what one request showed the model: the brief and its
/// input (the source's identity and the sections, or the task to vary).
pub(super) fn prompt_digest<I: Serialize + ?Sized>(brief: &str, shown: &I) -> Digest {
    Digest::of(prompt_text(brief, shown).as_bytes())
}

/// Everything one request showed the model, as one text.
pub(super) fn prompt_text<I: Serialize + ?Sized>(brief: &str, shown: &I) -> String {
    let sections = serde_json::to_string(shown).unwrap_or_else(|e| {
        // Integers and strings always serialize.
        unreachable!("sections serialize: {e}")
    });
    format!("{brief}\n{sections}")
}

/// The most instructions a brief lists as already written, newest kept: the
/// model needs the recent ones to steer away from, and every one listed costs
/// prompt tokens on each request of a small context.
pub const MAX_LISTED_INSTRUCTIONS: usize = 12;

/// The most characters of one listed instruction: enough to tell what it
/// asks, short enough that a long program in an instruction does not fill the
/// prompt.
pub const MAX_LISTED_CHARS: usize = 240;

/// `instruction` on one line, cut to [`MAX_LISTED_CHARS`].
fn listed(instruction: &str) -> String {
    let line = instruction.split_whitespace().collect::<Vec<_>>().join(" ");
    if line.chars().count() <= MAX_LISTED_CHARS {
        return line;
    }
    let cut: String = line.chars().take(MAX_LISTED_CHARS).collect();
    format!("{cut}...")
}

/// The brief for tasks of `kind`: the kind's own brief and the rules every
/// task is held to, with the name of the sections' `author` when it is
/// known, since a generator that has no name for the writer calls them "the
/// writer", which no instruction may. The sections are the call's input; the
/// reply's shape is its return type. The corrections for `refused` are
/// bounded (see [`super::MAX_CORRECTIONS`]).
pub(super) fn brief(
    kind: &TaskKind,
    count: usize,
    refused: &[Rejection],
    author: Option<&str>,
    written: &[String],
) -> String {
    let runtime = kind.runtime.as_deref().unwrap_or("-");
    let brief = kind
        .brief
        .replace("{count}", &count.to_string())
        .replace("{runtime}", runtime);
    let mut rules = vec![
        format!("Write at most {count} tasks."),
        "Each instruction is everything the student sees: it must stand on its own. Never \
         refer to the sections, a passage, a document, a letter, \"the author\", \"the writer\" \
         or any text the student is not shown: name the people, places and matters themselves. \
         Do not copy long runs of the sections into it."
            .to_string(),
        "Cite the evidence for each task: the position of each section the answer comes from."
            .to_string(),
    ];
    if let Some(author) = author {
        rules.push(format!(
            "The sections were written by {author}: say that name wherever the writer is \
             meant, never \"the writer\", \"the author\" or \"he\"."
        ));
    }
    if kind.names_subject() {
        rules.push(
            "Every instruction names its subject: the specific person, place, event, matter, \
             product, document, tool, component or version it is about, by a proper name or a \
             distinctive phrase the sections or the `source` use for it (its author's name \
             included) - never a generic word \
             such as \"letter\", \"text\", \"document\" or \"the writer\". Put that name in \
             `subject`, written exactly as the instruction writes it. Someone who has never \
             seen the source must get exactly one answer: a question whose answer would differ \
             for another person, matter, product or version is wrong."
                .to_string(),
        );
    }
    if kind.min_sections > 1 {
        rules.push(format!(
            "Each task must cite at least {} different sections.",
            kind.min_sections
        ));
    }
    if kind.shows_material {
        rules.push(
            "Put the material the task is about in `material` and write the instruction as the \
             question alone: the material is shown below it, so do not repeat it."
                .into(),
        );
    } else {
        rules.push("Leave `material` null.".into());
    }
    for material in &kind.requires {
        rules.push(match material {
            Material::Hints => "Give at least one hint in `hints`.".to_string(),
            Material::Checks => format!(
                "Give at least one check in `checks`: {runtime} code appended to the answer's \
                 code that exits 0 (or prints `stdout`) only when the answer is correct."
            ),
            Material::Tests => format!(
                "Give at least one test in `tests`: {runtime} code appended to the answer's \
                 code that exits 0 only when the answer is correct, and fails on small mistakes."
            ),
            Material::ChecksOrTests => format!(
                "Give at least one check in `checks` or test in `tests`: {runtime} code \
                 appended to the answer's code that exits 0 only when the answer is correct."
            ),
        });
    }
    let mut out = format!(
        "You write training tasks of the kind {:?}.\n\n{brief}\n\nRules:\n",
        kind.name
    );
    for rule in rules {
        out.push_str("- ");
        out.push_str(&rule);
        out.push('\n');
    }
    write_corrections(&mut out, refused);
    if !written.is_empty() {
        out.push_str(
            "\nThese tasks were already written. Write different ones: a different program or \
             question about other parts of the material, not the same task with renamed \
             variables or reworded:\n",
        );
        let first = written.len().saturating_sub(MAX_LISTED_INSTRUCTIONS);
        for instruction in &written[first..] {
            out.push_str("- ");
            out.push_str(&listed(instruction));
            out.push('\n');
        }
    }
    out.push_str("\nA reply looks like this:\n");
    out.push_str(REPLY_EXAMPLE);
    out.push('\n');
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tasks::Catalogue;

    /// A generator told who wrote the sections is told to name them, so it
    /// has a name where it would otherwise write "the writer".
    #[test]
    fn the_brief_names_the_author_where_the_writer_is_meant() {
        let kind = Catalogue::builtin().get("explain").unwrap().clone();
        let named = brief(&kind, 4, &[], Some("Thomas Jefferson"), &[]);
        assert!(
            named.contains("written by Thomas Jefferson: say that name"),
            "{named}"
        );
        let unnamed = brief(&kind, 4, &[], None, &[]);
        assert!(!unnamed.contains("written by"), "{unnamed}");
    }

    /// Instructions already written are listed so the model writes others,
    /// but only the newest few, each cut short, so the prompt stays small.
    #[test]
    fn the_brief_lists_a_bounded_number_of_short_instructions_already_written() {
        let kind = Catalogue::builtin().get("explain").unwrap().clone();
        let written: Vec<String> = (0..MAX_LISTED_INSTRUCTIONS + 3)
            .map(|i| format!("task {i} {}", "x".repeat(MAX_LISTED_CHARS * 2)))
            .collect();
        let brief = brief(&kind, 4, &[], None, &written);
        assert!(!brief.contains("- task 2 "), "{brief}");
        assert!(brief.contains("- task 3 "), "{brief}");
        assert!(brief.contains(&format!("- task {} ", written.len() - 1)));
        assert!(
            !brief.contains(&"x".repeat(MAX_LISTED_CHARS + 1)),
            "{brief}"
        );
        assert!(!super::brief(&kind, 4, &[], None, &[]).contains("already written"));
    }
}
