// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements pipelines that turn any body of documents
// into verified closed-book tasks, at the scale of a whole archive, for its
// clients. If your team needs expertise in task synthesis you can trust, you
// can procure our services by sending an email to info@swedishembedded.com.

//! `task.generate`: closed-book tasks a generator model proposes from
//! documents, admitted by code; see the module documentation of [`super`].
//!
//! The kinds are those of a catalogue file (`splinter.task-catalogue/v1`),
//! pinned in the lock like every file a stage names, so a changed catalogue
//! is a changed stage. Inside one document the sections are shown in windows
//! of at most `window_bytes` (and `sections_per_request` sections when a stage
//! says so), every window to every kind, a window being no more than the
//! generator model's context holds (a section longer than that is cut at
//! sentence ends); every request is timed in `calls.jsonl`; what a task cites is
//! resolved against the whole document, which the task's item holds. Across
//! documents, scale is `foreach`.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Duration;

use schemars::{schema_for, JsonSchema};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use splinter_agent::abort::Abort;
use splinter_agent::context::{context_window, is_context_refusal, FALLBACK_CONTEXT_TOKENS};
use splinter_agent::proposer::SvenProposer;
use splinter_agent::solve::Model;
use splinter_core::clock::SystemClock;
use splinter_core::factory::execution::Isolation;
use splinter_core::factory::items::{item_id, Item, ItemIndex, ITEMS_FILE};
use splinter_core::factory::operation::{
    ArtifactKind, OperationDescriptor, Reproducibility, OPERATION_SCHEMA,
};
use splinter_core::source::{CapturedSource, Origin, PartContent};
use splinter_core::terms::UsagePolicy;
use splinter_knowledge::corpus::{read, ItemTerms, TERMS_FILE, TEXT_FIELD};
use splinter_knowledge::tasks::catalogue_file::parse;
use splinter_knowledge::tasks::dedup::Seen;
use splinter_knowledge::tasks::{
    CallOutcome, CallRecord, Catalogue, GenerateError, GenerationPolicy, ModelTaskGenerator,
    Rejection, SourceText, TaskKind, DEFAULT_REASONING_TOKENS, LEAST_WINDOW_BYTES,
};

use super::window_queue::{record_unasked, unshown_parts, Pending, Window};
use super::{port, runtimes, source_store, write, KIND_FILE, SOURCES_DIR, TASK_FILE};
use crate::execute::{Call, Execute, Outcome};
use crate::judge_ops::STOPPED;
use crate::registry::OperationSpec;

/// `task.generate`.
pub const GENERATE: &str = "task.generate";

/// How many times a window a server refused for its size is shown again
/// over half the room before the document fails.
const MAX_REWINDOWS: usize = 4;

/// The catalogue a stage that names none generates from.
const STANDARD_CATALOGUE: &str = "std:catalogues/knowledge@1.yaml";

fn standard_catalogue() -> String {
    STANDARD_CATALOGUE.into()
}

/// `task.generate`'s parameters.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct GenerateParams {
    /// The catalogue file (`splinter.task-catalogue/v1`) the kinds are
    /// those of: a repository file, or a standard one (`std:PATH`).
    #[serde(default = "standard_catalogue")]
    pub catalogue: String,
    /// The task kinds asked for, by name in the catalogue; every kind of it
    /// a model can propose when this is not given.
    #[serde(default)]
    pub kinds: Option<Vec<String>>,
    /// The generator model's role.
    pub model: String,
    /// Output tokens one request may generate (otherwise what the tasks it
    /// asks for need, `tasks_per_request` times
    /// [`splinter_knowledge::tasks::REPLY_TOKENS_PER_TASK`], and no more than
    /// the context leaves); the reasoning of a model that thinks is allowed
    /// beside it ([`Self::reasoning_tokens`]).
    #[serde(default)]
    pub max_output_tokens: Option<u64>,
    /// Output tokens one request may spend reasoning, beside the answer's,
    /// when the generator's connection lets its model think (`--thinking`, or
    /// the connection's `thinking`); a model that does not think is given
    /// none. [`splinter_knowledge::tasks::DEFAULT_REASONING_TOKENS`]
    /// otherwise, and no more than the context leaves.
    #[serde(default)]
    pub reasoning_tokens: Option<u64>,
    /// How long one request may take, in seconds (the generator's default
    /// otherwise).
    #[serde(default)]
    pub deadline_seconds: Option<u64>,
    /// The most tasks one request asks for (the generator's default
    /// otherwise).
    #[serde(default)]
    pub tasks_per_request: Option<usize>,
    /// The most sections of a document one request shows; as many as fit
    /// the window's bytes otherwise. A longer document is shown window by
    /// window, and a window with fewer sections when the generator model's
    /// context holds no more.
    #[serde(default)]
    pub sections_per_request: Option<usize>,
    /// The most bytes of sections one request shows
    /// ([`splinter_knowledge::tasks::DEFAULT_WINDOW_BYTES`] otherwise): a
    /// short document is one window, whatever its sections.
    #[serde(default)]
    pub window_bytes: Option<usize>,
    /// The most windows asked of one document, each a request per kind; a
    /// document with more windows is sampled from its first to its last.
    /// Every window otherwise.
    #[serde(default)]
    pub max_requests: Option<usize>,
    /// How many of a window's requests (one per kind) may be with the model
    /// at once (the generator's default otherwise).
    #[serde(default)]
    pub requests_in_flight: Option<usize>,
}

/// The `task.generate` operation.
pub struct Generate;

fn generate_params(value: &Value) -> Result<GenerateParams, String> {
    serde_json::from_value(value.clone()).map_err(|e| e.to_string())
}

/// The kinds `p` asks of `catalogue`, in the order named (the catalogue's
/// order when none is named); why one cannot be.
fn chosen<'c>(p: &GenerateParams, catalogue: &'c Catalogue) -> Result<Vec<&'c TaskKind>, String> {
    let Some(names) = &p.kinds else {
        let all: Vec<&TaskKind> = catalogue.kinds().filter(|k| k.model_proposable()).collect();
        return if all.is_empty() {
            Err("holds no kind a model can propose".into())
        } else {
            Ok(all)
        };
    };
    if names.is_empty() {
        return Err("`kinds` names no task kind".into());
    }
    let mut kinds: Vec<&TaskKind> = Vec::new();
    let mut problems = Vec::new();
    for name in names {
        match catalogue.get(name) {
            None => problems.push(format!("no task kind {name:?} in the catalogue")),
            Some(kind) if !kind.model_proposable() => problems.push(format!(
                "task kind {name:?} is built by code, not proposed by a model"
            )),
            Some(kind) if !kinds.iter().any(|k| k.name == kind.name) => kinds.push(kind),
            Some(_) => {}
        }
    }
    if problems.is_empty() {
        Ok(kinds)
    } else {
        Err(problems.join("; "))
    }
}

impl OperationSpec for Generate {
    fn descriptor(&self) -> OperationDescriptor {
        OperationDescriptor {
            schema: OPERATION_SCHEMA.into(),
            name: GENERATE.into(),
            revision: 3,
            summary: "closed-book tasks a generator proposes from documents, admitted by code"
                .into(),
            inputs: vec![port("documents", ArtifactKind::Files, true)],
            outputs: vec![port("tasks", ArtifactKind::Files, false)],
            parameters: serde_json::to_value(schema_for!(GenerateParams)).unwrap_or(Value::Null),
            reproducibility: Reproducibility::Nondeterministic,
            isolation: Isolation::Any,
        }
    }

    fn check(&self, value: &Value) -> Result<(), String> {
        let p = generate_params(value)?;
        let nonzero = [
            ("sections_per_request", p.sections_per_request),
            ("max_requests", p.max_requests),
            ("requests_in_flight", p.requests_in_flight),
            ("tasks_per_request", p.tasks_per_request),
        ];
        if let Some((name, _)) = nonzero.iter().find(|(_, n)| *n == Some(0)) {
            return Err(format!("{name} is at least 1"));
        }
        match p.window_bytes {
            Some(bytes) if bytes < LEAST_WINDOW_BYTES => Err(format!(
                "window_bytes is at least {LEAST_WINDOW_BYTES}: a smaller window leaves a section \
                 next to no text beside its framing"
            )),
            _ => Ok(()),
        }
    }

    fn files(&self, value: &Value) -> Vec<String> {
        generate_params(value)
            .map(|p| vec![p.catalogue])
            .unwrap_or_default()
    }

    fn check_files(&self, value: &Value, files: &BTreeMap<String, String>) -> Vec<String> {
        let Ok(p) = generate_params(value) else {
            return Vec::new();
        };
        let Some(text) = files.get(&p.catalogue) else {
            return Vec::new();
        };
        let said = |why: String| format!("{}: {why}", p.catalogue);
        match parse(text) {
            Err(e) => e.0.into_iter().map(said).collect(),
            Ok(catalogue) => chosen(&p, &catalogue).err().map(said).into_iter().collect(),
        }
    }

    fn sends_document_text(&self) -> bool {
        true
    }

    fn model_roles(&self, value: &Value) -> Vec<String> {
        generate_params(value)
            .map(|p| vec![p.model])
            .unwrap_or_default()
    }

    fn executor(&self) -> Option<&dyn Execute> {
        Some(self)
    }
}

/// One request to the generator as `calls.jsonl` keeps it: what was asked of
/// which document, how large it was, how long it waited for the endpoint and then how long the
/// model took, and what came of it, so a run's throughput is read from the run.
fn call_record(document: &str, call: &CallRecord) -> Value {
    let outcome = match call.outcome {
        CallOutcome::Replied { candidates } => {
            json!({ "outcome": "replied", "candidates": candidates })
        }
        CallOutcome::Declined { rejection } => {
            json!({ "outcome": "declined", "reason": format!("{rejection:?}") })
        }
    };
    let mut record = json!({
        "document": document, "kind": call.kind, "prompt": call.prompt.to_string(),
        "prompt_bytes": call.prompt_bytes,
        "queued_ms": u64::try_from(call.queued.as_millis()).unwrap_or(u64::MAX),
        "elapsed_ms": u64::try_from(call.elapsed.as_millis()).unwrap_or(u64::MAX),
    });
    record.as_object_mut().into_iter().for_each(|fields| {
        fields.extend(outcome.as_object().cloned().unwrap_or_default());
    });
    record
}

/// The generator's policy as `p` states it.
fn policy_of(p: &GenerateParams, model: &Model) -> GenerationPolicy {
    let mut policy = GenerationPolicy::default();
    if let Some(tokens) = p.max_output_tokens {
        policy.max_output_tokens = Some(tokens);
    }
    if model.thinks() {
        policy.reasoning_tokens = p.reasoning_tokens.unwrap_or(DEFAULT_REASONING_TOKENS);
    }
    if let Some(seconds) = p.deadline_seconds {
        policy.deadline = Duration::from_secs(seconds);
    }
    if let Some(count) = p.tasks_per_request {
        policy.tasks_per_request = count;
    }
    if let Some(bytes) = p.window_bytes {
        policy.window_bytes = bytes;
    }
    // A model that batches is asked as many of a window's requests at once as
    // it decodes together, unless the stage says otherwise.
    if let Some(count) = p
        .requests_in_flight
        .or_else(|| model.declares_slots().then(|| model.slots()))
    {
        policy.requests_in_flight = count;
    }
    policy
}

impl Execute for Generate {
    fn implementation(&self) -> String {
        format!("{GENERATE} 5")
    }

    fn execute(&self, call: &Call<'_>) -> Result<Outcome, String> {
        call.abortable(|abort| generate(call, abort))
    }
}

/// The tasks of each document, asked of the model; its requests are dropped
/// where they wait once `abort` is set.
fn generate(call: &Call<'_>, abort: &Abort) -> Result<Outcome, String> {
    let p = generate_params(call.params)?;
    let model = call
        .models
        .get(&p.model)
        .ok_or_else(|| format!("model role {} is not bound", p.model))?;
    let text = call
        .files
        .get(&p.catalogue)
        .ok_or_else(|| format!("{} is not pinned", p.catalogue))?;
    let catalogue = parse(text).map_err(|e| format!("{}: {e}", p.catalogue))?;
    let kinds = chosen(&p, &catalogue).map_err(|e| format!("{}: {e}", p.catalogue))?;
    let state = crate::execute::scratch_in(&call.out).map_err(|e| e.to_string())?;
    let store = source_store(&state.path().join(SOURCES_DIR));
    let offered = runtimes(
        &state.path().join("sandbox"),
        kinds.iter().filter_map(|k| k.runtime.as_deref()),
    );
    let policy = policy_of(&p, model);
    let runtime = call.runtime.get()?;
    // The context the model's own gate refuses a request over: what the
    // provider knows, else what its server says now, else what a small
    // served model holds (a request over it is asked again over half the room
    // when the server refuses it).
    let context = runtime
        .block_on(context_window(&*model.provider()))
        .unwrap_or(FALLBACK_CONTEXT_TOKENS);
    let generator_for = |context: u32| {
        ModelTaskGenerator::new(Arc::new(SvenProposer::new(model.clone())), store.clone())
            .with_policy(policy)
            .with_runtimes(offered.clone())
            .with_context(Some(context))
    };
    let generator = generator_for(context);
    let mut found = Vec::new();
    for root in call.inputs.get("documents").into_iter().flatten() {
        found.extend(read(root, TEXT_FIELD).map_err(|e| e.to_string())?.documents);
    }
    let (mut items, mut rejected) = (Vec::new(), Vec::new());
    let mut calls: Vec<Value> = Vec::new();
    for found in found {
        let (document, media) = (found.path, found.media_type);
        let terms = ItemTerms {
            usage_policy: found.metadata.usage_policy.unwrap_or(UsagePolicy::Unknown),
        };
        let part = document.rsplit('/').next().unwrap_or(&document).to_owned();
        let captured = CapturedSource::new(
            Origin::Document {
                path: document.clone(),
            },
            vec![PartContent {
                name: part.clone(),
                media_type: media.into(),
                bytes: found.text.into_bytes(),
            }],
            &SystemClock,
        )
        .map_err(|e| format!("{document}: {e}"))?;
        let id = store.put_source(&captured).map_err(|e| e.to_string())?;
        let mut source = SourceText::load(&store, &id, &part).map_err(|e| e.to_string())?;
        if let Some(title) = &found.metadata.title {
            source = source.titled(title);
        }
        if let Some(author) = &found.metadata.author {
            source = source.by(author);
        }
        if source.sections().is_empty() {
            rejected.push(json!({ "document": document, "reason": "the text has no sections" }));
        }
        // What the document's earlier windows made: shown to the model
        // as tasks not to repeat, and held to by code.
        let mut written: Vec<String> = Vec::new();
        let mut seen = Seen::new(policy.shingle_words, policy.max_overlap);
        let per_request = p.sections_per_request.unwrap_or(usize::MAX);
        // The model's own window: a request over it is refused, so each
        // window is sized to what its context leaves for the sections.
        let shown_windows = generator
            .shown_windows(&source, &kinds, per_request, p.max_requests, Some(context))
            .map_err(|e| format!("{document}: {e}"))?;
        // The windows asked of the document, refused ones included, are what
        // `max_requests` bounds, however many splits a refusal makes.
        let (mut pending, unasked) = Pending::within(
            p.max_requests,
            shown_windows.into_iter().map(|shown| Window {
                shown,
                context,
                rewindowed: 0,
                kinds: kinds.clone(),
            }),
        );
        record_unasked(&mut rejected, &document, &unasked);
        // What each kind was refused for in the windows asked so far: the
        // next window's request carries the advice for it.
        let mut refused_before: BTreeMap<String, Vec<Rejection>> = BTreeMap::new();
        while let Some(window) = pending.next_window() {
            let Window {
                shown,
                context,
                rewindowed,
                kinds: asked_kinds,
            } = window;
            let asked = generator_for(context);
            let (report, refused) = match runtime
                .block_on(abort.guard(asked.generate_avoiding(
                    &shown,
                    &asked_kinds,
                    &refused_before,
                    &written,
                )))
                .map_err(|_| STOPPED.to_owned())?
            {
                Ok(report) => (report, None),
                // The context is less than it was taken to be: the kinds the
                // server refused for it are asked again over windows of half
                // the room, and the others keep the replies they were given.
                // A kind that failed for another reason (a timeout, a closed
                // connection) fails the document as that, not as a refusal.
                Err(GenerateError::Partial { failed, answered }) if rewindowed < MAX_REWINDOWS => {
                    if let Some((kind, error)) = failed
                        .iter()
                        .find(|(_, error)| !is_context_refusal(&format!("{error:#}")))
                    {
                        return Err(format!("{document}: {kind}: {error}"));
                    }
                    (*answered, Some(failed))
                }
                Err(e) => return Err(format!("{document}: {e}")),
            };
            if let Some(failed) = refused {
                let smaller = context / 2;
                let refused: Vec<&str> = failed.iter().map(|(kind, _)| kind.as_str()).collect();
                let error = failed.first().map(|(_, error)| error.to_string());
                let error = error.unwrap_or_default();
                let again: Vec<&TaskKind> = asked_kinds
                    .iter()
                    .copied()
                    .filter(|kind| refused.contains(&kind.name.as_str()))
                    .collect();
                // What the limit leaves once the windows already queued are
                // asked: a narrower window takes a request of that room.
                let remaining = pending.room();
                if remaining == Some(0) {
                    for kind in &again {
                        rejected.push(json!({
                            "document": document, "kind": kind.name, "reason": "Unasked",
                            "detail": "refused for the size of its window, and max_requests leaves no request to ask it over a narrower one",
                        }));
                    }
                } else {
                    let narrower = generator_for(smaller)
                        .shown_windows(&shown, &again, per_request, remaining, Some(smaller))
                        .map_err(|e| format!("{document}: {error}; over half the room: {e}"))?;
                    // The limit samples the narrower windows as it samples a
                    // document's: what they leave of the refused window is
                    // recorded for each kind that was refused.
                    for lost in unshown_parts(&shown, &narrower) {
                        for kind in &again {
                            rejected.push(json!({
                                "document": document, "kind": kind.name, "reason": "Unasked",
                                "detail": format!(
                                    "bytes {}..{} of the document were not shown again: max_requests left no request for a narrower window over them",
                                    lost.start, lost.end
                                ),
                            }));
                        }
                    }
                    let unasked = pending.split_front(narrower.into_iter().map(|shown| Window {
                        shown,
                        context: smaller,
                        rewindowed: rewindowed + 1,
                        kinds: again.clone(),
                    }));
                    record_unasked(&mut rejected, &document, &unasked);
                }
            }
            for rejection in &report.rejections {
                refused_before
                    .entry(rejection.kind.clone())
                    .or_default()
                    .push(rejection.reason);
            }
            calls.extend(report.calls.iter().map(|call| call_record(&document, call)));
            for rejection in &report.rejections {
                rejected.push(json!({
                    "document": document, "kind": rejection.kind, "index": rejection.index,
                    "reason": format!("{:?}", rejection.reason), "detail": rejection.detail,
                }));
            }
            for generated in report.admitted {
                let instruction = generated.task.instruction.clone();
                if seen.repeats(&instruction).is_some() {
                    rejected.push(json!({
                        "document": document, "kind": generated.task.task.kind,
                        "reason": "Repeat",
                        "detail": "repeats a task admitted from another window of the document",
                    }));
                    continue;
                }
                seen.admit(&instruction);
                written.push(instruction);
                // Named by its content alone: the same task is the same item,
                // and the document that holds it is named by whatever
                // flattens the collections of several.
                let id = generated.task.task.id.hex()[..16].to_owned();
                if !item_id(&id) {
                    return Err(format!("{document}: a task cannot be named {id:?}"));
                }
                let kind = catalogue
                    .get(&generated.task.task.kind)
                    .ok_or_else(|| format!("{document}: no kind {}", generated.task.task.kind))?;
                let dir = call.out.join(&id);
                std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
                write(&dir.join(TASK_FILE), &generated.task)?;
                write(&dir.join(KIND_FILE), kind)?;
                write(&dir.join(TERMS_FILE), &terms)?;
                source_store(&dir.join(SOURCES_DIR))
                    .put_source(&captured)
                    .map_err(|e| e.to_string())?;
                items.push(Item {
                    path: id.clone(),
                    id,
                });
            }
        }
    }
    for (file, records) in [("rejected.jsonl", &rejected), ("calls.jsonl", &calls)] {
        let lines: Vec<String> = records.iter().map(Value::to_string).collect();
        std::fs::write(call.out.join(file), lines.join("\n") + "\n").map_err(|e| e.to_string())?;
    }
    let index = ItemIndex::new(items, Vec::new()).map_err(|e| e.to_string())?;
    write(&call.out.join(ITEMS_FILE), &index)?;
    Ok(Outcome::Produced)
}
