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
//! is a changed stage. Inside one document the sections are shown
//! `sections_per_request` at a time at most, every window to every kind, a
//! window being as many sections as the generator model's context holds
//! (a section longer than that is cut at sentence ends); what a task cites is
//! resolved against the whole document, which the task's item holds. Across
//! documents, scale is `foreach`.

use std::collections::{BTreeMap, VecDeque};
use std::ops::Range;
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
    Catalogue, GenerateError, GenerationPolicy, ModelTaskGenerator, SourceText, TaskKind,
    DEFAULT_REASONING_TOKENS, SECTIONS_PER_REQUEST,
};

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
    /// The most sections of a document one request shows (3 otherwise); a
    /// longer document is shown window by window, and a window with fewer
    /// when the generator model's context holds no more.
    #[serde(default)]
    pub sections_per_request: Option<usize>,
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
            revision: 2,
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
        match nonzero.iter().find(|(_, n)| *n == Some(0)) {
            Some((name, _)) => Err(format!("{name} is at least 1")),
            None => Ok(()),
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

/// A window of a document, and what is still to be asked of it.
struct Window<'k> {
    /// The sections it shows.
    shown: SourceText,
    /// The context it is sized to.
    context: u32,
    /// How many times it was shown again over less room.
    rewindowed: usize,
    /// The kinds still to be asked over it.
    kinds: Vec<&'k TaskKind>,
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
        format!("{GENERATE} 3")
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
        let per_request = p.sections_per_request.unwrap_or(SECTIONS_PER_REQUEST);
        // The model's own window: a request over it is refused, so each
        // window is sized to what its context leaves for the sections.
        let shown_windows = generator
            .shown_windows(&source, &kinds, per_request, p.max_requests, Some(context))
            .map_err(|e| format!("{document}: {e}"))?;
        // The windows asked of the document, refused ones included, are what
        // `max_requests` bounds, however many splits a refusal makes.
        let mut pending = Pending::within(
            p.max_requests,
            shown_windows.into_iter().map(|shown| Window {
                shown,
                context,
                rewindowed: 0,
                kinds: kinds.clone(),
            }),
        );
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
                    &BTreeMap::new(),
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
                    pending.split_front(narrower.into_iter().map(|shown| Window {
                        shown,
                        context: smaller,
                        rewindowed: rewindowed + 1,
                        kinds: again.clone(),
                    }));
                }
            }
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
    let lines: Vec<String> = rejected.iter().map(Value::to_string).collect();
    std::fs::write(call.out.join("rejected.jsonl"), lines.join("\n") + "\n")
        .map_err(|e| e.to_string())?;
    let index = ItemIndex::new(items, Vec::new()).map_err(|e| e.to_string())?;
    write(&call.out.join(ITEMS_FILE), &index)?;
    Ok(Outcome::Produced)
}

/// The windows of one document still to be asked, and how many were asked.
///
/// `max_requests` is held by construction: windows enter only through
/// [`Pending::within`] and [`Pending::split_front`], which take no more than
/// the room the limit leaves, so the windows asked and queued never outnumber
/// it and a queued window can always be asked.
struct Pending<'k> {
    queued: VecDeque<Window<'k>>,
    asked: usize,
    most: Option<usize>,
}

impl<'k> Pending<'k> {
    /// A queue of the first of `windows` that `most` allows; no limit takes
    /// them all.
    fn within(most: Option<usize>, windows: impl IntoIterator<Item = Window<'k>>) -> Self {
        let mut pending = Self {
            queued: VecDeque::new(),
            asked: 0,
            most,
        };
        pending
            .queued
            .extend(windows.into_iter().take(pending.room_or_all()));
        pending
    }

    /// How many more windows the limit leaves room to queue; none when there
    /// is no limit.
    fn room(&self) -> Option<usize> {
        self.most.map(|most| most - self.asked - self.queued.len())
    }

    fn room_or_all(&self) -> usize {
        self.room().unwrap_or(usize::MAX)
    }

    /// The next window to ask; it counts as asked.
    fn next_window(&mut self) -> Option<Window<'k>> {
        let window = self.queued.pop_front()?;
        self.asked += 1;
        Some(window)
    }

    /// `windows` queued ahead of the rest, in their order, as many as the
    /// limit leaves room for.
    fn split_front(&mut self, windows: impl IntoIterator<Item = Window<'k>>) {
        let taken: Vec<_> = windows.into_iter().take(self.room_or_all()).collect();
        for window in taken.into_iter().rev() {
            self.queued.push_front(window);
        }
    }
}

/// The byte ranges of `shown`'s sections that no section of `narrower` covers,
/// trimmed of the white space beside them and without the ranges that are
/// only white space: what the windows over a refused window never show.
fn unshown_parts(shown: &SourceText, narrower: &[SourceText]) -> Vec<Range<usize>> {
    let mut covered: Vec<Range<usize>> = narrower
        .iter()
        .flat_map(|window| window.sections().iter().map(|s| s.range.clone()))
        .collect();
    covered.sort_by_key(|r| r.start);
    let mut lost = Vec::new();
    for (position, section) in shown.sections().iter().enumerate() {
        let text = shown.section_text(position).unwrap_or_default();
        let mut gaps = Vec::new();
        let mut cursor = section.range.start;
        for range in covered
            .iter()
            .filter(|r| r.end > section.range.start && r.start < section.range.end)
        {
            if range.start > cursor {
                gaps.push(cursor..range.start);
            }
            cursor = cursor.max(range.end);
        }
        if cursor < section.range.end {
            gaps.push(cursor..section.range.end);
        }
        lost.extend(gaps.into_iter().filter_map(|gap| {
            let part = text.get(gap.start - section.range.start..gap.end - section.range.start)?;
            let lost = part.trim();
            // The bytes of the lost piece, not the white space beside it.
            let start = gap.start + (part.len() - part.trim_start().len());
            (!lost.is_empty()).then(|| start..start + lost.len())
        }));
    }
    lost
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use async_trait::async_trait;
    use splinter_core::clock::SystemClock;
    use splinter_knowledge::tasks::propose::{
        ProposalRequest, ProposeError, Proposed, TaskProposer,
    };
    use splinter_store::sources::SourceStore;

    use super::*;

    const DOCUMENT: &str = "# One\nfirst section\n\n# Two\nsecond section\n\n\
                            # Three\nthird section\n\n# Four\nfourth section\n\n\
                            # Five\nfifth section\n";

    fn shown_document() -> SourceText {
        let state = tempfile::tempdir().unwrap();
        source_of(&source_store(state.path()), DOCUMENT)
    }

    fn source_of(store: &SourceStore, text: &str) -> SourceText {
        let captured = CapturedSource::new(
            Origin::Document {
                path: "corpus/document.md".into(),
            },
            vec![PartContent {
                name: "document.md".into(),
                media_type: "text/markdown".into(),
                bytes: text.as_bytes().to_vec(),
            }],
            &SystemClock,
        )
        .unwrap();
        let id = store.put_source(&captured).unwrap();
        SourceText::load(store, &id, "document.md").unwrap()
    }

    /// A proposer that is never asked: windows are only drawn, not sent.
    struct Unasked;

    #[async_trait]
    impl TaskProposer for Unasked {
        fn identity(&self) -> &str {
            "unasked"
        }

        async fn propose(&self, _: &ProposalRequest<'_>) -> Result<Proposed, ProposeError> {
            Err(ProposeError("a window was sent".into()))
        }
    }

    fn bytes(ranges: impl IntoIterator<Item = Range<usize>>) -> BTreeSet<usize> {
        ranges.into_iter().flatten().collect()
    }

    /// What the windows over a refused window never show is exactly the bytes
    /// of its sections the narrower windows leave out: no recorded range
    /// reaches into a section a narrower window shows, and none leaves out a
    /// byte nobody shows again.
    #[test]
    fn the_unshown_parts_are_exactly_the_bytes_no_narrower_window_shows() {
        let shown = shown_document();
        assert_eq!(shown.sections().len(), 5);
        let narrower: Vec<SourceText> = [vec![0, 1], vec![3]]
            .into_iter()
            .map(|positions| shown.clone().select(&positions).unwrap())
            .collect();
        let covered = bytes(
            narrower
                .iter()
                .flat_map(|window| window.sections().iter().map(|s| s.range.clone())),
        );
        let lost = unshown_parts(&shown, &narrower);
        assert_eq!(lost.len(), 2, "sections two and four of five: {lost:?}");
        for range in &lost {
            assert!(
                bytes([range.clone()]).is_disjoint(&covered),
                "{range:?} reaches into a section a narrower window shows"
            );
        }
        let unshown = bytes(shown.sections().iter().map(|s| s.range.clone()))
            .difference(&covered)
            .copied()
            .collect();
        assert_eq!(bytes(lost), unshown);
    }

    /// A window over one long paragraph, cut again over half the room and
    /// sampled by a request limit, leaves its section partly shown: the
    /// range recorded as unshown is exactly the bytes of the section that no
    /// narrower piece covers, from the first non-blank byte after the shown
    /// piece to the last before the next.
    #[test]
    fn a_section_partly_shown_by_narrower_cut_windows_is_recorded_for_its_unshown_bytes() {
        let paragraph: String = (1..=900)
            .map(|k| format!("Station {k} logs its pump pressure every hour. "))
            .collect();
        let state = tempfile::tempdir().unwrap();
        let store = source_store(state.path());
        let source = source_of(&store, &paragraph);
        let catalogue = Catalogue::builtin();
        let kinds = [catalogue.get("recall").unwrap()];
        let generator = |context| {
            ModelTaskGenerator::new(Arc::new(Unasked), store.clone()).with_context(Some(context))
        };
        let (context, smaller) = (8000, 4000);
        let shown = generator(context)
            .shown_windows(&source, &kinds, 50, None, Some(context))
            .unwrap()
            .swap_remove(0);
        let all = generator(smaller)
            .shown_windows(&shown, &kinds, 50, None, Some(smaller))
            .unwrap();
        assert!(
            all.len() >= 3,
            "the window is cut into several: {}",
            all.len()
        );
        let piece = |window: &SourceText| window.sections()[0].range.clone();

        // The first narrower window only: everything after it is unshown.
        let first = generator(smaller)
            .shown_windows(&shown, &kinds, 50, Some(1), Some(smaller))
            .unwrap();
        assert_eq!(first.len(), 1);
        let tail = unshown_parts(&shown, &first);
        let section = shown.sections()[0].range.clone();
        let after = &paragraph[piece(&first[0]).end..section.end];
        let start = piece(&first[0]).end + (after.len() - after.trim_start().len());
        assert_eq!(tail.len(), 1, "{tail:?}");
        assert_eq!(tail[0], start..section.end);
        assert!(paragraph[tail[0].clone()].starts_with("Station "));

        // The first and the last: exactly what lies between them is unshown.
        let ends = generator(smaller)
            .shown_windows(&shown, &kinds, 50, Some(2), Some(smaller))
            .unwrap();
        assert_eq!(ends.len(), 2);
        let (head, last) = (piece(&ends[0]), piece(&ends[1]));
        let between = &paragraph[head.end..last.start];
        let start = head.end + (between.len() - between.trim_start().len());
        let middle = unshown_parts(&shown, &ends);
        assert_eq!(middle.len(), 1, "{middle:?}");
        assert_eq!(middle[0], start..start + between.trim().len());
    }

    fn windows(count: usize) -> Vec<Window<'static>> {
        let shown = shown_document();
        (0..count)
            .map(|_| Window {
                shown: shown.clone(),
                context: 1,
                rewindowed: 0,
                kinds: Vec::new(),
            })
            .collect()
    }

    /// However windows are offered, the windows asked never outnumber
    /// `max_requests`: the queue takes no more than the limit leaves room
    /// for, so nothing queued is ever left unasked and nothing needs a check
    /// at the point of asking.
    #[test]
    fn the_windows_asked_never_outnumber_the_request_limit() {
        let pending = Pending::within(Some(3), windows(5));
        assert_eq!(pending.room(), Some(0), "five offered, three taken");

        let mut pending = Pending::within(Some(4), windows(2));
        assert!(pending.next_window().is_some());
        assert_eq!(pending.room(), Some(2));
        pending.split_front(windows(5));
        assert_eq!((pending.queued.len(), pending.room()), (3, Some(0)));

        // Every window asked is refused and split in three: the limit ends it.
        let mut pending = Pending::within(Some(7), windows(1));
        while pending.next_window().is_some() {
            pending.split_front(windows(3));
            assert!(pending.asked + pending.queued.len() <= 7);
        }
        assert_eq!(pending.asked, 7);

        // Without a limit nothing is held back.
        let mut pending = Pending::within(None, windows(5));
        pending.split_front(windows(4));
        assert_eq!((pending.queued.len(), pending.room()), (9, None));
    }
}
