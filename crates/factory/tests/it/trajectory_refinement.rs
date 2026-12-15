// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements training data refined from agent
// trajectories one message at a time, with the original kept untouched and
// every decision recorded, for its clients. If your team needs expertise in
// curating agent trajectories for fine-tuning, you can procure our services
// by sending an email to info@swedishembedded.com.

//! Spec: a recorded trajectory is refined message by message without being
//! changed.
//!
//! * Every message has an identifier, the same on every read.
//! * A disposition changes the projected record and its loss mask as the
//!   disposition table says; supervising the request is refused.
//! * The preview of a trajectory is the line the dataset build writes for
//!   it, byte for byte.
//! * Committing makes a derived trajectory and leaves the recorded trace as
//!   it was.
//! * Omitting an action whose written file a later kept action reads is
//!   flagged as needing a replay; until one passes, the dataset leaves the
//!   record out by its evidence class.
//! * A changed annotation makes a new dataset; the earlier one is unchanged
//!   and still verifies.
//! * A replay runs the derived trajectory through the continuation in a run
//!   that keeps only the stages its tasks come from, and only
//!   the verifier's pass upgrades it to verified derived execution; a replay
//!   event the replay run does not back is not trusted.

use std::path::Path;

use splinter_factory::query::{self, Page};
use splinter_factory::refine::annotations::{self, Annotation, AnnotationEvent};
use splinter_factory::refine::causal::FindingKind;
use splinter_factory::refine::{EvidenceClass, Marking, MessageId};
use splinter_factory::resolve::resolve;
use splinter_factory::run::{fork, verify, Factory, Services};
use splinter_factory::trajectories::{
    self, annotate, commit, preview, replay, AnnotateRequest, CommitRequest, PreviewRequest,
    PreviewSettings, RefinementState, ReplayRequest, Subject, TrajectoryFilter, TrialName,
};

use crate::factory_run::{resolved, run};
use crate::fakes::{FakeBackend, FakeTrainer, Outcome};
use crate::repo::{connections, Repo, RECIPE, TRAINING};

const SLOT: &str = "local/train/001-first/0";
const PLAIN: &str = "with: { target: student, seed: 13 }";
const ANNOTATED: &str =
    "with: { target: student, seed: 13, annotations: annotations/messages.jsonl }";

struct Project {
    repo: Repo,
    recipe: String,
    backend: FakeBackend,
    trainer: FakeTrainer,
    first: tempfile::TempDir,
}

fn project() -> Project {
    let repo = Repo::new();
    let recipe = RECIPE[..RECIPE.find(TRAINING).unwrap()].to_owned();
    // Each task's trials are told apart by their instruction; a trace
    // recorded twice is one trajectory, refined once.
    let backend = FakeBackend {
        echo_instruction: true,
        ..FakeBackend::with(Outcome::Pass)
    };
    let trainer = FakeTrainer::default();
    let first = tempfile::tempdir().unwrap();
    run(&resolved(&repo, &recipe), first.path(), &backend, &trainer).unwrap();
    Project {
        repo,
        recipe,
        backend,
        trainer,
        first,
    }
}

impl Project {
    fn trial(&self) -> TrialName {
        TrialName {
            run: self.first.path().to_path_buf(),
            stage: "local".into(),
            slot: SLOT.into(),
        }
    }

    fn message(&self, step: u64) -> MessageId {
        let trace = query::trial(self.first.path(), "local", SLOT, None, Page::default())
            .unwrap()
            .trace
            .unwrap();
        trace
            .steps
            .items
            .iter()
            .find(|s| s.step_id == step)
            .unwrap()
            .message_id
            .clone()
    }

    fn annotate(&self, step: u64, disposition: Marking) {
        annotate(
            &self.repo.root,
            &AnnotateRequest {
                trial: self.trial(),
                messages: vec![self.message(step)],
                disposition,
                reason: "spec".into(),
                author: "reviewer".into(),
            },
        )
        .unwrap();
    }

    /// The dataset built in a fork of the first run by the recipe with
    /// `with` as its dataset's parameters.
    fn build(&self, with: &str) -> tempfile::TempDir {
        let dir = tempfile::tempdir().unwrap();
        fork(self.first.path(), dir.path()).unwrap();
        let recipe = self.recipe.replace(PLAIN, with);
        run(
            &resolved(&self.repo, &recipe),
            dir.path(),
            &self.backend,
            &self.trainer,
        )
        .unwrap();
        dir
    }

    fn preview(&self, subject: Subject) -> trajectories::Preview {
        self.preview_with(subject, &self.trainer)
    }

    fn preview_with(&self, subject: Subject, trainer: &FakeTrainer) -> trajectories::Preview {
        let resolved = resolved(&self.repo, &self.recipe);
        let settings = PreviewSettings::of_dataset(&resolved, "sft").unwrap();
        preview(
            &resolved,
            &self.repo.root,
            &PreviewRequest {
                trial: self.trial(),
                subject,
                settings,
            },
            Some(trainer),
        )
        .unwrap()
    }
}

/// The training line the dataset in `run` wrote for the trial of `SLOT`.
fn line_of(run: &Path) -> Option<String> {
    ["train.jsonl", "validation.jsonl"]
        .iter()
        .flat_map(|f| {
            std::fs::read_to_string(run.join("sft").join(f))
                .unwrap()
                .lines()
                .map(str::to_owned)
                .collect::<Vec<_>>()
        })
        .find(|l| {
            let v: serde_json::Value = serde_json::from_str(l).unwrap();
            v["metadata"]["trial"]["slot"] == SLOT && v["metadata"]["trial"]["pass"] == "local"
        })
}

fn exclusion_of(run: &Path) -> Option<String> {
    std::fs::read_to_string(run.join("sft/excluded.jsonl"))
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str::<serde_json::Value>(l).unwrap())
        .find(|e| e["slot"] == SLOT && e["pass"] == "local")
        .map(|e| e["reason"].as_str().unwrap().to_owned())
}

#[test]
fn every_message_has_an_identifier_that_holds_across_reads() {
    let p = project();
    let read = || {
        query::trial(p.first.path(), "local", SLOT, None, Page::default())
            .unwrap()
            .trace
            .unwrap()
    };
    let (a, b) = (read(), read());
    let ids: Vec<MessageId> = a.steps.items.iter().map(|s| s.message_id.clone()).collect();
    assert_eq!(
        ids,
        b.steps
            .items
            .iter()
            .map(|s| s.message_id.clone())
            .collect::<Vec<_>>()
    );
    for (step, id) in a.steps.items.iter().zip(&ids) {
        assert_eq!(id.trace, a.digest);
        assert_eq!(id.step, step.step_id);
        assert_eq!(id.to_string().parse::<MessageId>().unwrap(), *id);
    }
}

#[test]
fn a_refined_trajectory_previews_as_the_build_writes_it_and_never_changes_the_original() {
    let p = project();
    let trace_file = p.first.path().join("local").join(
        query::trial(p.first.path(), "local", SLOT, None, Page::default())
            .unwrap()
            .row
            .trial
            .trace
            .unwrap()
            .path,
    );
    let recorded = std::fs::read(&trace_file).unwrap();

    // Supervising the request is refused, with the reason.
    let refused = annotate(
        &p.repo.root,
        &AnnotateRequest {
            trial: p.trial(),
            messages: vec![p.message(1)],
            disposition: Marking::Supervise,
            reason: "no".into(),
            author: "reviewer".into(),
        },
    )
    .unwrap_err()
    .to_string();
    assert!(refused.contains("user message"), "{refused}");

    // Context only: the step's action leaves the loss, nothing else moves.
    let original = p.preview(Subject::Original);
    p.annotate(4, Marking::ContextOnly);
    let draft = p.preview(Subject::Draft);
    let mask_of = |preview: &trajectories::Preview, step: u64| {
        preview
            .messages
            .iter()
            .find(|m| {
                m.message_id.as_ref().is_some_and(|id| id.step == step) && m.role == "assistant"
            })
            .map(|m| m.supervised)
            .unwrap()
    };
    assert!(mask_of(&original, 4));
    // Each message carries what the record renders: its text and calls.
    let action = original
        .messages
        .iter()
        .find(|m| m.message_id.as_ref().is_some_and(|id| id.step == 4) && m.role == "assistant")
        .unwrap();
    assert!(
        !action.tool_calls.is_empty() || !action.content.is_empty(),
        "{action:?}"
    );
    assert!(action.tool_calls.iter().all(|c| !c.name.is_empty()));
    assert!(!mask_of(&draft, 4));
    assert!(mask_of(&draft, 2));
    assert_eq!(draft.loss_mask.len(), original.loss_mask.len());
    assert_eq!(draft.supervised_messages + 1, original.supervised_messages);
    assert_eq!(draft.validation.evidence, EvidenceClass::Original);
    let tokens = draft.tokens.unwrap();
    assert!(tokens.projected > 0 && tokens.original > 0);
    // The fake trainer counts no context and supervised tokens apart: absent, never 0.
    assert_eq!(tokens.supervised, None);
    // It renders no record either: the mask is the record's by message, and why.
    assert!(draft.rendered.is_none());
    assert!(
        draft
            .template_unavailable
            .as_deref()
            .is_some_and(|why| why.contains("renders no records")),
        "{:?}",
        draft.template_unavailable
    );
    // A trainer that renders gives the record as it trains on it: per token,
    // in the dataset's reasoning mode, the supervised runs the messages in the loss.
    let rendering = crate::fakes::FakeTrainer {
        renders: true,
        ..crate::fakes::FakeTrainer::default()
    };
    let rendered = p.preview_with(Subject::Draft, &rendering);
    let shown = rendered.rendered.as_ref().expect("the record rendered");
    let mask = shown.examples[0].loss_mask();
    let trained = mask.iter().filter(|t| **t).count() as u64;
    let counted = rendered.tokens.unwrap();
    assert_eq!(
        (trained, mask.len() as u64),
        (counted.supervised.unwrap(), counted.projected)
    );
    let runs = &shown.examples[0].segments;
    assert_eq!(
        runs.iter().filter(|r| r.trained).count(),
        rendered.supervised_messages,
        "{runs:?}"
    );
    assert_eq!(rendered.template_unavailable, None);
    assert_eq!(
        rendered.line, draft.line,
        "the same record line as the build"
    );
    assert_eq!(*rendering.rendered_thinking.lock().unwrap(), vec![false]);

    // Committed: a derived trajectory, the recorded trace untouched; the
    // build writes the line the preview showed, byte for byte.
    let first = commit(
        &p.repo.root,
        &CommitRequest {
            trial: p.trial(),
            edits: Vec::new(),
            author: "reviewer".into(),
        },
    )
    .unwrap();
    assert!(first.path.is_file());
    assert_eq!(std::fs::read(&trace_file).unwrap(), recorded);
    let built = p.build(ANNOTATED);
    let previewed = p.preview(Subject::Derived(first.id.clone()));
    assert_eq!(line_of(built.path()).unwrap(), previewed.line);
    assert_eq!(previewed.line, draft.line);
    let dataset_before = std::fs::read(built.path().join("sft/dataset.json")).unwrap();

    // A changed annotation: the action that wrote the file a later action
    // reads is omitted. The replay it needs has not run: the record is left
    // out by its evidence class, in a new dataset; the first is unchanged.
    p.annotate(2, Marking::Omit);
    let second = commit(
        &p.repo.root,
        &CommitRequest {
            trial: p.trial(),
            edits: Vec::new(),
            author: "reviewer".into(),
        },
    )
    .unwrap();
    assert_ne!(second.id, first.id);
    let omitted = p.preview(Subject::Derived(second.id.clone()));
    assert!(omitted.validation.causal.replay_required);
    assert!(
        omitted
            .validation
            .causal
            .findings
            .iter()
            .any(|f| f.kind == FindingKind::ReadsWrittenPath && f.step == 2 && f.later == Some(4)),
        "{:?}",
        omitted.validation.causal.findings
    );
    assert_eq!(
        omitted.validation.evidence,
        EvidenceClass::UnverifiedSynthetic
    );
    assert!(omitted.omitted_messages >= 2, "the action and its result");
    assert!(omitted.validation.structural.is_empty());
    // A replay is refused where it is not needed, and checked before it
    // runs where it is.
    let ask = |derived: &splinter_core::digest::Digest| ReplayRequest {
        derived: derived.clone(),
        out: p.repo.root.join("runs/replay-check"),
        model: None,
        // seed: nothing runs; the check reads no seed.
        seed: 1,
        author: "reviewer".into(),
        teacher: None,
    };
    let unneeded = trajectories::check_replay(&p.repo.root, &ask(&first.id))
        .unwrap_err()
        .to_string();
    assert!(unneeded.contains("needs no replay"), "{unneeded}");
    trajectories::check_replay(&p.repo.root, &ask(&second.id)).unwrap();
    assert!(!p.repo.root.join("runs/replay-check").exists());
    let rebuilt = p.build(ANNOTATED);
    assert_eq!(
        exclusion_of(rebuilt.path()).as_deref(),
        Some("not_admitted:unverified-synthetic")
    );
    assert_ne!(
        std::fs::read(rebuilt.path().join("sft/dataset.json")).unwrap(),
        dataset_before
    );
    assert_eq!(
        std::fs::read(built.path().join("sft/dataset.json")).unwrap(),
        dataset_before
    );
    assert!(verify(built.path()).unwrap().is_empty());
    assert_eq!(std::fs::read(&trace_file).unwrap(), recorded);

    // Admitted when the dataset says so, as previewed.
    let admitting = p.build(
        "with: { target: student, seed: 13, annotations: annotations/messages.jsonl, admit: [original, unverified-synthetic] }",
    );
    assert_eq!(line_of(admitting.path()).unwrap(), omitted.line);

    // A replay event its run does not back is not trusted.
    annotations::append(
        &trajectories::annotation_file(&p.repo.root),
        &AnnotationEvent::now(
            omitted.trace.clone(),
            Annotation::Replay {
                derived: second.id.clone(),
                run: "nowhere".into(),
                stage: "local-replay".into(),
                slot: SLOT.into(),
                replay_trace: None,
                passed: true,
                detail: "claimed".into(),
            },
            "forger",
        ),
    )
    .unwrap();
    assert_eq!(
        p.preview(Subject::Derived(second.id.clone()))
            .validation
            .evidence,
        EvidenceClass::UnverifiedSynthetic
    );

    // Replayed through the continuation and passed by the verifier: verified
    // derived execution, admitted by default.
    let out = tempfile::tempdir().unwrap();
    let replay_dir = out.path().join("replay");
    let services = || Services {
        withdrawals: None,
        backend: &p.backend,
        trainer: Some(&p.trainer),
        models: None,
        variables: None,
        online: None,
        build: splinter_core::build::BuildInfo::this_executable(),
    };
    // seed: the replay states its seed; the fake backend draws nothing from it.
    let replayed = replay(
        &p.repo.root,
        &ReplayRequest {
            derived: second.id.clone(),
            out: replay_dir.clone(),
            model: None,
            seed: 7,
            author: "reviewer".into(),
            teacher: None,
        },
        |root, text, _| resolve(root, text, connections()).map_err(|e| e.0.join("; ")),
        |resolved, dir| {
            Factory::open(resolved, dir, services(), "test")
                .and_then(|mut f| f.run())
                .map(|_| ())
                .map_err(|e| e.to_string())
        },
    )
    .unwrap();
    assert!(replayed.passed, "{}", replayed.detail);
    // The replay's recipe keeps only what its tasks come from: it builds
    // no dataset, trains and evaluates nothing.
    assert!(
        !replayed.recipe.contains("dataset.project"),
        "{}",
        replayed.recipe
    );
    let continued = p
        .backend
        .executed()
        .into_iter()
        .rfind(|s| s.slot.pass == replayed.stage)
        .unwrap();
    let continuation = continued.agent.continuation.unwrap();
    assert!(continuation.prompt.is_empty());
    let verified = p.preview(Subject::Derived(second.id.clone()));
    assert_eq!(verified.validation.evidence, EvidenceClass::VerifiedDerived);
    assert_eq!(verified.validation.replayed, Some(true));
    let admitted = p.build(ANNOTATED);
    assert_eq!(line_of(admitted.path()).unwrap(), verified.line);
    assert_eq!(std::fs::read(&trace_file).unwrap(), recorded);
}

/// Every recorded trajectory of the project's runs is listed with how it
/// was verified, the datasets that admitted it and where its refinement
/// stands; a filter keeps those whose fields match, and the listing pages.
#[test]
fn every_recorded_trajectory_is_listed_filtered_and_paged() {
    let p = project();
    let runs = [p.first.path().to_path_buf()];
    let list = |filter: &str, page: Page| {
        trajectories::list(
            &p.repo.root,
            &runs,
            "test-host",
            &filter.parse::<TrajectoryFilter>().unwrap(),
            page,
        )
        .unwrap()
    };
    let all = list("", Page::default());
    assert!(all.total > 1, "{all:#?}");
    assert!(all
        .items
        .iter()
        .all(|r| r.refinement == RefinementState::Original && r.verification == "passed"));
    assert!(
        all.items.iter().all(|r| r.datasets == ["sft"]),
        "{:#?}",
        all.items
    );

    p.annotate(4, Marking::ContextOnly);
    // Every trial that recorded the annotated trace is that trajectory.
    let drafted = list("refinement=draft", Page::default());
    assert!(
        drafted.items.iter().any(|r| r.slot() == SLOT),
        "{drafted:#?}"
    );
    assert!(drafted
        .items
        .iter()
        .all(|r| r.trial.task == "train/001-first"));
    assert_eq!(
        list("refinement=original", Page::default()).total,
        all.total - drafted.total
    );
    assert_eq!(
        list("task=train/ verification=passed", Page::default()).total,
        all.total
    );
    assert_eq!(list("verification=failed", Page::default()).total, 0);

    let first = list("", Page::new(0, 1).unwrap());
    assert_eq!(
        (first.items.len(), first.total, first.next),
        (1, all.total, Some(1))
    );
    assert!("colour=blue".parse::<TrajectoryFilter>().is_err());
}

/// A trajectory of an agent that brings its own model, run from a profile
/// (no model role on its stage), replays under the same profile: the
/// replay names no model, as its stage named none.
#[test]
fn a_trajectory_of_an_agent_with_its_own_model_replays_under_its_profile() {
    let repo = Repo::new();
    let truncated = RECIPE[..RECIPE.find(TRAINING).unwrap()].to_owned();
    let own_model =
        "    with:\n      agent: sven\n      args: [--config, presets/sven.yaml]\n      \
                     files: [presets/sven.yaml]\n      model: student\n";
    assert!(truncated.contains(own_model));
    let recipe = truncated
        .replace(own_model, "    with:\n      profile: own\n")
        .replace(
            "stages:\n",
            "agents:\n  own: { agent: sven, args: [--config, presets/sven.yaml], files: [presets/sven.yaml] }\nstages:\n",
        );
    let backend = FakeBackend {
        echo_instruction: true,
        ..FakeBackend::with(Outcome::Pass)
    };
    let trainer = FakeTrainer::default();
    let first = tempfile::tempdir().unwrap();
    run(&resolved(&repo, &recipe), first.path(), &backend, &trainer).unwrap();
    let p = Project {
        repo,
        recipe,
        backend,
        trainer,
        first,
    };
    p.annotate(2, Marking::Omit);
    let derived = commit(
        &p.repo.root,
        &CommitRequest {
            trial: p.trial(),
            edits: Vec::new(),
            author: "reviewer".into(),
        },
    )
    .unwrap();
    let out = tempfile::tempdir().unwrap();
    let services = || Services {
        withdrawals: None,
        backend: &p.backend,
        trainer: Some(&p.trainer),
        models: None,
        variables: None,
        online: None,
        build: splinter_core::build::BuildInfo::this_executable(),
    };
    // seed: the replay states its seed; the fake backend draws nothing from it.
    let replayed = replay(
        &p.repo.root,
        &ReplayRequest {
            derived: derived.id.clone(),
            out: out.path().join("replay"),
            model: None,
            seed: 7,
            author: "reviewer".into(),
            teacher: None,
        },
        |root, text, _| resolve(root, text, connections()).map_err(|e| e.0.join("; ")),
        |resolved, dir| {
            Factory::open(resolved, dir, services(), "test")
                .and_then(|mut f| f.run())
                .map(|_| ())
                .map_err(|e| e.to_string())
        },
    )
    .unwrap();
    assert!(replayed.passed, "{}", replayed.detail);
    let continued = p
        .backend
        .executed()
        .into_iter()
        .rfind(|s| s.slot.pass == replayed.stage)
        .unwrap();
    assert_eq!(continued.agent.name, "sven");
    assert!(continued.model.is_none(), "{:?}", continued.model);
    assert!(continued.agent.continuation.is_some());
}
