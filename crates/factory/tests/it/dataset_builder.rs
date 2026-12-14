// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements reproducible training datasets curated
// across many agent runs, each snapshot immutable and checked before it is
// trusted, for its clients. If your team needs expertise in building
// auditable fine-tuning data from agent trajectories, you can procure our
// services by sending an email to info@swedishembedded.com.

//! Spec: a dataset is defined once and built across runs.
//!
//! * One specification builds one dataset from the trials of several runs,
//!   each record the line `dataset.project` writes for its trial.
//! * A preview shows what a build would make (admitted and excluded with
//!   each reason, tasks and families, tokens, samples, checks) and keeps
//!   nothing.
//! * A snapshot is immutable and found by its inputs: the same inputs are
//!   the same snapshot, a changed annotation is a new one, and the first is
//!   left as it was.
//! * An objective and a projection that do not go together are refused
//!   with why.
//! * A failing check stops the build with every problem, and nothing is
//!   committed.
//! * An export holds brain's records, the manifest, supervision and every
//!   admission and exclusion, and the portable formats, and brain read it.
//! * Preference, feedback and distill datasets are built across runs, each
//!   by its own view: a pair joins a pass in one run and a fail of the same
//!   task in another; an objective whose records cannot be made across runs
//!   (policy gradient, retrieval), or a setting that does not apply to one,
//!   is refused with why.
//! * A curation policy is a source: only the trials its review queue
//!   accepted are admitted, and the snapshot names the policy's version and
//!   every trace it accepted; a new acceptance is a new snapshot.

use std::path::{Path, PathBuf};

use splinter_factory::dataset_spec::{
    self, build, preview, snapshots, BuildContext, DatasetSpec, SpecError,
};
use splinter_factory::query::{self, Page};
use splinter_factory::refine::{Marking, MessageId};
use splinter_factory::resolve::{resolve, Resolved};
use splinter_factory::run::{fork, started_with, verify};
use splinter_factory::trajectories::{annotate, commit, AnnotateRequest, CommitRequest, TrialName};

use crate::factory_run::{resolved, run};
use crate::fakes::{FakeBackend, FakeTrainer, Outcome};
use crate::repo::{connections, Repo, DATASET, RECIPE};

/// The reference recipe's attempts, over the training tasks `ids`.
pub(crate) fn attempts_of(ids: &str) -> String {
    let attempts = RECIPE[..RECIPE.find(DATASET).unwrap()].to_owned();
    attempts.replace(
        "    with: { split: train }\n",
        &format!("    with: {{ split: train, ids: [{ids}] }}\n"),
    )
}

pub(crate) struct Project {
    pub(crate) repo: Repo,
    trainer: FakeTrainer,
    backend: FakeBackend,
    runs: tempfile::TempDir,
}

impl Project {
    pub(crate) fn new() -> Self {
        Self {
            repo: Repo::new(),
            trainer: FakeTrainer::default(),
            backend: FakeBackend {
                echo_instruction: true,
                vary_failures: true,
                ..FakeBackend::with(Outcome::Pass)
            },
            runs: tempfile::tempdir().unwrap(),
        }
    }

    /// A run of `recipe` in the run directory `name`.
    pub(crate) fn run(&self, name: &str, recipe: &str) -> PathBuf {
        let dir = self.runs.path().join(name);
        run(
            &resolved(&self.repo, recipe),
            &dir,
            &self.backend,
            &self.trainer,
        )
        .unwrap();
        dir
    }

    fn context<'a>(
        &'a self,
        resolve_run: &'a dyn Fn(&Path) -> Result<Resolved, String>,
    ) -> BuildContext<'a> {
        BuildContext {
            project: &self.repo.root,
            resolve: resolve_run,
            trainer: Some(&self.trainer),
        }
    }

    fn spec(&self, runs: &[&Path], extra: &str) -> DatasetSpec {
        DatasetSpec::parse(&self.spec_text(runs, extra)).unwrap()
    }

    /// The text of a specification over the trials of `runs`, with `extra`.
    pub(crate) fn spec_text(&self, runs: &[&Path], extra: &str) -> String {
        let sources: String = runs
            .iter()
            .map(|r| format!("  - run: {}\n", r.display()))
            .collect();
        // seed: a specification states its seed; the split it draws is not what these tests check.
        format!(
            "schema: splinter.dataset-spec/v1\nname: both\ntarget: \"brain:Qwen/Qwen3-4B\"\n\
             sources:\n{sources}per_task: 1\nseed: 13\n{extra}"
        )
    }
}

/// A run resolved again from the repository and recipe it started with.
pub(crate) fn resolve_run(run: &Path) -> Result<Resolved, String> {
    let started = started_with(run).map_err(|e| e.to_string())?;
    resolve(&started.repository, &started.recipe, connections()).map_err(|e| e.to_string())
}

fn lines(dir: &Path) -> Vec<serde_json::Value> {
    ["train.jsonl", "validation.jsonl"]
        .iter()
        .flat_map(|f| {
            std::fs::read_to_string(dir.join(f))
                .unwrap()
                .lines()
                .map(|l| serde_json::from_str(l).unwrap())
                .collect::<Vec<serde_json::Value>>()
        })
        .collect()
}

#[test]
fn one_spec_builds_one_dataset_from_several_runs_through_the_dataset_projection() {
    let p = Project::new();
    let first = p.run("first", &attempts_of("train/001-first"));
    let second = p.run("second", &attempts_of("train/002-second"));
    let resolve_run = resolve_run;
    let ctx = p.context(&resolve_run);
    let built = build(&ctx, &p.spec(&[&first, &second], "")).unwrap();
    assert!(!built.reused);
    let snapshot = built.snapshot;
    let records = lines(&snapshot.dir);
    assert_eq!(records.len(), 2, "one trial of each run's task");
    let passes: Vec<&str> = records
        .iter()
        .map(|r| r["metadata"]["trial"]["pass"].as_str().unwrap())
        .collect();
    assert!(
        passes.contains(&format!("{}/local", first.display()).as_str()),
        "{passes:?}"
    );
    assert!(
        passes.contains(&format!("{}/local", second.display()).as_str()),
        "{passes:?}"
    );
    let record = &snapshot.record;
    assert!(record
        .sources
        .iter()
        .any(|s| s.run == first.display().to_string()));
    assert!(record
        .sources
        .iter()
        .any(|s| s.run == second.display().to_string()));
    assert_eq!(record.seed, 13);
    assert!(
        record.checks.iter().all(|c| c.passed),
        "{:?}",
        record.checks
    );

    // The record of the first run's task is the line the run's own dataset
    // stage writes for it, but for the pass that names the run (and the
    // attempt kept of two alike, which the seed draws by its name).
    let own = p.runs.path().join("own");
    fork(&first, &own).unwrap();
    // seed: the run's own dataset must draw as the specification's does to write the same record.
    let recipe = format!(
        "{}  - id: sft\n    uses: dataset.project\n    inputs: {{ attempts: [$stages.local.attempts] }}\n    \
         with: {{ target: student, seed: 13, per_task: 1 }}\n",
        attempts_of("train/001-first")
    );
    run(&resolved(&p.repo, &recipe), &own, &p.backend, &p.trainer).unwrap();
    let mut written = lines(&own.join("sft")).remove(0);
    written["metadata"]["trial"]["pass"] = format!("{}/local", first.display()).into();
    let ours = records
        .iter()
        .find(|r| r["metadata"]["trial"]["pass"] == written["metadata"]["trial"]["pass"])
        .unwrap();
    written["metadata"]["trial"]["slot"] = ours["metadata"]["trial"]["slot"].clone();
    assert_eq!(ours, &written);
}

#[test]
fn a_snapshots_records_are_paged_each_with_the_trial_it_was_made_from() {
    let p = Project::new();
    let first = p.run("first", &attempts_of("train/001-first"));
    let second = p.run("second", &attempts_of("train/002-second"));
    let resolve_run = resolve_run;
    let ctx = p.context(&resolve_run);
    let snapshot = build(&ctx, &p.spec(&[&first, &second], ""))
        .unwrap()
        .snapshot;

    let one = |offset| {
        dataset_spec::records(
            &snapshot,
            query::Split::Train,
            Page::new(offset, 1).unwrap(),
        )
        .unwrap()
    };
    let (head, tail) = (one(0), one(1));
    assert_eq!(head.total as usize, snapshot.record.train_records);
    assert_eq!(head.next, Some(1), "a second page follows the first");
    assert_eq!(tail.next, None);
    assert_eq!((head.items[0].line, tail.items[0].line), (0, 1));

    let mut named: Vec<(String, String)> = [head, tail]
        .into_iter()
        .map(|page| {
            let provenance = page.items[0].provenance.clone().unwrap();
            let slot = provenance.slot.unwrap();
            let task = provenance.task.unwrap();
            assert!(slot.contains(&task), "{slot} names {task}");
            assert!(!provenance.supervised_messages.is_empty());
            (provenance.pass.unwrap(), task)
        })
        .collect();
    named.sort();
    assert_eq!(
        named,
        [
            (
                format!("{}/local", first.display()),
                "train/001-first".to_owned()
            ),
            (
                format!("{}/local", second.display()),
                "train/002-second".to_owned()
            ),
        ]
    );
    let validation = dataset_spec::records(
        &snapshot,
        query::Split::Validation,
        Page::new(0, 10).unwrap(),
    )
    .unwrap();
    assert_eq!(
        validation.total as usize,
        snapshot.record.validation_records
    );
}

#[test]
fn a_preview_shows_what_a_build_would_make_and_keeps_nothing() {
    let p = Project::new();
    let first = p.run("first", &attempts_of("train/001-first"));
    let second = p.run("second", &attempts_of("train/002-second"));
    let resolve_run = resolve_run;
    let ctx = p.context(&resolve_run);
    let shown = preview(&ctx, &p.spec(&[&first, &second], ""), 1).unwrap();
    assert_eq!(shown.train_records + shown.validation_records, 2);
    assert_eq!(shown.accepted.len(), 2);
    // Two attempts of each task, one kept: the other excluded with why.
    assert_eq!(shown.exclusions.get("per_task_limit"), Some(&2));
    assert!(shown.excluded.iter().all(|e| !e.detail.is_empty()));
    assert_eq!(shown.tasks.len(), 2);
    assert_eq!(shown.families.get("course"), Some(&2));
    assert!(shown.tokens.unwrap().total > 0);
    // The fake trainer counts no supervised tokens apart: absent, never 0.
    assert_eq!(shown.tokens.unwrap().supervised, None);
    assert_eq!(shown.samples.len(), 1);
    assert_eq!(shown.checks.len(), dataset_spec::CHECKS.len());
    assert!(shown.problems().is_empty(), "{:?}", shown.problems());
    assert_eq!(shown.built, None);
    assert!(
        snapshots(&p.repo.root).unwrap().is_empty(),
        "a preview keeps nothing"
    );
}

/// The first message of the agent step `step` of `slot` in `run`.
fn message(run: &Path, slot: &str, step: u64) -> MessageId {
    query::trial(run, "local", slot, None, Page::default())
        .unwrap()
        .trace
        .unwrap()
        .steps
        .items
        .iter()
        .find(|s| s.step_id == step)
        .unwrap()
        .message_id
        .clone()
}

fn refine(p: &Project, run: &Path, step: u64) {
    let trial = TrialName {
        run: run.to_path_buf(),
        stage: "local".into(),
        slot: "local/train/001-first/0".into(),
    };
    annotate(
        &p.repo.root,
        &AnnotateRequest {
            trial: trial.clone(),
            messages: vec![message(run, &trial.slot, step)],
            disposition: Marking::ContextOnly,
            reason: "spec".into(),
            author: "reviewer".into(),
        },
    )
    .unwrap();
    commit(
        &p.repo.root,
        &CommitRequest {
            trial,
            edits: Vec::new(),
            author: "reviewer".into(),
        },
    )
    .unwrap();
}

#[test]
fn a_changed_annotation_makes_a_new_snapshot_and_leaves_the_first_unchanged() {
    let p = Project::new();
    let first = p.run("first", &attempts_of("train/001-first"));
    let resolve_run = resolve_run;
    let ctx = p.context(&resolve_run);
    refine(&p, &first, 4);
    let spec = p.spec(&[&first], "annotations: annotations/messages.jsonl\n");
    let one = build(&ctx, &spec).unwrap().snapshot;
    let before = std::fs::read(one.dir.join("train.jsonl")).unwrap();
    assert!(one.record.annotations.is_some());

    // The same inputs are the same snapshot, built once.
    let again = build(&ctx, &spec).unwrap();
    assert!(again.reused);
    assert_eq!(again.snapshot.id, one.id);

    refine(&p, &first, 2);
    let two = build(&ctx, &spec).unwrap();
    assert!(!two.reused);
    assert_ne!(two.snapshot.id, one.id);
    assert_ne!(two.snapshot.record.annotations, one.record.annotations);
    assert_eq!(std::fs::read(one.dir.join("train.jsonl")).unwrap(), before);
    assert_eq!(
        dataset_spec::snapshot(&p.repo.root, &one.id.to_string()).unwrap(),
        one
    );
    assert_eq!(snapshots(&p.repo.root).unwrap().len(), 2);
    assert!(verify(&first).unwrap().is_empty());
}

#[test]
fn an_objective_and_a_projection_that_do_not_go_together_are_refused_with_why() {
    let p = Project::new();
    let first = p.run("first", &attempts_of("train/001-first"));
    let resolve_run = resolve_run;
    let ctx = p.context(&resolve_run);
    let refused = |extra: &str| -> String {
        let SpecError(problems) = build(&ctx, &p.spec(&[&first], extra)).unwrap_err();
        problems.join("; ")
    };
    let mixed = refused("objective: preference\nprojection: native-sft\n");
    assert!(
        mixed.contains("preference") && mixed.contains("native-sft"),
        "{mixed}"
    );
    let sft = refused("projection: preference\n");
    assert!(sft.contains("native-sft or portable-sft"), "{sft}");
    let other = refused("objective: policy-gradient\n");
    assert!(other.contains("dataset.project"), "{other}");
    assert!(snapshots(&p.repo.root).unwrap().is_empty());
}

#[test]
fn a_failing_check_stops_the_build_with_every_problem() {
    let p = Project::new();
    p.repo.write(
        "tasks/vim/train/002-second/instruction.md",
        "Log in with password=hunter2-correct-horse and do it.\n",
    );
    // No split: the held-out task is attempted too.
    let unsplit =
        RECIPE[..RECIPE.find(DATASET).unwrap()].replace("    with: { split: train }\n", "");
    let all = p.run("all", &unsplit);
    let resolve_run = resolve_run;
    let ctx = p.context(&resolve_run);
    let SpecError(problems) = build(&ctx, &p.spec(&[&all], "")).unwrap_err();
    let text = problems.join("\n");
    assert!(
        text.contains("evaluation_leakage") && text.contains("eval/001-held"),
        "{text}"
    );
    assert!(
        text.contains("sensitive")
            && text.contains("train/002-second")
            && text.contains("credential"),
        "{text}"
    );
    assert!(
        !text.contains("hunter2"),
        "a secret is named, never repeated: {text}"
    );
    assert!(
        snapshots(&p.repo.root).unwrap().is_empty(),
        "nothing is committed"
    );
}

#[test]
fn an_export_holds_brain_records_manifest_and_admissions_and_brain_read_it() {
    let p = Project::new();
    let first = p.run("first", &attempts_of("train/001-first"));
    let resolve_run = resolve_run;
    let ctx = p.context(&resolve_run);
    let snapshot = build(&ctx, &p.spec(&[&first], "")).unwrap().snapshot;
    let out = p.runs.path().join("export");
    let measured_before = p.trainer.measured.lock().unwrap().len();
    let export = dataset_spec::export(
        &p.repo.root,
        &snapshot.id.hex()[..12],
        &out,
        Some(&p.trainer),
    )
    .unwrap();
    for file in [
        "train.jsonl",
        "validation.jsonl",
        "dataset.json",
        "snapshot.json",
        "supervision.jsonl",
        "accepted.jsonl",
        "excluded.jsonl",
        "portable/messages-jsonl/train.jsonl",
        "portable/export.json",
        dataset_spec::EXPORT_FILE,
    ] {
        assert!(out.join(file).is_file(), "{file}");
    }
    assert_eq!(export.records, 1);
    let measured = p.trainer.measured.lock().unwrap();
    let train = std::fs::read_to_string(out.join("train.jsonl")).unwrap();
    assert!(
        measured[measured_before..]
            .iter()
            .any(|l| train.contains(l.as_str())),
        "brain read the exported records"
    );
    drop(measured);
    // Into a directory that holds files, nothing is written.
    let refused = dataset_spec::export(
        &p.repo.root,
        &snapshot.id.to_string(),
        &out,
        Some(&p.trainer),
    );
    assert!(refused.is_err());
}

const POLICY: &str = "schema: splinter.curation-policy/v1
name: vim-sft
version: 3
objectives: [sft]
admission: { verified: true }
rules: Keep what the agent used.
model: curator
calibration:
  min_labelled: 20
  max_false_acceptance: 0.45
  max_false_rejection: 0.35
  min_admission_agreement: 0.7
examples: 10
";

/// A person's approval of the trial `slot` of `run`'s `local` stage.
fn approve(p: &Project, run: &Path, slot: &str) {
    let trial = TrialName {
        run: run.to_path_buf(),
        stage: "local".into(),
        slot: slot.into(),
    };
    let item = splinter_factory::curate::item_of(&p.repo.root, &trial).unwrap();
    splinter_factory::review::append_trial(
        &p.repo.root.join(splinter_factory::review::PROJECT_REVIEWS),
        &splinter_factory::review::Review {
            run: Some(run.display().to_string()),
            target: splinter_factory::review::trial_target(
                "local",
                &item.task,
                item.index,
                item.attempt,
            ),
            decision: splinter_factory::review::Decision::Approved,
            note: "kept".into(),
            reviewer: "ann".into(),
        },
        item.trace.as_str(),
    )
    .unwrap();
}

#[test]
fn a_curation_policy_admits_only_what_its_review_queue_accepted_and_the_snapshot_names_it() {
    let p = Project::new();
    p.repo.write("policies/vim-sft.yaml", POLICY);
    let first = p.run("first", &attempts_of("train/001-first"));
    let second = p.run("second", &attempts_of("train/002-second"));
    approve(&p, &first, "local/train/001-first/0");
    let resolve_run = resolve_run;
    let ctx = p.context(&resolve_run);
    let spec = p.spec(&[&first, &second], "curation: vim-sft\n");
    let shown = preview(&ctx, &spec, 0).unwrap();
    // The queue decides by trace: the approved trial alone of its run's
    // task is admitted, and both trials of the other run are excluded.
    assert_eq!(shown.accepted.len(), 1, "{:?}", shown.excluded);
    assert_eq!(shown.accepted[0].task, "train/001-first");
    let refused: Vec<_> = shown
        .excluded
        .iter()
        .filter(|e| e.reason == "not_accepted_by_curation")
        .collect();
    assert_eq!(refused.len(), 2, "{refused:?}");
    assert!(refused
        .iter()
        .all(|e| e.task == "train/002-second" && e.detail.contains("vim-sft v3")));

    let one = build(&ctx, &spec).unwrap().snapshot;
    let curation = one.record.curation.clone().unwrap();
    assert_eq!(
        (curation.policy.name.as_str(), curation.policy.version),
        ("vim-sft", 3)
    );
    assert_eq!(curation.accepted.len(), 1);
    let before = std::fs::read(one.dir.join("train.jsonl")).unwrap();

    // A new acceptance is a new snapshot; the first is left as it was.
    approve(&p, &second, "local/train/002-second/1");
    let two = build(&ctx, &spec).unwrap();
    assert!(!two.reused);
    assert_eq!(two.snapshot.record.curation.unwrap().accepted.len(), 2);
    assert_eq!(std::fs::read(one.dir.join("train.jsonl")).unwrap(), before);

    // A policy the project does not hold is refused, nothing built.
    let SpecError(problems) = build(&ctx, &p.spec(&[&first], "curation: nobody\n")).unwrap_err();
    assert!(problems.join("; ").contains("nobody"), "{problems:?}");
}

#[test]
fn preference_feedback_and_distill_datasets_are_built_across_runs_each_by_its_own_view() {
    let p = Project::new();
    // What a distilled record's teacher is shown beside the attempt.
    p.repo.write(
        "tasks/vim/train/001-first/solution/solve.sh",
        "echo solved\n",
    );
    let first = p.run("first", &attempts_of("train/001-first"));
    p.backend
        .script("train/001-first", &[Outcome::Fail, Outcome::Fail]);
    let second = p.run("second", &attempts_of("train/001-first"));
    let resolve_run = resolve_run;
    let ctx = p.context(&resolve_run);
    // One attempt of the task from each run: two attempts alike in one run
    // would be one record twice, which the duplicates check refuses.
    let slot = "local/train/001-first/0";
    let spec = |objective: &str| {
        let text = format!(
            "schema: splinter.dataset-spec/v1\nname: {objective}\nobjective: {objective}\n\
             target: \"brain:Qwen/Qwen3-4B\"\nsources:\n  - run: {}\n    slots: [{slot}]\n  - run: {}\n    slots: [{slot}]\nseed: 13\n",
            first.display(),
            second.display()
        );
        DatasetSpec::parse(&text).unwrap()
    };

    let pairs = build(&ctx, &spec("preference")).unwrap().snapshot;
    assert_eq!(pairs.record.objective, "preference");
    assert_eq!(pairs.record.projection, "preference");
    assert!(
        pairs.record.checks.iter().all(|c| c.passed),
        "{:?}",
        pairs.record.checks
    );
    let records = lines(&pairs.dir);
    assert!(!records.is_empty());
    assert!(records
        .iter()
        .all(|r| r.get("chosen").is_some() && r.get("rejected").is_some()));
    // Each pair joins a pass of the first run and a fail of the second.
    let supervision = std::fs::read_to_string(pairs.dir.join("supervision.jsonl")).unwrap();
    for row in supervision.lines() {
        let row: serde_json::Value = serde_json::from_str(row).unwrap();
        let passes: Vec<&str> = row["trials"]
            .as_array()
            .unwrap()
            .iter()
            .map(|t| t["pass"].as_str().unwrap())
            .collect();
        assert_eq!(
            passes,
            [
                format!("{}/local", first.display()),
                format!("{}/local", second.display())
            ],
            "{row}"
        );
    }

    // Brain reads each pair as its two conversations before it is exported.
    let out = p.runs.path().join("pairs");
    let export =
        dataset_spec::export(&p.repo.root, &pairs.id.to_string(), &out, Some(&p.trainer)).unwrap();
    assert_eq!(export.records, records.len());
    assert!(!export.portable && !out.join("portable").exists());

    let judged = preview(&ctx, &spec("feedback"), 4).unwrap();
    assert!(judged.problems().is_empty(), "{:?}", judged.problems());
    let desirable: Vec<bool> = judged
        .samples
        .iter()
        .map(|r| r["desirable"].as_bool().unwrap())
        .collect();
    assert!(
        desirable.contains(&true) && desirable.contains(&false),
        "{desirable:?}"
    );
    let distilled = preview(&ctx, &spec("distill"), 1).unwrap();
    assert!(
        distilled.problems().is_empty(),
        "{:?}",
        distilled.problems()
    );
    assert!(distilled.train_records + distilled.validation_records > 0);

    let refused = |objective: &str, extra: &str| -> String {
        let text = format!(
            "schema: splinter.dataset-spec/v1\nname: x\nobjective: {objective}\n\
             target: \"brain:Qwen/Qwen3-4B\"\nsources:\n  - run: {}\nseed: 13\n{extra}",
            first.display()
        );
        let SpecError(problems) = build(&ctx, &DatasetSpec::parse(&text).unwrap()).unwrap_err();
        problems.join("; ")
    };
    assert!(refused("policy-gradient", "").contains("one policy's samples"));
    assert!(refused("retrieval", "").contains("answer.collect"));
    assert!(refused("preference", "per_task: 1\n").contains("per_task"));
    assert!(
        refused("feedback", "annotations: annotations/messages.jsonl\n").contains("annotations")
    );
    assert_eq!(snapshots(&p.repo.root).unwrap().len(), 1);
}
