// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements semi-autonomous curation of agent
// trajectories, where a model proposes and a person decides only where the
// model was not measured good enough, for its clients. If your team needs
// expertise in curating training data at scale, you can procure our services
// by sending an email to info@swedishembedded.com.

//! Spec: graded, calibrated, semi-autonomous curation.
//!
//! * A person reviews ten trajectories; their reviews become curation
//!   examples a policy shows its decision model.
//! * Until the model is calibrated, every proposal goes to a person.
//! * A calibration on a labelled collection is refused when a labelled
//!   trajectory is an example; on a separate one it measures false
//!   acceptance and false rejection apart, with intervals.
//! * Applied to a hundred more trajectories, the batch stops when the model
//!   server goes away, and run again it continues: no trajectory is asked
//!   about twice, and a finished batch asks nothing.
//! * A person corrects the model's mistakes; each correction becomes an
//!   example; accepted decisions are written through the review and
//!   annotation files; the recorded traces are unchanged.
//! * Grades are kept apart from verification, append-only, a person's apart
//!   from the model's, and their disagreements read back.

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use splinter_agent::solve::Model;
use splinter_core::digest::Digest;
use splinter_core::factory::execution::ModelBinding;
use splinter_factory::curate::{
    self, BatchKind, BatchRequest, CalibrateRequest, ExampleRequest, PersonGrade, Verdict,
};
use splinter_factory::curation::proposal::Admit;
use splinter_factory::curation::queue::Group;
use splinter_factory::execute::{Models, Thinking};
use splinter_factory::query::TrialFilter;
use splinter_factory::refine::{Marking, TrialName};
use splinter_factory::resolve::{resolve, Resolved};
use splinter_factory::review::{self, Decision, Review, PROJECT_REVIEWS};
use splinter_factory::run::{Factory, ItemRetry, Services};
use splinter_factory::trajectories::{self, AnnotateRequest};
use sven_sdk::model::{CompletionRequest, ModelProvider, ResponseEvent, ResponseStream};

use crate::factory_run::{resolved, run};
use crate::fakes::{FakeBackend, FakeTrainer, Outcome};
use crate::repo::{connections, Repo};

// seed: a recipe states its attempts' seed; nothing here draws from it.
const ATTEMPTS: &str = "schema: splinter.recipe/v2
name: attempts
inputs:
  course: { kind: files, path: collections/vim.yaml }
models:
  student: \"brain:Qwen/Qwen3-4B\"
stages:
  - id: tasks
    uses: tasks.pin
    inputs: { collection: $inputs.course }
    with: { split: train }
  - id: local
    uses: attempt.collect
    inputs: { tasks: $stages.tasks.tasks }
    with: { agent: sven, model: student, environment: environments/vim.yaml, attempts: 1, seed: 11 }
";

pub(crate) const POLICY: &str = "schema: splinter.curation-policy/v1
name: vim-sft
version: 1
objectives: [sft]
admission: { verified: true }
rules: A tool call whose result the agent did not use is context only.
model: curator
calibration:
  min_labelled: 20
  max_false_acceptance: 0.45
  max_false_rejection: 0.35
  min_admission_agreement: 0.7
  min_disposition_agreement: 0.5
examples: 10
";

const GRADING: &str = "schema: splinter.grading-policy/v1
name: careful
version: 1
model: grader
criteria:
  - { criterion: correctness, by: verifier }
  - { criterion: tool-use, by: code, measure: failed-calls }
  - { criterion: output-quality, by: model }
";

pub(crate) const CURATOR: &str = "hosted:org/curator";

/// Whether the task numbered `n` is one a person rejects.
pub(crate) fn bad(n: usize) -> bool {
    n.is_multiple_of(3)
}

fn task(n: usize) -> String {
    format!("train/{n:03}-{}", if bad(n) { "bad" } else { "good" })
}

/// The number of the last task named in `text`: the trajectory asked
/// about, which the input lists after its examples.
pub(crate) fn last_task(text: &str) -> Option<usize> {
    let at = text.rfind("train/")?;
    text[at + 6..at + 9].parse().ok()
}

/// The last message id of step 2 in `text`: the trajectory's own.
fn last_step_two(text: &str) -> Option<String> {
    let end = text.rfind("#2\\\"")?;
    let start = text[..end].rfind("\\\"")? + 2;
    Some(text[start..end + 2].to_owned())
}

/// A decision model that decides as a person would, except that it errs on
/// every task whose number modulo 10 it names (7 by default) and asks for a
/// person on 5 modulo 10; and a grader. Down, it fails every call as a
/// server that is gone does.
pub(crate) struct Scripted {
    errs_on: Vec<usize>,
    pub(crate) answered: Mutex<BTreeMap<usize, usize>>,
    graded: AtomicUsize,
    down_after: Mutex<Option<usize>>,
    down: AtomicBool,
    /// After this many answers the process ends, as a crash would end it.
    pub(crate) crash_after: Mutex<Option<usize>>,
}

impl Default for Scripted {
    fn default() -> Self {
        Self::erring_on(&[7])
    }
}

impl Scripted {
    /// A decision model that errs on the tasks whose number modulo 10 is
    /// one of `residues`.
    pub(crate) fn erring_on(residues: &[usize]) -> Self {
        Self {
            errs_on: residues.to_vec(),
            answered: Mutex::default(),
            graded: AtomicUsize::default(),
            down_after: Mutex::default(),
            down: AtomicBool::default(),
            crash_after: Mutex::default(),
        }
    }
}

#[async_trait::async_trait]
impl ModelProvider for Scripted {
    fn name(&self) -> &str {
        "scripted"
    }
    fn model_name(&self) -> &str {
        "curator-1"
    }
    async fn complete(&self, request: CompletionRequest) -> anyhow::Result<ResponseStream> {
        let text = serde_json::to_string(&request.messages).unwrap_or_default();
        let reply = if text.contains("output-quality") {
            self.graded.fetch_add(1, Ordering::SeqCst);
            r#"{"output-quality": {"score": 4, "evidence": "it reports what changed"}}"#.to_owned()
        } else {
            {
                let mut after = self.down_after.lock().unwrap();
                if *after == Some(0) {
                    self.down.store(true, Ordering::SeqCst);
                }
                if let Some(left) = after.as_mut().filter(|l| **l > 0) {
                    *left -= 1;
                }
            }
            if self.down.load(Ordering::SeqCst) {
                anyhow::bail!("HTTP 400 Bad Request: the model is not served here");
            }
            let n = last_task(&text).expect("the input names its task");
            *self.answered.lock().unwrap().entry(n).or_insert(0) += 1;
            let answers: usize = self.answered.lock().unwrap().values().sum();
            if self
                .crash_after
                .lock()
                .unwrap()
                .is_some_and(|n| answers > n)
            {
                std::process::exit(splinter_store::faults::injection::CRASHED);
            }
            let admit = bad(n) == self.errs_on.contains(&(n % 10));
            let message = last_step_two(&text).expect("the input names its messages");
            if admit {
                serde_json::json!({
                    "admission": {"decision": "approve", "objectives": ["sft"]},
                    "messages": [{"message": message, "disposition": "context-only",
                                  "reason": "its result was not used"}],
                    "reason": "the verifier passed it and it acted well",
                    "needs_person": n % 10 == 5,
                })
            } else {
                serde_json::json!({
                    "admission": {"decision": "reject", "objectives": []},
                    "messages": [], "reason": "it wandered", "needs_person": n % 10 == 5,
                })
            }
            .to_string()
        };
        Ok(Box::pin(futures::stream::iter(vec![
            Ok(ResponseEvent::TextDelta(reply)),
            Ok(ResponseEvent::Done),
        ])))
    }
}

/// The scripted models: a trained candidate (a model the trainer serves
/// from an adapter) is the candidate, any other model the curator.
struct Serving {
    curator: Arc<Scripted>,
    candidate: Arc<Scripted>,
}

impl Models for Serving {
    fn model(&self, binding: &ModelBinding, _: Thinking) -> Result<Model, String> {
        let served = if binding.model.contains(":candidate:") {
            self.candidate.clone()
        } else {
            self.curator.clone()
        };
        Ok(Model::new(served, "scripted/curator-1"))
    }
}

pub(crate) struct Project {
    pub(crate) repo: Repo,
    pub(crate) model: Arc<Scripted>,
    /// What a trained candidate decides like when it is asked.
    pub(crate) candidate: Mutex<Arc<Scripted>>,
    trials: BTreeMap<usize, TrialName>,
}

pub(crate) fn project(count: usize) -> Project {
    let repo = Repo::new();
    for n in 1..=count {
        let id = task(n);
        repo.write(
            &format!("tasks/vim/{id}/task.toml"),
            &format!("[task]\nname = \"org/{id}\"\n[metadata]\nbench_family = \"course\"\n"),
        );
        repo.write(
            &format!("tasks/vim/{id}/instruction.md"),
            &format!("Do {id}.\n"),
        );
        repo.write(&format!("tasks/vim/{id}/tests/test.sh"), "exit 0\n");
    }
    repo.write("policies/vim-sft.yaml", POLICY);
    repo.write("policies/careful.yaml", GRADING);
    let backend = FakeBackend {
        echo_instruction: true,
        ..FakeBackend::with(Outcome::Pass)
    };
    let attempts = repo.root.join("runs/attempts");
    run(
        &resolved(&repo, ATTEMPTS),
        &attempts,
        &backend,
        &FakeTrainer::default(),
    )
    .unwrap();
    let trials = trials_in(&repo.root);
    Project {
        repo,
        model: Arc::new(Scripted::default()),
        candidate: Mutex::new(Arc::new(Scripted::default())),
        trials,
    }
}

/// The trajectories the attempts run of the project in `root` recorded, by
/// task number.
pub(crate) fn trials_in(root: &Path) -> BTreeMap<usize, TrialName> {
    curate::select(
        &root.join("runs/attempts"),
        "local",
        &TrialFilter::default(),
    )
    .unwrap()
    .into_iter()
    .filter_map(|t| {
        let n = t.slot.split('/').nth(2)?.get(..3)?.parse().ok()?;
        t.slot
            .contains("-good/")
            .then_some(())
            .or(t.slot.contains("-bad/").then_some(()))?;
        Some((n, t))
    })
    .collect()
}

/// How a batch's recipe is resolved in a project.
pub(crate) fn resolver() -> impl Fn(&Path, &str) -> Result<Resolved, String> {
    |repo, text| resolve(repo, text, connections()).map_err(|e| e.0.join("; "))
}

/// How a batch's run is carried out: `curator` answers for the policy's
/// role, `candidate` for a trained candidate.
pub(crate) fn executor(
    curator: Arc<Scripted>,
    candidate: Arc<Scripted>,
) -> impl Fn(&Resolved, &Path) -> Result<(), String> {
    move |resolved, dir| {
        let backend = FakeBackend::with(Outcome::Pass);
        let trainer = FakeTrainer::default();
        let models = Serving {
            curator: curator.clone(),
            candidate: candidate.clone(),
        };
        let services = Services {
            withdrawals: None,
            backend: &backend,
            trainer: Some(&trainer),
            models: Some(&models),
            variables: None,
            online: None,
            build: splinter_core::build::BuildInfo::this_executable(),
        };
        let mut factory = Factory::open(resolved, dir, services, "test")
            .map_err(|e| e.to_string())?
            .with_item_retry(ItemRetry {
                attempts: 2,
                first_pause: std::time::Duration::from_millis(1),
            });
        factory.run().map(|_| ()).map_err(|e| e.to_string())
    }
}

/// A proposal batch over the trajectories `range` of `trials`.
pub(crate) fn batch_of(
    trials: &BTreeMap<usize, TrialName>,
    range: std::ops::RangeInclusive<usize>,
) -> BatchRequest {
    BatchRequest {
        kind: BatchKind::Propose,
        policy: "vim-sft".into(),
        selection: range.map(|n| trials[&n].clone()).collect(),
        model: CURATOR.into(),
        concurrency: 4,
        out: None,
    }
}

impl Project {
    pub(crate) fn root(&self) -> &Path {
        &self.repo.root
    }

    pub(crate) fn trials(&self, range: std::ops::RangeInclusive<usize>) -> Vec<TrialName> {
        range.map(|n| self.trials[&n].clone()).collect()
    }

    pub(crate) fn resolve(&self) -> impl Fn(&Path, &str) -> Result<Resolved, String> {
        resolver()
    }

    pub(crate) fn execute(&self) -> impl Fn(&Resolved, &Path) -> Result<(), String> {
        executor(self.model.clone(), self.candidate.lock().unwrap().clone())
    }

    /// A person's review of task `n`: approved with its tool call context
    /// only, or rejected.
    pub(crate) fn review(&self, n: usize) {
        let trial = &self.trials[&n];
        let item = curate::item_of(self.root(), trial).unwrap();
        let target = review::trial_target(&trial.stage, &item.task, item.index, item.attempt);
        let decision = if bad(n) {
            Decision::Rejected
        } else {
            Decision::Approved
        };
        review::append_trial(
            &self.root().join(PROJECT_REVIEWS),
            &Review {
                run: Some("runs/attempts".into()),
                target,
                decision,
                note: "by eye".into(),
                reviewer: "ann".into(),
            },
            item.trace.as_str(),
        )
        .unwrap();
        if !bad(n) {
            trajectories::annotate(
                self.root(),
                &AnnotateRequest {
                    trial: trial.clone(),
                    messages: vec![item.message(2)],
                    disposition: Marking::ContextOnly,
                    reason: "its result was not used".into(),
                    author: "ann".into(),
                },
            )
            .unwrap();
        }
    }

    pub(crate) fn batch(&self, range: std::ops::RangeInclusive<usize>) -> BatchRequest {
        batch_of(&self.trials, range)
    }
}

#[test]
fn ten_reviews_make_a_policy_that_is_calibrated_applied_to_a_hundred_corrected_stopped_and_continued(
) {
    let p = project(140);
    let traces_before: Vec<Digest> = p
        .trials(1..=140)
        .iter()
        .map(|t| curate::item_of(p.root(), t).unwrap().trace)
        .collect();

    // Ten reviewed trajectories become the policy's examples.
    for n in 1..=10 {
        p.review(n);
        let example = curate::record_example(
            p.root(),
            &ExampleRequest {
                trial: p.trials[&n].clone(),
                objectives: vec![splinter_data::Objective::Sft],
                grading: None,
                author: "ann".into(),
            },
        )
        .unwrap();
        assert_eq!(example.decision.admission.decision == Admit::Reject, bad(n));
    }
    assert_eq!(curate::examples(p.root()).unwrap().len(), 10);

    // Before a calibration, every proposal goes to a person.
    curate::run_batch(p.root(), &p.batch(41..=42), p.resolve(), p.execute()).unwrap();
    let queue = curate::queue(p.root(), "vim-sft", &[]).unwrap();
    assert_eq!(queue.counts.get(&Group::NeedsPerson), Some(&2), "{queue:?}");
    assert!(queue.entries[0]
        .routing
        .iter()
        .any(|r| r.contains("not calibrated")));

    // A labelled collection that holds an example is refused.
    for n in 11..=40 {
        p.review(n);
    }
    let calibrate = |labelled| CalibrateRequest {
        policy: "vim-sft".into(),
        labelled,
        model: CURATOR.into(),
        concurrency: 4,
        out: None,
    };
    let mixed = curate::calibrate(
        p.root(),
        &calibrate(p.trials(9..=40)),
        p.resolve(),
        p.execute(),
    )
    .unwrap_err()
    .to_string();
    assert!(mixed.contains("example"), "{mixed}");

    // On a separate one: false acceptance and rejection apart, with intervals.
    let calibrated = curate::calibrate(
        p.root(),
        &calibrate(p.trials(11..=40)),
        p.resolve(),
        p.execute(),
    )
    .unwrap();
    let m = &calibrated.measured;
    assert_eq!(m.labelled, 30);
    let fa = m.false_acceptance.unwrap();
    assert_eq!((fa.successes, fa.total), (1, 10), "task 27 approved");
    let fr = m.false_rejection.unwrap();
    assert_eq!(
        (fr.successes, fr.total),
        (2, 20),
        "tasks 17 and 37 rejected"
    );
    assert!(fa.low <= fa.value && fa.value <= fa.high);
    assert!(calibrated.meets(), "{:?}", calibrated.shortfalls);

    // A hundred more: the server goes away after forty answers.
    *p.model.down_after.lock().unwrap() = Some(40);
    let stopped = curate::run_batch(p.root(), &p.batch(41..=140), p.resolve(), p.execute())
        .unwrap_err()
        .to_string();
    assert!(stopped.contains("run it again"), "{stopped}");
    let asked_before = p.model.answered.lock().unwrap().values().sum::<usize>();
    assert_eq!(asked_before, 30 + 2 + 40, "it stopped mid-way");
    p.model.down.store(false, Ordering::SeqCst);
    *p.model.down_after.lock().unwrap() = None;
    let continued =
        curate::run_batch(p.root(), &p.batch(41..=140), p.resolve(), p.execute()).unwrap();
    assert!(!continued.plan.pending.is_empty());
    let answered = p.model.answered.lock().unwrap().clone();
    assert_eq!(answered.len(), 30 + 100, "every trajectory asked about");
    assert!(
        answered.values().all(|n| *n == 1),
        "nothing repeated: {answered:?}"
    );
    let again = curate::run_batch(p.root(), &p.batch(41..=140), p.resolve(), p.execute()).unwrap();
    assert!(again.plan.pending.is_empty() && again.plan.decided.len() == 100);

    // The person corrects the model's mistakes and accepts the rest.
    let queue = curate::queue(p.root(), "vim-sft", &[]).unwrap();
    for entry in queue
        .of(Group::NeedsPerson)
        .chain(queue.of(Group::Unreviewed))
    {
        let n = last_task(&entry.task).unwrap();
        let proposal = entry.proposal.as_ref().unwrap();
        let proposed = proposal.decision.as_ref().unwrap().admission.decision;
        let verdict = if (proposed == Admit::Reject) == bad(n) {
            Verdict::Accept
        } else {
            Verdict::Reject {
                reason: "wrong admission".into(),
            }
        };
        if entry.group == Group::NeedsPerson || verdict != Verdict::Accept {
            curate::decide(p.root(), &proposal.id, &verdict, "ann").unwrap();
        }
    }
    let routine = curate::accept_routine(p.root(), "vim-sft", "ann").unwrap();
    assert!(!routine.is_empty());
    let queue = curate::queue(p.root(), "vim-sft", &[]).unwrap();
    for entry in queue
        .entries
        .iter()
        .filter(|e| last_task(&e.task).unwrap() > 40)
    {
        let n = last_task(&entry.task).unwrap();
        let want = if bad(n) {
            Group::Rejected
        } else {
            Group::Approved
        };
        assert_eq!(entry.group, want, "{entry:?}");
    }
    let corrections = (41..=140).filter(|n| n % 10 == 7).count();
    assert_eq!(curate::examples(p.root()).unwrap().len(), 10 + corrections);

    // Accepted approvals are annotated through the annotation file; the
    // recorded traces are unchanged.
    let approved = &p.trials[&44];
    let annotations = trajectories::annotations(p.root(), approved).unwrap();
    assert_eq!(annotations.effective.len(), 1);
    let traces_after: Vec<Digest> = p
        .trials(1..=140)
        .iter()
        .map(|t| curate::item_of(p.root(), t).unwrap().trace)
        .collect();
    assert_eq!(traces_before, traces_after);
}

#[test]
fn grades_are_kept_apart_append_only_by_policy_version_and_a_person_disagreement_reads_back() {
    let p = project(3);
    let selection = p.trials(1..=3);
    let request = BatchRequest {
        kind: BatchKind::Grade,
        policy: "careful".into(),
        selection: selection.clone(),
        model: "hosted:org/grader".into(),
        concurrency: 2,
        out: None,
    };
    let ran = curate::run_batch(p.root(), &request, p.resolve(), p.execute()).unwrap();
    assert_eq!(ran.stored, 3);
    assert_eq!(p.model.graded.load(Ordering::SeqCst), 3);
    let grades = curate::grades(p.root(), None).unwrap();
    let first = &grades[0];
    assert_eq!(first.policy.version, 1);
    assert_eq!(first.scores["correctness"].value, Some(1.0));
    assert_eq!(first.scores["output-quality"].value, Some(4.0));
    assert!(
        matches!(&first.grader, splinter_factory::curation::grading::Grader::Model { model, .. } if model == "scripted/curator-1")
    );

    // Run again, nothing is asked; a new version grades again beside the old.
    curate::run_batch(p.root(), &request, p.resolve(), p.execute()).unwrap();
    assert_eq!(p.model.graded.load(Ordering::SeqCst), 3);
    p.repo.write(
        "policies/careful.yaml",
        &GRADING.replace("version: 1", "version: 2"),
    );
    curate::run_batch(p.root(), &request, p.resolve(), p.execute()).unwrap();
    let grades = curate::grades(p.root(), None).unwrap();
    assert_eq!(grades.len(), 6);
    assert_eq!(grades.iter().filter(|g| g.policy.version == 1).count(), 3);

    // A person's grade is kept apart, and where it differs it is read back.
    let person = curate::grade_by_person(
        p.root(),
        &PersonGrade {
            trial: selection[0].clone(),
            policy: "careful".into(),
            scores: BTreeMap::from([(
                "output-quality".to_owned(),
                (1.0, "it never checked".to_owned()),
            )]),
            author: "ann".into(),
        },
    )
    .unwrap();
    assert!(person.by_person());
    let found = curate::disagreements(p.root(), "careful").unwrap();
    assert_eq!(found.len(), 1);
    assert_eq!((found[0].person, found[0].graded), (1.0, 4.0));
}

#[test]
fn a_batch_run_started_elsewhere_is_stored_once_and_a_preview_writes_nothing() {
    let p = project(4);
    let request = p.batch(1..=4);
    let preview = curate::preview_batch(p.root(), &request).unwrap();
    assert_eq!(preview.pending.len(), 4);
    assert!(
        !p.root().join(&preview.inputs).exists(),
        "a preview writes no inputs"
    );
    // The batch's run carried out by itself, as a detached job does.
    let plan = curate::plan_batch(p.root(), &request).unwrap();
    let resolved = (p.resolve())(p.root(), &plan.recipe).unwrap();
    (p.execute())(&resolved, &plan.run).unwrap();
    assert_eq!(
        curate::queue(p.root(), "vim-sft", &[])
            .unwrap()
            .entries
            .len(),
        0
    );
    assert_eq!(curate::import_batches(p.root()).unwrap(), 4);
    assert_eq!(curate::import_batches(p.root()).unwrap(), 0, "stored once");
    assert_eq!(
        curate::queue(p.root(), "vim-sft", &[])
            .unwrap()
            .entries
            .len(),
        4
    );
}
