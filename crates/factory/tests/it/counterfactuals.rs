// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements counterfactual agent trajectories, each
// derived from a recorded one at a branch point and verified by running it,
// for its clients. If your team needs expertise in turning agent failures
// and detours into verified training data, you can procure our services by
// sending an email to info@swedishembedded.com.

//! Spec: counterfactual trajectories of a recorded trial.
//!
//! * A branch keeps the history up to a message, is recorded with its source
//!   and branch point, and leaves the recorded run as it was.
//! * Running it restores the environment before the branch point (the kept
//!   tool calls run again), the agent goes on, the task's verifier grades
//!   the end; only a pass its run backs makes it verified derived execution,
//!   and a successful original says nothing of it.
//! * A generated correction is a fork correction of its trial alone, the
//!   teacher held to the branch point by the schema it answers; its
//!   guidance is the continuation's turn.
//! * An injected fault's notice is the turn the continuation adds.
//! * A counterfactual is checked as it is made, refused for the same reasons,
//!   and nothing is written by checking it.
//! * Original and derived execution compare side by side; choosing which
//!   trains writes both decisions to the review file, and the derived side
//!   trains only once a run of it passed.

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use splinter_agent::solve::Model;
use splinter_core::factory::execution::ModelBinding;
use splinter_factory::execute::{Models, Thinking};
use splinter_factory::refine::{EvidenceClass, Transformation};
use splinter_factory::resolve::resolve;
use splinter_factory::run::{Factory, Services};
use splinter_factory::trajectories::{
    self, check_derive, check_replay, choose, compare, counterfactuals, derive, preview, replay,
    CounterfactualRequest, PreviewRequest, PreviewSettings, ReplayRequest, Replayed, Subject,
    Trains, TrialName,
};
use sven_sdk::model::{CompletionRequest, ModelProvider, ResponseEvent, ResponseStream};

use crate::factory_run::{resolved, run};
use crate::fakes::{FakeBackend, FakeTrainer, Outcome};
use crate::repo::{connections, Repo, RECIPE, TRAINING};

const TASK: &str = "train/001-first";

struct Project {
    repo: Repo,
    backend: FakeBackend,
    trainer: FakeTrainer,
    first: tempfile::TempDir,
    recipe: String,
}

/// The recipe's attempts alone, every one ending as `outcome`.
fn project(outcome: Outcome) -> Project {
    project_of(outcome, "  - id: remote", &[])
}

/// The recipe up to the stage `end` begins with, every attempt ending as
/// `outcome` but the tasks `scripted` names, which end as it says.
fn project_of(outcome: Outcome, end: &str, scripted: &[(&str, &[Outcome])]) -> Project {
    let repo = Repo::new();
    let recipe = RECIPE[..RECIPE.find(end).unwrap()].to_owned();
    let backend = FakeBackend::with(outcome);
    for (task, outcomes) in scripted {
        backend.script(task, outcomes);
    }
    let trainer = FakeTrainer::default();
    let first = tempfile::tempdir().unwrap();
    run(&resolved(&repo, &recipe), first.path(), &backend, &trainer).unwrap();
    Project {
        repo,
        backend,
        trainer,
        first,
        recipe,
    }
}

/// Every file of `dir` with its bytes, in order.
fn files(dir: &Path) -> Vec<(PathBuf, Vec<u8>)> {
    let mut all = Vec::new();
    let mut pending = vec![dir.to_path_buf()];
    while let Some(at) = pending.pop() {
        for entry in std::fs::read_dir(&at).unwrap().flatten() {
            let path = entry.path();
            if path.is_dir() {
                pending.push(path);
            } else {
                all.push((path.clone(), std::fs::read(&path).unwrap()));
            }
        }
    }
    all.sort();
    all
}

/// A teacher that writes one guidance and keeps every request it was sent.
#[derive(Clone, Default)]
struct Teacher(Arc<Mutex<Vec<String>>>);

const GUIDANCE: &str = "Append the word with A, then read the file back before you finish.";

#[async_trait::async_trait]
impl ModelProvider for Teacher {
    fn name(&self) -> &str {
        "scripted"
    }
    fn model_name(&self) -> &str {
        "teacher-1"
    }
    async fn complete(&self, request: CompletionRequest) -> anyhow::Result<ResponseStream> {
        self.0
            .lock()
            .unwrap()
            .push(serde_json::to_string(&request.messages).unwrap_or_default());
        let reply = serde_json::json!({ "keep_through": 3, "guidance": GUIDANCE }).to_string();
        Ok(Box::pin(futures::stream::iter(vec![
            Ok(ResponseEvent::TextDelta(reply)),
            Ok(ResponseEvent::Done),
        ])))
    }
}

impl Models for Teacher {
    fn model(&self, _: &ModelBinding, _thinking: Thinking) -> Result<Model, String> {
        Ok(Model::new(Arc::new(self.clone()), "scripted/teacher-1"))
    }
}

impl Project {
    fn trial(&self, slot: &str) -> TrialName {
        TrialName {
            run: self.first.path().to_path_buf(),
            stage: "local".into(),
            slot: format!("local/{TASK}/{slot}"),
        }
    }

    fn derive(&self, slot: &str, transformation: Transformation) -> splinter_core::digest::Digest {
        derive(
            &self.repo.root,
            &CounterfactualRequest {
                trial: self.trial(slot),
                transformation,
                reason: "spec".into(),
                author: "reviewer".into(),
                proposal: None,
            },
        )
        .unwrap()
        .id
    }

    fn ask(&self, derived: &splinter_core::digest::Digest, teacher: Option<&str>) -> ReplayRequest {
        ReplayRequest {
            derived: derived.clone(),
            out: self
                .repo
                .root
                .join(format!("runs/cf-{}", &derived.hex()[..8])),
            model: None,
            // seed: the run states its seed; the fake backend draws nothing from it.
            seed: 7,
            author: "reviewer".into(),
            teacher: teacher.map(str::to_owned),
        }
    }

    fn replay(&self, request: &ReplayRequest, models: Option<&dyn Models>) -> Replayed {
        let services = || Services {
            withdrawals: None,
            backend: &self.backend,
            trainer: Some(&self.trainer),
            models,
            variables: None,
            online: None,
            build: splinter_core::build::BuildInfo::this_executable(),
        };
        replay(
            &self.repo.root,
            request,
            |root, text, _| resolve(root, text, connections()).map_err(|e| e.0.join("; ")),
            |resolved, dir| {
                Factory::open(resolved, dir, services(), "test")
                    .and_then(|mut f| f.run())
                    .map(|_| ())
                    .map_err(|e| e.to_string())
            },
        )
        .unwrap()
    }

    /// The spec the backend was last given for the attempt stage `stage`.
    fn continuation(&self, stage: &str) -> splinter_core::factory::execution::Continuation {
        self.backend
            .executed()
            .into_iter()
            .rfind(|s| s.slot.pass == stage)
            .and_then(|s| s.agent.continuation)
            .expect("the run continued a conversation")
    }
}

#[test]
fn a_branch_is_continued_from_its_point_verified_by_its_run_compared_and_chosen() {
    let p = project(Outcome::Fail);
    let recorded = files(p.first.path());
    // The fixture trial: a request (1), two actions (2 and 4, each answered
    // in the step after it), a final reply (6).
    let id = p.derive("0", Transformation::Branch { at: 4 });
    let made = trajectories::counterfactual(&p.repo.root, &id).unwrap();
    let cf = made.derived.counterfactual.clone().unwrap();
    assert_eq!(cf.branch_point, Some(4));
    assert_eq!(
        made.derived.steps_from,
        [Some(1), Some(2), Some(3), Some(4), Some(5)],
        "the history up to the branch point, the kept call with its result"
    );
    assert_eq!(made.derived.source.slot, format!("local/{TASK}/0"));
    assert_eq!(made.evidence, EvidenceClass::UnverifiedSynthetic);
    assert!(made.executions.is_empty());
    // It is no refinement of the trial: the dataset never applies it there.
    let settings = PreviewSettings::new(
        resolved(&p.repo, &p.recipe)
            .model("student")
            .unwrap()
            .clone(),
    );
    assert!(preview(
        &resolved(&p.repo, &p.recipe),
        &p.repo.root,
        &PreviewRequest {
            trial: p.trial("0"),
            subject: Subject::Derived(id.clone()),
            settings,
        },
        None,
    )
    .is_err());
    // Choosing before it ran is refused.
    assert!(choose(&p.repo.root, &id, Trains::Derived, "spec", "reviewer").is_err());

    // Its run: the kept steps continued, no turn added, the verifier passes.
    p.backend.script(TASK, &[Outcome::Pass]);
    let replayed = p.replay(&p.ask(&id, None), None);
    assert!(replayed.passed, "{}", replayed.detail);
    assert!(p.continuation(&replayed.stage).prompt.is_empty());
    let listed = counterfactuals(&p.repo.root, &p.trial("0")).unwrap();
    assert_eq!(listed.len(), 1);
    assert_eq!(listed[0].evidence, EvidenceClass::VerifiedDerived);
    assert!(listed[0].executions[0].verified);

    // Side by side.
    let compared = compare(&p.repo.root, &id).unwrap();
    assert_eq!(compared.original.verification, "failed");
    let derived = compared.derived.clone().expect("its run made a trial");
    assert_eq!(derived.verification, "passed");
    assert_eq!(compared.original.actions, 2);
    assert!(compared.original.messages >= 3);
    assert_eq!(compared.branch_point, Some(4));

    // The derived execution trains, the original does not: both decisions
    // are in the review file, with their traces.
    let chosen = choose(
        &p.repo.root,
        &id,
        Trains::Derived,
        "the corrected path",
        "reviewer",
    )
    .unwrap();
    assert_eq!(chosen.lines.len(), 2);
    assert_eq!(chosen.lines[0]["decision"], "rejected");
    assert_eq!(chosen.lines[1]["decision"], "approved");
    assert!(chosen.lines.iter().all(|l| l["trace"].is_string()));
    let listed = counterfactuals(&p.repo.root, &p.trial("0")).unwrap();
    assert_eq!(listed[0].trains, Some(Trains::Derived));
    // Every earlier choice stays.
    choose(&p.repo.root, &id, Trains::Both, "both teach", "reviewer").unwrap();
    let lines = std::fs::read_to_string(p.repo.root.join("reviews/decisions.jsonl")).unwrap();
    assert_eq!(lines.lines().count(), 4);
    assert_eq!(
        counterfactuals(&p.repo.root, &p.trial("0")).unwrap()[0].trains,
        Some(Trains::Both)
    );

    assert_eq!(
        files(p.first.path()),
        recorded,
        "the recorded run is unchanged"
    );
}

#[test]
fn a_successful_original_never_implies_a_successful_derivation() {
    let p = project(Outcome::Pass);
    let id = p.derive("0", Transformation::Branch { at: 2 });
    p.backend.script(TASK, &[Outcome::Fail]);
    let replayed = p.replay(&p.ask(&id, None), None);
    assert!(!replayed.passed);
    let status = trajectories::counterfactual(&p.repo.root, &id).unwrap();
    assert_eq!(status.evidence, EvidenceClass::UnverifiedSynthetic);
    assert!(choose(&p.repo.root, &id, Trains::Derived, "spec", "reviewer").is_err());
    // The original may still be chosen alone.
    choose(
        &p.repo.root,
        &id,
        Trains::Original,
        "the original passed",
        "reviewer",
    )
    .unwrap();
    // A generated correction corrects a failed attempt only.
    assert!(derive(
        &p.repo.root,
        &CounterfactualRequest {
            trial: p.trial("0"),
            transformation: Transformation::GenerateCorrection { at: 4 },
            reason: "spec".into(),
            author: "reviewer".into(),
            proposal: None,
        }
    )
    .is_err());
}

#[test]
fn a_generated_correction_is_written_by_the_teacher_at_its_branch_point_and_verified() {
    // The run builds a dataset of what the teacher's attempts solved; the
    // correction's fork keeps only what its continuation needs.
    let solved_remotely: &[Outcome] = &[Outcome::Fail, Outcome::Fail, Outcome::Pass];
    let p = project_of(
        Outcome::Fail,
        TRAINING,
        &[
            (TASK, solved_remotely),
            ("train/002-second", solved_remotely),
        ],
    );
    // The last failed attempt of the task: the one a fork correction
    // continues.
    let id = p.derive("1", Transformation::GenerateCorrection { at: 4 });
    let made = trajectories::counterfactual(&p.repo.root, &id).unwrap();
    assert_eq!(made.derived.counterfactual.unwrap().branch_point, Some(3));
    let unnamed = check_replay(&p.repo.root, &p.ask(&id, None)).unwrap_err();
    assert!(unnamed.to_string().contains("teacher"), "{unnamed}");

    let teacher = Teacher::default();
    p.backend.script(TASK, &[Outcome::Pass]);
    let replayed = p.replay(&p.ask(&id, Some("teacher")), Some(&teacher));
    assert!(replayed.passed, "{}", replayed.detail);
    assert_eq!(p.continuation(&replayed.stage).prompt, GUIDANCE);
    // The teacher was asked once, about this trial, and held to the step
    // before the failed one.
    let asked = teacher.0.lock().unwrap().clone();
    assert_eq!(asked.len(), 1, "{asked:?}");
    assert!(asked[0].contains("step 4") && asked[0].contains("keep_through 3"));
    assert!(replayed.recipe.contains("attempts.failures"));
    assert!(
        !replayed.recipe.contains("dataset.project"),
        "{}",
        replayed.recipe
    );
    let status = trajectories::counterfactual(&p.repo.root, &id).unwrap();
    assert_eq!(status.evidence, EvidenceClass::VerifiedDerived);
}

#[test]
fn an_injected_fault_is_the_pinned_result_of_the_call_not_a_turn_the_continuation_adds() {
    let p = project(Outcome::Fail);
    let id = p.derive(
        "0",
        Transformation::InjectFault {
            at: 4,
            failure: "permission denied".into(),
        },
    );
    p.backend.script(TASK, &[Outcome::Pass]);
    let replayed = p.replay(&p.ask(&id, None), None);
    let continuation = p.continuation(&replayed.stage);
    assert_eq!(continuation.prompt, "", "the fault is no user turn");
    let [pin] = continuation.pinned.as_slice() else {
        panic!("{:?}", continuation.pinned);
    };
    assert_eq!(
        (pin.content.as_str(), pin.is_error),
        ("permission denied", true)
    );
    // What a comparison shows as an injected fault is a step whose result
    // the trace records as pinned; the recorded run has none.
    let compared = compare(&p.repo.root, &id).unwrap();
    assert!(compared.original.steps.iter().all(|s| !s.pinned));
    let derived = trajectories::counterfactual(&p.repo.root, &id).unwrap();
    assert_eq!(
        derived.derived.counterfactual.unwrap().pinned,
        continuation.pinned
    );
}

#[test]
fn a_counterfactual_is_checked_as_it_is_made_and_checking_writes_nothing() {
    let p = project(Outcome::Pass);
    let ask = |transformation| CounterfactualRequest {
        trial: p.trial("0"),
        transformation,
        reason: "spec".into(),
        author: "reviewer".into(),
        proposal: None,
    };
    let before = files(&p.repo.root);
    check_derive(&p.repo.root, &ask(Transformation::Branch { at: 2 })).unwrap();
    // The refusals of making one: a corrected reply that calls no tool, and a
    // generated correction of an attempt that passed.
    for refused in [
        Transformation::CorrectAction {
            at: 2,
            message: splinter_factory::refine::NewMessage {
                role: "assistant".into(),
                content: "done".into(),
                tool_calls: Vec::new(),
            },
        },
        Transformation::GenerateCorrection { at: 4 },
    ] {
        let request = ask(refused);
        assert!(check_derive(&p.repo.root, &request).is_err());
        assert!(derive(&p.repo.root, &request).is_err());
    }
    assert_eq!(files(&p.repo.root), before);
}
