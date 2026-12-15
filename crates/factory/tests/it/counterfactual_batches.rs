// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements counterfactual agent trajectories proposed
// by a model or made in batches, applied only once a person accepts them,
// for its clients. If your team needs expertise in turning agent failures
// and detours into verified training data, you can procure our services by
// sending an email to info@swedishembedded.com.

//! Spec: counterfactuals proposed by a model and made in batches.
//!
//! * A model's proposal is structured data checked against the trajectory:
//!   a transformation it cannot take is kept with the reason and proposes
//!   nothing. A proposal changes nothing until a person accepts it; the
//!   counterfactual then names the proposal, and accepting it again makes
//!   no second one.
//! * A batch is a factory run with one item per trajectory. Stopped mid-way,
//!   it stores what it committed, and run again it does only the rest:
//!   no trajectory is asked about twice.
//! * A transformation that names no message is applied to every selected
//!   trajectory; run again, the batch does nothing.

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::{Arc, Mutex};

use splinter_agent::solve::Model;
use splinter_core::factory::execution::ModelBinding;
use splinter_factory::execute::{Models, Thinking};
use splinter_factory::refine::{Transformation, TransformationKind, TrialName};
use splinter_factory::resolve::Resolved;
use splinter_factory::run::{Factory, ItemRetry, Services};
use splinter_factory::trajectories::{
    accept, counterfactuals, proposals, run_batch, AcceptRequest, BatchMode, BatchRequest,
};
use sven_sdk::model::{CompletionRequest, ModelProvider, ResponseEvent, ResponseStream};

use crate::curation::{last_task, project, resolver};
use crate::fakes::{FakeBackend, FakeTrainer, Outcome};

const PROPOSER: &str = "hosted:org/proposer";

/// A proposing model: it proposes a branch at the trajectory's step 4, and
/// on task 3 the removal of the request, which the trajectory cannot take.
/// After `down_after` answers it fails every call.
#[derive(Default)]
struct Proposer {
    answered: Mutex<BTreeMap<usize, usize>>,
    down_after: Mutex<Option<usize>>,
}

/// The message id of step `step` the request text names.
fn message(text: &str, step: u64) -> String {
    let end = text
        .rfind(&format!("#{step}\\\""))
        .expect("the input names the step");
    let start = text[..end].rfind("\\\"").unwrap() + 2;
    text[start..end + format!("#{step}").len()].to_owned()
}

#[async_trait::async_trait]
impl ModelProvider for Proposer {
    fn name(&self) -> &str {
        "scripted"
    }
    fn model_name(&self) -> &str {
        "proposer-1"
    }
    async fn complete(&self, request: CompletionRequest) -> anyhow::Result<ResponseStream> {
        let text = serde_json::to_string(&request.messages).unwrap_or_default();
        {
            let answers: usize = self.answered.lock().unwrap().values().sum();
            if self
                .down_after
                .lock()
                .unwrap()
                .is_some_and(|n| answers >= n)
            {
                anyhow::bail!("HTTP 400 Bad Request: the model is not served here");
            }
        }
        let n = last_task(&text).expect("the input names its task");
        *self.answered.lock().unwrap().entry(n).or_insert(0) += 1;
        let reply = if n == 3 {
            serde_json::json!({ "transformations": [{
                "kind": "remove-instructions", "messages": [message(&text, 1)],
                "reason": "the request says too much" }] })
        } else {
            serde_json::json!({ "transformations": [{
                "kind": "branch", "messages": [message(&text, 4)],
                "reason": "the second action is where it can do better" }] })
        };
        Ok(Box::pin(futures::stream::iter(vec![
            Ok(ResponseEvent::TextDelta(reply.to_string())),
            Ok(ResponseEvent::Done),
        ])))
    }
}

struct Serving(Arc<Proposer>);

impl Models for Serving {
    fn model(&self, _: &ModelBinding, _: Thinking) -> Result<Model, String> {
        Ok(Model::new(self.0.clone(), "scripted/proposer-1"))
    }
}

fn executor(proposer: Arc<Proposer>) -> impl Fn(&Resolved, &Path) -> Result<(), String> {
    move |resolved, dir| {
        let backend = FakeBackend::with(Outcome::Pass);
        let trainer = FakeTrainer::default();
        let models = Serving(proposer.clone());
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
                attempts: 1,
                first_pause: std::time::Duration::from_millis(1),
            });
        factory.run().map(|_| ()).map_err(|e| e.to_string())
    }
}

fn proposing(trials: Vec<TrialName>, concurrency: usize) -> BatchRequest {
    BatchRequest {
        mode: BatchMode::Propose {
            model: PROPOSER.into(),
        },
        selection: trials,
        concurrency,
        author: "reviewer".into(),
        out: None,
    }
}

#[test]
fn a_proposal_is_checked_and_kept_until_a_person_accepts_it() {
    let p = project(3);
    let root = p.root().to_path_buf();
    let model = Arc::new(Proposer::default());
    let report = run_batch(
        &root,
        &proposing(p.trials(1..=3), 2),
        resolver(),
        executor(model.clone()),
    )
    .unwrap();
    assert_eq!(report.stored, 3);
    let listed = proposals(&root, None).unwrap();
    assert_eq!(listed.len(), 3);
    assert!(listed
        .iter()
        .all(|s| s.accepted.iter().all(Option::is_none)));
    // Nothing is made before a person accepts.
    for trial in p.trials(1..=3) {
        assert!(counterfactuals(&root, &trial).unwrap().is_empty());
    }
    let refused = listed
        .iter()
        .find(|s| s.proposal.task.starts_with("train/003"))
        .unwrap();
    assert!(refused.proposal.transformations.is_empty());
    assert!(
        refused
            .proposal
            .problems
            .iter()
            .any(|w| w.contains("request")),
        "{:?}",
        refused.proposal.problems
    );
    let ask = |proposal: &splinter_core::digest::Digest| AcceptRequest {
        proposal: proposal.clone(),
        index: Some(0),
        author: "reviewer".into(),
    };
    assert!(accept(&root, &ask(&refused.proposal.id)).is_err());

    let first = listed
        .iter()
        .find(|s| s.proposal.task.starts_with("train/001"))
        .unwrap();
    let made = accept(&root, &ask(&first.proposal.id)).unwrap();
    let cf = made[0].derived.counterfactual.clone().unwrap();
    assert_eq!(cf.transformation, Transformation::Branch { at: 4 });
    assert_eq!(cf.proposal.as_ref(), Some(&first.proposal.id));
    let again = accept(&root, &ask(&first.proposal.id)).unwrap();
    assert_eq!(again[0].id, made[0].id, "accepted again, it is the same");
    let trial = &p.trials(1..=1)[0];
    assert_eq!(counterfactuals(&root, trial).unwrap().len(), 1);
    let listed = proposals(&root, Some(trial)).unwrap();
    assert_eq!(listed.len(), 1);
    assert_eq!(listed[0].accepted, [Some(made[0].id.clone())]);
}

#[test]
fn a_batch_stopped_midway_continues_without_asking_twice() {
    let p = project(8);
    let root = p.root().to_path_buf();
    let model = Arc::new(Proposer::default());
    *model.down_after.lock().unwrap() = Some(3);
    let stopped = run_batch(
        &root,
        &proposing(p.trials(1..=8), 1),
        resolver(),
        executor(model.clone()),
    );
    let answered_before: usize = model.answered.lock().unwrap().values().sum();
    assert_eq!(answered_before, 3, "it stopped mid-way");
    assert!(stopped.is_err());
    assert_eq!(
        proposals(&root, None).unwrap().len(),
        3,
        "what it did is stored"
    );

    *model.down_after.lock().unwrap() = None;
    let report = run_batch(
        &root,
        &proposing(p.trials(1..=8), 1),
        resolver(),
        executor(model.clone()),
    )
    .unwrap();
    assert_eq!(report.plan.pending.len(), 5);
    assert_eq!(report.plan.done.len(), 3);
    let answered = model.answered.lock().unwrap().clone();
    assert_eq!(answered.len(), 8);
    assert!(
        answered.values().all(|n| *n == 1),
        "each asked once: {answered:?}"
    );
    assert_eq!(proposals(&root, None).unwrap().len(), 8);
}

#[test]
fn a_transformation_that_names_no_message_is_applied_to_every_selected_trajectory_once() {
    let p = project(4);
    let root = p.root().to_path_buf();
    let model = Arc::new(Proposer::default());
    let apply = BatchRequest {
        mode: BatchMode::Apply {
            transformation: TransformationKind::AlternativeSolution,
            reason: "another way to solve each".into(),
        },
        selection: p.trials(1..=4),
        concurrency: 2,
        author: "reviewer".into(),
        out: None,
    };
    let report = run_batch(&root, &apply, resolver(), executor(model.clone())).unwrap();
    assert_eq!(report.stored, 4);
    for trial in p.trials(1..=4) {
        let made = counterfactuals(&root, &trial).unwrap();
        assert_eq!(made.len(), 1);
        assert_eq!(
            made[0]
                .derived
                .counterfactual
                .as_ref()
                .unwrap()
                .transformation,
            Transformation::AlternativeSolution
        );
        assert_eq!(made[0].author, "reviewer");
    }
    let again = run_batch(&root, &apply, resolver(), executor(model.clone())).unwrap();
    assert!(again.plan.pending.is_empty());
    assert_eq!((again.plan.done.len(), again.stored), (4, 0));
    // A transformation that names messages is the model's to locate.
    let branch = BatchRequest {
        mode: BatchMode::Apply {
            transformation: TransformationKind::Branch,
            reason: "spec".into(),
        },
        ..apply
    };
    assert!(run_batch(&root, &branch, resolver(), executor(model)).is_err());
}
