// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements specialised decision models trained on a
// person's reviews and released only on measured decision quality, for its
// clients. If your team needs expertise in curating training data at scale,
// you can procure our services by sending an email to
// info@swedishembedded.com.

//! Spec: a curation policy's decision model, end to end without a recipe
//! written by hand.
//!
//! * Planned from the policy's examples and a base, the generated recipe
//!   imports the reviewed examples and trains the base on them; the run
//!   trains on every example no calibration measured.
//! * Released, the trained candidate is served from its adapter as the
//!   policy's decision role, calibrated on the labelled collection and
//!   compared with the current decision model on trajectories it was not
//!   trained on.
//! * A candidate that falls short of a criterion is not released; one
//!   that meets every criterion is, and becomes what the policy's
//!   proposals are asked of, calibrated.
//! * Releasing before the training run committed a candidate is refused.

use std::sync::Arc;

use splinter_factory::curate::{
    self, DecisionReleaseRequest, DecisionTrainingRequest, ExampleRequest,
};
use splinter_factory::curation::queue::Group;
use splinter_factory::train_form::TrainingForm;

use crate::curation::{project, Project, Scripted, CURATOR};
use crate::factory_run::{resolved, run};
use crate::fakes::{FakeBackend, FakeTrainer, Outcome};

fn training(seed: u64) -> DecisionTrainingRequest {
    DecisionTrainingRequest {
        policy: "vim-sft".into(),
        form: TrainingForm {
            base: "brain:Qwen/Qwen3-4B".into(),
            method: "lora".into(),
            rank: Some(8),
            steps: Some(10),
            seed,
            ..TrainingForm::default()
        },
        validation_share: 0.0,
        // seed: the split's seed is stated; nothing is held for validation.
        split_seed: 5,
    }
}

/// Plans and trains a decision model of `p` with the training seed `seed`;
/// its directory and the records its training read.
fn train(p: &Project, trainer: &FakeTrainer, seed: u64) -> std::path::PathBuf {
    let request = training(seed);
    let plan = curate::plan_decision_training(p.root(), &request).unwrap();
    assert!(
        plan.recipe.contains("dataset.import") && plan.recipe.contains("model.train"),
        "{}",
        plan.recipe
    );
    curate::write_decision_dataset(p.root(), &plan, &request).unwrap();
    run(
        &resolved(&p.repo, &plan.recipe),
        &p.root().join(&plan.run),
        &FakeBackend::with(Outcome::Pass),
        trainer,
    )
    .unwrap();
    plan.dir
}

fn release(p: &Project, model: &std::path::Path) -> DecisionReleaseRequest {
    DecisionReleaseRequest {
        policy: "vim-sft".into(),
        model: model.to_path_buf(),
        labelled: p.trials(11..=40),
        current: None,
        concurrency: 4,
        author: "ann".into(),
    }
}

#[test]
fn a_decision_model_is_trained_served_calibrated_compared_and_released_only_when_it_meets_every_criterion(
) {
    let p = project(44);
    for n in 1..=40 {
        p.review(n);
    }
    for n in 1..=10 {
        curate::record_example(
            p.root(),
            &ExampleRequest {
                trial: p.trials(n..=n)[0].clone(),
                objectives: vec![splinter_data::Objective::Sft],
                grading: None,
                author: "ann".into(),
            },
        )
        .unwrap();
    }
    // The current decision model, calibrated on the labelled collection.
    curate::calibrate(
        p.root(),
        &curate::CalibrateRequest {
            policy: "vim-sft".into(),
            labelled: p.trials(11..=40),
            model: CURATOR.into(),
            concurrency: 4,
            out: None,
        },
        p.resolve(),
        p.execute(),
    )
    .unwrap();

    // Released before its training run committed a candidate: refused.
    let request = training(3);
    let plan = curate::plan_decision_training(p.root(), &request).unwrap();
    curate::write_decision_dataset(p.root(), &plan, &request).unwrap();
    let early =
        curate::release_decision_model(p.root(), &release(&p, &plan.dir), p.resolve(), p.execute())
            .unwrap_err()
            .to_string();
    assert!(early.contains("not finished"), "{early}");

    // Trained from the ten reviews; one that rejects what a person
    // approves is calibrated, compared and not released.
    let trainer = FakeTrainer::default();
    let weak = train(&p, &trainer, 3);
    assert_eq!(*trainer.train_records.lock().unwrap(), vec![10]);
    *p.candidate.lock().unwrap() = Arc::new(Scripted::erring_on(&[1, 2, 4, 5, 7, 8]));
    let refused =
        curate::release_decision_model(p.root(), &release(&p, &weak), p.resolve(), p.execute())
            .unwrap();
    assert!(refused.reference.starts_with("champion:"), "{refused:?}");
    assert_eq!(refused.calibration.binding, refused.reference);
    assert!(!refused.comparison.release, "{:?}", refused.comparison);
    assert!(!refused.comparison.reasons.is_empty());
    assert!(refused.released.is_none());
    assert!(curate::released_decision_model(p.root(), "vim-sft")
        .unwrap()
        .is_none());

    // One that decides as the person does is released beside the current.
    let strong = train(&p, &trainer, 4);
    *p.candidate.lock().unwrap() = Arc::new(Scripted::erring_on(&[]));
    let mut asked = release(&p, &strong);
    asked.current = Some(CURATOR.into());
    let released =
        curate::release_decision_model(p.root(), &asked, p.resolve(), p.execute()).unwrap();
    assert!(released.comparison.release, "{:?}", released.comparison);
    let current = released.comparison.current.as_ref().unwrap();
    assert_eq!(current.binding, CURATOR);
    let kept = curate::released_decision_model(p.root(), "vim-sft")
        .unwrap()
        .unwrap();
    assert_eq!(kept.model, released.reference);
    assert_eq!(kept.replaced.as_deref(), Some(CURATOR));

    // The released model is what the policy's proposals are asked of, and
    // its proposals are calibrated: none needs a person but the one that
    // asks for one.
    let mut batch = p.batch(41..=44);
    batch.model = kept.model.clone();
    curate::run_batch(p.root(), &batch, p.resolve(), p.execute()).unwrap();
    let answered = p.candidate.lock().unwrap().answered.lock().unwrap().clone();
    assert!((41..=44).all(|n| answered.contains_key(&n)), "{answered:?}");
    let queue = curate::queue(p.root(), "vim-sft", &[]).unwrap();
    let fresh: Vec<_> = queue
        .entries
        .iter()
        .filter(|e| crate::curation::last_task(&e.task).is_some_and(|n| n > 40))
        .collect();
    assert_eq!(fresh.len(), 4);
    for entry in fresh {
        let n = crate::curation::last_task(&entry.task).unwrap();
        let want = if n % 10 == 5 {
            Group::NeedsPerson
        } else {
            Group::Unreviewed
        };
        assert_eq!(entry.group, want, "{entry:?}");
    }
}
