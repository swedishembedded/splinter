// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements counterfactual agent trajectories made in
// batches over many recorded trajectories, resumed where they stopped, for
// its clients. If your team needs expertise in turning agent failures and
// detours into verified training data, you can procure our services by
// sending an email to info@swedishembedded.com.

//! Spec: a counterfactual batch over the trajectories marked in the
//! Trajectories view.
//!
//! * `:cf-batch propose MODEL` and `:cf-batch apply KIND REASON` ask the
//!   SDK's batch over exactly the marked trajectories (else the selected
//!   one), started as a detached job; an applied kind that names messages
//!   is refused before anything is asked, as are a read-only session and
//!   any other view.
//! * Each marked trial is resolved to the slot its own pass recorded it in.
//! * The page of trajectories carries the project's counterfactual batch
//!   runs as the SDK reads them, so the view shows their progress.

use std::path::Path;

use splinter_app::control::counterfactual::{batch_request, BatchHow, CounterfactualBatchAsk};
use splinter_app::control::Request;
use splinter_app::demo;
use splinter_app::input::Key;
use splinter_app::model::{RunId, TrajectoriesAt, TrialKey};
use splinter_app::read::{ProjectSource, RunDirectories};
use splinter_app::Effect;
use splinter_sdk::counterfactuals::{
    self, BatchMode, BatchState, TransformationKind, DEFAULT_CONCURRENCY,
};

use crate::fixture::{self, Session, ENTER};
use crate::trajectories::{delivered, row};

fn session(read_only: bool) -> Session {
    let mut model = fixture::model();
    delivered(
        &mut model,
        TrajectoriesAt::default(),
        vec![row("train/a", "original"), row("train/b", "original")],
        2,
    );
    let mut s = Session::new(model);
    s.state.read_only = read_only;
    s.keys(&[Key::ch('y'), Key::ch('g'), Key::ch('g')]);
    s
}

fn command(s: &mut Session, line: &str) -> Vec<Request> {
    let before = s.effects.len();
    s.keys(&[Key::ch(':')]);
    s.typed(line);
    s.keys(&[ENTER]);
    s.effects
        .drain(before..)
        .filter_map(|e| match e {
            Effect::Control(r) => Some(r),
            _ => None,
        })
        .collect()
}

fn ask(trials: Vec<TrialKey>, how: BatchHow) -> Request {
    Request::CounterfactualBatch(Box::new(CounterfactualBatchAsk { trials, how }))
}

#[test]
fn a_batch_is_asked_over_the_marked_trajectories_else_the_selected_one() {
    let mut s = session(false);
    let apply = BatchHow::Apply {
        transformation: TransformationKind::AlternativeSolution,
        reason: "solve it afresh".into(),
    };
    // The selected trajectory, when none is marked.
    assert_eq!(
        command(
            &mut s,
            "cf-batch apply alternative-solution solve it afresh"
        ),
        [ask(vec![fixture::key("train/a", 0)], apply.clone())]
    );
    // Exactly the marked ones.
    s.keys(&[Key::ch('c'), Key::ch('j'), Key::ch('c')]);
    assert_eq!(
        command(
            &mut s,
            "cf-batch apply alternative-solution solve it afresh"
        ),
        [ask(
            vec![fixture::key("train/a", 0), fixture::key("train/b", 0)],
            apply
        )]
    );
    assert_eq!(
        command(&mut s, "cf-batch propose hosted:org/proposer"),
        [ask(
            vec![fixture::key("train/a", 0), fixture::key("train/b", 0)],
            BatchHow::Propose {
                model: "hosted:org/proposer".into()
            }
        )]
    );
}

#[test]
fn what_cannot_be_a_batch_is_refused_before_anything_is_asked() {
    let mut s = session(false);
    for (line, why) in [
        ("cf-batch apply branch why", "propose it with a model"),
        ("cf-batch apply alternative-solution", "REASON"),
        ("cf-batch", "cf-batch propose MODEL"),
        ("cf-batch apply nonsense why", "not a transformation"),
    ] {
        assert!(command(&mut s, line).is_empty(), "{line}");
        let said = &s.state.notice.as_ref().unwrap().text;
        assert!(said.contains(why), "{line}: {said}");
    }
    // Only the Trajectories view has marks to make a batch of.
    s.keys(&[Key::ch('u')]);
    assert!(command(&mut s, "cf-batch propose hosted:org/proposer").is_empty());
    let said = &s.state.notice.as_ref().unwrap().text;
    assert!(said.contains("Trajectories view"), "{said}");

    let mut s = session(true);
    assert!(command(&mut s, "cf-batch propose hosted:org/proposer").is_empty());
    let said = &s.state.notice.as_ref().unwrap().text;
    assert!(
        said.contains("read-only") && said.contains("splinter trajectories batch"),
        "{said}"
    );
}

#[test]
fn each_marked_trial_is_resolved_to_the_slot_its_own_pass_recorded_it_in() {
    let dir = tempfile::tempdir().unwrap();
    let project = demo::build(&dir.path().join("demo")).unwrap();
    let root = project.root.clone();
    let trials = root.join(demo::RUN).join("local/trials.jsonl");
    // The stage's last slots were run by a second pass.
    let text = std::fs::read_to_string(&trials).unwrap();
    let second = text
        .lines()
        .map(|line| {
            let mut trial: serde_json::Value = serde_json::from_str(line).unwrap();
            if trial["slot"]["slot"] == 2 {
                trial["slot"]["pass"] = "second".into();
            }
            trial.to_string()
        })
        .collect::<Vec<_>>()
        .join("\n");
    std::fs::write(&trials, second).unwrap();
    let mut config = splinter_sdk::Config::from_vars(|_| None, &dir.path().join("home"));
    config.working_dir = root.clone();
    let trial = |pass: &str, slot: u32| TrialKey {
        run: RunId(demo::RUN.into()),
        stage: "local".into(),
        pass: pass.into(),
        task: "train/001-first".into(),
        slot,
        attempt: 0,
    };
    let request = batch_request(
        &config,
        &CounterfactualBatchAsk {
            trials: vec![trial("local", 0), trial("second", 2)],
            how: BatchHow::Apply {
                transformation: TransformationKind::AlternativeSolution,
                reason: "solve it afresh".into(),
            },
        },
    )
    .unwrap();
    let slots: Vec<&str> = request.selection.iter().map(|t| t.slot.as_str()).collect();
    assert_eq!(
        slots,
        ["local/train/001-first/0", "second/train/001-first/2"]
    );
    assert_eq!(request.concurrency, DEFAULT_CONCURRENCY);
    assert!(matches!(request.mode, BatchMode::Apply { .. }));
    // The SDK plans exactly those trajectories, nothing written.
    let plan = counterfactuals::preview_batch(&root, &request).unwrap();
    assert_eq!(plan.pending.len(), 2, "{plan:?}");
    // A trial no pass recorded is named, not guessed at.
    let error = batch_request(
        &config,
        &CounterfactualBatchAsk {
            trials: vec![trial("local", 2)],
            how: BatchHow::Propose {
                model: "hosted:org/proposer".into(),
            },
        },
    )
    .unwrap_err();
    assert!(error.contains("local/train/001-first#2.0"), "{error}");
}

/// A counterfactual batch run `id` of `items` items, `done` of them done,
/// held by a controller.
fn running_batch(project: &Path, id: &str, items: usize, done: usize) {
    let inputs = project.join("trajectories/batches").join(id).join("items");
    std::fs::create_dir_all(&inputs).unwrap();
    for i in 0..items {
        std::fs::write(inputs.join(format!("{i:016x}.json")), "{}").unwrap();
    }
    let run = project.join("runs/counterfactuals").join(id);
    std::fs::create_dir_all(run.join("state")).unwrap();
    std::fs::write(run.join("recipe.lock.json"), "{}").unwrap();
    std::fs::write(
        run.join("recipe.yaml"),
        "schema: splinter.recipe/v2\nname: counterfactual-apply\nstages: []\n",
    )
    .unwrap();
    let stage = |name: String, state: &str| {
        let seed = name
            .bytes()
            .fold(0u64, |h, b| h.wrapping_mul(31).wrapping_add(u64::from(b)));
        let hex = format!("{seed:016x}").repeat(4);
        serde_json::json!({
            "stage_id": format!("blake3:{hex}"), "name": name,
            "kind": "counterfactual.apply", "state": state, "version": 1,
            "product": null, "error": null, "updated_at": 900
        })
    };
    let mut stages = vec![stage("apply".into(), "running")];
    for i in 0..done {
        stages.push(stage(format!("_items/apply/{i}"), "completed"));
    }
    let status = serde_json::json!({
        "schema": "splinter.run-status/1", "published_at": 900,
        "lease": {"owner": "other:42@ns:7", "token": 1, "expires_at": u64::MAX / 2},
        "stages": stages
    });
    std::fs::write(run.join("state/status.json"), status.to_string()).unwrap();
}

#[test]
fn the_page_of_trajectories_carries_the_counterfactual_batches_and_their_progress() {
    let dir = tempfile::tempdir().unwrap();
    let project = demo::build(dir.path()).unwrap();
    running_batch(&project.root, "0123456789abcdef", 3, 1);
    // seed: the observations' intervals; the listing reads none.
    let source = RunDirectories::discover(&project.root)
        .with_seed(3)
        .with_services(demo::services(&project.root).unwrap());
    let page = source.trajectories(&TrajectoriesAt::default()).unwrap();
    let [batch] = page.batches.as_slice() else {
        panic!("{:?}", page.batches);
    };
    assert_eq!(batch.id, "0123456789abcdef");
    assert_eq!(batch.kind, "apply");
    assert_eq!(batch.run.0, "runs/counterfactuals/0123456789abcdef");
    assert_eq!((batch.total, batch.done), (Some(3), 1));
    assert_eq!(batch.state, BatchState::Running);
}
