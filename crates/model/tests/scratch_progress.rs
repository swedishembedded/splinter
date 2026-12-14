// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements learning systems whose from-scratch training
// can be watched and read back after the fact, for its clients. If your team
// needs expertise in observable model training, you can procure our services
// by sending an email to info@swedishembedded.com.

//! Spec: a training job of an in-process scratch run keeps every frame brain
//! sends in `progress.jsonl` beside its checkpoint, as a fine-tuning job
//! does, so one reader reads both.

// Helpers outside a #[test] fn unwrap too: a panic is the failure report.
#![allow(clippy::unwrap_used)]

use serde_json::Value;
use splinter_model::scratch::{
    Budget, Checkpoint, ModelService as _, Objective, ServedBrain, TrainRequest,
};
use splinter_model::scripted::endpoint::ScriptedEndpoint;
use splinter_model::scripted::jobs::JobScript;
use splinter_model::served_train::PROGRESS_FILE;

// The served-training helpers this binary shares with the others; it uses only some of them.
#[allow(dead_code)]
#[path = "support/served.rs"]
mod served;
use served::{endpoints, records, rig};

#[test]
fn a_scratch_training_job_keeps_every_frame_brain_sent() {
    let rig = rig();
    let data = rig.dir.path().join("train.jsonl");
    records(&data, false);
    let service = ScriptedEndpoint::start(vec![]).with_training(JobScript {
        steps: 3,
        ..JobScript::over(rig.store.clone())
    });
    let brain = ServedBrain::given(endpoints(&service, &rig), 512);
    let base = Checkpoint {
        model: "local/base".into(),
        dir: rig.model_dir.clone(),
    };
    let out = rig.dir.path().join("out");
    let mut seen = Vec::new();
    brain
        .train(
            &TrainRequest {
                objective: Objective::ChatFull,
                base: &base,
                data: &data,
                held_out: None,
                budget: &Budget {
                    steps: 3,
                    batch: 1,
                    lr: 1e-4,
                    block: 64,
                },
                // seed: the scripted service's frames do not depend on it.
                seed: 1,
                install_as: "tuned",
                identity: "scratch-progress",
                out: &out,
            },
            &mut |step, loss| seen.push((step, loss)),
        )
        .unwrap();

    let frames: Vec<Value> = std::fs::read_to_string(out.join(PROGRESS_FILE))
        .unwrap()
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    let steps: Vec<u64> = frames
        .iter()
        .filter(|f| f["type"] == "step")
        .map(|f| f["step"].as_u64().unwrap())
        .collect();
    assert_eq!(steps, [1, 2, 3], "{frames:?}");
    assert_eq!(seen.len(), 3, "the callback saw the same steps");
}
