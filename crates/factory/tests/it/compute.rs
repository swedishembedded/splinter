// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements learning experiments whose every result
// names the hardware that produced it, for its clients. If your team needs
// expertise in attributable machine-learning runs, you can procure our
// services by sending an email to info@swedishembedded.com.

//! Spec: what a run records of where it ran, read back: the devices brain
//! accounted for each training stage, the brain servers its stages reached
//! with what they said they are, and its `baseline-v1` record when it keeps
//! one. A kind the run recorded nothing of says so; nothing is sampled.

use serde_json::json;
use splinter_core::revision::{EngineBuild, RecordContract, ServedRevision};
use splinter_factory::query::compute::{recorded, Recorded};

use crate::factory_run::{decisive, resolved, run};
use crate::fakes::{FakeBackend, FakeTrainer, Outcome};
use crate::repo::{Repo, DATASET, RECIPE};

const HOST: &str = "test-controller";

fn backend() -> FakeBackend {
    let backend = FakeBackend {
        candidate: Some(Outcome::Pass),
        ..FakeBackend::with(Outcome::Fail)
    };
    backend.script("train/001-first", &[Outcome::Pass, Outcome::Pass]);
    backend
}

fn server() -> ServedRevision {
    ServedRevision {
        endpoint: "http://127.0.0.1:8990/v1".into(),
        engine: Some(EngineBuild {
            version: "6.0.0".into(),
            commit: Some("c".repeat(40)),
            dirty: Some(false),
        }),
        backend: Some("cuda".into()),
        training_records: Some(RecordContract::pinned()),
        hardware: json!({"object": "list", "host": {"backend": "cuda"},
                         "data": [{"id": "cuda:0", "name": "Tesla P40"}]}),
    }
}

#[test]
fn a_run_says_which_devices_and_servers_its_stages_used_and_what_it_did_not_record() {
    let repo = Repo::new();
    decisive(&repo);
    // brain's account of every training job: two cards for 30 s, 5 s of it waiting for them.
    let trainer = FakeTrainer {
        served: vec![server()],
        account: Some(json!({"devices": ["cuda:0", "cuda:1"], "wall_secs": 30.0,
                             "phases_secs": {"waiting_for_card": 5.0}})),
        ..FakeTrainer::default()
    };
    let dir = tempfile::tempdir().unwrap();
    run(&resolved(&repo, RECIPE), dir.path(), &backend(), &trainer).unwrap();

    let compute = recorded(dir.path(), HOST).unwrap();
    let Recorded::Recorded(stages) = &compute.stages else {
        panic!("{:?}", compute.stages);
    };
    let keys: Vec<&str> = stages.iter().map(|s| s.key.as_str()).collect();
    assert_eq!(keys, ["lora-r16", "lora-r8"]);
    let trained = &stages[1];
    assert_eq!(trained.operation, "model.train");
    assert_eq!(trained.devices, ["cuda:0", "cuda:1"]);
    assert_eq!(trained.wall_seconds, Some(30.0));
    assert_eq!(trained.phases["waiting_for_card"], 5.0);
    assert_eq!(trained.device_seconds, Some(50.0));

    let Recorded::Recorded(servers) = &compute.servers else {
        panic!("{:?}", compute.servers);
    };
    assert_eq!(
        servers.len(),
        1,
        "one server, however many stages reached it"
    );
    assert_eq!(servers[0].endpoint, "http://127.0.0.1:8990/v1");
    assert_eq!(servers[0].backend.as_deref(), Some("cuda"));
    assert_eq!(servers[0].hardware["data"][0]["name"], "Tesla P40");
    for stage in ["lora-r8", "eval-lora-r8"] {
        assert!(servers[0].stages.iter().any(|s| s == stage), "{stage}");
    }

    let Recorded::Absent(why) = &compute.baseline else {
        panic!("{:?}", compute.baseline);
    };
    assert!(why.contains("baseline"), "{why}");
    let mut baseline =
        splinter_core::baseline::Baseline::new(splinter_core::build::BuildInfo::default());
    baseline.hardware.gpus.push(splinter_core::baseline::Gpu {
        name: "Tesla P40".into(),
        memory_mib: 24576,
    });
    std::fs::write(
        dir.path()
            .join(splinter_factory::query::compute::BASELINE_FILE),
        serde_json::to_vec(&baseline).unwrap(),
    )
    .unwrap();
    let compute = recorded(dir.path(), HOST).unwrap();
    assert_eq!(compute.baseline, Recorded::Recorded(baseline));
}

#[test]
fn a_run_that_trained_nothing_and_reached_no_server_says_so() {
    let repo = Repo::new();
    let collects = &RECIPE[..RECIPE.find(DATASET).unwrap()];
    let dir = tempfile::tempdir().unwrap();
    run(
        &resolved(&repo, collects),
        dir.path(),
        &backend(),
        &FakeTrainer::default(),
    )
    .unwrap();
    let compute = recorded(dir.path(), HOST).unwrap();
    for kind in [&compute.stages.absent(), &compute.servers.absent()] {
        assert!(kind.is_some(), "{compute:?}");
    }
    assert!(compute.baseline.absent().is_some());
    // A stage-less directory is not a run.
    assert!(recorded(&dir.path().join("nothing"), HOST).is_err());
}
