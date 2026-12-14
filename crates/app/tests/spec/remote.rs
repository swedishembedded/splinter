// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements long-running experiments that their
// researchers can follow from any machine without being able to disturb
// them, for its clients. If your team needs expertise in remote monitoring
// of machine-learning jobs, you can procure our services by sending an
// email to info@swedishembedded.com.

//! Spec: a run whose controller runs on another host and records a status
//! endpoint is read through the endpoint (its runs, stages, trials,
//! conversation and events), and from its files again once nothing answers
//! there; a dataset's records and the run's compute are read through it
//! as the local queries read them.

use splinter_app::demo;
use splinter_app::model::{Origin, StageState};
use splinter_app::read::{ProjectSource, RunDirectories};
use splinter_sdk::endpoint::{serve_run, Bind, ENDPOINT_FILE, TOKEN_FILE};

#[test]
fn a_run_served_from_another_host_is_read_through_its_endpoint() {
    let dir = tempfile::tempdir().unwrap();
    let project = demo::build(dir.path()).unwrap();
    let (run, forked) = (
        project.root.join(demo::RUN),
        project.root.join(demo::FORKED_RUN),
    );
    // The endpoint the first run records serves its fork, so what is read
    // through it (stages a fork brought over) is told apart from the first
    // run's own files (every stage computed).
    let served = serve_run(
        &forked,
        "controller-host",
        None,
        Some(Bind::loopback()),
        None,
    )
    .unwrap()
    .expect("asked, so served");
    for file in [ENDPOINT_FILE, TOKEN_FILE] {
        std::fs::copy(forked.join(file), run.join(file)).unwrap();
    }
    let source = RunDirectories::discover(&project.root).on_host("reader-host");
    let id = splinter_app::model::RunId(demo::RUN.to_owned());

    let stages = source.stages(&id).unwrap();
    assert!(
        stages.iter().any(|s| matches!(s.origin, Origin::Forked(_))),
        "read through the endpoint: {stages:#?}"
    );
    let summary = source
        .runs()
        .unwrap()
        .into_iter()
        .find(|r| r.id == id)
        .unwrap();
    assert_eq!(
        summary.stages.completed, summary.stages.total,
        "{summary:?}"
    );
    let attempts = stages
        .iter()
        .find(|s| s.has_trials && s.operation.as_deref() == Some("attempt.collect"))
        .expect("an attempt stage");
    let trials = source.trials(&id, &attempts.key).unwrap();
    assert!(!trials.is_empty());
    let traced = trials.iter().find(|t| t.has_trace).expect("a traced trial");
    let part = source.conversation(&traced.key, 0, 2).unwrap();
    assert!(!part.steps.is_empty() && part.total >= part.steps.len());
    assert!(!source.events(&id, 20).unwrap().is_empty());

    // Nothing answers there now: the run's own files are read again.
    drop(served);
    std::fs::copy(forked.join(ENDPOINT_FILE), run.join(ENDPOINT_FILE)).unwrap();
    let stages = source.stages(&id).unwrap();
    assert!(
        stages
            .iter()
            .all(|s| s.state == StageState::Completed && s.origin == Origin::Computed),
        "{stages:#?}"
    );
}

#[test]
fn a_run_says_whether_it_was_read_from_its_database_files_or_endpoint() {
    use splinter_app::model::ReadSource;
    use splinter_app::value::Reading;
    use splinter_sdk::store::factory::observed;

    let dir = tempfile::tempdir().unwrap();
    let project = demo::build(dir.path()).unwrap();
    let run = project.root.join(demo::RUN);
    let id = splinter_app::model::RunId(demo::RUN.to_owned());
    let source_of = |source: &RunDirectories| {
        source
            .runs()
            .unwrap()
            .into_iter()
            .find(|r| r.id == id)
            .unwrap()
            .source
    };
    // The demo's controller names no host; one on "controller-host" is
    // published in its status, as a controller there publishes it.
    let status_path = run.join("state/status.json");
    let mut status: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&status_path).unwrap()).unwrap();
    status["lease"]["owner"] = "controller-host:1@pid:[1]:1".into();
    std::fs::write(&status_path, serde_json::to_vec(&status).unwrap()).unwrap();
    assert!(observed::lease(&run).unwrap().is_some());

    let here = RunDirectories::discover(&project.root).on_host("controller-host");
    assert_eq!(source_of(&here), Reading::Measured(ReadSource::Database));
    let elsewhere = RunDirectories::discover(&project.root).on_host("reader-host");
    assert_eq!(source_of(&elsewhere), Reading::Measured(ReadSource::Files));

    let served = serve_run(&run, "controller-host", None, Some(Bind::loopback()), None)
        .unwrap()
        .expect("asked, so served");
    let reach = served.serving().unwrap().reach();
    assert_eq!(
        source_of(&elsewhere),
        Reading::Measured(ReadSource::Endpoint(reach))
    );
}

#[test]
fn training_curves_read_through_an_endpoint_carry_checkpoints_and_the_selected_step() {
    let dir = tempfile::tempdir().unwrap();
    let project = demo::build(dir.path()).unwrap();
    let run = project.root.join(demo::RUN);
    let id = splinter_app::model::RunId(demo::RUN.to_owned());
    let local = RunDirectories::discover(&project.root).on_host("reader-host");
    let training = local
        .stages(&id)
        .unwrap()
        .into_iter()
        .find(|s| s.trains())
        .expect("a training stage");
    let from_files = local.training(&id, &training.key).unwrap();
    assert!(from_files.selected_step.is_some() && !from_files.checkpoints.is_empty());

    let _served = serve_run(&run, "controller-host", None, Some(Bind::loopback()), None)
        .unwrap()
        .expect("asked, so served");
    let remote = RunDirectories::discover(&project.root).on_host("reader-host");
    let summary = remote
        .runs()
        .unwrap()
        .into_iter()
        .find(|r| r.id == id)
        .unwrap();
    assert_eq!(summary.source.value().map(|s| s.name()), Some("endpoint"));
    let through = remote.training(&id, &training.key).unwrap();
    assert_eq!(through.selected_step, from_files.selected_step);
    assert_eq!(through.checkpoints, from_files.checkpoints);
    assert_eq!(through.last_step, from_files.last_step);
}

/// Counts the requests of each route the endpoint is asked.
struct Counting {
    routes: splinter_sdk::endpoint::Routes<'static>,
    asked: std::sync::Mutex<std::collections::BTreeMap<String, usize>>,
}

impl splinter_sdk::endpoint::Handler for Counting {
    fn answer(&self, request: &splinter_sdk::endpoint::Request) -> splinter_sdk::endpoint::Answer {
        *self
            .asked
            .lock()
            .unwrap()
            .entry(request.path.clone())
            .or_default() += 1;
        self.routes.answer(request)
    }
}

#[test]
fn a_conversation_read_through_an_endpoint_looks_its_trial_up_once() {
    use std::sync::Arc;

    use splinter_app::read::EndpointRun;
    use splinter_sdk::endpoint::{start, Client, Routes, Token};

    let dir = tempfile::tempdir().unwrap();
    let project = demo::build(dir.path()).unwrap();
    let run = project.root.join(demo::RUN);
    let id = splinter_app::model::RunId(demo::RUN.to_owned());
    let counting = Arc::new(Counting {
        routes: Routes::run(&run, "controller-host", None),
        asked: std::sync::Mutex::new(std::collections::BTreeMap::new()),
    });
    let token = Token::generate().unwrap();
    let server = start(Bind::loopback(), None, token.clone(), counting.clone()).unwrap();
    let remote = EndpointRun::new(
        id.clone(),
        Client::new(&server.address().to_string(), token),
    );
    let attempts = remote
        .stages(&id)
        .unwrap()
        .into_iter()
        .find(|s| s.has_trials && s.operation.as_deref() == Some("attempt.collect"))
        .expect("an attempt stage");
    let trials = remote.trials(&id, &attempts.key).unwrap();
    let traced = trials.iter().find(|t| t.has_trace).expect("a traced trial");
    counting.asked.lock().unwrap().clear();

    let first = remote.conversation(&traced.key, 0, 1).unwrap();
    assert!(first.total >= 2, "{}", first.total);
    for from in 1..first.total.min(4) {
        let part = remote.conversation(&traced.key, from, 1).unwrap();
        assert_eq!(part.steps[0].index, from);
    }
    let asked = counting.asked.lock().unwrap().clone();
    assert_eq!(asked.get("/v1/run/trials"), Some(&1), "{asked:?}");
    assert!(
        asked.get("/v1/run/trial").is_some_and(|n| *n >= 2),
        "{asked:?}"
    );
}

#[test]
fn a_run_whose_endpoint_stopped_answering_is_listed_from_its_files() {
    use splinter_app::model::ReadSource;
    use splinter_app::value::Reading;

    let dir = tempfile::tempdir().unwrap();
    let project = demo::build(dir.path()).unwrap();
    let run = project.root.join(demo::RUN);
    let id = splinter_app::model::RunId(demo::RUN.to_owned());
    let source = RunDirectories::discover(&project.root).on_host("reader-host");
    let listed = |source: &RunDirectories| {
        source
            .runs()
            .unwrap()
            .into_iter()
            .find(|r| r.id == id)
            .unwrap()
    };

    // A controller killed while it served leaves its record saying so.
    let served = serve_run(&run, "controller-host", None, Some(Bind::loopback()), None)
        .unwrap()
        .expect("asked, so served");
    let left = std::fs::read(run.join(ENDPOINT_FILE)).unwrap();
    let address = served.serving().unwrap().address;
    assert!(matches!(
        listed(&source).source,
        Reading::Measured(ReadSource::Endpoint(_))
    ));
    drop(served);
    std::fs::write(run.join(ENDPOINT_FILE), &left).unwrap();
    let summary = listed(&source);
    assert_eq!(summary.source, Reading::Measured(ReadSource::Files));
    assert_eq!(
        summary.stages.completed, summary.stages.total,
        "{summary:?}"
    );

    // Its next controller serves at the same address with a new token: the
    // reader follows it there.
    let again = serve_run(
        &run,
        "controller-host",
        None,
        Some(Bind {
            address,
            allow_plaintext: false,
        }),
        None,
    )
    .unwrap()
    .expect("asked, so served");
    assert_eq!(again.serving().unwrap().address, address);
    assert_eq!(
        listed(&source).source,
        Reading::Measured(ReadSource::Endpoint(address.to_string()))
    );
}

/// Each stage's key with whether it is sealed and whether it is interactive.
fn flags(stages: &[splinter_app::model::Stage]) -> Vec<(String, bool, bool)> {
    let mut flags: Vec<_> = stages
        .iter()
        .map(|s| (s.key.clone(), s.sealed, s.interactive))
        .collect();
    flags.sort();
    flags
}

#[test]
fn a_run_read_through_its_endpoint_says_which_stages_are_sealed_and_interactive() {
    use splinter_app::model::ReadSource;
    use splinter_app::value::Reading;
    use splinter_sdk::endpoint::Client;

    let dir = tempfile::tempdir().unwrap();
    let project = demo::build(dir.path()).unwrap();
    let run = project.root.join(demo::RUN);
    let id = splinter_app::model::RunId(demo::RUN.to_owned());
    // Its teacher pass played by people, and its evaluation protected.
    let recipe = run.join("recipe.yaml");
    let text = std::fs::read_to_string(&recipe).unwrap();
    let played = text.replace("model: teacher,", "model: teacher, interactive: true,");
    assert_ne!(played, text);
    std::fs::write(&recipe, played).unwrap();
    let result = run.join("eval-lora-r8/result.json");
    let mut evaluation: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&result).unwrap()).unwrap();
    evaluation["protected"] = true.into();
    std::fs::write(&result, evaluation.to_string()).unwrap();

    let local = RunDirectories::discover(&project.root).on_host("reader-host");
    let from_files = local.stages(&id).unwrap();
    let _served = serve_run(&run, "controller-host", None, Some(Bind::loopback()), None)
        .unwrap()
        .expect("asked, so served");
    let remote = RunDirectories::discover(&project.root).on_host("reader-host");
    let listed = remote
        .runs()
        .unwrap()
        .into_iter()
        .find(|r| r.id == id)
        .unwrap();
    assert!(matches!(
        listed.source,
        Reading::Measured(ReadSource::Endpoint(_))
    ));
    let through = remote.stages(&id).unwrap();
    assert_eq!(flags(&through), flags(&from_files));
    let sealed: Vec<_> = through
        .iter()
        .filter(|s| s.sealed)
        .map(|s| s.key.as_str())
        .collect();
    assert!(sealed.contains(&"eval-lora-r8"), "{sealed:?}");
    let arm = sealed
        .iter()
        .find(|k| k.starts_with("eval-lora-r8/"))
        .expect("an arm sealed with its evaluation");
    assert!(through.iter().any(|s| s.key == "remote" && s.interactive));
    assert!(through.iter().all(|s| s.key == "remote" || !s.interactive));

    // The endpoint itself refuses the sealed arm's items, and the reader
    // does not read them from the files instead.
    let client = Client::of_run(&run).unwrap().unwrap();
    let refused = client
        .get_value("/v1/run/trials", &[("stage", (*arm).to_owned())])
        .unwrap_err();
    assert!(refused.contains(": 403:"), "{refused}");
    let read = remote.trials(&id, arm).unwrap_err();
    assert!(read.contains("sealed"), "{read}");
    let read = local.trials(&id, arm).unwrap_err();
    assert!(read.contains("sealed"), "{read}");

    // The workbench enables a trial's actions alike on both reads.
    for key in ["remote", *arm] {
        let of = |stages: &[splinter_app::model::Stage]| {
            let s = stages.iter().find(|s| s.key == key).unwrap();
            crate::control::trial_actions(s.sealed, s.interactive)
        };
        assert_eq!(of(&through), of(&from_files), "{key}");
    }
}

#[test]
fn records_and_compute_read_through_an_endpoint_are_the_local_queries() {
    use splinter_app::model::{RecordSplit, RecordsAt, RunId};
    use splinter_sdk::endpoint::Client;
    use splinter_sdk::query::{self, Page, Split};

    let dir = tempfile::tempdir().unwrap();
    let project = demo::build(dir.path()).unwrap();
    let run = project.root.join(demo::RUN);
    let id = RunId(demo::RUN.to_owned());
    let local = RunDirectories::discover(&project.root).on_host("reader-host");
    let at = RecordsAt {
        run: id.clone(),
        dataset: "sft".into(),
        split: RecordSplit::Train,
        offset: 0,
    };
    let from_files = local.records(&at).unwrap();
    let record = &from_files.records[0];
    let stage = record.pass.clone().unwrap();
    let slot = record.slot.clone().unwrap();
    let trial = local
        .trials(&id, &stage)
        .unwrap()
        .into_iter()
        .find(|t| format!("{stage}/{}/{}", t.key.task, t.key.slot) == slot)
        .unwrap()
        .key;
    let became = local.trial_records(&trial).unwrap();
    assert!(!became.records.is_empty());

    // The routes answer the query verbs' JSON.
    let served = serve_run(&run, "controller-host", None, Some(Bind::loopback()), None)
        .unwrap()
        .expect("asked, so served");
    let client = Client::of_run(&run).unwrap().unwrap();
    for (split, name) in [(Split::Train, "train"), (Split::Validation, "validation")] {
        let answered = client
            .get_value(
                "/v1/run/records",
                &[
                    ("stage", "sft".to_owned()),
                    ("split", name.to_owned()),
                    ("page_size", "1000".to_owned()),
                ],
            )
            .unwrap();
        let queried = query::records(&run, "sft", split, Page::new(0, 1000).unwrap()).unwrap();
        assert_eq!(answered, serde_json::to_value(queried).unwrap(), "{name}");
    }
    let compute = client.get_value("/v1/run/compute", &[]).unwrap();
    let recorded =
        serde_json::to_value(query::compute::recorded(&run, "controller-host").unwrap()).unwrap();
    for kind in ["run", "stages", "servers", "baseline"] {
        assert_eq!(compute[kind], recorded[kind], "{kind}: {compute}");
    }
    let jobs = compute["jobs"]["absent"].as_str().unwrap_or_default();
    assert!(jobs.contains("read locally"), "{compute}");
    drop(served);

    // The workbench reads them through the endpoint: a copy of the run
    // serves, and the run's own dataset is gone.
    let elsewhere = dir.path().join("elsewhere/vim");
    crate::fixture::copy(&run, &elsewhere);
    let _served = serve_run(
        &elsewhere,
        "controller-host",
        None,
        Some(Bind::loopback()),
        None,
    )
    .unwrap()
    .expect("asked, so served");
    for file in [ENDPOINT_FILE, TOKEN_FILE] {
        std::fs::copy(elsewhere.join(file), run.join(file)).unwrap();
    }
    std::fs::remove_dir_all(run.join("sft")).unwrap();
    let remote = RunDirectories::discover(&project.root).on_host("reader-host");
    assert_eq!(remote.records(&at).unwrap(), from_files);
    assert_eq!(remote.trial_records(&trial).unwrap(), became);
    // What the run recorded of its compute comes from the copy that
    // serves; the jobs from the reader's own state root.
    let config = splinter_sdk::Config::from_vars(|_| None, &dir.path().join("home"));
    let splinter = splinter_sdk::Splinter::builder(config).build().unwrap();
    let compute = splinter_sdk::compute::of_reader(&splinter.jobs(), &run, "reader-host").unwrap();
    assert_eq!(
        compute.recorded.run.canonicalize().unwrap(),
        elsewhere.canonicalize().unwrap()
    );
    assert!(compute.jobs.absent().is_some(), "{compute:?}");
}
