// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements long-running experiments that their
// researchers and platforms can follow from anywhere without being able to
// change them, for its clients. If your team needs expertise in read-only
// status services for machine-learning jobs, you can procure our services
// by sending an email to info@swedishembedded.com.

//! The status endpoint's routes: a run served beside its controller is
//! found through the run's record and read with the token beside it; a
//! stage key, trace path or run name that leads out of the run or the
//! project is refused; the record says when nothing serves the run.

#![allow(clippy::unwrap_used)]

use std::path::Path;

use serde_json::Value;
use splinter_sdk::endpoint::{
    serve_run, Answer, Bind, Client, EndpointRecord, Handler, Request, Routes, TOKEN_FILE,
};
use splinter_sdk::project::{discover, Project};

/// A run directory with a lock, one event and nothing else.
fn a_run(dir: &Path) {
    std::fs::create_dir_all(dir.join("state")).unwrap();
    std::fs::write(dir.join("recipe.lock.json"), "{}").unwrap();
    std::fs::write(
        dir.join("state/events.jsonl"),
        "{\"at\":1,\"kind\":\"note\",\"subject\":\"s\",\"detail\":{}}\n",
    )
    .unwrap();
}

fn ask(routes: &Routes<'_>, path: &str, query: &[(&str, &str)]) -> Answer {
    routes.answer(&Request {
        path: path.to_owned(),
        query: query
            .iter()
            .map(|(k, v)| ((*k).to_owned(), (*v).to_owned()))
            .collect(),
    })
}

#[test]
fn a_served_run_is_found_through_its_record_and_read_with_its_token() {
    let dir = tempfile::tempdir().unwrap();
    a_run(dir.path());
    assert!(Client::of_run(dir.path()).unwrap().is_none());
    let served = serve_run(dir.path(), "host", None, Some(Bind::loopback()), None)
        .unwrap()
        .expect("asked, so served");
    let client = Client::of_run(dir.path())
        .unwrap()
        .expect("the record says where");
    let events: Value = client.get("/v1/run/events", &[]).unwrap();
    assert_eq!(events["items"][0]["kind"], "note", "{events}");
    let api: Value = client.get("/v1", &[]).unwrap();
    assert_eq!(api["api"], "splinter.endpoint/v1");
    assert_eq!(api["scope"], "run");
    drop(served);
    let record = EndpointRecord::read(dir.path()).unwrap().unwrap();
    assert_eq!(record.serving, None, "nothing serves it now");
    assert_eq!(record.requested, Bind::loopback(), "what was asked is kept");
    assert!(dir.path().join(TOKEN_FILE).is_file());

    // A later controller serves what the run asked for without being told.
    let again = serve_run(dir.path(), "host", None, None, None).unwrap();
    assert!(again.is_some_and(|served| served.serving().is_some()));
}

#[test]
fn a_path_out_of_the_run_or_the_project_is_refused() {
    let dir = tempfile::tempdir().unwrap();
    let run = dir.path().join("runs/first");
    a_run(&run);
    std::fs::write(dir.path().join("secret.txt"), "not served").unwrap();
    let routes = Routes::run(&run, "host", None);
    for stage in ["../../secret.txt", "/etc", "..", "a/../../b"] {
        let answer = ask(&routes, "/v1/run/trials", &[("stage", stage)]);
        assert!(
            matches!(answer.status, 400 | 404),
            "{stage}: {} {}",
            answer.status,
            answer.body
        );
        assert!(!answer.body.to_string().contains("not served"));
    }
    let answer = ask(
        &routes,
        "/v1/run/trial",
        &[("stage", "../x"), ("slot", "p/t/0")],
    );
    assert!(matches!(answer.status, 400 | 404), "{}", answer.body);
    assert_eq!(ask(&routes, "/v1/run", &[("run", "../first")]).status, 404);
    assert_eq!(ask(&routes, "/v1/nothing", &[]).status, 404);
    assert_eq!(ask(&routes, "/v1/project", &[]).status, 404);

    let snapshot = || Ok(serde_json::json!({ "runs": [] }));
    let project = Project::load(dir.path()).unwrap();
    let no_plan = |_: &Path| None;
    let runs = || discover(&project);
    let routes = Routes::project(&project.dir, &runs, "host", &snapshot, &no_plan);
    assert_eq!(ask(&routes, "/v1/project", &[]).status, 200);
    let named = ask(&routes, "/v1/run/events", &[("run", "runs/first")]);
    assert_eq!(named.status, 200, "{}", named.body);
    for name in ["../outside", "/etc", "runs/../runs/first", "runs"] {
        let answer = ask(&routes, "/v1/run/events", &[("run", name)]);
        assert_eq!(answer.status, 404, "{name}: {}", answer.body);
    }
    assert_eq!(ask(&routes, "/v1/run/events", &[]).status, 400);
}

#[test]
fn a_sealed_stage_is_refused_over_http_on_every_route_that_reads_its_items() {
    let dir = tempfile::tempdir().unwrap();
    a_run(dir.path());
    // A protected evaluation, with an arm's trials and progress under it.
    let arm = dir.path().join("exam/_arms/candidate");
    std::fs::create_dir_all(&arm).unwrap();
    std::fs::write(
        dir.path().join("exam/result.json"),
        serde_json::json!({"schema": splinter_sdk::vocabulary::factory::product::EVAL_SCHEMA, "protected": true})
            .to_string(),
    )
    .unwrap();
    std::fs::write(arm.join("trials.jsonl"), "").unwrap();
    std::fs::write(arm.join("progress.jsonl"), "{\"step\":1,\"loss\":0.5}\n").unwrap();
    let _served = serve_run(dir.path(), "host", None, Some(Bind::loopback()), None)
        .unwrap()
        .expect("asked, so served");
    let client = Client::of_run(dir.path()).unwrap().unwrap();
    for stage in ["exam", "exam/_arms/candidate"] {
        for (route, extra) in [
            ("/v1/run/trials", vec![]),
            ("/v1/run/trial", vec![("slot", "p/t/0".to_owned())]),
            ("/v1/run/progress", vec![]),
            ("/v1/run/records", vec![]),
        ] {
            let mut query = vec![("stage", stage.to_owned())];
            query.extend(extra);
            let refused = client.get_value(route, &query).unwrap_err();
            assert!(
                refused.contains(": 403:") && refused.contains("sealed"),
                "{route} {stage}: {refused}"
            );
        }
    }
}
