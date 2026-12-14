// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements long-running experiments that their
// researchers can follow from any machine, never shown a stale reading as a
// current one, for its clients. If your team needs expertise in remote
// monitoring of machine-learning jobs, you can procure our services by
// sending an email to info@swedishembedded.com.

//! Spec: a run read through its status endpoint from another host, whose
//! connection drops in the middle of every answer (a network cut off
//! between the reader and the controller).
//!
//! * A cut answer is never taken for an answer: the reader says the answer
//!   was cut off.
//! * The run is listed from its files where they are at hand, and says so;
//!   its stages are read from them.
//! * What only the endpoint serves (the running attempts, a live session)
//!   is reported as not readable, and the workbench keeps what it read
//!   before marked stale with why, never as current.
//! * Once the network is back, the endpoint is read again.

#![allow(clippy::unwrap_used)]

use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use serde_json::json;
use splinter_app::demo;
use splinter_app::model::{LiveKey, Model, ReadSource, RunId, StageState};
use splinter_app::read::{ProjectSource, RunDirectories};
use splinter_app::value::{Reading, Slot};
use splinter_sdk::endpoint::{serve_run, Bind, Client, ENDPOINT_FILE, TOKEN_FILE};

/// A relay between the reader and an endpoint that, while `cut` is set,
/// passes on only the first part of every answer and then drops the
/// connection.
fn relay(to: SocketAddr, cut: Arc<AtomicBool>) -> SocketAddr {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let address = listener.local_addr().unwrap();
    std::thread::spawn(move || {
        for client in listener.incoming().flatten() {
            let cut = Arc::clone(&cut);
            std::thread::spawn(move || pass(client, to, &cut));
        }
    });
    address
}

/// One request through the relay: the request passed on whole, the answer
/// whole or cut.
fn pass(mut client: TcpStream, to: SocketAddr, cut: &AtomicBool) {
    let mut request = Vec::new();
    let mut byte = [0u8; 1];
    while !request.ends_with(b"\r\n\r\n") && client.read(&mut byte).unwrap_or(0) == 1 {
        request.push(byte[0]);
    }
    let Ok(mut server) = TcpStream::connect(to) else {
        return;
    };
    if server.write_all(&request).is_err() {
        return;
    }
    let mut answer = Vec::new();
    let _ = server.read_to_end(&mut answer);
    let sent = if cut.load(Ordering::SeqCst) {
        // The head and the first part of the body: the connection drops
        // mid-answer.
        let body = answer
            .windows(4)
            .position(|w| w == b"\r\n\r\n")
            .map_or(0, |at| at + 4);
        &answer[..body + (answer.len() - body) / 2]
    } else {
        &answer[..]
    };
    let _ = client.write_all(sent);
}

/// The demo project whose first run is read from another host through the
/// endpoint of a copy of it, behind a relay, with a live attempt recorded.
struct Cut {
    _dir: tempfile::TempDir,
    source: RunDirectories,
    run: std::path::PathBuf,
    cut: Arc<AtomicBool>,
    reach: String,
    _endpoint: splinter_sdk::endpoint::RunEndpoint,
}

fn behind_a_relay() -> Cut {
    let dir = tempfile::tempdir().unwrap();
    let project = demo::build(&dir.path().join("project")).unwrap();
    let run = project.root.join(demo::RUN);
    let forked = dir.path().join("elsewhere/vim");
    crate::fixture::copy(&run, &forked);
    let trial = forked.join("work/attempts/batches/0/harbor/job/a__1");
    std::fs::create_dir_all(trial.join("agent")).unwrap();
    std::fs::write(
        trial.join("agent/live.json"),
        json!({
            "schema": "splinter.live/1",
            "slot": {"pass": "attempts", "task": "a", "slot": 0},
            "attempt": 0,
            "started_at": "2026-12-14T10:00:00Z",
            "identity": {"agent": "sven", "model": "brain/qwen", "sandbox": "proot"},
            "session_id": "s-1",
            "socket": forked.join("gone.sock"),
        })
        .to_string(),
    )
    .unwrap();
    let endpoint = serve_run(
        &forked,
        "controller-host",
        None,
        Some(Bind::loopback()),
        None,
    )
    .unwrap()
    .expect("asked, so served");
    let cut = Arc::new(AtomicBool::new(false));
    let through = relay(endpoint.serving().unwrap().address, Arc::clone(&cut));
    // The run records the relay's address: the reader reaches it through it.
    let mut record: serde_json::Value =
        serde_json::from_slice(&std::fs::read(forked.join(ENDPOINT_FILE)).unwrap()).unwrap();
    record["serving"]["address"] = json!(through.to_string());
    std::fs::write(run.join(ENDPOINT_FILE), record.to_string()).unwrap();
    std::fs::copy(forked.join(TOKEN_FILE), run.join(TOKEN_FILE)).unwrap();
    let source = RunDirectories::discover(&project.root)
        .on_host("reader-host")
        .with_services(demo::services(&project.root).unwrap());
    Cut {
        _dir: dir,
        source,
        run,
        cut,
        reach: through.to_string(),
        _endpoint: endpoint,
    }
}

fn source_of(source: &RunDirectories) -> Reading<ReadSource> {
    let id = RunId(demo::RUN.to_owned());
    source
        .runs()
        .unwrap()
        .into_iter()
        .find(|r| r.id == id)
        .unwrap()
        .source
}

fn all_completed(source: &RunDirectories) -> bool {
    let stages = source.stages(&RunId(demo::RUN.to_owned())).unwrap();
    !stages.is_empty() && stages.iter().all(|s| s.state == StageState::Completed)
}

fn key() -> LiveKey {
    LiveKey {
        run: RunId(demo::RUN.to_owned()),
        attempt: "attempts/a#0.0".into(),
    }
}

#[test]
fn an_answer_cut_off_mid_read_is_never_taken_and_the_reader_falls_back_or_says_so() {
    let c = behind_a_relay();
    let mut model = Model::default();
    assert_eq!(
        source_of(&c.source),
        Reading::Measured(ReadSource::Endpoint(c.reach.clone()))
    );
    assert!(all_completed(&c.source));
    model.apply(splinter_app::model::Update::Attempts(c.source.attempts()));
    assert!(matches!(&model.attempts, Slot::Ready(rows) if rows.len() == 1));

    c.cut.store(true, Ordering::SeqCst);
    let client = Client::of_run(&c.run).unwrap().unwrap();
    let cut = client.get_value("/v1/run", &[]).unwrap_err();
    assert!(cut.contains("cut off"), "{cut}");
    // Listed from the run's files, which say so; its stages read from them.
    assert_eq!(source_of(&c.source), Reading::Measured(ReadSource::Files));
    assert!(all_completed(&c.source));
    // What only the endpoint serves is not readable, and what was read
    // before is kept stale with why.
    let unread = c.source.attempts().unwrap_err();
    assert!(unread.contains("cut off"), "{unread}");
    model.apply(splinter_app::model::Update::Attempts(c.source.attempts()));
    match &model.attempts {
        Slot::Stale(rows, why) => {
            assert_eq!(rows.len(), 1);
            assert!(why.contains("cut off"), "{why}");
        }
        other => panic!("not stale: {other:?}"),
    }
    let live = c.source.live(&key()).unwrap_err();
    assert!(live.contains("cut off"), "{live}");

    // The network back, the endpoint is read again.
    c.cut.store(false, Ordering::SeqCst);
    assert_eq!(
        source_of(&c.source),
        Reading::Measured(ReadSource::Endpoint(c.reach.clone()))
    );
    model.apply(splinter_app::model::Update::Attempts(c.source.attempts()));
    assert!(matches!(&model.attempts, Slot::Ready(_)));
}
