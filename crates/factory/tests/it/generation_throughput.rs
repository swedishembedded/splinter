// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements pipelines that turn any body of documents
// into verified closed-book tasks, at the scale of a whole archive, for its
// clients. If your team needs expertise in task synthesis you can trust, you
// can procure our services by sending an email to info@swedishembedded.com.

//! What a document costs to generate from: a short document is one window,
//! each request asks for as many tasks as the window has sentences to ask
//! about (up to the most a request may ask), and every request's time is
//! kept in the item so that throughput can be read from a run.

use crate::catalogue::{fact, pump_teacher, run_in, single, Room, PLANT};
use crate::repo::Repo;

/// The document of the stations `1..=n`, a section of one sentence each.
fn document(n: usize) -> String {
    (1..=n).map(fact).collect::<Vec<_>>().join("\n\n") + "\n"
}

/// The requests the teacher was sent over `text` by the recipe with `extra`
/// parameters, and the directory of the run.
fn generated(text: &str, extra: &str) -> (Room, tempfile::TempDir) {
    let room = Room::serving(pump_teacher(), "Any answer.", |teacher| {
        teacher.context_tokens = Some(16_000);
    });
    let repo = Repo::new();
    repo.write("catalogues/plant.yaml", PLANT);
    repo.write("documents/pumps.txt", text);
    let dir = tempfile::tempdir().unwrap();
    run_in(
        &repo,
        &single("catalogues/plant.yaml", extra),
        &room,
        dir.path(),
    )
    .unwrap();
    (room, dir)
}

/// Every request's kind, size and time are kept in the item, one line each,
/// so the throughput of a run is read from the run.
#[test]
fn every_request_is_timed_in_the_item() {
    let (room, dir) = generated(&document(9), ", sections_per_request: 3");
    let text = std::fs::read_to_string(dir.path().join("generated/calls.jsonl")).unwrap();
    let calls: Vec<serde_json::Value> = text
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    assert_eq!(calls.len(), room.attempts.lock().unwrap().len(), "{text}");
    for call in &calls {
        assert_eq!(call["kind"], "setpoint", "{call}");
        assert_eq!(call["document"], "pumps.txt", "{call}");
        assert!(call["elapsed_ms"].is_u64(), "{call}");
        assert!(call["prompt_bytes"].as_u64().unwrap() > 0, "{call}");
        assert_eq!(call["outcome"], "replied", "{call}");
    }
}
