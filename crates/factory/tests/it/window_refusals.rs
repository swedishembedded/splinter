// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements pipelines that turn any body of documents
// into verified closed-book tasks on servers of modest context, for its
// clients. If your team needs expertise in task synthesis you can trust, you
// can procure our services by sending an email to info@swedishembedded.com.

//! A window of a document is sized to the context its server holds, and a
//! window the server refuses for its size is shown again over half the room,
//! asking again only the kinds the server refused.

use std::sync::Arc;

use serde_json::json;
use splinter_knowledge::tasks::Rejection;

use crate::catalogue::{
    fact, ids, input_budget, logged, pump_teacher, run_in, single, Proposer, Room, PLANT,
};
use crate::repo::Repo;

/// A document of seven stations, each a section of about as many tokens as a
/// small window holds a few of.
fn long_document() -> String {
    (1..=7)
        .map(|k| logged(k, 120))
        .collect::<Vec<_>>()
        .join("\n\n")
}

fn generated_from(text: &str, room: &Room) -> Result<tempfile::TempDir, String> {
    let recipe = single(
        "catalogues/plant.yaml",
        // A window as large as the sections are: the server, not the window's own
        // limit, is what refuses them.
        ", sections_per_request: 3, window_bytes: 1000000",
    );
    let repo = Repo::new();
    repo.write("catalogues/plant.yaml", PLANT);
    repo.write("documents/pumps.txt", text);
    let dir = tempfile::tempdir().unwrap();
    run_in(&repo, &recipe, room, dir.path())?;
    Ok(dir)
}

/// A server lists the context it holds on its models, as brain does; a
/// provider built before the listing was read (the server was busy) does not
/// know it yet. The windows are sized to what the server says when asked,
/// as the client's own gate would refuse them.
#[test]
fn a_window_is_sized_to_the_context_the_server_lists_when_the_provider_has_not_learned_it() {
    let context = 6500;
    let room = Room::serving(pump_teacher(), "Any answer.", |teacher| {
        teacher.served_context_tokens = Some(context);
        teacher.refuses_over = Some(context);
    });
    let dir = generated_from(&long_document(), &room).unwrap();
    for estimate in room.estimates.lock().unwrap().iter() {
        assert!(*estimate <= input_budget(context), "{estimate}");
    }
    assert_eq!(ids(&dir.path().join("generated")).len(), 7, "every section");
}

/// A server that holds less context than it states and refuses a request over
/// it has the window shown again over half the room, not the item failed.
#[test]
fn a_window_a_server_refuses_for_its_size_is_shown_again_over_half_the_room() {
    let context = 4500;
    // The provider states a context of 16000 tokens and the server holds
    // less, as a server started with a smaller `--ctx` than the model's does.
    let room = Room::serving(pump_teacher(), "Any answer.", |teacher| {
        teacher.context_tokens = Some(16_000);
        teacher.refuses_over = Some(context);
    });
    let dir = generated_from(&long_document(), &room).unwrap();
    assert_eq!(ids(&dir.path().join("generated")).len(), 7, "every section");
    let estimates = room.estimates.lock().unwrap().clone();
    assert!(
        estimates.iter().any(|e| *e > input_budget(context)),
        "the first windows were too large for the server: {estimates:?}"
    );
}

/// The catalogue of two kinds that ask alike.
const PLANT_TWO: &str = "schema: splinter.task-catalogue/v1
name: plant
kinds:
  - name: setpoint
    brief: \"Write up to {count} questions, each asking for one pump speed the sections state. The reference is the speed with its unit.\"
    answer: text
    verifiers: [stated]
  - name: rating
    brief: \"Write up to {count} questions, each asking for one pump rating the sections state. The reference is the rating with its unit.\"
    answer: text
    verifiers: [stated]
";

/// When a server refuses the request of one kind for its size, only that
/// kind is asked again over narrower windows: the other kind's reply to the
/// window is kept, so the kind that was never refused is asked fewer times.
#[test]
fn a_refused_kind_is_asked_again_over_half_the_room_and_the_others_are_not() {
    let room = Room::serving(pump_teacher(), "Any answer.", |teacher| {
        teacher.context_tokens = Some(16_000);
        teacher.refuses_over = Some(4500);
        teacher.refuses_kind = Some("rating");
    });
    let repo = Repo::new();
    repo.write("catalogues/plant.yaml", PLANT_TWO);
    repo.write("documents/pumps.txt", &long_document());
    let recipe = single(
        "catalogues/plant.yaml",
        ", sections_per_request: 3, window_bytes: 1000000",
    );
    let dir = tempfile::tempdir().unwrap();
    run_in(&repo, &recipe, &room, dir.path()).unwrap();
    let asked_of = |kind: &str| {
        let marker = format!("of the kind \\\"{kind}\\\"");
        room.requests
            .lock()
            .unwrap()
            .iter()
            .filter(|shown| shown.contains(&marker))
            .cloned()
            .collect::<Vec<_>>()
    };
    let setpoint = asked_of("setpoint");
    let rating = asked_of("rating");
    assert!(
        rating.len() > setpoint.len(),
        "the refused kind was asked again over narrower windows: {} requests of rating, {} of setpoint",
        rating.len(),
        setpoint.len()
    );
}

/// The stage's request limit bounds the document, not each split of it: the
/// windows a refusal shows again are asked within `max_requests` together with
/// the ones asked before, so a limit that bounds what a document costs still
/// bounds it when the server's context is smaller than the model's.
#[test]
fn max_requests_holds_over_the_narrower_windows_of_a_refusal() {
    let asked = |extra: &str| {
        let room = Room::serving(pump_teacher(), "Any answer.", |teacher| {
            teacher.context_tokens = Some(16_000);
            teacher.refuses_over = Some(4500);
        });
        let recipe = single("catalogues/plant.yaml", extra);
        let repo = Repo::new();
        repo.write("catalogues/plant.yaml", PLANT);
        repo.write("documents/pumps.txt", &long_document());
        let dir = tempfile::tempdir().unwrap();
        run_in(&repo, &recipe, &room, dir.path()).unwrap();
        let requests = room.attempts.lock().unwrap().len();
        requests
    };
    let unlimited = asked(", sections_per_request: 3");
    let limited = asked(", sections_per_request: 3, max_requests: 1");
    // The window the limit allows was asked, refused, and that was the one
    // request the document was allowed.
    assert!(limited <= 1, "{limited} requests under max_requests: 1");
    assert!(
        unlimited > limited,
        "without the limit the document takes more: {unlimited} against {limited}"
    );
}

/// Two windows are all a document may be asked, each a request of every kind,
/// whatever a refusal of one kind shows again.
#[test]
fn max_requests_bounds_the_whole_document_when_one_kind_is_refused() {
    let room = Room::serving(pump_teacher(), "Any answer.", |teacher| {
        teacher.context_tokens = Some(16_000);
        teacher.refuses_over = Some(4500);
        teacher.refuses_kind = Some("rating");
    });
    let repo = Repo::new();
    repo.write("catalogues/plant.yaml", PLANT_TWO);
    repo.write("documents/pumps.txt", &long_document());
    let recipe = single(
        "catalogues/plant.yaml",
        ", sections_per_request: 3, max_requests: 2",
    );
    let dir = tempfile::tempdir().unwrap();
    run_in(&repo, &recipe, &room, dir.path()).unwrap();
    let asked = room.attempts.lock().unwrap().len();
    // Two windows, each a request of the two kinds.
    assert!(asked <= 4, "{asked} requests under max_requests: 2");
}

/// A kind whose request failed for a reason other than the size of the window
/// is not asked again as though it had been refused for it: the failure is
/// the document's, whichever kind came first.
#[test]
fn a_kind_that_failed_for_another_reason_is_not_asked_again_beside_a_refused_one() {
    let room = Room::serving(pump_teacher(), "Any answer.", |teacher| {
        teacher.context_tokens = Some(16_000);
        teacher.refuses_over = Some(4500);
        // The kinds are asked in the order of their names.
        teacher.refuses_kind = Some("rating");
        teacher.fails_kind = Some("setpoint");
    });
    let repo = Repo::new();
    repo.write("catalogues/plant.yaml", PLANT_TWO);
    repo.write("documents/pumps.txt", &long_document());
    let recipe = single(
        "catalogues/plant.yaml",
        ", sections_per_request: 3, window_bytes: 1000000",
    );
    let dir = tempfile::tempdir().unwrap();
    let failure = run_in(&repo, &recipe, &room, dir.path()).unwrap_err();
    assert!(failure.contains("closed the connection"), "{failure}");
    let failed = room
        .attempts
        .lock()
        .unwrap()
        .iter()
        .filter(|shown| shown.contains("of the kind \\\"setpoint\\\""))
        .count();
    assert_eq!(failed, 1, "the failed kind was asked again");
}

/// A window the request limit leaves unasked is recorded, never dropped: with
/// the limit the document's windows already fill, the windows a refused kind
/// would be shown again over are not queued beyond it, and every kind left
/// without a request says so among the rejected tasks.
#[test]
fn a_window_the_request_limit_leaves_unasked_is_recorded_not_dropped() {
    let room = Room::serving(pump_teacher(), "Any answer.", |teacher| {
        teacher.context_tokens = Some(16_000);
        teacher.refuses_over = Some(4500);
        teacher.refuses_kind = Some("rating");
    });
    let repo = Repo::new();
    repo.write("catalogues/plant.yaml", PLANT_TWO);
    repo.write("documents/pumps.txt", &long_document());
    let recipe = single(
        "catalogues/plant.yaml",
        ", sections_per_request: 3, max_requests: 4, window_bytes: 1000000",
    );
    let dir = tempfile::tempdir().unwrap();
    run_in(&repo, &recipe, &room, dir.path()).unwrap();
    let rejected = std::fs::read_to_string(dir.path().join("generated/rejected.jsonl")).unwrap();
    assert!(
        rejected.lines().any(|l| l.contains("\"Unasked\"")),
        "no window was recorded as left unasked:\n{rejected}"
    );
    // Four windows, each a request of the two kinds: the limit holds.
    let asked = room.attempts.lock().unwrap().len();
    assert!(asked <= 8, "{asked} requests under max_requests: 4");
}

/// A refused window shown again over narrower windows within what the limit
/// leaves is sampled, as the windows of a document are: the parts of the
/// refused window no narrower window shows are recorded for the kind that was
/// refused, and only for it.
#[test]
fn the_parts_of_a_refused_window_the_request_limit_does_not_show_again_are_recorded() {
    let room = Room::serving(pump_teacher(), "Any answer.", |teacher| {
        teacher.context_tokens = Some(16_000);
        teacher.refuses_over = Some(4500);
        teacher.refuses_kind = Some("rating");
    });
    let document = long_document();
    let repo = Repo::new();
    repo.write("catalogues/plant.yaml", PLANT_TWO);
    repo.write("documents/pumps.txt", &document);
    let recipe = single(
        "catalogues/plant.yaml",
        ", sections_per_request: 3, max_requests: 5, window_bytes: 1000000",
    );
    let dir = tempfile::tempdir().unwrap();
    run_in(&repo, &recipe, &room, dir.path()).unwrap();
    let rejected = std::fs::read_to_string(dir.path().join("generated/rejected.jsonl")).unwrap();
    let records: Vec<serde_json::Value> = rejected
        .lines()
        .filter_map(|l| serde_json::from_str::<serde_json::Value>(l).ok())
        .filter(|r| {
            r["detail"]
                .as_str()
                .is_some_and(|d| d.contains("not shown again"))
        })
        .collect();
    assert!(
        !records.is_empty(),
        "no part of the refused window was recorded as not shown again:\n{rejected}"
    );
    for record in &records {
        assert_eq!(record["kind"], "rating", "{record}");
        assert_eq!(record["reason"], "Unasked", "{record}");
    }
    // Each range lies inside the document and is its lost bytes, with no
    // white space beside them; across records the ranges name bytes no
    // answered request of the refused kind showed.
    let shown_of_rating: Vec<String> = room
        .requests
        .lock()
        .unwrap()
        .iter()
        .filter(|shown| shown.contains("of the kind \\\"rating\\\""))
        .cloned()
        .collect();
    let mut ranges: Vec<(usize, usize)> = records
        .iter()
        .map(|record| {
            let detail = record["detail"].as_str().unwrap();
            let range = detail
                .strip_prefix("bytes ")
                .and_then(|rest| rest.split(' ').next())
                .and_then(|range| range.split_once(".."))
                .unwrap_or_else(|| panic!("no range in {detail}"));
            (range.0.parse().unwrap(), range.1.parse().unwrap())
        })
        .collect();
    ranges.sort_unstable();
    ranges.dedup();
    for (start, end) in ranges {
        let lost = document.get(start..end).unwrap_or_else(|| {
            panic!(
                "{start}..{end} is no part of the {} byte document",
                document.len()
            )
        });
        assert!(!lost.is_empty() && lost == lost.trim(), "{lost:?}");
        let escaped = serde_json::to_string(lost).unwrap();
        let escaped = &escaped[1..escaped.len() - 1];
        assert!(
            !shown_of_rating.iter().any(|shown| shown.contains(escaped)),
            "bytes {start}..{end} were shown again"
        );
    }
}

/// A kind refused in one window of a document is told why in the windows
/// after it: the advice for the refusal is in the next requests' briefs, and
/// not in the first's.
#[test]
fn a_window_is_sent_the_advice_for_what_its_kind_was_refused_in_an_earlier_window() {
    let advice = Rejection::QuoteNotFound.advice().unwrap();
    let paraphrasing: Arc<Proposer> = Arc::new(|shown| {
        if !shown.contains(&fact(1)) {
            return pump_teacher()(shown);
        }
        json!([{
            "instruction": "At what speed does the pump at station 1 run under full load?",
            "reference": "1050 rpm",
            "subject": "pump at station 1",
            "evidence": [{ "section": 0, "quote": "the first pump turns at 1050 rpm" }],
        }])
    });
    let room = Room::serving(paraphrasing, "Any answer.", |_| {});
    let document = (1..=7).map(fact).collect::<Vec<_>>().join("\n\n");
    generated_from(&document, &room).unwrap();

    let requests = room.requests.lock().unwrap();
    assert_eq!(requests.len(), 3, "one per window");
    let advised: Vec<bool> = requests
        .iter()
        .map(|shown| shown.contains(advice))
        .collect();
    assert_eq!(advised, [false, true, true], "{requests:?}");
}
