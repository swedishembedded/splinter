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

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;

use splinter_agent::solve::Model;
use splinter_core::factory::execution::ModelBinding;
use splinter_factory::execute::{Models, Thinking};
use splinter_factory::resolve::resolve;
use splinter_factory::run::{Factory, Services};
use sven_sdk::model::{CompletionRequest, ModelProvider, ResponseEvent, ResponseStream};

use crate::catalogue::{fact, pump_teacher, run_in, single, Room, PLANT};
use crate::fakes::{FakeBackend, Outcome};
use crate::repo::{connections, Repo};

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

/// A document of a hundred words or so is shown whole in one request per
/// kind, however many sections it has: windows are sized by the bytes the
/// model is shown, and a section count caps them only where a stage says so.
#[test]
fn a_short_document_is_one_window_however_many_sections_it_has() {
    let (room, _) = generated(&document(9), "");
    assert_eq!(
        room.attempts.lock().unwrap().len(),
        1,
        "one kind, one window"
    );
    let (room, _) = generated(&document(9), ", sections_per_request: 3");
    assert_eq!(
        room.attempts.lock().unwrap().len(),
        3,
        "a stated cap still holds"
    );
}

/// A request asks for no more tasks than its window has sentences to ask
/// about, and never more than a request may ask.
#[test]
fn the_tasks_a_request_asks_for_scale_with_what_the_window_holds() {
    let asked = |stations: usize| {
        let (room, _) = generated(&document(stations), "");
        let shown = room.attempts.lock().unwrap()[0].clone();
        (1..=8)
            .rev()
            .find(|n| shown.contains(&format!("Write up to {n} questions")))
            .unwrap_or_else(|| panic!("no count in the request: {shown}"))
    };
    assert_eq!(asked(3), 3);
    assert_eq!(asked(5), 5);
    let most = asked(12);
    assert!(most > 5, "a longer window asks for more: {most}");
    assert_eq!(asked(30), most, "and no more than a request may ask");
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

/// A server that answers every request with no tasks after a pause, and
/// remembers the most requests it was ever asked together.
struct Pausing {
    in_flight: AtomicUsize,
    peak: AtomicUsize,
}

#[async_trait::async_trait]
impl ModelProvider for Pausing {
    fn name(&self) -> &str {
        "pausing"
    }
    fn model_name(&self) -> &str {
        "model-1"
    }
    async fn complete(&self, _request: CompletionRequest) -> anyhow::Result<ResponseStream> {
        let now = self.in_flight.fetch_add(1, Ordering::SeqCst) + 1;
        self.peak.fetch_max(now, Ordering::SeqCst);
        tokio::time::sleep(Duration::from_millis(300)).await;
        self.in_flight.fetch_sub(1, Ordering::SeqCst);
        Ok(Box::pin(futures::stream::iter(vec![
            Ok(ResponseEvent::TextDelta(r#"{"tasks": []}"#.into())),
            Ok(ResponseEvent::Done),
        ])))
    }
}

struct Shared(Arc<Pausing>);

impl Models for Shared {
    fn model(&self, _binding: &ModelBinding, _thinking: Thinking) -> Result<Model, String> {
        Ok(Model::new(self.0.clone(), "scripted/model-1"))
    }
}

/// Documents are generated from together, not one after another: the item of
/// each is with the server while the other's is, as long as the server has
/// slots free.
#[test]
fn two_documents_are_generated_from_together_against_a_server_with_free_slots() {
    let repo = Repo::new();
    repo.write("catalogues/plant.yaml", PLANT);
    repo.write("documents/a/a.txt", &document(3));
    repo.write("documents/b/b.txt", &document(4));
    let recipe = "schema: splinter.recipe/v2
name: two-documents
inputs:
  docs: { kind: files, path: documents }
models:
  teacher: \"brain:org/teacher\"
stages:
  - id: generated
    uses: task.generate
    foreach: $inputs.docs
    inputs: { documents: [$item] }
    with: { model: teacher, catalogue: catalogues/plant.yaml }
";
    let server = Arc::new(Pausing {
        in_flight: AtomicUsize::new(0),
        peak: AtomicUsize::new(0),
    });
    let models = Shared(server.clone());
    let resolved = resolve(&repo.root, recipe, connections()).unwrap();
    let backend = FakeBackend::with(Outcome::Pass);
    let services = Services {
        backend: &backend,
        trainer: None,
        models: Some(&models),
        variables: None,
        online: None,
        build: splinter_core::build::BuildInfo::this_executable(),
    };
    let dir = tempfile::tempdir().unwrap();
    Factory::open(&resolved, dir.path(), services, "test")
        .unwrap()
        .run()
        .unwrap();
    assert_eq!(
        server.peak.load(Ordering::SeqCst),
        2,
        "both documents' requests were with the server together"
    );
}
