// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements task generation that fits the small
// context windows of local models, for its clients. If your team needs
// expertise in running synthetic data pipelines on modest hardware, you can
// procure our services by sending an email to info@swedishembedded.com.

//! What a generation request costs a small context. Each kind of the
//! standard catalogue is asked in a request of its own, carrying that kind's
//! brief and the document's sections, so a request over one short document
//! stays a small part of a 4096-token context; and a reply that is cut at its
//! cap and sent back for repair does not grow the next request past it,
//! because a request names the reply it may take and a server ends a reply
//! there.

use std::sync::Arc;

use serde_json::json;
use splinter_agent::proposer::SvenProposer;
use splinter_agent::solve::Model;
use splinter_core::clock::FixedClock;
use splinter_core::source::{CapturedSource, Origin, PartContent};
use splinter_knowledge::tasks::catalogue_file::parse;
use splinter_knowledge::tasks::{ModelTaskGenerator, SourceText};
use splinter_model::scripted_endpoint::{Card, ScriptedEndpoint, Seen, SCRIPTED_KEY};
use splinter_model::selection::{ModelSelection, RemoteModel};
use splinter_store::sources::SourceStore;
use splinter_store::StateRoot;

/// The context of the smallest server a generation is held to fit.
const CONTEXT_TOKENS: u32 = 4096;

/// Bytes of a request that count as a token when it is sized: three, a
/// tokenizer's cost of the JSON a prompt is mostly made of.
const BYTES_PER_TOKEN: usize = 3;

/// The most tokens the first request of one kind over a short document may
/// take: three eighths of the context, which leaves the reply and a repair.
const REQUEST_TOKEN_BOUND: usize = CONTEXT_TOKENS as usize * 3 / 8;

const FERRY: &str = "# The ferry\n\nThe ferry crosses the strait twice a day. It carries forty passengers and six cars, and its captain, Anna Berg, has sailed it since 1998.\n";

fn tokens_of(request: &Seen) -> usize {
    let bytes: usize = request.messages.iter().map(|(_, text)| text.len()).sum();
    bytes.div_ceil(BYTES_PER_TOKEN)
}

fn generator_on(endpoint: &ScriptedEndpoint) -> (ModelTaskGenerator, SourceText) {
    let remote = RemoteModel {
        spec: "openai/org/teacher".into(),
        base_url: Some(endpoint.url()),
        api_key: Some(SCRIPTED_KEY.into()),
        ..RemoteModel::default()
    };
    let loaded = ModelSelection::Remote(remote).load_remote().unwrap();
    let model = Model::new(loaded.provider(), loaded.identity());
    let dir = std::env::temp_dir().join(format!(
        "splinter-generation-request-{}",
        std::process::id()
    ));
    let store = SourceStore::new(&splinter_store::workspace::Workspace::at(&StateRoot::new(
        dir,
    )));
    let captured = CapturedSource::new(
        Origin::Document {
            path: "corpus/ferry.md".into(),
        },
        vec![PartContent {
            name: "ferry.md".into(),
            media_type: "text/markdown".into(),
            bytes: FERRY.as_bytes().to_vec(),
        }],
        &FixedClock::new("2026-10-01T00:00:00.000Z"),
    )
    .unwrap();
    let id = store.put_source(&captured).unwrap();
    let source = SourceText::load(&store, &id, "ferry.md").unwrap();
    let generator = ModelTaskGenerator::new(Arc::new(SvenProposer::new(model)), store)
        .with_context(Some(CONTEXT_TOKENS));
    (generator, source)
}

#[tokio::test]
async fn every_kind_of_the_standard_catalogue_is_asked_in_a_request_that_fits_a_small_context() {
    let endpoint = ScriptedEndpoint::start(vec![Card::base("org/teacher")])
        .with_reply(|_| json!({ "tasks": [] }).to_string());
    let (generator, source) = generator_on(&endpoint);
    let catalogue = parse(include_str!("../../stdlib/catalogues/knowledge@1.yaml")).unwrap();
    let kinds: Vec<_> = catalogue.kinds().filter(|k| k.model_proposable()).collect();
    generator.generate(&source, &kinds).await.unwrap();

    let asked = endpoint.seen();
    assert_eq!(asked.len(), kinds.len(), "one request for each kind");
    for kind in &kinds {
        let own: Vec<_> = asked
            .iter()
            .filter(|r| {
                r.messages
                    .iter()
                    .any(|(_, text)| text.contains(&format!("of the kind {:?}", kind.name)))
            })
            .collect();
        assert_eq!(
            own.len(),
            1,
            "{} is asked in a request of its own",
            kind.name
        );
        let tokens = tokens_of(own[0]);
        assert!(
            tokens <= REQUEST_TOKEN_BOUND,
            "{}: {tokens} tokens over one short document, more than {REQUEST_TOKEN_BOUND}",
            kind.name
        );
    }
}

#[tokio::test]
async fn a_reply_cut_at_its_cap_and_sent_back_for_repair_still_fits_the_context() {
    let rambling = "word ".repeat(20_000);
    let endpoint = ScriptedEndpoint::start(vec![Card::base("org/teacher")])
        .cutting_at_the_cap()
        .with_reply(move |_| rambling.clone());
    let (generator, source) = generator_on(&endpoint);
    let kind = parse(include_str!("../../stdlib/catalogues/knowledge@1.yaml"))
        .unwrap()
        .get("recall")
        .unwrap()
        .clone();
    generator.generate(&source, &[&kind]).await.unwrap();

    let asked = endpoint.seen();
    assert!(asked.len() >= 2, "the reply was not sent back for repair");
    for request in &asked {
        let cap =
            usize::try_from(request.max_tokens.expect("a request names its reply cap")).unwrap();
        assert!(
            tokens_of(request) + cap <= CONTEXT_TOKENS as usize,
            "{} tokens of prompt and a reply of up to {cap} do not fit {CONTEXT_TOKENS}",
            tokens_of(request)
        );
    }
}
