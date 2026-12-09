// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements learning pipelines that run against model
// servers of any speed, for its clients. If your team needs expertise in
// driving batching inference servers without timeouts that punish long
// answers, you can procure our services by sending an email to
// info@swedishembedded.com.

//! A first-byte limit tells a dead server from a slow one; it must not punish
//! a long answer. A batching server such as brain sends the headers of a reply
//! that is not streamed only when its generation ends, and those of a streamed
//! one at once. Every call the pipeline makes asks for a stream, so a reply
//! that takes longer than the limit to generate still arrives, and the
//! operation's own deadline is what bounds its time. A reply is also asked for
//! no more tokens than the operation needs.

use std::time::{Duration, Instant};

use serde_json::json;
use splinter_agent::proposer::SvenProposer;
use splinter_agent::solve::Model;
use splinter_knowledge::tasks::propose::{ProposalRequest, Proposed, TaskProposer};
use splinter_model::scripted::endpoint::{Card, ScriptedEndpoint, SCRIPTED_KEY};
use splinter_model::selection::{ModelSelection, RemoteModel};

/// The longest a response may take to start.
const FIRST_RESPONSE: Duration = Duration::from_secs(1);

/// A reply takes more than twice the limit to generate.
const GENERATION: Duration = Duration::from_millis(2600);

/// A model on `endpoint` as the host builds one for a connection, allowed
/// [`FIRST_RESPONSE`] to start answering.
fn model_on(endpoint: &ScriptedEndpoint) -> Model {
    let remote = RemoteModel {
        spec: "openai/org/teacher".into(),
        base_url: Some(endpoint.url()),
        api_key: Some(SCRIPTED_KEY.into()),
        ..RemoteModel::default()
    };
    let loaded = ModelSelection::Remote(remote).load_remote().unwrap();
    Model::new(loaded.provider(), loaded.identity()).with_first_response(FIRST_RESPONSE)
}

/// brain, paced: a reply of [`GENERATION`] with no headers before the end
/// unless it is streamed.
fn slow_endpoint() -> ScriptedEndpoint {
    ScriptedEndpoint::start(vec![Card::base("org/teacher")])
        .with_generation_time(GENERATION)
        .with_reply(|_| json!({ "tasks": [] }).to_string())
}

fn request(max_output_tokens: Option<u64>) -> ProposalRequest<'static> {
    ProposalRequest {
        method: "propose",
        brief: "Write tasks.",
        role: "You write tasks.",
        input: json!({ "sections": [] }),
        kind: None,
        runtime: None,
        count: 4,
        deadline: Duration::from_secs(30),
        max_output_tokens,
        repairs: 0,
    }
}

#[tokio::test]
async fn a_reply_slower_than_the_first_byte_limit_still_arrives_by_streaming() {
    let endpoint = slow_endpoint();
    let proposer = SvenProposer::new(model_on(&endpoint));
    let started = Instant::now();
    let proposed = proposer.propose(&request(Some(512))).await.unwrap();
    assert!(
        matches!(proposed, Proposed::Replied(_)),
        "no reply: {proposed:?}"
    );
    assert!(started.elapsed() > FIRST_RESPONSE, "the reply was not slow");
    assert!(
        endpoint.seen().iter().all(|asked| asked.streamed),
        "a request was not streamed"
    );
}

#[tokio::test]
async fn a_request_asks_the_server_for_no_more_reply_than_the_operation_needs() {
    let endpoint = slow_endpoint();
    let proposer = SvenProposer::new(model_on(&endpoint));
    proposer.propose(&request(Some(512))).await.unwrap();
    let asked = endpoint.seen();
    assert!(!asked.is_empty());
    for request in asked {
        assert_eq!(
            request.max_tokens,
            Some(512),
            "a request that names no cap leaves the server to answer until its context is full"
        );
    }
}
