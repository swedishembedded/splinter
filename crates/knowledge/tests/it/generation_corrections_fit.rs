// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements model-driven task generation that fits
// small local models without failed requests, for its clients. If your
// team needs expertise in synthetic data generation under a tight model
// context, you can procure our services by sending an email to
// info@swedishembedded.com.

//! Spec: a window sized to the generator model's context stays within it for
//! every request the window is sent with, including the retries of a
//! generator whose proposals were refused: the corrections such a retry's
//! brief carries are bounded, and the sizing leaves room for them.

// Helpers outside a #[test] fn unwrap too: a panic is the failure report.
#![allow(clippy::unwrap_used)]

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use async_trait::async_trait;
use schemars::schema_for;
use splinter_core::clock::FixedClock;
use splinter_core::source::{CapturedSource, Origin, PartContent};
use splinter_knowledge::source_text::SourceText;
use splinter_knowledge::tasks::propose::{
    ProposalRequest, ProposeError, Proposed, TaskProposer, REPAIR_EXCERPT_BYTES,
};
use splinter_knowledge::tasks::reply::Reply;
use splinter_knowledge::tasks::{
    Catalogue, GenerationPolicy, ModelTaskGenerator, Rejection, MAX_LISTED_CHARS,
    MAX_LISTED_INSTRUCTIONS, REPLY_TOKENS_PER_TASK,
};
use splinter_store::sources::SourceStore;
use splinter_store::StateRoot;

const CONTEXT_TOKENS: usize = 8000;
/// What the client keeps for a reply at the least, and the share of the rest
/// it keeps at most.
const MIN_REPLY_TOKENS: usize = 256;
const REPLY_SHARE: usize = 4;
/// What the call adds around the brief and the input.
const CALL_FRAMING_BYTES: usize = 1024;

/// Refusals a generator can be given advice for, in the order a model that
/// fixes one fault and commits the next meets them.
const FAULTS: [Rejection; 6] = [
    Rejection::NotSelfContained,
    Rejection::WrongForm,
    Rejection::NoSubject,
    Rejection::QuoteNotFound,
    Rejection::NotQuoted,
    Rejection::Ungrounded,
];

/// A model whose every reply is refused for the next fault in turn, and that
/// records what each request cost as the client's input gate counts it: a
/// quarter of the bytes, with a tenth over.
struct Refused {
    asked: AtomicUsize,
    estimates: Mutex<Vec<usize>>,
}

#[async_trait]
impl TaskProposer for Refused {
    fn identity(&self) -> &str {
        "refused"
    }

    async fn propose(&self, request: &ProposalRequest<'_>) -> Result<Proposed, ProposeError> {
        let schema = serde_json::to_string(&schema_for!(Reply)).unwrap().len();
        let bytes =
            request.brief.len() + request.input.to_string().len() + schema + CALL_FRAMING_BYTES;
        self.estimates.lock().unwrap().push(bytes * 11 / 40);
        let fault = FAULTS[self.asked.fetch_add(1, Ordering::SeqCst) % FAULTS.len()];
        Ok(Proposed::Declined {
            rejection: fault,
            detail: "scripted".into(),
        })
    }
}

/// The directory of the sources a test of this file keeps, one for each test
/// (they run beside each other in one process).
fn fit_dir(test: &str) -> std::path::PathBuf {
    std::env::temp_dir().join(format!("splinter-fit-{}-{test}", std::process::id()))
}

fn document(test: &str) -> SourceText {
    document_of(test, 1600)
}

/// A document of `stations` sentences.
fn document_of(test: &str, stations: usize) -> SourceText {
    let dir = fit_dir(test);
    let _ = std::fs::remove_dir_all(&dir);
    let store = SourceStore::new(&splinter_store::workspace::Workspace::at(&StateRoot::new(
        dir,
    )));
    // One long paragraph of short sentences: it is cut to the room a window
    // has, so each window is packed close to its budget and any room the
    // sizing does not reserve is used.
    let paragraph: String = (1..=stations)
        .map(|k| format!("Station {k} logs its pump pressure every hour. "))
        .collect();
    let captured = CapturedSource::new(
        Origin::Repository {
            path: "/plant".into(),
            revision: None,
            skipped: Vec::new(),
        },
        vec![PartContent {
            name: "plant.txt".into(),
            media_type: "text/plain".into(),
            bytes: paragraph.into_bytes(),
        }],
        &FixedClock::new("2026-10-01T00:00:00.000Z"),
    )
    .unwrap();
    let id = store.put_source(&captured).unwrap();
    SourceText::load(&store, &id, "plant.txt").unwrap()
}

#[tokio::test]
async fn a_request_stays_within_the_context_however_many_corrections_the_retries_carry() {
    let text = document("corrections");
    let catalogue = Catalogue::builtin();
    let kinds: Vec<_> = ["recall", "explain"]
        .iter()
        .map(|name| catalogue.get(name).unwrap())
        .collect();
    let model = Arc::new(Refused {
        asked: AtomicUsize::new(0),
        estimates: Mutex::new(Vec::new()),
    });
    let store = SourceStore::new(&splinter_store::workspace::Workspace::at(&StateRoot::new(
        fit_dir("corrections"),
    )));
    let generator = ModelTaskGenerator::new(model.clone(), store);
    let windows = generator
        .shown_windows(&text, &kinds, 50, None, Some(CONTEXT_TOKENS as u32))
        .unwrap();
    assert!(windows.len() > 3, "the document needs several windows");

    // The most instructions a brief lists as already written, each at its
    // longest: nothing else in the request is slack.
    let written = vec!["x".repeat(MAX_LISTED_CHARS); MAX_LISTED_INSTRUCTIONS];
    // A caller that keeps every refusal and passes them all back: the
    // longest correction history a retry can be sent with.
    let mut history: BTreeMap<String, Vec<Rejection>> = BTreeMap::new();
    for window in &windows {
        for _ in 0..FAULTS.len() * 2 {
            let report = generator
                .generate_avoiding(window, &kinds, &history, &written)
                .await
                .unwrap();
            for refusal in report.rejections {
                history
                    .entry(refusal.kind)
                    .or_default()
                    .push(refusal.reason);
            }
        }
    }

    let usable = CONTEXT_TOKENS - MIN_REPLY_TOKENS;
    let budget = usable - usable / REPLY_SHARE;
    let estimates = model.estimates.lock().unwrap().clone();
    assert_eq!(
        estimates.len(),
        windows.len() * FAULTS.len() * 2 * kinds.len()
    );
    let worst = estimates.iter().max().unwrap();
    assert!(
        *worst <= budget,
        "a request cost {worst} tokens of the {budget} the context leaves for input"
    );
}

/// A model that records the longest reply each request lets it write.
struct Capped {
    caps: Mutex<Vec<Option<u64>>>,
}

#[async_trait]
impl TaskProposer for Capped {
    fn identity(&self) -> &str {
        "capped"
    }

    async fn propose(&self, request: &ProposalRequest<'_>) -> Result<Proposed, ProposeError> {
        self.caps.lock().unwrap().push(request.max_output_tokens);
        Ok(Proposed::Declined {
            rejection: Rejection::WrongForm,
            detail: "scripted".into(),
        })
    }
}

/// A generator told its model's context asks for no longer a reply than the
/// room its windows leave: a server refuses a request whose prompt and
/// reply together exceed the context, whatever the generator's own cap.
#[tokio::test]
async fn a_request_asks_for_no_longer_a_reply_than_the_context_leaves_beside_its_window() {
    let text = document("reply");
    let catalogue = Catalogue::builtin();
    let kinds = [catalogue.get("recall").unwrap()];
    let model = Arc::new(Capped {
        caps: Mutex::new(Vec::new()),
    });
    let store = SourceStore::new(&splinter_store::workspace::Workspace::at(&StateRoot::new(
        fit_dir("reply"),
    )));
    let generator =
        ModelTaskGenerator::new(model.clone(), store).with_context(Some(CONTEXT_TOKENS as u32));
    let window = generator
        .shown_windows(&text, &kinds, 50, None, Some(CONTEXT_TOKENS as u32))
        .unwrap()
        .remove(0);
    generator
        .generate_avoiding(&window, &kinds, &BTreeMap::new(), &[])
        .await
        .unwrap();

    let usable = CONTEXT_TOKENS - MIN_REPLY_TOKENS;
    let caps = model.caps.lock().unwrap().clone();
    assert!(!caps.is_empty());
    for cap in caps {
        let cap = cap.expect("a request names the reply it allows");
        assert!(
            cap <= (usable / REPLY_SHARE) as u64,
            "{cap} tokens of reply asked for in a context of {CONTEXT_TOKENS}"
        );
    }
}

/// A model that records what a request costs when every repair its policy
/// allows is sent, and the reply it may write: the request, then for each
/// repair the excerpt of the malformed reply (one as long as the cap lets it
/// be) and the correction the client appends, counted as the client's input
/// gate counts them.
struct Repaired {
    /// Each request's input estimate with all its repairs, in tokens, and the
    /// reply it allows, in tokens.
    /// Per request: its input tokens, its reply cap and the tasks it asks for.
    estimates: Mutex<Vec<(usize, usize, usize)>>,
}

/// The correction a repair turn appends, at its longest: the client's fixed
/// words and the parse error it quotes.
const CORRECTION_BYTES: usize = 400;

#[async_trait]
impl TaskProposer for Repaired {
    fn identity(&self) -> &str {
        "repaired"
    }

    async fn propose(&self, request: &ProposalRequest<'_>) -> Result<Proposed, ProposeError> {
        let schema = serde_json::to_string(&schema_for!(Reply)).unwrap().len();
        let cap = request.max_output_tokens.unwrap() as usize;
        let excerpt = (cap * 40 / 11).min(REPAIR_EXCERPT_BYTES);
        let bytes = request.brief.len()
            + request.input.to_string().len()
            + schema
            + CALL_FRAMING_BYTES
            + request.repairs as usize * (excerpt + CORRECTION_BYTES);
        self.estimates
            .lock()
            .unwrap()
            .push((bytes * 11 / 40, cap, request.count));
        Ok(Proposed::Declined {
            rejection: Rejection::WrongForm,
            detail: "scripted".into(),
        })
    }
}

/// Every window of a document of `stations` sentences, sent with all the
/// repairs of `policy` over a context of `context` tokens: the request, the
/// excerpts and corrections it may be sent back with, and the reply it allows
/// together fit the context. Returns the requests' sizes (input tokens, reply
/// tokens).
async fn repaired_requests(
    test: &str,
    stations: usize,
    context: usize,
    policy: GenerationPolicy,
) -> Vec<(usize, usize)> {
    let text = document_of(test, stations);
    let catalogue = Catalogue::builtin();
    let kinds = [catalogue.get("recall").unwrap()];
    let model = Arc::new(Repaired {
        estimates: Mutex::new(Vec::new()),
    });
    let store = SourceStore::new(&splinter_store::workspace::Workspace::at(&StateRoot::new(
        fit_dir(test),
    )));
    let generator = ModelTaskGenerator::new(model.clone(), store)
        .with_policy(policy)
        .with_context(Some(context as u32));
    let windows = generator
        .shown_windows(&text, &kinds, 50, None, Some(context as u32))
        .unwrap();
    for window in &windows {
        generator
            .generate_avoiding(window, &kinds, &BTreeMap::new(), &[])
            .await
            .unwrap();
    }
    let requests = model.estimates.lock().unwrap().clone();
    assert_eq!(requests.len(), windows.len());
    for (input, reply, tasks) in &requests {
        assert!(
            input + reply <= context - MIN_REPLY_TOKENS,
            "a request cost {input} tokens beside a reply of {reply} in a context of {context}"
        );
        assert!(
            *reply >= REPLY_TOKENS_PER_TASK as usize,
            "a reply of {reply} tokens holds less than one task"
        );
        assert!(
            *reply >= *tasks * REPLY_TOKENS_PER_TASK as usize,
            "{tasks} tasks are asked in a reply of {reply} tokens, under {REPLY_TOKENS_PER_TASK} a task"
        );
    }
    requests
        .into_iter()
        .map(|(input, reply, _)| (input, reply))
        .collect()
}

/// A request that is sent back for repair carries an excerpt of the malformed
/// reply and the correction beside the prompt: the sizing reserves them for
/// every repair the policy allows, so the last repair still fits the context.
#[tokio::test]
async fn a_repair_turn_after_a_malformed_reply_of_cap_length_stays_within_the_context() {
    let policy = GenerationPolicy {
        repairs: 2,
        ..GenerationPolicy::default()
    };
    let sizes = repaired_requests("repairs", 1500, 6144, policy).await;
    assert!(sizes.len() > 1, "the document needs several windows");
}

/// One kind over a short document is a small request: a context of four
/// thousand tokens holds it with its repairs, by asking for fewer tasks when
/// the reply cap the context's share allows would not fit.
#[tokio::test]
async fn one_kind_over_a_short_document_fits_a_4096_token_context_with_its_repairs() {
    let sizes = repaired_requests("short", 4, 4096, GenerationPolicy::default()).await;
    assert_eq!(sizes.len(), 1);
}

/// A context that cannot hold the brief, the schema and the reply of one
/// task is refused before anything is sent, saying so.
#[test]
fn a_context_too_small_for_one_task_is_refused_saying_so() {
    let text = document_of("tiny", 4);
    let catalogue = Catalogue::builtin();
    let kinds = [catalogue.get("recall").unwrap()];
    let store = SourceStore::new(&splinter_store::workspace::Workspace::at(&StateRoot::new(
        fit_dir("tiny"),
    )));
    let generator = ModelTaskGenerator::new(
        Arc::new(Capped {
            caps: Mutex::new(Vec::new()),
        }),
        store,
    );
    let refused = generator
        .shown_windows(&text, &kinds, 50, None, Some(1500))
        .unwrap_err();
    let message = refused.to_string();
    assert!(
        message.contains("1500 tokens") && message.contains("one task"),
        "{message}"
    );
}
