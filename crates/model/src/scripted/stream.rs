// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements online reinforcement learning against a
// training service that serves each policy version it trains, for its
// clients. If your team needs expertise in testing streaming training clients
// against a scripted service, you can procure our services by sending an
// email to info@swedishembedded.com.

//! The streaming half of the scripted training service: a `brain/train` run
//! with a `stream` document, answering as brain's streaming policy-gradient
//! job does without a model.
//!
//! Records (`POST /v1/jobs/{id}/records?epoch=N`) must be complete groups
//! (each group two rollouts or more); a group's policy tokens are the
//! `token_ids` of its supervised messages and its age the oldest
//! `policy_version` of its records. A step trains once `step_tokens` are
//! queued (or, after `finish`, whatever is queued): whole groups in arrival
//! order, a group more than `max_staleness` versions behind dropped instead.
//! Every `publish_every` steps a version is published (an adapter blob in the
//! artifact store); every `checkpoint_every` steps (and at the end) what was
//! applied is committed. An offer past `queue_tokens` is refused (429) unless
//! less than a step is queued. Every key is accepted once per run: a resumed
//! run (the same `resume_key`) starts in the next epoch with its committed
//! keys and its published version, and answers them as duplicates.
//!
//! Steps are taken when the run's events are read (or it is told to finish),
//! never while an offer is answered, so a test can fill the queue between
//! two reads. What a script can make it do ([`StreamScript`]): restart once a number of
//! steps is reached (the job is then unknown, 404, and a new create of the
//! same run continues it in the next epoch, losing what was not committed),
//! and list the run's policy (`GET /v1/models`) only some time after the job
//! was created, as brain does while it loads the base.

// Test support: a poisoned lock or a socket that cannot be written is the
// failure report.
#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::collections::{BTreeMap, HashSet, VecDeque};
use std::net::TcpStream;
use std::sync::Mutex;

use serde_json::{json, Value};
use splinter_core::digest::Digest;

use crate::scripted::endpoint::{respond, respond_keeping};

mod served;
use served::{published, ServedVersion};

/// How a scripted streaming run behaves beyond its stream document.
#[derive(Clone, Debug, Default)]
pub struct StreamScript {
    /// The run restarts (its job forgotten, uncommitted work lost) the first
    /// time it reaches this many steps.
    pub restart_at_step: Option<u64>,
    /// While set, the run takes no step: a test fills its queue.
    pub paused: std::sync::Arc<std::sync::atomic::AtomicBool>,
    /// The run's policy is listed this long after the job was created
    /// (`Duration::MAX`: never); `None` lists it from the start. brain lists
    /// it once the base is loaded and the first version published.
    pub withhold_policy: Option<std::time::Duration>,
    /// The first this many `result` reads are answered 409 ("the job has
    /// not finished"), as brain answers while a finished run writes its
    /// outputs.
    pub result_pending: u32,
    /// The first this many calls of each of `finish`, `hold` and `result`
    /// are dropped unanswered (the connection closed), as a server that
    /// dropped an idle connection the client reused does.
    pub unanswered_calls: u32,
    /// The server keeps its connections open between the run's calls and
    /// closes one that has been idle this long, as brain's HTTP server does
    /// (its header read timeout); `None` closes every connection after its
    /// answer.
    pub idle_close: Option<std::time::Duration>,
}

/// One group waiting in the queue.
#[derive(Clone, Debug)]
struct Queued {
    key: String,
    tokens: u64,
    oldest: u64,
}

/// What a run keeps across its epochs: its checkpoint.
#[derive(Clone, Debug, Default)]
struct Durable {
    epoch: u64,
    version: u64,
    step: u64,
    committed: HashSet<String>,
    committed_step: u64,
    restarted: bool,
    last_adapter: Option<String>,
    /// What a weights run last published.
    last_weights: Option<Vec<u8>>,
}

/// The run being streamed now.
#[derive(Debug)]
struct Live {
    resume_key: String,
    doc: Value,
    checkpoint_every: u64,
    queue: VecDeque<Queued>,
    held: HashSet<String>,
    applied: Vec<String>,
    frames: Vec<(u64, Value)>,
    finishing: bool,
    done: bool,
    gone: bool,
    dropped_stale: u64,
    /// When the run's policy is listed (`None`: never).
    served_from: Option<std::time::Instant>,
}

/// The streaming runs of the scripted service.
#[derive(Default)]
pub struct Streams {
    /// The versions served under ids of their own (`<published id>-v<version>`), by id: those a run retains and
    /// those held, which stay after the run that published them ended.
    served: Mutex<BTreeMap<String, ServedVersion>>,
    live: Mutex<Option<Live>>,
    durable: Mutex<BTreeMap<String, Durable>>,
    offered: Mutex<Vec<String>>,
    trained: Mutex<Vec<String>>,
    finished: Mutex<usize>,
    results_pending: Mutex<u32>,
    /// Calls dropped unanswered so far, by the route they asked for.
    dropped: Mutex<BTreeMap<&'static str, u32>>,
}

impl Streams {
    /// Cancels the live run as brain cancels a job: its training state is written (what it applied is committed)
    /// and it ends. `false` when no run is live.
    pub(crate) fn cancel(&self) -> bool {
        let mut live = self.live.lock().unwrap();
        let Some(run) = live.as_mut().filter(|run| !run.done && !run.gone) else {
            return false;
        };
        let mut durable = self.durable.lock().unwrap();
        let durable = durable.entry(run.resume_key.clone()).or_default();
        let mut push = |run: &mut Live, frame: Value| {
            let id = run.frames.last().map_or(1, |f| f.0 + 1);
            run.frames.push((id, frame));
        };
        commit(run, durable, &mut push);
        push(run, json!({"type": "done", "status": "cancelled"}));
        run.done = true;
        true
    }

    /// Ends the streaming run's hold on the job routes: a job of another
    /// kind was created.
    pub(crate) fn clear(&self) {
        *self.live.lock().unwrap() = None;
    }

    /// The policy id the live run serves now, as `GET /v1/models` lists it. As brain: an adapter run is served under
    /// its publish id (the newest version), a weights run only under the id of each version it keeps
    /// (`<id>-v<N>`): the newest is the policy.
    pub(crate) fn served_policy(&self) -> Option<String> {
        let live = self.live.lock().unwrap();
        let run = live.as_ref().filter(|run| !run.gone)?;
        if !run
            .served_from
            .is_some_and(|from| std::time::Instant::now() >= from)
        {
            return None;
        }
        let (id, weights) = published(&run.doc)?;
        if !weights {
            return Some(id.to_string());
        }
        let served = self.served.lock().unwrap();
        served
            .iter()
            .filter(|(_, v)| v.published == id)
            .max_by_key(|(_, v)| v.version)
            .map(|(versioned, _)| versioned.clone())
    }

    /// Every group key offered, in order, each time it was offered.
    pub fn offered(&self) -> Vec<String> {
        self.offered.lock().unwrap().clone()
    }

    /// Every group key a step applied, in order (a key applied in a lost
    /// epoch and again later is listed twice).
    pub fn applied(&self) -> Vec<String> {
        self.trained.lock().unwrap().clone()
    }

    /// Every key committed by every run, sorted.
    pub fn committed(&self) -> Vec<String> {
        let mut keys: Vec<String> = self
            .durable
            .lock()
            .unwrap()
            .values()
            .flat_map(|d| d.committed.iter().cloned())
            .collect();
        keys.sort();
        keys
    }

    /// How many times a run was told to finish.
    pub fn finishes(&self) -> usize {
        *self.finished.lock().unwrap()
    }
}

/// The base digest every published version's lineage names.
pub const SCRIPTED_BASE_DIGEST: &str =
    "sha256:baba000000000000000000000000000000000000000000000000000000000000";
/// The tokenizer digest a scripted run's `stream` frame names.
pub const SCRIPTED_TOKENIZER_DIGEST: &str =
    "sha256:70c0000000000000000000000000000000000000000000000000000000000000";

fn number(doc: &Value, key: &str, default: u64) -> u64 {
    doc[key].as_u64().unwrap_or(default)
}

/// Creates a streaming run from `params` (which hold a `stream` document);
/// returns its first frame's epoch, or the refusal.
/// Why the scripted service did not create a streaming run.
pub(crate) enum NotCreated {
    /// The stream document is invalid (400).
    Invalid(String),
    /// A job of the run is still running (429).
    Busy(String),
}

/// What a weights run refuses of an adapter run, and the reverse: as brain does, each says which field it refused.
fn check_policy(
    streams: &Streams,
    doc: &Value,
    params: &Value,
    weights: bool,
) -> Result<(), NotCreated> {
    let invalid = |why: String| Err(NotCreated::Invalid(format!("stream: {why}")));
    if !weights {
        if doc.get("start_weights").is_some() {
            return invalid("start_weights needs a weights stream (publish_weights)".into());
        }
        return Ok(());
    }
    if doc.get("start_adapter").is_some() {
        return invalid("a weights stream refuses start_adapter".into());
    }
    // As brain: a weights version is served under the base it was trained from, so the published id names that base.
    let base = params["base"].as_str().unwrap_or_default();
    let base_repo = base.split(':').next().unwrap_or(base);
    let publish = doc["publish_weights"].as_str().unwrap_or_default();
    if publish.split(':').next() != Some(base_repo) {
        return invalid(format!(
            "this server serves no base that {publish} names as the policy"
        ));
    }
    for field in [
        "rank",
        "alpha",
        "adapter_id",
        "base_format",
        "return_adapter",
    ] {
        if params.get(field).is_some() {
            return invalid(format!("a weights stream refuses {field}"));
        }
    }
    if params["kl_beta"].as_f64().is_some_and(|beta| beta != 0.0) {
        return invalid("a weights stream needs kl_beta 0".into());
    }
    if let Some(start) = doc.get("start_weights") {
        let id = start["version"].as_str().unwrap_or_default();
        if !streams.serves_version(id) {
            return invalid(format!(
                "start_weights: the server serves no version {id:?}"
            ));
        }
    }
    Ok(())
}

pub(crate) fn create(
    streams: &Streams,
    script: &StreamScript,
    params: &Value,
) -> Result<u64, NotCreated> {
    let doc: Value = serde_json::from_str(params["stream"].as_str().unwrap_or("{}"))
        .map_err(|e| NotCreated::Invalid(format!("stream: {e}")))?;
    for field in ["publish_every", "step_tokens", "queue_tokens"] {
        if doc.get(field).is_none() {
            return Err(NotCreated::Invalid(format!("stream: missing {field}")));
        }
    }
    let (published_as, weights) = published(&doc).ok_or_else(|| {
        NotCreated::Invalid(
            "stream: exactly one of publish_adapter and publish_weights".to_string(),
        )
    })?;
    check_policy(streams, &doc, params, weights)?;
    if number(&doc, "queue_tokens", 0) < number(&doc, "step_tokens", 1) {
        return Err(NotCreated::Invalid(
            "stream: queue_tokens is below step_tokens".into(),
        ));
    }
    let resume_key = params["resume_key"].as_str().unwrap_or("").to_string();
    // As brain: a run's next job starts only once its last one has let go of the run (brain answers 429 once its
    // admission deadline passes, the last job holding the run's lane).
    if streams
        .live
        .lock()
        .unwrap()
        .as_ref()
        .is_some_and(|run| run.resume_key == resume_key && !run.done && !run.gone)
    {
        return Err(NotCreated::Busy(format!(
            "a job of resume_key {resume_key:?} is still running"
        )));
    }
    let mut durable = streams.durable.lock().unwrap();
    let record = durable.entry(resume_key.clone()).or_default();
    record.epoch += 1;
    // A run continued from its checkpoint: what came after it is lost.
    record.step = record.committed_step;
    let first = json!({
        "type": "stream", "epoch": record.epoch, "tokenizer_digest": SCRIPTED_TOKENIZER_DIGEST,
        (if weights { "publish_weights" } else { "publish_adapter" }): published_as,
        "version": record.version, "step_tokens": doc["step_tokens"],
        "queue_tokens": doc["queue_tokens"], "max_staleness": doc["max_staleness"],
    });
    let epoch = record.epoch;
    let mut frames = vec![
        (1, json!({"step": 0, "total": 100})),
        (2, json!({"type": "stage", "stage": "staging the datasets"})),
        (3, first),
    ];
    // As brain: a server that restarted serves nothing of the run, so the job continued from its checkpoint
    // publishes the policy the checkpoint holds before it takes records.
    if record.restarted && epoch > 1 {
        record.version += 1;
        frames.push((4, json!({"type": "published", "version": record.version, "digest": format!("sha256:{}", record.last_adapter.clone().unwrap_or_default()), "step": record.committed_step})));
    }
    // As brain: a weights run serves the weights it starts from as its first version at once, under that version's
    // own id, before it takes records.
    if weights && record.version == 0 {
        record.version = 1;
        let retain = doc["retain_versions"].as_u64().unwrap_or(2);
        streams.serve_version(published_as, 1, retain);
        frames.push((
            4,
            json!({"type": "published", "version": 1, "digest": "sha256:start", "step": 0,
                               "version_id": format!("{published_as}-v1")}),
        ));
    }
    *streams.live.lock().unwrap() = Some(Live {
        resume_key,
        checkpoint_every: params["checkpoint_every"].as_u64().unwrap_or(1).max(1),
        doc,
        queue: VecDeque::new(),
        held: HashSet::new(),
        applied: Vec::new(),
        // As brain: a progress frame (untyped) and a stage frame come before
        // the stream frame.
        frames,
        finishing: false,
        done: false,
        gone: false,
        dropped_stale: 0,
        served_from: match script.withhold_policy {
            None => Some(std::time::Instant::now()),
            Some(after) => std::time::Instant::now().checked_add(after),
        },
    });
    Ok(epoch)
}

fn refuse(stream: &mut TcpStream, status: &str, message: &str, detail: Value) {
    let body = json!({"error": {"message": message}, "detail": detail}).to_string();
    let _ = respond(stream, status, "application/json", &body);
}

/// A 200 answer with a JSON body; its connection stays open for the client's next call when the script has the
/// server keep connections between calls.
fn reply_json(stream: &mut TcpStream, script: &StreamScript, body: &str) {
    let _ = respond_keeping(
        stream,
        "200 OK",
        "application/json",
        body,
        script.idle_close.is_some(),
    );
}

/// The epoch a request line names (`?epoch=N`).
fn epoch_of(request_line: &str) -> Option<u64> {
    let query = request_line.split_whitespace().nth(1)?.split_once('?')?.1;
    query
        .split('&')
        .find_map(|pair| pair.strip_prefix("epoch="))
        .and_then(|e| e.parse().ok())
}

/// Whether the live run may be addressed by `request_line`; answers the
/// refusal when not.
fn addressed<'a>(
    stream: &mut TcpStream,
    live: &'a mut Option<Live>,
    durable: &BTreeMap<String, Durable>,
    request_line: &str,
) -> Option<&'a mut Live> {
    let Some(run) = live.as_mut().filter(|run| !run.gone) else {
        refuse(stream, "404 Not Found", "no such job", Value::Null);
        return None;
    };
    let epoch = durable.get(&run.resume_key).map_or(0, |d| d.epoch);
    if epoch_of(request_line).is_some_and(|asked| asked != epoch) {
        refuse(
            stream,
            "409 Conflict",
            "another epoch",
            json!({"epoch": epoch}),
        );
        return None;
    }
    if run.done || run.finishing && request_line.contains("/records") {
        refuse(
            stream,
            "409 Conflict",
            "the run is finishing",
            json!({"epoch": epoch}),
        );
        return None;
    }
    Some(run)
}

/// A group of the body: its key, policy tokens, oldest version and rollouts.
fn groups_of(body: &[u8]) -> Result<Vec<Queued>, String> {
    let text = std::str::from_utf8(body).map_err(|e| e.to_string())?;
    let mut groups: BTreeMap<String, (u64, u64, HashSet<String>)> = BTreeMap::new();
    let mut order = Vec::new();
    for (n, line) in text
        .lines()
        .enumerate()
        .filter(|(_, l)| !l.trim().is_empty())
    {
        let record: Value =
            serde_json::from_str(line).map_err(|e| format!("line {}: {e}", n + 1))?;
        let key = record["group"]
            .as_str()
            .ok_or_else(|| format!("line {}: no group", n + 1))?
            .to_string();
        if record["reward"].as_f64().is_none() {
            return Err(format!("line {}: no reward", n + 1));
        }
        let tokens: u64 = record["messages"]
            .as_array()
            .into_iter()
            .flatten()
            .filter(|m| m["train"] == true)
            .map(|m| m["token_ids"].as_array().map_or(0, Vec::len) as u64)
            .sum();
        let version = record["policy_version"].as_u64().unwrap_or(0);
        let rollout = record["rollout"].as_str().unwrap_or(line).to_string();
        let entry = groups.entry(key.clone()).or_insert_with(|| {
            order.push(key.clone());
            (0, u64::MAX, HashSet::new())
        });
        entry.0 += tokens;
        entry.1 = entry.1.min(version);
        entry.2.insert(rollout);
    }
    order
        .into_iter()
        .map(|key| {
            let (tokens, oldest, rollouts) = &groups[&key];
            if rollouts.len() < 2 {
                return Err(format!("group {key} holds one rollout (group_of_one)"));
            }
            Ok(Queued {
                key,
                tokens: *tokens,
                oldest: *oldest,
            })
        })
        .collect()
}

/// Trains every step the queue can fill, publishes and commits as the
/// document says, and ends the run when it is finishing and empty or at its
/// step limit.
fn advance(
    streams: &Streams,
    run: &mut Live,
    durable: &mut Durable,
    script: &StreamScript,
    store: &std::path::Path,
) {
    if script.paused.load(std::sync::atomic::Ordering::SeqCst) {
        return;
    }
    let step_tokens = number(&run.doc, "step_tokens", 1);
    let publish_every = number(&run.doc, "publish_every", 1).max(1);
    let max_staleness = run.doc["max_staleness"].as_u64();
    let max_steps = run.doc["max_steps"].as_u64();
    let mut next = run.frames.last().map_or(1, |f| f.0 + 1);
    let mut push = |run: &mut Live, frame: Value| {
        run.frames.push((next, frame));
        next += 1;
    };
    loop {
        let queued: u64 = run.queue.iter().map(|g| g.tokens).sum();
        let at_limit = max_steps.is_some_and(|m| durable.step >= m);
        if run.queue.is_empty() || at_limit || (queued < step_tokens && !run.finishing) {
            break;
        }
        let (mut tokens, mut taken, mut dropped, mut ages) =
            (0, Vec::new(), Vec::new(), Vec::new());
        while tokens < step_tokens {
            let Some(group) = run.queue.pop_front() else {
                break;
            };
            let age = durable.version.saturating_sub(group.oldest);
            if max_staleness.is_some_and(|m| age > m) {
                dropped.push(group.key);
                continue;
            }
            tokens += group.tokens;
            ages.push(age);
            taken.push(group.key);
        }
        if !dropped.is_empty() {
            run.dropped_stale += dropped.len() as u64;
            for key in &dropped {
                run.held.remove(key);
            }
            push(
                run,
                json!({"type": "dropped", "reason": "stale", "groups": dropped}),
            );
        }
        if taken.is_empty() {
            continue;
        }
        durable.step += 1;
        let step = durable.step;
        streams
            .trained
            .lock()
            .unwrap()
            .extend(taken.iter().cloned());
        let staleness_max = ages.iter().copied().max().unwrap_or(0);
        #[allow(clippy::cast_precision_loss)]
        let staleness_mean = ages.iter().sum::<u64>() as f64 / ages.len() as f64;
        push(
            run,
            json!({"type": "applied", "step": step, "groups": taken}),
        );
        let queue_tokens: u64 = run.queue.iter().map(|g| g.tokens).sum();
        push(
            run,
            // brain's step figures are its metrics map's: every one a float, counts included.
            json!({"type": "step", "step": step, "pg": {
                "staleness_mean": staleness_mean, "staleness_max": staleness_max as f64,
                "policy_tokens": tokens as f64, "learner_wait_seconds": 0.0,
                "queue_groups": run.queue.len() as f64, "queue_tokens": queue_tokens as f64,
                "time_in_queue_seconds": 0.0, "dropped_stale": run.dropped_stale as f64,
            }}),
        );
        run.applied.extend(taken);
        if step.is_multiple_of(publish_every) {
            durable.version += 1;
            let (id, weights) = published(&run.doc).unwrap_or_default();
            let retain = run.doc["retain_versions"].as_u64().unwrap_or(0);
            let kind = if weights { "weights" } else { "adapter" };
            let bytes =
                format!("scripted streamed {kind}, version {}", durable.version).into_bytes();
            let digest = Digest::of(&bytes);
            let sha = format!("sha256:{}", Digest::sha256_of(&bytes).hex());
            let mut frame = json!({"type": "published", "version": durable.version, "digest": sha,
                                   "step": step});
            if weights {
                // The weights are written when the run ends, as a checkpoint.
                durable.last_weights = Some(bytes);
            } else {
                // In the store by its BLAKE3 name (the run's result names the last); the frame names the
                // file's SHA-256, as brain's does, and the run-level identity brain names beside the
                // serving version.
                let _ = std::fs::write(store.join(digest.hex()), &bytes);
                durable.last_adapter = Some(digest.hex().to_string());
                frame["lineage"] = json!({"run": run.resume_key, "epoch": durable.epoch, "update": step,
                                          "base_digest": SCRIPTED_BASE_DIGEST, "adapter_digest": sha});
            }
            // As brain: a run that retains its versions names the id each is served under.
            if retain > 0 {
                frame["version_id"] = json!(format!("{id}-v{}", durable.version));
                if !weights {
                    frame["artifact_digest"] = json!(digest.hex());
                }
                streams.serve_version(id, durable.version, retain);
            }
            push(run, frame);
        }
        if step.is_multiple_of(run.checkpoint_every) {
            commit(run, durable, &mut push);
        }
        if script.restart_at_step == Some(step) && !durable.restarted {
            // The server goes down: nothing after the last checkpoint survives.
            durable.restarted = true;
            run.gone = true;
            return;
        }
    }
    let at_limit = max_steps.is_some_and(|m| durable.step >= m);
    if (run.finishing && run.queue.is_empty()) || at_limit {
        commit(run, durable, &mut push);
        push(run, json!({"type": "done", "status": "succeeded"}));
        run.done = true;
    }
}

fn commit(run: &mut Live, durable: &mut Durable, push: &mut impl FnMut(&mut Live, Value)) {
    if run.applied.is_empty() {
        return;
    }
    let groups = std::mem::take(&mut run.applied);
    durable.committed.extend(groups.iter().cloned());
    let step = durable.step;
    durable.committed_step = step;
    push(
        run,
        json!({"type": "committed", "step": step, "groups": groups}),
    );
}

/// Answers a streaming route (`records`, `finish`, `events`, `result`);
/// `false` when the live run is not a stream.
pub(crate) fn route(
    stream: &mut TcpStream,
    streams: &Streams,
    script: &StreamScript,
    store: &std::path::Path,
    request_line: &str,
    last_event_id: Option<u64>,
    body: &[u8],
) -> bool {
    let mut live = streams.live.lock().unwrap();
    if live.is_none() {
        return false;
    }
    let mut durable_map = streams.durable.lock().unwrap();
    if request_line.contains("/events") {
        let Some(run) = live.as_mut().filter(|run| !run.gone) else {
            refuse(stream, "404 Not Found", "no such job", Value::Null);
            return true;
        };
        let durable = durable_map.entry(run.resume_key.clone()).or_default();
        advance(streams, run, durable, script, store);
        if run.gone {
            refuse(stream, "404 Not Found", "no such job", Value::Null);
            return true;
        }
        let after = last_event_id.unwrap_or(0);
        let mut sse = String::new();
        for (id, frame) in run.frames.iter().filter(|(id, _)| *id > after) {
            let name = if frame["type"] == "done" {
                "done"
            } else {
                "frame"
            };
            sse.push_str(&format!("id: {id}\nevent: {name}\ndata: {frame}\n\n"));
        }
        let _ = respond(stream, "200 OK", "text/event-stream", &sse);
        return true;
    }
    for route in ["/result", "/hold", "/finish"] {
        if request_line.contains(route) {
            let mut dropped = streams.dropped.lock().unwrap();
            let count = dropped.entry(route).or_default();
            if *count < script.unanswered_calls {
                *count += 1;
                let _ = stream.shutdown(std::net::Shutdown::Both);
                return true;
            }
        }
    }
    if request_line.contains("/result") {
        let Some(run) = live.as_ref() else {
            return false;
        };
        let mut pending = streams.results_pending.lock().unwrap();
        if *pending < script.result_pending {
            *pending += 1;
            refuse(
                stream,
                "409 Conflict",
                "the job has not finished",
                Value::Null,
            );
            return true;
        }
        let durable = durable_map
            .get(&run.resume_key)
            .cloned()
            .unwrap_or_default();
        let mut outputs = json!({"status": "completed", "version": durable.version, "steps": durable.step,
                                 "committed": durable.committed.len()});
        // As brain: a weights run's outputs are a checkpoint, an adapter run's an adapter.
        match &durable.last_weights {
            Some(weights) if published(&run.doc).is_some_and(|(_, w)| w) => {
                let checkpoint = crate::scripted::checkpoint::publish_checkpoint(store, weights);
                outputs["checkpoint_digest"] = json!(checkpoint.manifest.hex());
                outputs["weights_sha256"] = json!(Digest::sha256_of(weights).as_str());
                outputs["files"] = json!(checkpoint.listed);
            }
            _ => outputs["adapter_digest"] = json!(durable.last_adapter),
        }
        let body = json!({"outputs": outputs, "blobs": {}});
        reply_json(stream, script, &body.to_string());
        return true;
    }
    if request_line.contains("/hold") {
        // As brain: a retained version is held while the client refers to it; the double serves no versions, it
        // answers with the version's id.
        let asked: Value = serde_json::from_slice(body).unwrap_or_default();
        let id = live.as_ref().map_or(String::new(), |run| {
            format!(
                "{}-v{}",
                published(&run.doc).map_or("", |(id, _)| id),
                asked["version"]
            )
        });
        streams.hold_version(&id, asked["held"].as_bool().unwrap_or(false));
        let body = json!({"version": asked["version"], "held": asked["held"], "version_id": id});
        reply_json(stream, script, &body.to_string());
        return true;
    }
    let finish = request_line.contains("/finish");
    if !finish && !request_line.contains("/records") {
        return false;
    }
    let Some(run) = addressed(stream, &mut live, &durable_map, request_line) else {
        return true;
    };
    let durable = durable_map.entry(run.resume_key.clone()).or_default();
    if finish {
        *streams.finished.lock().unwrap() += 1;
        run.finishing = true;
        advance(streams, run, durable, script, store);
        reply_json(stream, script, &json!({"status": "finishing"}).to_string());
        return true;
    }
    let groups = match groups_of(body) {
        Ok(groups) => groups,
        Err(why) => {
            refuse(stream, "400 Bad Request", &why, Value::Null);
            return true;
        }
    };
    streams
        .offered
        .lock()
        .unwrap()
        .extend(groups.iter().map(|g| g.key.clone()));
    let step_tokens = number(&run.doc, "step_tokens", 1);
    let queue_tokens = number(&run.doc, "queue_tokens", step_tokens);
    let (mut accepted, mut duplicates, mut fresh) = (Vec::new(), Vec::new(), Vec::new());
    for group in groups {
        if run.held.contains(&group.key) || durable.committed.contains(&group.key) {
            duplicates.push(group.key);
        } else {
            fresh.push(group);
        }
    }
    let queued: u64 = run.queue.iter().map(|g| g.tokens).sum();
    let offered: u64 = fresh.iter().map(|g| g.tokens).sum();
    let epoch = durable.epoch;
    if !fresh.is_empty() && queued >= step_tokens && queued + offered > queue_tokens {
        let detail = json!({"allowance": queue_tokens.saturating_sub(queued), "queued_tokens": queued,
                            "offered_tokens": offered, "epoch": epoch});
        refuse(stream, "429 Too Many Requests", "the queue is full", detail);
        return true;
    }
    for group in fresh {
        run.held.insert(group.key.clone());
        accepted.push(group.key.clone());
        run.queue.push_back(group);
    }
    let queued: u64 = run.queue.iter().map(|g| g.tokens).sum();
    let answer = json!({
        "accepted": accepted, "duplicates": duplicates, "zero_advantage": 0,
        "queued_groups": run.queue.len(), "queued_tokens": queued,
        "allowance": queue_tokens.saturating_sub(queued), "epoch": epoch, "version": durable.version,
    });
    reply_json(stream, script, &answer.to_string());
    true
}
