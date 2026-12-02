// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements learning systems that run their training as
// a job on a shared model service instead of in their own process, for its
// clients. If your team needs expertise in driving long training jobs over a
// service API with progress, cancellation and recovery, you can procure our
// services by sending an email to info@swedishembedded.com.

//! One brain job over HTTP: create it (`POST /jobs`), follow it as server-sent
//! events (`GET /jobs/{id}/events`), fetch its result, cancel it (`DELETE`).
//!
//! * **Refusal is a wait.** brain places a training run on the cards serving
//!   shares and refuses it (HTTP 429) when every card that could hold it is
//!   busy; the run is then asked of the next endpoint, and of all of them
//!   again after [`REFUSED_WAIT`], until it is placed or the caller cancels.
//!   Any other refusal (a request that could never run) ends the job with
//!   brain's reason.
//! * **The stream is resumed, not trusted.** When the connection ends before
//!   the job's `done` event, it is reopened with `Last-Event-ID`, so no step is
//!   missed and none is reported twice, up to [`RECONNECTS`] times in a row.
//! * **Cancelling is prompt.** The caller's token is polled every
//!   [`POLL`]; when it fires the job is cancelled on the server (it stops at
//!   its next optimiser step) and the call returns.
//!
//! The work happens on a thread of its own with its own runtime, so the
//! caller may be inside an async runtime; the step frames come back over a
//! channel and are handed to the caller's closure on the caller's thread.

use std::sync::mpsc::{channel, Sender};
use std::time::Duration;

use serde_json::Value;

#[path = "job_servers.rs"]
mod servers;

use super::target::JobTarget;

/// How often the caller's cancel token is read.
const POLL: Duration = Duration::from_millis(250);

/// How long every endpoint is left alone after all of them refused a run for
/// want of room.
pub const REFUSED_WAIT: Duration = Duration::from_secs(30);

/// How many times in a row every endpoint may refuse a run for want of room
/// (each refusal followed by the refused wait: an hour at the default) before
/// the run fails as the endpoints'. A run is never waited for without bound.
pub const REFUSED_ROUNDS: u32 = 120;

/// How many times in a row a broken event stream is reopened before the job
/// is given up on.
pub const RECONNECTS: u32 = 20;

/// How long a connection may be silent: brain sends a comment every 15
/// seconds.
const SILENCE: Duration = Duration::from_secs(120);

/// How long a short call (status, result, cancel) may take.
const SHORT_CALL: Duration = Duration::from_secs(60);

/// Why a job did not produce a result.
#[derive(Debug, PartialEq, Eq)]
pub enum JobError {
    /// The caller's cancel fired, or the server cancelled the job. When the
    /// caller's did after the job was placed, what asking brain to stop it
    /// came to: the job, where, and whether brain confirmed it.
    Cancelled(Option<String>),
    /// The job ran or was refused for a reason brain gave.
    Failed(String),
    /// An endpoint could not be reached or answered something else than the
    /// API: its URL and what happened.
    Transport(String, String),
}

/// One server-sent event.
#[derive(Debug, PartialEq, Eq)]
pub struct Event {
    /// The `id:` field: the frame's sequence number.
    pub id: Option<u64>,
    /// The `event:` field.
    pub name: String,
    /// The `data:` field.
    pub data: String,
}

/// Splits a stream of bytes into [`Event`]s. Comments (keep-alives) and
/// fields it does not know are dropped; a line ends with `\n` or `\r\n`.
#[derive(Default)]
pub struct EventParser {
    buffer: String,
}

impl EventParser {
    /// Adds `chunk` and returns the events it completed.
    pub fn feed(&mut self, chunk: &[u8]) -> Vec<Event> {
        self.buffer.push_str(&String::from_utf8_lossy(chunk));
        self.buffer = self.buffer.replace("\r\n", "\n");
        let mut events = Vec::new();
        while let Some(end) = self.buffer.find("\n\n") {
            let block: String = self.buffer.drain(..end + 2).collect();
            let (mut id, mut name, mut data) = (None, String::new(), Vec::new());
            for line in block.lines() {
                if let Some(value) = line.strip_prefix("id:") {
                    id = value.trim().parse().ok();
                } else if let Some(value) = line.strip_prefix("event:") {
                    name = value.trim().to_string();
                } else if let Some(value) = line.strip_prefix("data:") {
                    data.push(value.strip_prefix(' ').unwrap_or(value).to_string());
                }
            }
            if !name.is_empty() {
                events.push(Event {
                    id,
                    name,
                    data: data.join("\n"),
                });
            }
        }
        events
    }
}

/// The cancel token a job watches.
pub trait Cancel: Sync {
    /// Whether the caller wants the job stopped.
    fn cancelled(&self) -> bool;
}

impl Cancel for sven_sdk::CancelToken {
    fn cancelled(&self) -> bool {
        self.is_cancelled()
    }
}

/// Runs the job `target` with `params` on the first of `urls` that places
/// it, calling `on_frame` with each structured frame (a training step) as it
/// arrives, and returns the job's report (`outputs` of its result).
pub fn run(
    urls: &[String],
    key: &str,
    refused_wait: Duration,
    first: usize,
    (target, params): (JobTarget<'_>, &Value),
    cancel: Option<&dyn Cancel>,
    on_frame: &mut dyn FnMut(&Value),
) -> Result<Value, JobError> {
    let (frames, received) = channel::<Value>();
    std::thread::scope(|scope| {
        let worker = scope.spawn(move || {
            drive(
                urls,
                key,
                refused_wait,
                first,
                (target, params),
                cancel,
                &frames,
            )
        });
        for frame in received {
            on_frame(&frame);
        }
        worker
            .join()
            .unwrap_or_else(|_| Err(JobError::Failed("the job client panicked".into())))
    })
}

/// [`run`] on `brain`'s endpoints, spread over their cards as
/// [`crate::endpoint::BrainEndpoints::train_span`] says: one card (as
/// [`run`]), several cards of the server the run is placed on, or one
/// data-parallel job over every server ([`servers`]).
pub fn run_spread(
    brain: &crate::endpoint::BrainEndpoints,
    first: usize,
    (target, params): (JobTarget<'_>, &Value),
    cancel: Option<&dyn Cancel>,
    on_frame: &mut dyn FnMut(&Value),
) -> Result<Value, JobError> {
    use crate::endpoint::TrainSpan;
    let (urls, key, wait) = (brain.urls(), brain.key(), brain.refused_wait());
    match brain.train_span() {
        TrainSpan::OneCard => run(urls, key, wait, first, (target, params), cancel, on_frame),
        TrainSpan::Cards(cards) => {
            let mut wide = params.clone();
            wide["cards"] = serde_json::json!(cards);
            run(urls, key, wait, first, (target, &wide), cancel, on_frame)
        }
        TrainSpan::Servers(job) => {
            let (frames, received) = channel::<Value>();
            std::thread::scope(|scope| {
                let worker = scope.spawn(move || {
                    servers::drive(urls, key, wait, job, (target, params), cancel, &frames)
                });
                for frame in received {
                    on_frame(&frame);
                }
                worker
                    .join()
                    .unwrap_or_else(|_| Err(JobError::Failed("the job client panicked".into())))
            })
        }
    }
}

/// Runs one action synchronously (`POST /run`) on the first of `urls` that
/// takes it, and returns its result (`outputs` and `blobs`). A refusal for
/// want of room is asked of the next endpoint, and of all of them again
/// after `refused_wait`, as a job's creation is.
pub fn call(
    urls: &[String],
    key: &str,
    refused_wait: Duration,
    first: usize,
    body: &Value,
) -> Result<Value, JobError> {
    std::thread::scope(|scope| {
        scope
            .spawn(move || {
                let runtime = tokio::runtime::Builder::new_current_thread()
                    .enable_all()
                    .build()
                    .map_err(|e| JobError::Failed(format!("starting a runtime: {e}")))?;
                runtime.block_on(async {
                    let client = sven_sdk::http::model_client_builder()
                        .no_proxy()
                        .connect_timeout(Duration::from_secs(15))
                        .build()
                        .map_err(|e| JobError::Failed(e.to_string()))?;
                    post_run(&client, urls, key, refused_wait, first, body).await
                })
            })
            .join()
            .unwrap_or_else(|_| Err(JobError::Failed("the run client panicked".into())))
    })
}

async fn post_run(
    client: &reqwest::Client,
    urls: &[String],
    key: &str,
    refused_wait: Duration,
    first: usize,
    body: &Value,
) -> Result<Value, JobError> {
    loop {
        let mut unreachable = Vec::new();
        for offset in 0..urls.len() {
            let url = &urls[(first + offset) % urls.len()];
            let response = match client
                .post(format!("{url}/run"))
                .bearer_auth(key)
                .json(body)
                .send()
                .await
            {
                Ok(response) => response,
                Err(e) => {
                    unreachable.push((url.clone(), e.to_string()));
                    continue;
                }
            };
            let status = response.status();
            let text = response.text().await.unwrap_or_default();
            if status.is_success() {
                return serde_json::from_str(&text)
                    .map_err(|e| JobError::Transport(url.clone(), format!("the result: {e}")));
            }
            if status != reqwest::StatusCode::TOO_MANY_REQUESTS {
                return Err(JobError::Failed(format!(
                    "{url} refused the call (HTTP {}): {}",
                    status.as_u16(),
                    message_of(&text)
                )));
            }
        }
        if unreachable.len() == urls.len() {
            let (url, reason) = unreachable.swap_remove(0);
            return Err(JobError::Transport(url, reason));
        }
        tokio::time::sleep(refused_wait).await;
    }
}

fn drive(
    urls: &[String],
    key: &str,
    refused_wait: Duration,
    first: usize,
    (target, params): (JobTarget<'_>, &Value),
    cancel: Option<&dyn Cancel>,
    frames: &Sender<Value>,
) -> Result<Value, JobError> {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .map_err(|e| JobError::Failed(format!("starting a runtime: {e}")))?;
    runtime.block_on(async {
        let client = sven_sdk::http::model_client_builder()
            .no_proxy()
            .connect_timeout(Duration::from_secs(15))
            .build()
            .map_err(|e| JobError::Failed(e.to_string()))?;
        let api = Api {
            client,
            key,
            cancel,
        };
        let (url, id) = api
            .create(urls, refused_wait, first, target, params)
            .await?;
        let outcome = match api.follow(&url, &id, frames).await {
            Ok(()) => match api.result(&url, &id).await {
                // brain's account of the job (its devices and time), beside its outputs.
                Ok(mut outputs) => {
                    if let (Some(account), Some(map)) =
                        (api.account(&url, &id).await, outputs.as_object_mut())
                    {
                        map.insert(ACCOUNT.into(), account);
                    }
                    Ok(outputs)
                }
                Err(e) => Err(e),
            },
            Err(JobError::Cancelled(_)) if cancel.is_some_and(Cancel::cancelled) => {
                Err(JobError::Cancelled(Some(api.cancel(&url, &id).await)))
            }
            Err(other) => Err(other),
        };
        api.forget(&url, &id).await;
        outcome
    })
}

/// Where a finished job's outputs carry brain's account of it.
pub(crate) const ACCOUNT: &str = "account";

struct Api<'a> {
    client: reqwest::Client,
    key: &'a str,
    cancel: Option<&'a dyn Cancel>,
}

impl Api<'_> {
    fn cancelled(&self) -> bool {
        self.cancel.is_some_and(Cancel::cancelled)
    }

    /// `future`, abandoned with [`JobError::Cancelled`] as soon as the caller
    /// cancels.
    async fn unless_cancelled<T>(
        &self,
        future: impl std::future::Future<Output = T>,
    ) -> Result<T, JobError> {
        tokio::pin!(future);
        loop {
            tokio::select! {
                value = &mut future => return Ok(value),
                () = tokio::time::sleep(POLL) => {
                    if self.cancelled() {
                        return Err(JobError::Cancelled(None));
                    }
                }
            }
        }
    }

    /// Forgets an ended job on its endpoint (`DELETE` of a finished job), so
    /// it no longer counts against the jobs brain holds for this caller; a
    /// job left held stays counted until brain's result time to live runs out,
    /// and enough of them make brain refuse every new job. A failure to forget
    /// is reported and not an error of the run, whose result is already read.
    pub(super) async fn forget(&self, url: &str, id: &str) {
        let forgotten = self
            .client
            .delete(format!("{url}/jobs/{id}"))
            .bearer_auth(self.key)
            .timeout(SHORT_CALL)
            .send()
            .await;
        match forgotten {
            Ok(response)
                if response.status().is_success()
                    || response.status() == reqwest::StatusCode::NOT_FOUND => {}
            Ok(response) => eprintln!(
                "brain: {url} did not forget ended job {id} (HTTP {}); it holds it until its result expires",
                response.status().as_u16()
            ),
            Err(e) => eprintln!(
                "brain: {url} did not forget ended job {id} ({e}); it holds it until its result expires"
            ),
        }
    }

    /// Creates the job on the first endpoint that places it; returns that
    /// endpoint and the job's id. Every endpoint refusing it for want of room
    /// is waited out `refused_wait` at a time, reported each time, and for at
    /// most [`REFUSED_ROUNDS`] rounds; then the run fails as the endpoints'.
    async fn create(
        &self,
        urls: &[String],
        refused_wait: Duration,
        first: usize,
        target: JobTarget<'_>,
        params: &Value,
    ) -> Result<(String, String), JobError> {
        let body = serde_json::json!({
            "model": target.model,
            "action": target.action,
            "params": params,
        });
        let mut rounds = 0u32;
        loop {
            let mut unreachable = Vec::new();
            let mut refusal = None;
            for offset in 0..urls.len() {
                let url = &urls[(first + offset) % urls.len()];
                // brain answers once the run is placed or refused, which can
                // take its whole admission deadline: no total timeout, the
                // caller's cancel instead.
                let sent = self
                    .unless_cancelled(
                        self.client
                            .post(format!("{url}/jobs"))
                            .bearer_auth(self.key)
                            .json(&body)
                            .send(),
                    )
                    .await?;
                let response = match sent {
                    Ok(response) => response,
                    Err(e) => {
                        unreachable.push((url.clone(), e.to_string()));
                        continue;
                    }
                };
                let status = response.status();
                let text = response.text().await.unwrap_or_default();
                if status == reqwest::StatusCode::ACCEPTED {
                    let id = serde_json::from_str::<Value>(&text)
                        .ok()
                        .and_then(|v| v["id"].as_str().map(str::to_string))
                        .ok_or_else(|| {
                            JobError::Transport(url.clone(), "created a job with no id".into())
                        })?;
                    return Ok((url.clone(), id));
                }
                if status != reqwest::StatusCode::TOO_MANY_REQUESTS {
                    return Err(JobError::Failed(format!(
                        "{url} refused the job (HTTP {}): {}",
                        status.as_u16(),
                        message_of(&text)
                    )));
                }
                refusal = Some((url.clone(), message_of(&text)));
            }
            if unreachable.len() == urls.len() {
                let (url, reason) = unreachable.swap_remove(0);
                return Err(JobError::Transport(url, reason));
            }
            // Every endpoint that answered said it had no room: wait for
            // serving to go quiet, but not for ever.
            let (url, why) = refusal.unwrap_or_default();
            rounds += 1;
            if rounds >= REFUSED_ROUNDS {
                return Err(JobError::Transport(
                    url,
                    format!(
                        "no endpoint placed the job in {rounds} tries {}s apart; the last refusal (HTTP 429): {why}",
                        refused_wait.as_secs_f64()
                    ),
                ));
            }
            eprintln!(
                "brain: {url} has no room for the job (HTTP 429: {why}); asking again in {}s ({rounds} of {REFUSED_ROUNDS})",
                refused_wait.as_secs_f64()
            );
            self.unless_cancelled(tokio::time::sleep(refused_wait))
                .await?;
        }
    }

    /// Follows the job's events until its `done` event; each structured
    /// frame goes to `frames`. Returns when the job succeeded; its failure or
    /// cancellation is the error.
    async fn follow(&self, url: &str, id: &str, frames: &Sender<Value>) -> Result<(), JobError> {
        let (mut last, mut broken) = (None::<u64>, 0u32);
        loop {
            match self
                .read_events(url, id, &mut last, &mut broken, frames)
                .await?
            {
                Step::Ended(Ended::Succeeded) => return Ok(()),
                Step::Ended(Ended::Cancelled) => return Err(JobError::Cancelled(None)),
                Step::Ended(Ended::Failed(why)) => return Err(JobError::Failed(why)),
                Step::Forgotten => {
                    return Err(JobError::Failed(format!(
                        "{url} no longer knows job {id} (it restarted, or its record expired)"
                    )))
                }
                Step::Reopen(reason) => {
                    broken += 1;
                    if broken > RECONNECTS {
                        return Err(JobError::Transport(url.to_string(), reason));
                    }
                }
            }
            self.unless_cancelled(tokio::time::sleep(Duration::from_secs(2)))
                .await?;
        }
    }

    /// One connection to the job's event stream, resumed after `last`.
    async fn read_events(
        &self,
        url: &str,
        id: &str,
        last: &mut Option<u64>,
        broken: &mut u32,
        frames: &Sender<Value>,
    ) -> Result<Step, JobError> {
        // A partial event of an earlier connection is not the start of this one's.
        let mut parser = EventParser::default();
        let mut request = self
            .client
            .get(format!("{url}/jobs/{id}/events"))
            .bearer_auth(self.key);
        if let Some(seen) = last {
            request = request.header("last-event-id", seen.to_string());
        }
        let mut response = match self.unless_cancelled(request.send()).await? {
            Ok(response) => response,
            Err(e) => return Ok(Step::Reopen(e.to_string())),
        };
        match response.status() {
            status if status.is_success() => {}
            reqwest::StatusCode::NOT_FOUND => return Ok(Step::Forgotten),
            status => return Ok(Step::Reopen(format!("HTTP {}", status.as_u16()))),
        }
        loop {
            let read = self
                .unless_cancelled(tokio::time::timeout(SILENCE, response.chunk()))
                .await?;
            let chunk = match read {
                Err(_elapsed) => return Ok(Step::Reopen("the stream went silent".into())),
                Ok(Err(e)) => return Ok(Step::Reopen(e.to_string())),
                // The server ended the stream without a `done` event.
                Ok(Ok(None)) => return Ok(Step::Reopen("the stream ended early".into())),
                Ok(Ok(Some(chunk))) => chunk,
            };
            *broken = 0;
            for event in parser.feed(&chunk) {
                *last = event.id.or(*last);
                if let Some(ended) = handle(&event, frames) {
                    return Ok(Step::Ended(ended));
                }
            }
        }
    }

    /// The account the job published of itself (`GET /v1/jobs/{id}`'s
    /// `account`: its devices, wall time and phases); `None` from a brain
    /// that keeps none, or when it cannot be read: no outcome depends on it.
    async fn account(&self, url: &str, id: &str) -> Option<Value> {
        let response = self
            .client
            .get(format!("{url}/jobs/{id}"))
            .bearer_auth(self.key)
            .timeout(SHORT_CALL)
            .send()
            .await
            .ok()?;
        let mut status: Value = response.json().await.ok()?;
        Some(status.get_mut(ACCOUNT)?.take()).filter(Value::is_object)
    }

    async fn result(&self, url: &str, id: &str) -> Result<Value, JobError> {
        let response = self
            .client
            .get(format!("{url}/jobs/{id}/result"))
            .bearer_auth(self.key)
            .timeout(SHORT_CALL)
            .send()
            .await
            .map_err(|e| JobError::Transport(url.to_string(), e.to_string()))?;
        let status = response.status();
        let text = response.text().await.unwrap_or_default();
        if !status.is_success() {
            return Err(JobError::Failed(format!(
                "{url} gave no result for job {id} (HTTP {}): {}",
                status.as_u16(),
                message_of(&text)
            )));
        }
        let mut result: Value = serde_json::from_str(&text)
            .map_err(|e| JobError::Transport(url.to_string(), format!("the result: {e}")))?;
        Ok(result["outputs"].take())
    }

    /// Asks brain to stop the job (`DELETE /v1/jobs/{id}`; it stops at its
    /// next optimiser step) and says what came of it: a job brain did not
    /// confirm stopping keeps its card, so the statement says how to find and
    /// stop it.
    async fn cancel(&self, url: &str, id: &str) -> String {
        let answer = self
            .client
            .delete(format!("{url}/jobs/{id}"))
            .bearer_auth(self.key)
            .timeout(SHORT_CALL)
            .send()
            .await;
        match answer {
            Ok(response) if response.status().is_success() => {
                format!("brain job {id} at {url} was cancelled")
            }
            Ok(response) => format!(
                "brain job {id} at {url} may still be running: cancelling it answered HTTP {} \
                 (GET {url}/jobs lists it, DELETE {url}/jobs/{id} stops it)",
                response.status().as_u16()
            ),
            Err(e) => format!(
                "brain job {id} at {url} may still be running: cancelling it failed: {e} \
                 (GET {url}/jobs lists it, DELETE {url}/jobs/{id} stops it)"
            ),
        }
    }
}

/// How a job ended.
#[derive(Debug, PartialEq, Eq)]
enum Ended {
    Succeeded,
    Cancelled,
    /// With the reason brain gave.
    Failed(String),
}

/// What reading the event stream came to.
enum Step {
    Ended(Ended),
    /// The server does not know the job any more.
    Forgotten,
    /// The connection broke or ended early, for this reason: open it again.
    Reopen(String),
}

/// What one event means: `None` while the job goes on.
fn handle(event: &Event, frames: &Sender<Value>) -> Option<Ended> {
    let data: Value = serde_json::from_str(&event.data).unwrap_or(Value::Null);
    match event.name.as_str() {
        "frame" => {
            let _ = frames.send(data);
            None
        }
        "done" => Some(match data["status"].as_str() {
            Some("succeeded") => Ended::Succeeded,
            Some("cancelled") => Ended::Cancelled,
            Some("failed") => Ended::Failed(brain_reason(&data["error"])),
            other => Ended::Failed(format!("it ended with the unknown status {other:?}")),
        }),
        _ => None,
    }
}

/// The message of brain's error body, else the body.
pub(super) fn message_of(body: &str) -> String {
    match serde_json::from_str::<Value>(body) {
        Ok(v) if v["error"].is_object() => brain_reason(&v["error"]),
        _ => bounded(body),
    }
}

/// The most characters of brain's reason a failure carries.
const REASON_CHARS: usize = 600;

/// Brain's `{"message", "code"}` error as the reason a failure carries: its
/// message verbatim, with the status it answered. The text is the server's,
/// untrusted: control characters become spaces and its length is bounded.
fn brain_reason(error: &Value) -> String {
    let Some(message) = error["message"].as_str() else {
        return "brain gave no reason".into();
    };
    match error["code"].as_u64() {
        Some(code) => format!("brain answered {code}: {}", bounded(message)),
        None => format!("brain answered: {}", bounded(message)),
    }
}

/// `text` without control characters, cut to [`REASON_CHARS`] with `...`.
fn bounded(text: &str) -> String {
    let spaced: String = text
        .chars()
        .map(|c| if c.is_control() { ' ' } else { c })
        .collect();
    let clean = spaced.trim();
    if clean.chars().count() <= REASON_CHARS {
        return clean.to_string();
    }
    let mut cut: String = clean.chars().take(REASON_CHARS).collect();
    cut.push_str("...");
    cut
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn events_are_assembled_across_chunks_and_keep_alives_are_ignored() {
        let mut parser = EventParser::default();
        assert!(parser.feed(b": keep-alive\n\nid: 1\nevent: fra").is_empty());
        let events = parser.feed(b"me\ndata: {\"step\":1}\n\nid: 2\r\nevent: done\r\ndata: {\"status\":\"succeeded\"}\r\n\r\n");
        assert_eq!(
            events,
            vec![
                Event {
                    id: Some(1),
                    name: "frame".into(),
                    data: "{\"step\":1}".into()
                },
                Event {
                    id: Some(2),
                    name: "done".into(),
                    data: "{\"status\":\"succeeded\"}".into()
                },
            ]
        );
    }

    #[test]
    fn a_done_event_decides_how_the_job_ended() {
        let (frames, _kept) = channel();
        let done = |status: &str, error: &str| {
            handle(
                &Event {
                    id: Some(9),
                    name: "done".into(),
                    data: format!(
                        "{{\"status\":\"{status}\",\"error\":{{\"message\":\"{error}\"}}}}"
                    ),
                },
                &frames,
            )
        };
        assert_eq!(done("succeeded", ""), Some(Ended::Succeeded));
        assert_eq!(done("cancelled", ""), Some(Ended::Cancelled));
        assert_eq!(
            done("failed", "no room"),
            Some(Ended::Failed("brain answered: no room".into()))
        );
    }

    #[test]
    fn brains_reason_reaches_the_caller_bounded_and_with_its_status() {
        let (frames, _kept) = channel();
        let failed = |error: serde_json::Value| {
            let data = serde_json::json!({"status": "failed", "error": error}).to_string();
            match handle(
                &Event {
                    id: Some(1),
                    name: "done".into(),
                    data,
                },
                &frames,
            ) {
                Some(Ended::Failed(why)) => why,
                other => panic!("{other:?}"),
            }
        };
        let why = failed(serde_json::json!({
            "message": "ChatFineTune: selecting on the monitoring loss needs eval_every > 0",
            "code": 400
        }));
        assert_eq!(
            why,
            "brain answered 400: ChatFineTune: selecting on the monitoring loss needs eval_every > 0"
        );
        // Untrusted text: control characters become spaces, the length is bounded.
        let why = failed(
            serde_json::json!({"message": format!("a\u{1b}[2Jb\n{}", "x".repeat(5000)), "code": 500}),
        );
        assert!(why.starts_with("brain answered 500: a [2Jb "), "{why}");
        assert!(why.chars().count() <= REASON_CHARS + 32, "{}", why.len());
        assert!(why.ends_with("..."), "a cut reason says so");
        assert!(!why.chars().any(char::is_control));
        assert_eq!(failed(serde_json::json!({})), "brain gave no reason");
        assert_eq!(
            message_of(r#"{"error":{"message":"no room\u0007","code":429}}"#),
            "brain answered 429: no room"
        );
    }
}
