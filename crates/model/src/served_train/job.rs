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
//!   again after [`REFUSED_WAIT`](crate::endpoint::REFUSED_WAIT), until it
//!   is placed or the caller cancels.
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

#[path = "job_events.rs"]
mod events;
#[path = "job_servers.rs"]
mod servers;

pub(super) use events::message_of;
pub use events::EventParser;
use events::{handle, Ended};

use super::job_record::JobRecord;
use super::target::JobTarget;

/// How often the caller's cancel token is read.
const POLL: Duration = Duration::from_millis(250);

/// How many times in a row every endpoint may refuse a run for want of room
/// (each refusal followed by the refused wait: an hour at the default) before
/// the run fails as the endpoints'. A run is never waited for without bound.
pub const REFUSED_ROUNDS: u32 = 120;

/// How many times in a row a broken event stream is reopened before the job
/// is given up on.
pub const RECONNECTS: u32 = 20;

/// How long a broken event stream is waited out before it is reopened; the
/// crate's own specifications wait a moment, so an outage of every reconnect
/// takes no minute to stage.
const REOPEN_PAUSE: Duration = if cfg!(test) {
    Duration::from_millis(20)
} else {
    Duration::from_secs(2)
};

/// How long a connection may be silent: brain sends a comment every 15
/// seconds.
const SILENCE: Duration = Duration::from_secs(120);

/// How long a short call (status, result, cancel) may take.
const SHORT_CALL: Duration = Duration::from_secs(60);

/// How long a job's creation is still waited for once the caller cancelled,
/// so a job brain accepted meanwhile is known and cancelled, not left running.
const CANCEL_GRACE: Duration = Duration::from_secs(10);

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
    let service = Service {
        urls,
        key,
        refused_wait,
    };
    run_recorded(&service, first, (target, params), cancel, None, on_frame)
}

/// The endpoints a job is asked of, the key they take, and how long every
/// one refusing it for want of room is waited out.
pub(crate) struct Service<'a> {
    pub(crate) urls: &'a [String],
    pub(crate) key: &'a str,
    pub(crate) refused_wait: Duration,
}

/// [`run`] keeping `record` (the attempt's [`JobRecord`]): a job an earlier
/// controller recorded is followed to its end first, its frames that
/// controller logged passed over, and the job this one creates is recorded
/// while it is followed.
pub(crate) fn run_recorded(
    service: &Service<'_>,
    first: usize,
    (target, params): (JobTarget<'_>, &Value),
    cancel: Option<&dyn Cancel>,
    record: Option<&JobRecord>,
    on_frame: &mut dyn FnMut(&Value),
) -> Result<Value, JobError> {
    let (frames, received) = channel::<Value>();
    std::thread::scope(|scope| {
        let worker =
            scope.spawn(move || drive(service, first, (target, params), cancel, record, &frames));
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
pub(crate) fn run_spread(
    brain: &crate::endpoint::BrainEndpoints,
    first: usize,
    (target, params): (JobTarget<'_>, &Value),
    cancel: Option<&dyn Cancel>,
    record: Option<&JobRecord>,
    on_frame: &mut dyn FnMut(&Value),
) -> Result<Value, JobError> {
    use crate::endpoint::TrainSpan;
    let service = Service {
        urls: brain.urls(),
        key: brain.key(),
        refused_wait: brain.refused_wait(),
    };
    match brain.train_span() {
        TrainSpan::OneCard => {
            run_recorded(&service, first, (target, params), cancel, record, on_frame)
        }
        TrainSpan::Cards(cards) => {
            let mut wide = params.clone();
            wide["cards"] = serde_json::json!(cards);
            run_recorded(&service, first, (target, &wide), cancel, record, on_frame)
        }
        // A job over several servers is one job on each: none is recorded,
        // and a restarted controller asks for the run again.
        TrainSpan::Servers(job) => {
            let (frames, received) = channel::<Value>();
            let Service {
                urls,
                key,
                refused_wait,
            } = service;
            std::thread::scope(|scope| {
                let worker = scope.spawn(move || {
                    servers::drive(
                        urls,
                        key,
                        refused_wait,
                        job,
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
    service: &Service<'_>,
    first: usize,
    (target, params): (JobTarget<'_>, &Value),
    cancel: Option<&dyn Cancel>,
    record: Option<&JobRecord>,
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
            key: service.key,
            cancel,
        };
        let request = super::job_record::request_identity(target.model, target.action, params);
        // A job that made its result already answers the same request again.
        if let Some(kept) = record.and_then(|r| r.kept(&request)) {
            return Ok(kept);
        }
        // The frames logged before the job this controller creates.
        let mut logged = record.map_or(0, JobRecord::logged);
        if let Some(prior) = record.and_then(|r| r.prior(service.urls)) {
            let mut cursor = Cursor::skipping(prior.skip);
            let followed = api
                .follow_from(&prior.url, &prior.id, frames, &mut cursor)
                .await;
            logged += cursor.sent;
            match followed {
                Ok(()) => {
                    let outcome = api.outcome(&prior.url, &prior.id).await;
                    return settle(&api, record, &request, (&prior.url, &prior.id), outcome).await;
                }
                Err(JobError::Cancelled(_)) if cancel.is_some_and(Cancel::cancelled) => {
                    return Err(JobError::Cancelled(Some(
                        api.cancel(&prior.url, &prior.id).await,
                    )));
                }
                Err(unknown @ JobError::Transport(..)) => {
                    return settle(&api, record, &request, (&prior.url, &prior.id), Err(unknown)).await;
                }
                Err(e) => {
                    eprintln!(
                        "brain: job {} on {}, which an earlier controller of this run followed, did not end well ({}); the run is asked for again",
                        prior.id,
                        prior.url,
                        reason(&e)
                    );
                    api.forget(&prior.url, &prior.id).await;
                }
            }
        }
        let (url, id) = api
            .create(service.urls, service.refused_wait, first, target, params)
            .await?;
        if let Some(record) = record {
            record.write(&url, &id, logged);
        }
        let outcome = match api.follow(&url, &id, frames).await {
            Ok(()) => api.outcome(&url, &id).await,
            Err(JobError::Cancelled(_)) if cancel.is_some_and(Cancel::cancelled) => {
                Err(JobError::Cancelled(Some(api.cancel(&url, &id).await)))
            }
            Err(other) => Err(other),
        };
        settle(&api, record, &request, (&url, &id), outcome).await
    })
}

/// Ends the follow of job `id` on `url` with `outcome`: a job that ended
/// (succeeded, failed, cancelled or forgotten by brain) is forgotten and its
/// record removed; a recorded one whose end is unknown because brain could
/// not be reached stays recorded and held, so the next controller of the
/// attempt follows it instead of asking for the run again beside it. What a
/// job asked with `request` answered is kept first when the record keeps
/// outcomes, so it is never lost with the job.
async fn settle(
    api: &Api<'_>,
    record: Option<&JobRecord>,
    request: &str,
    (url, id): (&str, &str),
    outcome: Result<Value, JobError>,
) -> Result<Value, JobError> {
    if let (Err(JobError::Transport(at, why)), Some(_)) = (&outcome, record) {
        eprintln!(
            "brain: job {id} on {url} could not be followed to its end ({at}: {why}); it stays \
             recorded, and the next run of this attempt follows it instead of asking again"
        );
        return outcome;
    }
    if let (Ok(outputs), Some(record)) = (&outcome, record) {
        record.keep(request, outputs);
    }
    api.forget(url, id).await;
    if let Some(record) = record {
        record.remove();
    }
    outcome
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

    /// `request`'s answer, waited for [`CANCEL_GRACE`] past a cancel instead
    /// of abandoned: a creation brain already accepted would otherwise run on
    /// with nobody to stop it. A job created this way is returned, and the
    /// caller, finding itself cancelled, cancels it on the server.
    async fn answered_despite_cancel<T>(
        &self,
        request: impl std::future::Future<Output = T>,
    ) -> Result<T, JobError> {
        tokio::pin!(request);
        match self.unless_cancelled(&mut request).await {
            Ok(answer) => Ok(answer),
            Err(cancelled) => tokio::time::timeout(CANCEL_GRACE, request)
                .await
                .map_err(|_| cancelled),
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
                if self.cancelled() {
                    return Err(JobError::Cancelled(None));
                }
                // brain answers once the run is placed or refused, which can
                // take its whole admission deadline: no total timeout, the
                // caller's cancel instead.
                let sent = self
                    .answered_despite_cancel(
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

    /// The outputs of the job that succeeded, with brain's account of it
    /// (its devices and time) beside them.
    async fn outcome(&self, url: &str, id: &str) -> Result<Value, JobError> {
        let mut outputs = self.result(url, id).await?;
        if let (Some(account), Some(map)) = (self.account(url, id).await, outputs.as_object_mut()) {
            map.insert(ACCOUNT.into(), account);
        }
        Ok(outputs)
    }

    /// Follows the job's events until its `done` event; each structured
    /// frame goes to `frames`. Returns when the job succeeded; its failure or
    /// cancellation is the error.
    async fn follow(&self, url: &str, id: &str, frames: &Sender<Value>) -> Result<(), JobError> {
        self.follow_from(url, id, frames, &mut Cursor::default())
            .await
    }

    /// [`Self::follow`] from `cursor`, which passes over the frames it is
    /// told to skip and counts those it sends.
    async fn follow_from(
        &self,
        url: &str,
        id: &str,
        frames: &Sender<Value>,
        cursor: &mut Cursor,
    ) -> Result<(), JobError> {
        loop {
            match self.read_events(url, id, cursor, frames).await? {
                Step::Ended(Ended::Succeeded) => return Ok(()),
                Step::Ended(Ended::Cancelled) => return Err(JobError::Cancelled(None)),
                Step::Ended(Ended::Failed(why)) => return Err(JobError::Failed(why)),
                Step::Forgotten => {
                    return Err(JobError::Failed(format!(
                        "{url} no longer knows job {id} (it restarted, or its record expired)"
                    )))
                }
                Step::Reopen(reason) => {
                    cursor.broken += 1;
                    if cursor.broken > RECONNECTS {
                        return Err(JobError::Transport(url.to_string(), reason));
                    }
                }
            }
            self.unless_cancelled(tokio::time::sleep(REOPEN_PAUSE))
                .await?;
        }
    }

    /// One connection to the job's event stream, resumed after the last
    /// event `cursor` read.
    async fn read_events(
        &self,
        url: &str,
        id: &str,
        cursor: &mut Cursor,
        frames: &Sender<Value>,
    ) -> Result<Step, JobError> {
        // A partial event of an earlier connection is not the start of this one's.
        let mut parser = EventParser::default();
        let mut request = self
            .client
            .get(format!("{url}/jobs/{id}/events"))
            .bearer_auth(self.key);
        if let Some(seen) = cursor.last {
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
            cursor.broken = 0;
            for event in parser.feed(&chunk) {
                cursor.last = event.id.or(cursor.last);
                if event.name == "frame" {
                    if cursor.skip > 0 {
                        cursor.skip -= 1;
                        continue;
                    }
                    cursor.sent += 1;
                }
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

/// How far a job's event stream has been read: the last event's id, the
/// connections broken in a row, the frames still to pass over (a controller
/// before this one logged them) and the frames sent on.
#[derive(Default)]
struct Cursor {
    last: Option<u64>,
    broken: u32,
    skip: u64,
    sent: u64,
}

impl Cursor {
    fn skipping(skip: u64) -> Self {
        Self {
            skip,
            ..Self::default()
        }
    }
}

/// What reading the event stream came to.
enum Step {
    Ended(Ended),
    /// The server does not know the job any more.
    Forgotten,
    /// The connection broke or ended early, for this reason: open it again.
    Reopen(String),
}

/// Why a job ended without a result, in words.
fn reason(error: &JobError) -> String {
    match error {
        JobError::Cancelled(_) => "it was cancelled".into(),
        JobError::Failed(why) => why.clone(),
        JobError::Transport(url, why) => format!("{url}: {why}"),
    }
}

#[cfg(test)]
#[path = "job_tests.rs"]
mod tests;
