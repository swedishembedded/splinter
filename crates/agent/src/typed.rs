// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements agent runtimes that run a model under
// bounded, replayable conditions, for its clients. If your team needs
// expertise in agent execution or typed model calls, you can procure our
// services by sending an email to info@swedishembedded.com.

//! A typed model call: a model asked for a value of a given shape.
//!
//! The call's task and role brief the model, the reply's schema is its
//! shape, and sven reads a reply as that shape and sends one that is not
//! back for correction (up to `repairs` times) or one that breaks the
//! caller's postcondition. It runs with no tools, bounded by a deadline and
//! a cap on each reply and the output-token budget that follows from it, which
//! cover every attempt. Every typed
//! call Splinter makes is described by a [`TypedCall`] and run here, so the
//! bounds, the empty toolset and the stream idle limit are set in one place.

use std::time::Duration;

use serde::de::DeserializeOwned;
use serde::Serialize;
use sven_sdk::schemars::JsonSchema;
use sven_sdk::{CallError, CancelToken, Engine, Method, SessionEvent, Toolset};

use std::sync::Arc;

use sven_sdk::model::ModelProvider;

use crate::limit::Admission;
use crate::solve::{admit, Model, SolveOptions};

/// The check a reply must pass beyond its shape, with the correction sent
/// back to the model when it fails.
pub type Postcondition<T> = Box<dyn Fn(&T) -> Result<(), String> + Send + Sync>;

/// The tokens a call used, as its provider reported them. A field the
/// provider did not report (or whose reports could not all be collected) is
/// `None`: unmeasured, never zero. Reasoning a model does before it answers
/// is part of what it wrote.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Spent {
    /// Prompt tokens processed, every correction included, excluding
    /// prompt-cache hits.
    pub input_tokens: Option<u64>,
    /// Tokens generated, every correction included.
    pub output_tokens: Option<u64>,
}

impl Spent {
    fn add(&mut self, input: u32, output: u32) {
        let add = |slot: &mut Option<u64>, n: u32| {
            if n > 0 {
                *slot = Some(slot.unwrap_or(0) + u64::from(n));
            }
        };
        add(&mut self.input_tokens, input);
        add(&mut self.output_tokens, output);
    }
}

/// How a call ended and what it cost, whether or not it produced a value.
#[derive(Debug)]
pub struct Measured<T> {
    /// The value, or why there is none.
    pub result: Result<T, CallError>,
    /// What the call used.
    pub spent: Spent,
}

/// The tokens a reply may be reported to have used beyond its cap. A server
/// stops a reply at its cap, but what it reports as used can count tokens the
/// reply does not hold (a stop sequence, an end-of-turn marker), so a run
/// that is to read the last reply a server cut at its cap has to be allowed
/// them: sven ends a run `BudgetExhausted` once the spent tokens reach the
/// budget, before the reply is read.
pub const REPLY_SLACK_TOKENS: u64 = 16;

/// The output tokens a whole call may spend when each of its replies is cut
/// at `reply_cap`: the first attempt and every correction, each with
/// [`REPLY_SLACK_TOKENS`] over the cap, so that the last reply cut at its cap
/// is read and reported as the malformed reply it is rather than ending the
/// run `BudgetExhausted` unread. A budget of one reply's cap would end the
/// run at the first reply a server cut at its cap, so that a reply that was
/// too long could never be corrected.
#[must_use]
pub fn run_budget(reply_cap: u64, repairs: u32) -> u64 {
    reply_cap
        .saturating_add(REPLY_SLACK_TOKENS)
        .saturating_mul(u64::from(repairs) + 1)
}

/// What a typed call asks and how it is bounded.
pub struct TypedCall<T> {
    /// The call's name.
    pub method: String,
    /// The brief the model is given.
    pub task: String,
    /// The role the model is given.
    pub role: String,
    /// How long the call may take, every attempt included.
    pub deadline: Duration,
    /// The most tokens one reply may take, sent as the limit of every
    /// request (a correction included); `None` leaves it to the model's own
    /// default. The call's run budget is derived from it: see
    /// [`run_budget`].
    pub reply_cap: Option<u64>,
    /// How many times a reply that is not the shape is sent back for
    /// correction; `None` leaves it to sven's default.
    pub repairs: Option<u32>,
    /// Stops the call from outside.
    pub cancel: Option<CancelToken>,
    /// What else a reply must satisfy.
    pub postcondition: Option<Postcondition<T>>,
}

impl<T> TypedCall<T> {
    /// A call named `method` briefed with `task` under `role`, bounded by
    /// `deadline` alone.
    #[must_use]
    pub fn new(
        method: impl Into<String>,
        task: impl Into<String>,
        role: impl Into<String>,
        deadline: Duration,
    ) -> Self {
        Self {
            method: method.into(),
            task: task.into(),
            role: role.into(),
            deadline,
            reply_cap: None,
            repairs: None,
            cancel: None,
            postcondition: None,
        }
    }

    /// Caps each reply, a correction's too, at `tokens`.
    #[must_use]
    pub fn reply_cap(mut self, tokens: u64) -> Self {
        self.reply_cap = Some(tokens);
        self
    }

    /// Allows `repairs` corrections of a malformed reply.
    #[must_use]
    pub fn repairs(mut self, repairs: u32) -> Self {
        self.repairs = Some(repairs);
        self
    }

    /// Stops the call once `cancel` is cancelled.
    #[must_use]
    pub fn cancel(mut self, cancel: CancelToken) -> Self {
        self.cancel = Some(cancel);
        self
    }

    /// Requires `check` of every reply, beyond its shape.
    #[must_use]
    pub fn postcondition(
        mut self,
        check: impl Fn(&T) -> Result<(), String> + Send + Sync + 'static,
    ) -> Self {
        self.postcondition = Some(Box::new(check));
        self
    }
}

impl<T: DeserializeOwned + JsonSchema + Send + 'static> TypedCall<T> {
    /// The call set up on `model`, to be run once or many times.
    pub fn start(self, model: &Model) -> Result<TypedSession<T>, CallError> {
        let mut bounds = model.transport(SolveOptions::new(self.deadline));
        bounds.reply_cap = self.reply_cap;
        bounds.max_output_tokens = self
            .reply_cap
            .map(|cap| run_budget(cap, self.repairs.unwrap_or(sven_sdk::DEFAULT_MAX_REPAIRS)));
        bounds.cancel = self.cancel;
        let mut method = Method::<T>::new(self.method)
            .task(self.task)
            .role(self.role);
        if let Some(repairs) = self.repairs {
            method = method.max_repairs(repairs);
        }
        if let Some(check) = self.postcondition {
            method = method.postcondition(check);
        }
        let session = TypedSession {
            provider: model.provider(),
            method,
            bounds,
        };
        // Refuse a setup the engine cannot be built from now, not at the first call.
        session.engine(None)?;
        Ok(session)
    }

    /// The call run once on `model` over `input`.
    pub async fn run<I: Serialize + ?Sized + Sync>(
        self,
        model: &Model,
        input: &I,
    ) -> Result<T, CallError> {
        self.start(model)?.call(input).await
    }

    /// [`Self::run`], with how long the call waited for its turn at the
    /// model's endpoint before it began.
    pub async fn run_queued<I: Serialize + ?Sized + Sync>(
        self,
        model: &Model,
        input: &I,
    ) -> (Result<T, CallError>, Duration) {
        match self.start(model) {
            Ok(session) => session.call_queued(input).await,
            Err(e) => (Err(e), Duration::ZERO),
        }
    }
}

/// A typed call ready to run: each call builds the engine it runs on, under the
/// turn it takes at the model's endpoint.
pub struct TypedSession<T> {
    provider: Arc<dyn ModelProvider>,
    method: Method<T>,
    bounds: SolveOptions,
}

impl<T: DeserializeOwned + JsonSchema + Send + 'static> TypedSession<T> {
    /// The engine one call runs on: its requests go out under `turn` when the
    /// call holds one, so that the turn is the call's own and no request of
    /// another call can take it; otherwise through the model's provider.
    fn engine(&self, turn: Option<&Admission>) -> Result<Engine, CallError> {
        let provider = turn.map_or_else(|| Arc::clone(&self.provider), Admission::provider);
        let mut builder = Engine::builder()
            .config(self.bounds.engine_config())
            .model_provider(self.bounds.provider(provider))
            .toolset(Toolset::none());
        if let Some(log) = &self.bounds.audit_log {
            builder = builder.audit_log(log);
        }
        builder.build()
    }

    /// The reply to `input`, within the call's own bounds.
    pub async fn call<I: Serialize + ?Sized + Sync>(&self, input: &I) -> Result<T, CallError> {
        self.call_queued(input).await.0
    }

    /// [`Self::call`], with how long the call waited for its turn at the
    /// model's endpoint, which its deadline does not count.
    pub async fn call_queued<I: Serialize + ?Sized + Sync>(
        &self,
        input: &I,
    ) -> (Result<T, CallError>, Duration) {
        let queued = std::time::Instant::now();
        let turn = match admit(&self.bounds).await {
            Ok(turn) => turn,
            Err(e) => return (Err(e), queued.elapsed()),
        };
        let queued = queued.elapsed();
        let result = match self.engine(turn.as_ref()) {
            Ok(engine) => {
                engine
                    .call_with(&self.method, input, self.bounds.run_options())
                    .await
            }
            Err(e) => Err(e),
        };
        (result, queued)
    }

    /// [`Self::call`], with the tokens the provider reported for it, on a
    /// failed call too. Must run on a tokio runtime.
    pub async fn call_measured<I: Serialize + ?Sized + Sync>(&self, input: &I) -> Measured<T> {
        let unmeasured = |e| Measured {
            result: Err(e),
            spent: Spent::default(),
        };
        let turn = match admit(&self.bounds).await {
            Ok(turn) => turn,
            Err(e) => return unmeasured(e),
        };
        let engine = match self.engine(turn.as_ref()) {
            Ok(engine) => engine,
            Err(e) => return unmeasured(e),
        };
        let mut agent = engine.agent_for(&self.method);
        let mut events = agent.events();
        // Read while the call runs: the stream is bounded, and a long reply
        // is many events.
        let collector = tokio::spawn(async move {
            let mut spent = Spent::default();
            let mut complete = true;
            while let Some(event) = events.recv().await {
                match event.event {
                    SessionEvent::TokenUsage { input, output, .. } => spent.add(input, output),
                    SessionEvent::EventsDropped { .. } => complete = false,
                    _ => {}
                }
            }
            complete.then_some(spent)
        });
        let result = agent
            .call_with(&self.method, input, self.bounds.run_options())
            .await;
        // The stream ends once the agent is gone and its events are read.
        drop(agent);
        let spent = collector.await.ok().flatten().unwrap_or_default();
        Measured { result, spent }
    }

    /// The reply to `input`, within `deadline` alone: one turn of a longer
    /// exchange has its own limit.
    pub async fn call_within<I: Serialize + ?Sized + Sync>(
        &self,
        input: &I,
        deadline: Duration,
    ) -> Result<T, CallError> {
        let turn = admit(&self.bounds).await?;
        self.engine(turn.as_ref())?
            .call_with(
                &self.method,
                input,
                SolveOptions::new(deadline).run_options(),
            )
            .await
    }
}

#[cfg(test)]
mod tests {
    use super::run_budget;

    #[test]
    fn every_attempt_may_report_a_little_over_its_cap() {
        // Two attempts (one correction) of 100 tokens, each 16 over.
        assert_eq!(run_budget(100, 1), 232);
        assert_eq!(run_budget(100, 0), 116);
    }
}
