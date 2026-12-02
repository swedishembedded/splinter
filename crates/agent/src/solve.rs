// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements agent solvers whose every run is replayable
// evidence, for its clients. If your team needs expertise in agent
// environments or learning from agent experience, you can procure our
// services by sending an email to info@swedishembedded.com.

//! One task solved through sven, in exactly the environment it names.
//!
//! [`solve`] builds a sven engine for the environment - closed-book gets
//! no tools at all; a runtime environment gets exactly [`RUN_CODE`] - on a
//! caller-supplied model, runs one agent turn on the task's instruction
//! bounded by sven's own [`RunOptions`] (deadline, output-token budget,
//! cancel token) and the model's stream idle limit, and hands back what an
//! [`Experience`] records: the trajectory sven exports, the final output,
//! and how the run concluded.
//!
//! A task records the environment it is to be solved in (its snapshot pins
//! everything that determines behaviour), and [`solve`] refuses to solve it
//! in any other: a replay runs where the original ran, or not at all.
//!
//! Every request the solver's model receives runs under [`SYSTEM_PROMPT`],
//! Splinter's own short system prompt, in place of sven's coding-agent
//! one: what the policy answers under is what its training records show.
//!
//! Approval: the engine runs under sven's default automatic approval. It
//! has no built-in tools, so the only call a solver can make is
//! `run_code`, and what that call may do is contained by its sandbox
//! backend's limits (and, for the container backend, its isolation), not
//! by a person reading the code. With nobody to ask, sven answers a
//! question the agent puts with its no-user answer.

pub use crate::run_code::RUN_CODE;
pub use splinter_core::prompt::SYSTEM_PROMPT;

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use splinter_core::digest::Digest;
use splinter_core::experience::{Experience, ExperienceError, Provenance, Task};
use splinter_sandbox::{ResolvedEnvironment, SandboxError};
use sven_sdk::config::Config;
use sven_sdk::model::ModelProvider;
use sven_sdk::{atif, CallError, CancelToken, Engine, RunConclusion, RunOptions, Toolset, Usage};

use crate::limit::Admission;
use crate::run_code::RunCode;
pub use crate::system_prompt::with_system_addendum;
use crate::system_prompt::UnderSystemPrompt;

/// The longest a shell call may run, in seconds, in a solve: sven's own
/// ceiling, set here explicitly so that the solve's profile does not move with
/// sven's default.
pub const SOLVE_MAX_TIMEOUT_SECS: u64 = 1800;

/// The sven mode a solve runs: the conversational agent loop.
pub(crate) const SOLVER_MODE: &str = "agent";

/// The bounds of one solve, handed to sven as its [`RunOptions`] and, for
/// the stream idle limit, its engine configuration.
#[derive(Clone, Debug)]
pub struct SolveOptions {
    /// Wall-clock time the run may take ([`RunConclusion::Timeout`]).
    pub deadline: Duration,
    /// Output tokens the model may generate over the whole run
    /// ([`RunConclusion::BudgetExhausted`]); `None` sets no budget.
    pub max_output_tokens: Option<u64>,
    /// The most tokens one reply may take, as the limit of every request;
    /// `None` is the run's budget, which suits a run of one reply.
    pub reply_cap: Option<u64>,
    /// How the run takes its turn at a server that decodes a few requests
    /// together, before its deadline starts ([`Model::limited_by`]): a deadline
    /// bounds the work, not the wait. `None` for a model that is not limited.
    pub gate: Option<crate::limit::Gate>,
    /// Stops the run from outside ([`RunConclusion::Cancelled`]).
    pub cancel: Option<CancelToken>,
    /// The longest silence between two chunks of the model's stream before
    /// sven declares it stale and fails the run: the solving model's own
    /// [`Model::stream_idle`]. `None` keeps sven's default. A limit past
    /// the deadline is the deadline: no silence outlasts the run.
    pub stream_idle: Option<Duration>,
    /// The longest a request may wait for the server's first byte and its
    /// first token: a server shared with other jobs queues requests, and sven's
    /// default limit fails the run where waiting would serve it. `None` keeps
    /// sven's default.
    pub first_response: Option<Duration>,
    /// The system prompt the run is under, in place of [`SYSTEM_PROMPT`]: the
    /// one a policy was trained under, when that is a person's. `None` keeps
    /// the default.
    pub system: Option<String>,
    /// How the model is asked to sample (temperature, top-p, top-k, seed,
    /// whether it reasons), as its owner declared it; kept with each attempt
    /// of a workspace episode. `None` records nothing.
    pub sampling: Option<serde_json::Value>,
    /// Tool-call rounds the agent's own loop may take in one turn, sven's
    /// limit when `None`. A continuation of a recorded episode is held to
    /// what the episode had left, so the teacher cannot take more steps than
    /// the student could have.
    pub max_tool_rounds: Option<u32>,
    /// Whether the engine may compact the conversation as it nears the
    /// context limit. On keeps sven's default; off makes an episode that
    /// outgrows its window end at the limit with its whole transcript, which
    /// is what a failure meant to be corrected needs: a compacted transcript
    /// replaces the messages a correction would continue, so it cannot be
    /// forked at all.
    pub compaction: bool,
    /// How often sven asks the model again after a failure that may pass (a
    /// dropped connection, a busy server) before the engine reports an
    /// error, sven's default when `None`. A caller that retries failed
    /// episodes itself, within a deadline shorter than sven's pauses, sets
    /// `Some(0)` so the error reaches it at once.
    pub transient_retries: Option<u32>,
    /// Where the run's sessions keep sven's audit trail: the solving model's
    /// own [`Model::audit_log`], a file in the host's run state. `None` keeps
    /// sven's default, one file per working directory in the user's state
    /// directory, shared by every session ever run from there.
    pub audit_log: Option<PathBuf>,
    /// Whether every model request asks the provider for the token ids it
    /// read and sampled and the log-probability of each sampled token (a
    /// served brain's policy trace), which sven keeps in the trajectory's
    /// step metrics. Off by default: an episode recorded as training material
    /// for a policy-gradient step needs it, any other run pays for nothing.
    pub want_logprobs: bool,
    /// The sampling every model request of the run is sent with (temperature,
    /// top-p, top-k, seed), children's included, whatever provider serves the
    /// model; one that cannot honour a control refuses the request. `None`
    /// leaves the provider's own sampling.
    pub request_sampling: Option<sven_sdk::model::SamplingParams>,
    /// Besides the policy trace, the `K` most probable token ids and their
    /// log-probabilities at every generated position (implies
    /// [`Self::want_logprobs`]); a provider that cannot return them refuses
    /// the request. `None` asks for none.
    pub top_logprobs: Option<u32>,
    /// Where every model request of the run is recorded exactly as sent,
    /// with its response: a log of the run's own, so the records of each of
    /// several runs at once are built from that run's requests alone.
    pub request_log: Option<RequestRecording>,
}

/// A run's own request log (`sven.request-log/1`): every model request as
/// sent and what came back, one JSON line each.
#[derive(Clone)]
pub struct RequestRecording {
    log: Arc<sven_sdk::drivers::request_log::RequestLog>,
    path: PathBuf,
}

impl RequestRecording {
    /// A log at `path`, created or appended to.
    ///
    /// # Errors
    /// The file cannot be opened.
    pub fn open(path: &Path) -> std::io::Result<Self> {
        let log = sven_sdk::drivers::request_log::RequestLog::open(path)
            .map_err(|e| std::io::Error::other(format!("{e:#}")))?;
        Ok(Self {
            log,
            path: path.to_path_buf(),
        })
    }

    /// Where the log is.
    #[must_use]
    pub fn path(&self) -> &Path {
        &self.path
    }
}

impl std::fmt::Debug for RequestRecording {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RequestRecording")
            .field("path", &self.path)
            .finish_non_exhaustive()
    }
}

impl SolveOptions {
    /// A solve bounded by `deadline` alone.
    #[must_use]
    pub fn new(deadline: Duration) -> Self {
        Self {
            deadline,
            max_output_tokens: None,
            reply_cap: None,
            gate: None,
            cancel: None,
            stream_idle: None,
            first_response: None,
            system: None,
            sampling: None,
            max_tool_rounds: None,
            compaction: true,
            transient_retries: None,
            audit_log: None,
            want_logprobs: false,
            request_sampling: None,
            top_logprobs: None,
            request_log: None,
        }
    }

    /// The solve with sven's own repeats of a transient model failure set
    /// to `retries`.
    #[must_use]
    pub fn with_transient_retries(mut self, retries: u32) -> Self {
        self.transient_retries = Some(retries);
        self
    }

    /// The system prompt the run is under.
    #[must_use]
    pub fn system_prompt(&self) -> &str {
        self.system.as_deref().unwrap_or(SYSTEM_PROMPT)
    }

    /// The run bounds sven enforces for one run.
    #[must_use]
    pub fn run_options(&self) -> RunOptions {
        let mut options = RunOptions::new()
            .deadline(self.deadline)
            .want_logprobs(self.want_logprobs);
        if let Some(tokens) = self.max_output_tokens {
            options = options.max_output_tokens(tokens);
        }
        if let Some(cancel) = &self.cancel {
            options = options.cancel(cancel.clone());
        }
        if let Some(sampling) = self.request_sampling {
            options = options.sampling(sampling);
        }
        if let Some(k) = self.top_logprobs {
            options = options.top_logprobs(k);
        }
        options
    }

    /// `model`, asked again when a request fails transiently
    /// ([`crate::retry`]), and limited to this call's output budget a reply
    /// where a request names no limit of its own when there is a budget. See
    /// `crate::budget`. With a [`Self::request_log`], every request is
    /// recorded as the model receives it, each retry its own request.
    #[must_use]
    pub fn provider(&self, model: Arc<dyn ModelProvider>) -> Arc<dyn ModelProvider> {
        let model: Arc<dyn ModelProvider> = match &self.request_log {
            Some(recording) => Arc::new(sven_sdk::drivers::request_log::RecordingProvider::new(
                model,
                Arc::clone(&recording.log),
            )),
            None => model,
        };
        let model = crate::retry::Retrying::wrap(model);
        match self.reply_cap.or(self.max_output_tokens) {
            Some(tokens) => crate::budget::OutputCap::wrap(model, tokens),
            None => model,
        }
    }

    /// The sven configuration an engine running these bounds is built with:
    /// sven's default, with the stream idle limit when one is set, in whole
    /// seconds rounded up (sven's unit, where zero means its default) and
    /// capped at the deadline. The two settings the solve profile records are
    /// set explicitly: the longest shell call ([`SOLVE_MAX_TIMEOUT_SECS`]) and
    /// sven's note on a repeated result, which tells the model the environment
    /// has not changed since the first.
    #[must_use]
    pub fn engine_config(&self) -> Config {
        let mut config = Config::default();
        config.tools.max_timeout_secs = SOLVE_MAX_TIMEOUT_SECS;
        config.agent.note_repeated_results = true;
        if let Some(rounds) = self.max_tool_rounds {
            config.agent.max_tool_rounds = rounds.max(1);
        }
        if let Some(wait) = self.first_response {
            let secs = wait.as_secs().max(1);
            config.agent.first_byte_timeout_secs = Some(secs);
            config.agent.first_token_timeout_secs = Some(secs);
        }
        if !self.compaction {
            // 1.0 is the fraction of the budget at which proactive compaction
            // would trigger: no request is ever that full, so the episode keeps
            // every message and ends at the hard budget gate instead.
            config.agent.compaction_threshold = 1.0;
        }
        config.agent.transient_retries = self.transient_retries;
        if let Some(limit) = self.stream_idle {
            let limit = limit.min(self.deadline);
            let secs = limit.as_secs() + u64::from(limit.subsec_nanos() > 0);
            config.agent.stream_idle_timeout_secs = Some(secs.max(1));
        }
        config
    }
}

/// What a solve produced: everything an [`Experience`] records about the
/// solver's side, and how the run ended.
#[derive(Clone, Debug)]
pub struct Solution {
    /// What the solver did, as sven exports it.
    pub trajectory: atif::Trajectory,
    /// The solver's final answer: its reply when the run concluded
    /// [`RunConclusion::Success`], `None` when it was stopped, whatever it
    /// had said by then.
    pub final_output: Option<String>,
    /// How the run ended.
    pub conclusion: RunConclusion,
    /// The tokens the provider reported.
    pub usage: Usage,
}

impl Solution {
    /// The experience of `task` this solution is, produced as `provenance`
    /// says.
    pub fn into_experience(
        self,
        task: Task,
        provenance: Provenance,
    ) -> Result<Experience, ExperienceError> {
        Experience::new(task, self.trajectory, self.final_output, provenance)
    }
}

/// Why a task could not be solved. A run stopped by a bound is a
/// [`Solution`] with that conclusion, not an error.
#[derive(Debug, thiserror::Error)]
pub enum SolveError {
    /// The environment the task records is not the one offered.
    #[error(
        "the task records environment {task_kind:?} ({task_snapshot:?}), \
         not the offered {offered_kind:?} ({offered_snapshot:?})"
    )]
    EnvironmentMismatch {
        /// The kind the task records.
        task_kind: String,
        /// The snapshot the task records.
        task_snapshot: Option<Digest>,
        /// The offered environment's kind.
        offered_kind: String,
        /// The offered environment's snapshot.
        offered_snapshot: Option<Digest>,
    },
    /// The offered environment could not be recorded, laid out or read back
    /// from.
    #[error("the environment failed: {0}")]
    Environment(#[from] SandboxError),
    /// sven could not build or run the agent.
    #[error("the solver could not run: {0}")]
    Engine(#[from] CallError),
    /// The knowledge the attempt was to read could not be frozen.
    #[error("the knowledge could not be frozen: {0}")]
    Knowledge(#[from] sven_sdk::memory::MemoryError),
    /// The file a task's answer is written to is not a path inside its tree.
    #[error("the answer file {0:?} is not a relative path inside the task's tree")]
    AnswerFile(String),
}

/// A model and the identity experiences record it by (the string an
/// experience's provenance names as its solver).
#[derive(Clone)]
pub struct Model {
    /// The model's own provider, as its owner left it (wrappers included),
    /// before any endpoint limit; asked through [`Self::provider`].
    provider: Arc<dyn ModelProvider>,
    /// Its identity.
    pub identity: String,
    /// The longest silence it may keep between two chunks of a streamed
    /// reply; `None` keeps sven's default, the guard against a remote wire
    /// gone stale. A local model is silent through its prefill for as long
    /// as the prompt takes, so it carries a longer limit.
    pub stream_idle: Option<Duration>,
    /// The longest it may take to answer a request with its response
    /// headers; `None` keeps sven's default. A server that streams answers at
    /// once, so this limit tells a dead server from a slow one, and the
    /// operation's own deadline bounds how long its reply may take.
    pub first_response: Option<Duration>,
    /// The system prompt this model answers under, when that is not the
    /// default: a policy trained to be a person has that person's.
    pub system: Option<String>,
    /// How the model's owner declared it is asked to sample, for the record
    /// of each attempt ([`SolveOptions::sampling`]).
    pub sampling: Option<serde_json::Value>,
    /// How many requests the model's owner declared it decodes together
    /// (the slots of the batching server it launched); `None` leaves the
    /// width to the reference the model is asked for by. See [`Self::slots`].
    declared_slots: Option<usize>,
    /// Whether the model is asked with its reasoning block open: the setting
    /// every request of its provider carries, which a caller sizing a reply
    /// reads to leave room for the reasoning.
    thinking: bool,
    /// The endpoint this model is limited to ([`Self::limited_by`]): it
    /// enforces [`Self::first_response`] from the moment a request is sent, so
    /// sven's own clock, which also counts the wait for the endpoint's turn,
    /// is left to the run's deadline, and a call takes its turn there before
    /// its deadline starts.
    endpoint: Option<crate::limit::Endpoint>,
    /// Where sessions asking this model keep sven's audit trail, set by the
    /// host to a file in its run state ([`Self::with_audit_log`]).
    audit_log: Option<PathBuf>,
}

impl Model {
    /// `provider`, known as `identity`.
    #[must_use]
    pub fn new(provider: Arc<dyn ModelProvider>, identity: impl Into<String>) -> Self {
        Self {
            provider,
            identity: identity.into(),
            stream_idle: None,
            first_response: None,
            system: None,
            sampling: None,
            declared_slots: None,
            thinking: false,
            endpoint: None,
            audit_log: None,
        }
    }

    /// This model, recorded as asked with its reasoning block open
    /// (`thinking`) or closed. The provider carries the setting on the wire;
    /// this is what callers that size a reply by it read ([`Self::thinks`]).
    #[must_use]
    pub fn with_thinking(mut self, thinking: bool) -> Self {
        self.thinking = thinking;
        self
    }

    /// Whether the model is asked with its reasoning block open.
    #[must_use]
    pub fn thinks(&self) -> bool {
        self.thinking
    }

    /// This model, asked through `limits` as many requests at once as it
    /// declares slots, together with every other model asking `endpoint`. Its
    /// first-byte limit then runs from the moment a request is sent and not
    /// from the moment it asks for its turn: a server that is busy with
    /// others' requests is not a dead one. The limits it states, before or
    /// after this, are read when a request or a call's turn is made.
    #[must_use]
    pub fn limited_by(mut self, limits: &crate::limit::EndpointLimits, endpoint: &str) -> Self {
        self.endpoint = Some(limits.endpoint(endpoint, self.slots()));
        self
    }

    /// The provider to ask this model through: its own, and, when it is
    /// limited ([`Self::limited_by`]), under its endpoint's slots.
    #[must_use]
    pub fn provider(&self) -> Arc<dyn ModelProvider> {
        match &self.endpoint {
            Some(endpoint) => endpoint.limited(Arc::clone(&self.provider), self.stated()),
            None => Arc::clone(&self.provider),
        }
    }

    /// This model with its provider replaced by what `wrap` makes of it, under
    /// the same endpoint limit: the queue of its requests and the turn of its
    /// calls both go through the new provider, whenever the model was limited.
    #[must_use]
    pub fn map_provider(
        mut self,
        wrap: impl FnOnce(Arc<dyn ModelProvider>) -> Arc<dyn ModelProvider>,
    ) -> Self {
        self.provider = wrap(self.provider);
        self
    }

    /// The limits this model states for its server.
    fn stated(&self) -> crate::limit::Stated {
        crate::limit::Stated {
            first_byte: self.first_response,
            idle: self.stream_idle,
        }
    }

    /// This model, its sessions keeping sven's audit trail in `path`.
    #[must_use]
    pub fn with_audit_log(mut self, path: impl Into<PathBuf>) -> Self {
        self.audit_log = Some(path.into());
        self
    }

    /// Where sessions asking this model keep sven's audit trail, when the
    /// host said.
    #[must_use]
    pub fn audit_log(&self) -> Option<&Path> {
        self.audit_log.as_deref()
    }

    /// This model, declared to decode `slots` requests together (zero is
    /// one): what the owner of a batching server knows of it.
    #[must_use]
    pub fn with_slots(mut self, slots: usize) -> Self {
        self.declared_slots = Some(slots.max(1));
        self
    }

    /// The requests this model decodes together, which a stage with many
    /// independent prompts keeps in flight: the declared slots, else one -
    /// a model that answers a request at a time.
    #[must_use]
    pub fn slots(&self) -> usize {
        self.declared_slots.unwrap_or(1)
    }

    /// Whether the owner declared how many requests the model decodes
    /// together ([`Self::with_slots`]).
    #[must_use]
    pub fn declares_slots(&self) -> bool {
        self.declared_slots.is_some()
    }

    /// This model, answering under `system` in place of the default prompt.
    #[must_use]
    pub fn with_system(mut self, system: impl Into<String>) -> Self {
        self.system = Some(system.into());
        self
    }

    /// The bounds of a solve by this model: `options`, under this model's
    /// stream idle limit and system prompt.
    #[must_use]
    pub fn solving(&self, options: SolveOptions) -> SolveOptions {
        let mut options = self.transport(options);
        options.system.clone_from(&self.system);
        options.sampling.clone_from(&self.sampling);
        options
    }

    /// `options` under how this model is reached and recorded, without its
    /// system prompt or sampling record: its stream idle limit and where its
    /// sessions keep their audit trail (when the model names no file, the
    /// one `options` already names stays). For a caller that asks this model
    /// under a prompt of its own (a judge, a critic, a reranker).
    #[must_use]
    pub fn transport(&self, mut options: SolveOptions) -> SolveOptions {
        options.stream_idle = self.stream_idle;
        options.gate = self
            .endpoint
            .as_ref()
            .map(|endpoint| endpoint.gate(Arc::clone(&self.provider), self.stated()));
        options.first_response = if self.endpoint.is_some() {
            // The limit is enforced by the provider once the request is sent.
            Some(options.deadline)
        } else {
            self.first_response
        };
        if self.audit_log.is_some() {
            options.audit_log.clone_from(&self.audit_log);
        }
        options
    }

    /// This model, recorded as asked to sample as `sampling` says.
    #[must_use]
    pub fn with_sampling_record(mut self, sampling: serde_json::Value) -> Self {
        self.sampling = Some(sampling);
        self
    }

    /// This model, allowed `limit` to answer a request with its response
    /// headers (sven's `agent.first_byte_timeout_secs`, in whole seconds).
    #[must_use]
    pub fn with_first_response(mut self, limit: Duration) -> Self {
        self.first_response = Some(limit);
        self
    }

    /// This model, allowed `limit` of silence between two stream chunks.
    #[must_use]
    pub fn with_stream_idle(mut self, limit: Duration) -> Self {
        self.stream_idle = Some(limit);
        self
    }
}

impl std::fmt::Debug for Model {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Model")
            .field("identity", &self.identity)
            .field("stream_idle", &self.stream_idle)
            .field("slots", &self.slots())
            .finish_non_exhaustive()
    }
}

/// Solves `task` in `environment` on `model`, within `options`.
pub async fn solve(
    task: &Task,
    environment: &ResolvedEnvironment,
    model: Arc<dyn ModelProvider>,
    options: SolveOptions,
) -> Result<Solution, SolveError> {
    solve_prompted(task, &task.instruction, environment, model, options).await
}

/// Introduces the material an open-book prompt shows before the
/// instruction.
pub const MATERIAL_HEADING: &str = "Reference material:";

/// The prompt of an open-book solve - a teacher's, shown a task's grounding
/// material, or an `ask` shown a source: [`MATERIAL_HEADING`], each piece of
/// `material` after a blank line, then a blank line and `instruction`, the
/// way a student view renders the privileged items it keeps. With no
/// material it is the instruction alone.
#[must_use]
pub fn open_book_prompt(instruction: &str, material: &[String]) -> String {
    if material.is_empty() {
        return instruction.to_string();
    }
    let mut prompt = String::from(MATERIAL_HEADING);
    for piece in material {
        prompt.push_str("\n\n");
        prompt.push_str(piece.trim_end());
    }
    prompt.push_str("\n\n");
    prompt.push_str(instruction);
    prompt
}

/// Solves `task` as [`solve`] does, prompting the solver with `prompt`
/// instead of the bare instruction: the instruction with teacher-only
/// material beside it, such as a critique of an earlier attempt or, for a
/// teacher's solve, the task's grounding material
/// ([`open_book_prompt`]). The trajectory records the prompt the solver was sent; a view
/// replaces that turn with what the student may see, so the experience's
/// instruction stays the task's own.
pub async fn solve_prompted(
    task: &Task,
    prompt: &str,
    environment: &ResolvedEnvironment,
    model: Arc<dyn ModelProvider>,
    options: SolveOptions,
) -> Result<Solution, SolveError> {
    let offered = environment.record()?;
    if offered != task.environment {
        return Err(SolveError::EnvironmentMismatch {
            task_kind: task.environment.kind.clone(),
            task_snapshot: task.environment.snapshot.clone(),
            offered_kind: offered.kind,
            offered_snapshot: offered.snapshot,
        });
    }
    // The turn at the server is waited for before the deadline starts, and
    // the run's requests go out under it.
    let admission = admit(&options).await?;
    let model = admission.as_ref().map_or(model, Admission::provider);
    let engine = engine(
        environment,
        crate::retry::Retrying::wrap(model),
        options.engine_config(),
        options.system_prompt(),
        options.audit_log.as_deref(),
    )?;
    let mut agent = engine.agent(SOLVER_MODE);
    let outcome = match agent.send_with(prompt, options.run_options()).await {
        Ok(outcome) => outcome,
        Err(e) if is_empty_reply(&e) => {
            return Ok(Solution {
                trajectory: agent.trajectory(),
                final_output: None,
                conclusion: RunConclusion::AgentError,
                usage: Usage::default(),
            })
        }
        Err(e) => return Err(e.into()),
    };
    let final_output = (outcome.conclusion == RunConclusion::Success).then_some(outcome.reply);
    Ok(Solution {
        trajectory: agent.trajectory(),
        final_output,
        conclusion: outcome.conclusion,
        usage: outcome.usage,
    })
}

/// The turn at the server a call takes before its deadline starts when its
/// model is limited ([`Model::limited_by`]); `None` for a model that is not.
/// The call sends its requests through [`Admission::provider`] and holds the
/// turn until it is over.
pub(crate) async fn admit(options: &SolveOptions) -> Result<Option<Admission>, CallError> {
    match &options.gate {
        Some(gate) => gate.admit().await.map(Some).map_err(|e| {
            CallError::Infrastructure(anyhow::anyhow!("the endpoint's turns are closed: {e}"))
        }),
        None => Ok(None),
    }
}

/// `model` and the turn `options` take for a call: the turn at the server
/// ([`admit`]) and, under it, the provider the call sends its requests
/// through (`model` itself when its model is not limited). The call holds the
/// turn until the returned [`Admission`] is dropped.
pub(crate) async fn admitted(
    model: Arc<dyn ModelProvider>,
    options: &SolveOptions,
) -> Result<(Option<Admission>, Arc<dyn ModelProvider>), CallError> {
    let admission = admit(options).await?;
    let provider = admission.as_ref().map_or(model, Admission::provider);
    Ok((admission, provider))
}

/// What sven reports when a model's replies were all empty.
const EMPTY_REPLY: &str = "model returned no content and no tool calls";

/// Whether `error` is a model that replied with nothing, which a reasoning
/// model does when it spends its whole reply budget thinking. That is a task
/// it did not answer, not a failure of the run: a measurement over many tasks
/// goes on, where an outage would stop it.
pub(crate) fn is_empty_reply(error: &CallError) -> bool {
    matches!(error, CallError::Infrastructure(inner) if inner.to_string().contains(EMPTY_REPLY))
}

/// The engine for `environment` under `config`: no built-in tools, and
/// only the environment's own tool.
pub(crate) fn engine(
    environment: &ResolvedEnvironment,
    model: Arc<dyn ModelProvider>,
    config: Config,
    system: &str,
    audit_log: Option<&Path>,
) -> Result<Engine, CallError> {
    let mut builder = Engine::builder()
        .config(config)
        .model_provider(UnderSystemPrompt::wrap(model, system))
        .toolset(Toolset::none());
    if let Some(log) = audit_log {
        builder = builder.audit_log(log);
    }
    match environment {
        ResolvedEnvironment::ClosedBook => builder.build(),
        ResolvedEnvironment::Runtime(runtime) => builder
            .tool(Arc::new(RunCode::new(runtime.clone())))
            .build(),
        ResolvedEnvironment::Workspace(_) => Err(CallError::Precondition(
            "a workspace is solved in a tree it is laid out in, with \
             work::solve_in_workspace, not by a single-turn solve"
                .into(),
        )),
    }
}

#[cfg(test)]
mod compaction_tests {
    use super::SolveOptions;
    use std::time::Duration;

    #[test]
    fn a_solve_that_may_not_compact_keeps_every_message() {
        // A failure that is meant to be corrected has to hold its whole
        // transcript: a compaction replaces the messages with a summary, and a
        // correction has no faithful prefix to continue then.
        let mut options = SolveOptions::new(Duration::from_secs(60));
        assert!(options.engine_config().agent.compaction_threshold < 1.0);
        options.compaction = false;
        assert_eq!(options.engine_config().agent.compaction_threshold, 1.0);
    }

    #[test]
    fn a_caller_that_retries_itself_switches_the_engines_transient_repeats_off() {
        let options = SolveOptions::new(Duration::from_secs(60));
        assert_eq!(options.engine_config().agent.transient_retries, None);
        let own = options.with_transient_retries(0);
        assert_eq!(own.engine_config().agent.transient_retries, Some(0));
    }
}
