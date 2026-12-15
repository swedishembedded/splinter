// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements coding agents that work inside a confined
// directory and leave a complete, replayable record of what they did, for
// its clients. If your team needs expertise in agent runtimes or in
// measuring what an agent really did, you can procure our services by
// sending an email to info@swedishembedded.com.

//! A coding agent working in a directory it is confined to.
//!
//! [`solve`](crate::solve::solve) gives a solver the one tool its
//! environment names. A task that is a change to a repository needs sven's
//! own file, search and shell tools instead, and the bounds a person puts on
//! such a run: [`Worker`] is that agent. It is bounded by sven's run options
//! (deadline, output tokens, cancel) and by a cap on tool calls, which sven
//! has no run option for.
//!
//! * The file tools resolve every path against the workspace and refuse a
//!   path outside it. The shell starts there too, but it is not a sandbox:
//!   a caller that must contain what a command can do runs the worker in a
//!   disposable checkout, as the loop sample does.
//! * Tools that reach the network, hand work to another model or bring in
//!   state from outside the task are withheld ([`WITHHELD_TOOLS`]): the
//!   model the worker runs on is the only one that sees the repository.
//! * Every event sven emits is handed to an [`Observer`] in order, and a
//!   gap in the stream (a slow observer) is reported as [`Observed::Dropped`]
//!   rather than silently skipped.
//! * A worker suspends into sven's serialisable [`AgentState`], and resumes
//!   from one, so a run can outlive its process.
//! * [`solve_in_workspace`] is a whole episode on a task that changes a
//!   repository: a fresh copy of the task's snapshot, a worker in it, the
//!   visible checks run after each reply with their failures put back to the
//!   worker as a follow-up turn, and the change read back from git as the
//!   patch.

use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use splinter_core::annotation::{AttemptReport, MemoryUse};
use splinter_sandbox::Baseline;
use sven_sdk::config::Config;
use sven_sdk::model::ModelProvider;
use sven_sdk::tool::Tool;
use sven_sdk::{
    Agent, AgentState, ApprovalPolicy, CallError, CancelToken, Engine, RunConclusion, SessionEvent,
    Toolset, Usage,
};
use tokio::sync::oneshot;

use crate::knowledge::{memory_use, Knowledge};
use crate::solve::{is_empty_reply, Solution, SolveError, SolveOptions, SOLVER_MODE};
use crate::system_prompt::UnderSystemPrompt;

/// The built-in tools a worker is never given: the two that reach the
/// network, delegation to another agent, asking a person, the tool that
/// switches the agent's mode or model, and the three that bring in state or
/// instructions from outside the task: the user's memory file and the
/// semantic memory store, which outlive a run (and would carry one task's
/// material into the next), and the user's skills, whose listing is part
/// of the tool's description and so of every prompt.
pub const WITHHELD_TOOLS: &[&str] = &[
    "web_fetch",
    "web_search",
    "task",
    "ask_question",
    "system",
    "memory",
    "semantic_memory",
    "skill",
];

mod answer;
mod episode;
mod guard;
mod profile;
mod watch;
pub use episode::{solve_in_workspace, tail, WorkProtocol, WorkspaceSolution};
use guard::{Armed, GuardSlot, RepetitionGuard};
pub use profile::SOLVE_PROFILE_KEY;
use watch::Watch;

/// How often a running worker looks at its caller's cancel token: the
/// longest a cancel waits to be seen between two events.
const CANCEL_POLL: Duration = Duration::from_millis(100);

/// What an [`Observer`] is told about the stream of a worker's events.
#[derive(Debug)]
pub enum Observed<'a> {
    /// The next event, in the order sven emitted it.
    Event(&'a SessionEvent),
    /// This many events were lost because the observer fell behind sven's
    /// bounded event buffer. The history is incomplete at this point.
    Dropped(u64),
}

/// Receives every event of a worker's runs, in order.
pub type Observer = Arc<dyn Fn(Observed<'_>) + Send + Sync>;

/// Makes the observer of an episode on a workspace once its tree is laid
/// out: it is told where the tree is and the baseline the change is read
/// back against, so what the worker has changed can be read between events.
pub type TreeObserver = Arc<dyn Fn(&Path, &Baseline) -> Observer + Send + Sync>;

/// The bounds and the observer of one worker.
#[derive(Clone)]
pub struct WorkOptions {
    /// The bounds sven enforces: deadline, output tokens, cancel, stream
    /// idle limit, and the system prompt the model runs under.
    pub solve: SolveOptions,
    /// Tool calls the model may request in one [`Worker::send`]; the run is
    /// stopped as soon as it asks for one more. `None` sets no cap beyond
    /// sven's own limit on tool rounds.
    pub max_tool_calls: Option<u32>,
    /// How many times one call (same tool, same arguments) may return the
    /// same answer in one [`Worker::send`] before the run is stopped as
    /// going nowhere. A repeated call whose answer changes (a test run after
    /// an edit) is progress and is not counted. `None` sets no bound.
    pub max_repeated_results: Option<u32>,
    /// Told of every event, if set.
    pub observer: Option<Observer>,
    /// Makes a second observer for [`solve_in_workspace`], which lays its
    /// tree out itself; told of every event after `observer`. A worker
    /// started in a directory of the caller's has no use for it.
    pub tree_observer: Option<TreeObserver>,
    /// Memory [`solve_in_workspace`] gives the worker to retrieve from,
    /// frozen when the episode starts. A worker started directly gets it from
    /// [`Worker::start_with_knowledge`].
    pub knowledge: Option<Knowledge>,
    /// Offer the worker no tool at all: it answers in its reply.
    pub toolless: bool,
    /// Passages [`solve_in_workspace`] shows before the task's instruction
    /// in its first message, as an open-book question shows its material;
    /// none shows the instruction alone.
    pub passages: Vec<String>,
}

impl WorkOptions {
    /// A worker bounded by `solve` alone.
    #[must_use]
    pub fn new(solve: SolveOptions) -> Self {
        Self {
            solve,
            max_tool_calls: None,
            max_repeated_results: None,
            observer: None,
            tree_observer: None,
            knowledge: None,
            toolless: false,
            passages: Vec::new(),
        }
    }
}

/// What one [`Worker::send`] produced.
#[derive(Clone, Debug)]
pub struct WorkReport {
    /// The trajectory, final output, conclusion and usage, as for a solve.
    pub solution: Solution,
    /// The tool calls the model requested during this send.
    pub tool_calls: u32,
    /// Whether the run was stopped because it asked for more tool calls than
    /// the cap allows (its conclusion is then [`RunConclusion::Cancelled`]).
    pub stopped_by_tool_cap: bool,
    /// Whether the run was stopped because one call kept returning the same
    /// answer ([`WorkOptions::max_repeated_results`]).
    pub stopped_by_repetition: bool,
    /// The call that kept returning the same answer (tool name and the
    /// start of its arguments), when the run was stopped for it.
    pub repeated_call: Option<String>,
    /// Events the observer missed, if it fell behind.
    pub dropped_events: u64,
    /// The memory the worker has read so far (all sends, not only this one);
    /// `None` when it retrieved nothing.
    pub memory: Option<MemoryUse>,
}

impl WorkReport {
    /// The facts of this attempt that an experience, being immutable, does
    /// not carry, for the annotation that keeps them. Only what the report
    /// measured is set; the rest stays absent.
    #[must_use]
    pub fn attempt_report(&self, wall: Duration) -> AttemptReport {
        AttemptReport {
            wall_seconds: Some(wall.as_secs_f64()),
            tool_calls: Some(self.tool_calls),
            stopped_by_tool_cap: self.stopped_by_tool_cap,
            stopped_by_repetition: self.stopped_by_repetition,
            memory: self.memory.clone(),
            ..AttemptReport::default()
        }
    }
}

/// A coding agent working in one directory.
pub struct Worker {
    agent: Agent,
    guard: GuardSlot,
    options: WorkOptions,
    memory_snapshot: Option<String>,
}

/// The engine a worker runs on: sven's coding tools, confined to
/// `workspace`, without the tools in [`WITHHELD_TOOLS`], on `model` under
/// the system prompt in `options`. A tool in `replacing` takes the place of
/// the built-in of its name.
pub(crate) fn engine(
    workspace: &Path,
    model: Arc<dyn ModelProvider>,
    options: &WorkOptions,
    replacing: &[Arc<dyn Tool>],
    with_knowledge: bool,
) -> Result<Engine, CallError> {
    let mut config: Config = options.solve.engine_config();
    // The memory tool is withheld unless the worker is given frozen knowledge,
    // which replaces whatever store the engine would have found on its own.
    config.tools.disabled = WITHHELD_TOOLS
        .iter()
        .filter(|t| !(with_knowledge && **t == "semantic_memory"))
        .map(|t| (*t).to_string())
        .collect();
    let mut builder = Engine::builder()
        .config(config)
        .model_provider(UnderSystemPrompt::wrap(
            options.solve.provider(model),
            options.solve.system_prompt(),
        ))
        .toolset(if options.toolless {
            Toolset::none()
        } else {
            Toolset::coding()
        })
        .project_root(workspace)
        .approvals(ApprovalPolicy::Auto);
    if let Some(log) = &options.solve.audit_log {
        builder = builder.audit_log(log);
    }
    for tool in replacing {
        builder = builder.tool(Arc::clone(tool));
    }
    builder.build()
}

impl Worker {
    /// A fresh worker in `workspace` (which must exist) on `model`.
    pub fn start(
        workspace: &Path,
        model: Arc<dyn ModelProvider>,
        options: WorkOptions,
    ) -> Result<Self, SolveError> {
        Self::start_replacing(workspace, model, options, &[])
    }

    /// A fresh worker as [`Worker::start`] makes one, with each tool in
    /// `replacing` taking the place of the built-in tool of its name.
    pub fn start_replacing(
        workspace: &Path,
        model: Arc<dyn ModelProvider>,
        options: WorkOptions,
        replacing: &[Arc<dyn Tool>],
    ) -> Result<Self, SolveError> {
        let guard = GuardSlot::default();
        let model = RepetitionGuard::wrap(model, guard.clone());
        let agent = engine(workspace, model, &options, replacing, false)?.agent(SOLVER_MODE);
        Ok(Self {
            agent,
            guard,
            options,
            memory_snapshot: None,
        })
    }

    /// A worker continuing the conversation `state` was suspended from.
    pub fn resume(
        workspace: &Path,
        model: Arc<dyn ModelProvider>,
        options: WorkOptions,
        state: AgentState,
    ) -> Result<Self, SolveError> {
        let guard = GuardSlot::default();
        let model = RepetitionGuard::wrap(model, guard.clone());
        let agent = engine(workspace, model, &options, &[], false)?.resume(state)?;
        Ok(Self {
            agent,
            guard,
            options,
            memory_snapshot: None,
        })
    }

    /// A fresh worker as [`Worker::start_replacing`] makes one, given
    /// `knowledge` to retrieve from, frozen on the content it has now: the
    /// worker reads that memory however the store changes, and cannot write to
    /// it. The memory tool is offered only to a worker started this way.
    ///
    /// # Errors
    /// [`SolveError::Knowledge`] when the memory cannot be frozen.
    pub async fn start_with_knowledge(
        workspace: &Path,
        model: Arc<dyn ModelProvider>,
        options: WorkOptions,
        replacing: &[Arc<dyn Tool>],
        knowledge: &Knowledge,
    ) -> Result<Self, SolveError> {
        let scope = knowledge.frozen_scope().await?;
        let memory_snapshot = scope.snapshot_id().map(str::to_owned);
        let guard = GuardSlot::default();
        let model = RepetitionGuard::wrap(model, guard.clone());
        let agent = engine(workspace, model, &options, replacing, true)?
            .agent(SOLVER_MODE)
            .with_memory(scope)
            .await?;
        Ok(Self {
            agent,
            guard,
            options,
            memory_snapshot,
        })
    }

    /// The identity of the memory the worker was frozen on, if it was given
    /// knowledge.
    #[must_use]
    pub fn memory_snapshot(&self) -> Option<&str> {
        self.memory_snapshot.as_deref()
    }

    /// The conversation so far, in sven's serialisable form.
    #[must_use]
    pub fn suspend(self) -> AgentState {
        self.agent.suspend()
    }

    /// The bounds the next [`Worker::send`] runs under, which a caller
    /// narrows between sends (the time or tool calls an attempt has left).
    pub fn options_mut(&mut self) -> &mut WorkOptions {
        &mut self.options
    }

    /// What the worker has done, as sven exports it.
    #[must_use]
    pub fn trajectory(&self) -> sven_sdk::atif::Trajectory {
        self.agent.trajectory()
    }

    /// Sends `prompt` and works until the run concludes or a bound stops it.
    /// A run stopped by a bound is a report with that conclusion, not an
    /// error.
    pub async fn send(&mut self, prompt: &str) -> Result<WorkReport, SolveError> {
        let stop = CancelToken::new();
        // The solve's own bounds, cancelled through `stop`: the watch below
        // forwards the caller's cancel to it.
        let run = self.options.solve.run_options().cancel(stop.clone());

        let watch = Watch {
            events: self.agent.events(),
            stop,
            external: self.options.solve.cancel.clone(),
            cap: self.options.max_tool_calls,
            observer: self.options.observer.clone(),
            tool_calls: Arc::new(AtomicU32::new(0)),
            capped: Arc::new(AtomicBool::new(false)),
        };
        let (tool_calls, capped) = (watch.tool_calls.clone(), watch.capped.clone());
        let repeated = Arc::new(AtomicBool::new(false));
        let repeated_call = Arc::new(Mutex::new(None));
        if let Some(bound) = self.options.max_repeated_results {
            self.guard.arm(Armed {
                bound,
                stop: watch.stop.clone(),
                repeated: repeated.clone(),
                repeated_call: repeated_call.clone(),
            });
        }
        let (done, finished) = oneshot::channel();
        let watcher = tokio::spawn(watch.run(finished));

        let outcome = self.agent.send_with(prompt, run).await;
        self.guard.disarm();
        // The watcher drains what is buffered before it returns, so the
        // observer has seen every event of this run by the time we do.
        let _ = done.send(());
        let dropped_events = watcher.await.unwrap_or(0);

        let (final_output, conclusion, usage) = match outcome {
            Ok(outcome) => (
                (outcome.conclusion == RunConclusion::Success).then_some(outcome.reply),
                outcome.conclusion,
                outcome.usage,
            ),
            Err(e) if is_empty_reply(&e) => (None, RunConclusion::AgentError, Usage::default()),
            Err(e) => return Err(e.into()),
        };
        let trajectory = self.agent.trajectory();
        Ok(WorkReport {
            memory: memory_use(&trajectory),
            solution: Solution {
                trajectory,
                final_output,
                conclusion,
                usage,
            },
            tool_calls: tool_calls.load(Ordering::SeqCst),
            stopped_by_tool_cap: capped.load(Ordering::SeqCst),
            stopped_by_repetition: repeated.load(Ordering::SeqCst),
            repeated_call: repeated_call.lock().ok().and_then(|c| c.clone()),
            dropped_events,
        })
    }
}
