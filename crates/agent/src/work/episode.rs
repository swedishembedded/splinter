// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements coding agents that change a repository
// without ever seeing the tests that judge them, for its clients. If your
// team needs expertise in measuring what a code-editing agent really did,
// you can procure our services by sending an email to
// info@swedishembedded.com.

//! One episode on a workspace: the worker laid out on a fresh copy of a
//! snapshot, asked the task, given feedback from the checks it may see, and
//! its change read back as a patch.

use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use splinter_core::annotation::MemoryUse;
use splinter_core::experience::Task;
use splinter_core::prompt::CodingPrompt;
use splinter_sandbox::workspace::DEFAULT_EXCLUDED;
use splinter_sandbox::{
    Baseline, CodeResult, CommandCall, Patch, ResolvedEnvironment, SandboxError,
    WorkspaceEnvironment,
};
use sven_sdk::model::ModelProvider;
use sven_sdk::tool::Tool;
use sven_sdk::RunConclusion;

use super::{
    answer, profile, Observed, Observer, WorkOptions, WorkReport, Worker, SOLVE_PROFILE_KEY,
};
use crate::solve::{Solution, SolveError};
use crate::workspace_shell::SandboxShell;

/// The lines of a failing check's output a follow-up shows.
const FEEDBACK_LINES: usize = 40;

/// The most characters of a failing check's output a follow-up shows: a
/// few very long lines must not fill the conversation.
const FEEDBACK_CHARS: usize = 4_000;

/// How one episode on a workspace is run.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WorkProtocol {
    /// How many follow-up user turns the worker may be sent after the
    /// visible checks stay red; `0` sends none and runs no check.
    pub follow_ups: u32,
    /// Tool calls the model may request over the whole episode, follow-ups
    /// included (each send is held to what is left). `None` sets no cap
    /// beyond sven's own limit on tool rounds.
    pub max_tool_calls: Option<u32>,
    /// How many times one call may return the same answer in the episode
    /// before it is stopped as going nowhere; see
    /// [`WorkOptions::max_repeated_results`].
    pub max_repeated_results: Option<u32>,
    /// The coding-agent prompt the worker is held to when the model brings
    /// none of its own.
    pub prompt: CodingPrompt,
    /// Whether the episode may compact its conversation as it nears the
    /// context limit. On by default; off keeps the transcript whole, which a
    /// failure that is meant to be corrected needs, because a compacted
    /// transcript replaces the messages a correction would continue and so
    /// cannot be forked at all. The episode then ends at the budget gate.
    pub compaction: bool,
    /// A task answered in the reply: the worker is offered no tool, sends one
    /// reply and is sent no follow-up, and the reply (when its run concluded)
    /// is written to this path of its tree before the change is read back, so
    /// the task's check grades it as it would a file the worker wrote. A path
    /// that is not relative and inside the tree is refused.
    pub answer_file: Option<String>,
}

impl Default for WorkProtocol {
    fn default() -> Self {
        Self {
            follow_ups: 0,
            max_tool_calls: None,
            max_repeated_results: None,
            prompt: CodingPrompt::default(),
            compaction: true,
            answer_file: None,
        }
    }
}

#[cfg(test)]
mod protocol_tests {
    use super::WorkProtocol;

    #[test]
    fn an_episode_may_compact_unless_it_is_told_not_to() {
        // A compacted transcript has no faithful prefix to continue, so a run
        // whose failures are meant to be corrected turns this off; every other
        // run keeps sven's compaction.
        assert!(WorkProtocol::default().compaction);
    }
}

/// What an episode on a workspace produced.
#[derive(Clone, Debug)]
pub struct WorkspaceSolution {
    /// The trajectory of the whole episode, follow-ups included, and how
    /// its last send concluded. The final output is the patch text: it is
    /// recorded whether or not the run was stopped, because the work on
    /// disk is what is judged. The agent's last reply is in the trajectory.
    pub solution: Solution,
    /// What the worker changed, read back from git (never from what the
    /// worker said), without sven's own working directory.
    pub patch: Patch,
    /// The follow-up turns that were sent.
    pub feedback_rounds: u32,
    /// The sends added up: tool calls and dropped events summed, a stop by
    /// the tool cap or by repetition if any send had one, and the first
    /// repeated call. Its `solution` is the last send's.
    pub report: WorkReport,
}

/// Solves `task`, a change to the repository `env` is a snapshot of, on
/// `model`.
///
/// `archive` is the tar the snapshot digests; it is laid out in a fresh
/// directory that goes when the call returns, and a worker with sven's
/// file, search and shell tools works there on `task`'s instruction. Where
/// `env`'s sandbox is a container the shell runs in it (see
/// `SandboxShell`); otherwise sven's own shell runs on the host, and the
/// environment's record says the sandbox does not isolate.
///
/// After each reply that ends the worker's turn (a run that ends announcing a
/// call it never made, [`RunConclusion::StoppedWithoutConclusion`], did not end
/// its turn and is not sent another), the `visible` checks run in the tree.
/// While one is red and `protocol.follow_ups` and the time and tool calls allow, the worker is sent one more user turn naming each failing
/// check and the tail of its output; a reply that left the tree unchanged with
/// no shown check red is sent one more user turn asking for the edit. That is
/// all the worker learns from a
/// check: the checks given here are the ones the task shows its solver, and
/// nothing the tree does not hold can reach it. A run stopped by a bound
/// (cancel, deadline, tool cap, repetition) is not resumed.
///
/// `options.solve.deadline` bounds the whole episode, not each send.
///
/// The tree the worker sees is `archive` and nothing else: material a task
/// withholds must not be in it (the task's generator leaves it out), and
/// nothing is given back to the tree after the episode.
pub async fn solve_in_workspace(
    task: &Task,
    env: &WorkspaceEnvironment,
    archive: &Path,
    visible: &[CommandCall],
    model: Arc<dyn ModelProvider>,
    mut options: WorkOptions,
    protocol: &WorkProtocol,
) -> Result<WorkspaceSolution, SolveError> {
    let answer_file = protocol
        .answer_file
        .as_deref()
        .map(answer::answer_path)
        .transpose()?;
    options.toolless |= answer_file.is_some();
    let offered = ResolvedEnvironment::Workspace(env.clone()).record()?;
    if offered != task.environment {
        return Err(SolveError::EnvironmentMismatch {
            task_kind: task.environment.kind.clone(),
            task_snapshot: task.environment.snapshot.clone(),
            offered_kind: offered.kind,
            offered_snapshot: offered.snapshot,
        });
    }
    // A solver of a repository works under the coding-agent prompt unless the
    // model it is asked for brings one of its own (a policy trained to be a
    // person); what it was held to is recorded with the attempt.
    let system = options
        .solve
        .system
        .get_or_insert_with(|| protocol.prompt.text().to_string())
        .clone();
    let profile = profile::solve_profile(&options, &system);
    let scratch = tempfile::tempdir().map_err(|source| SandboxError::Io {
        path: "temporary directory".into(),
        source,
    })?;
    let tree = scratch.path().join("tree");
    let baseline = env.materialize(archive, &tree)?;
    if let Some(make) = options.tree_observer.take() {
        options.observer = Some(both(options.observer.take(), make(&tree, &baseline)));
    }

    // The model's commands always go through the sandbox: a container, or
    // the process sandbox's filesystem confinement. sven's own shell would
    // run them with the whole filesystem.
    let confined: Vec<Arc<dyn Tool>> = if options.toolless {
        Vec::new()
    } else {
        vec![Arc::new(SandboxShell::for_episode(
            env.clone(),
            tree.clone(),
            scratch.path(),
        )?)]
    };
    let episode = options.solve.deadline;
    options.max_repeated_results = protocol.max_repeated_results;
    // The turn at the server is waited for last, with the tree laid out and
    // the shell set up, so that a call holds the endpoint's slot only for the
    // work that asks it; the episode's deadline starts once it is held, and
    // every request of the episode goes out under it.
    let (_turn, model) = crate::solve::admitted(model, &options.solve).await?;
    let passages = std::mem::take(&mut options.passages);
    let mut worker = match options.knowledge.take() {
        Some(knowledge) => {
            Worker::start_with_knowledge(&tree, model, options, &confined, &knowledge).await?
        }
        None => Worker::start_replacing(&tree, model, options, &confined)?,
    };

    let started = Instant::now();
    let mut message = if passages.is_empty() {
        task.instruction.clone()
    } else {
        crate::solve::open_book_prompt(&task.instruction, &passages)
    };
    let mut feedback_rounds = 0;
    let mut sum = Sum::default();
    let last = loop {
        let bounds = worker.options_mut();
        bounds.solve.deadline = episode.saturating_sub(started.elapsed());
        bounds.max_tool_calls = protocol
            .max_tool_calls
            .map(|cap| cap.saturating_sub(sum.tool_calls));
        let report = worker.send(&message).await?;
        sum.add(&report);

        let ended_itself = report.solution.conclusion == RunConclusion::Success
            && !report.stopped_by_tool_cap
            && !report.stopped_by_repetition;
        if !ended_itself || feedback_rounds >= protocol.follow_ups || answer_file.is_some() {
            break report;
        }
        let failures = failing(env, &tree, visible).await?;
        let unchanged = tree_unchanged(env, &tree, &baseline).await?;
        let out_of_time = started.elapsed() >= episode;
        let out_of_calls = protocol
            .max_tool_calls
            .is_some_and(|cap| sum.tool_calls >= cap);
        if (failures.is_empty() && !unchanged) || out_of_time || out_of_calls {
            break report;
        }
        // A red check says more than "change something", so it wins; an
        // unchanged tree with every shown check green (or none shown) gets
        // the request for the edit.
        message = if failures.is_empty() {
            NO_CHANGE_FOLLOW_UP.to_string()
        } else {
            follow_up(&failures)
        };
        feedback_rounds += 1;
    };

    if let (Some(path), Some(reply)) = (&answer_file, &last.solution.final_output) {
        answer::write_answer(&tree, path, reply)?;
    }
    let patch = {
        let (env, tree) = (env.clone(), tree.clone());
        blocking("reading the change back", move || {
            env.diff_since(&tree, &baseline, &DEFAULT_EXCLUDED)
        })
        .await?
    };
    let mut solution = last.solution;
    // The exposure audit needs to know which tree was this episode's own.
    if let serde_json::Value::Object(extra) = solution
        .trajectory
        .agent
        .extra
        .get_or_insert_with(|| serde_json::json!({}))
    {
        extra.insert(SOLVE_PROFILE_KEY.into(), profile);
        extra.insert(
            splinter_eval::exposure::WORKSPACE_TREE_KEY.into(),
            serde_json::json!(tree.display().to_string()),
        );
    }
    solution.final_output = Some(String::from_utf8_lossy(&patch.diff).into_owned());
    Ok(WorkspaceSolution {
        report: sum.into_report(solution.clone()),
        solution,
        patch,
        feedback_rounds,
    })
}

/// An observer that tells `first`, if there is one, and then `second`.
fn both(first: Option<Observer>, second: Observer) -> Observer {
    match first {
        None => second,
        Some(first) => Arc::new(move |seen: Observed<'_>| {
            first(match &seen {
                Observed::Event(event) => Observed::Event(event),
                Observed::Dropped(count) => Observed::Dropped(*count),
            });
            second(seen);
        }),
    }
}

/// The sends of one episode, added up.
#[derive(Default)]
struct Sum {
    tool_calls: u32,
    stopped_by_tool_cap: bool,
    stopped_by_repetition: bool,
    repeated_call: Option<String>,
    dropped_events: u64,
    memory: Option<MemoryUse>,
}

impl Sum {
    fn add(&mut self, report: &WorkReport) {
        self.tool_calls += report.tool_calls;
        self.stopped_by_tool_cap |= report.stopped_by_tool_cap;
        self.stopped_by_repetition |= report.stopped_by_repetition;
        if self.repeated_call.is_none() {
            self.repeated_call.clone_from(&report.repeated_call);
        }
        self.dropped_events += report.dropped_events;
        // Each send reports the whole conversation's reads so far.
        self.memory.clone_from(&report.memory);
    }

    fn into_report(self, solution: Solution) -> WorkReport {
        WorkReport {
            solution,
            tool_calls: self.tool_calls,
            stopped_by_tool_cap: self.stopped_by_tool_cap,
            stopped_by_repetition: self.stopped_by_repetition,
            repeated_call: self.repeated_call,
            dropped_events: self.dropped_events,
            memory: self.memory,
        }
    }
}

/// A visible check that did not pass, as the worker is told of it.
struct Failure {
    name: String,
    result: CodeResult,
}

/// Runs `visible` in `tree` and returns the checks that did not exit with
/// zero in time.
async fn failing(
    env: &WorkspaceEnvironment,
    tree: &Path,
    visible: &[CommandCall],
) -> Result<Vec<Failure>, SandboxError> {
    let mut failures = Vec::new();
    for check in visible {
        let (env, tree, check) = (env.clone(), tree.to_path_buf(), check.clone());
        let name = check.argv.join(" ");
        let result = blocking("running a visible check", move || env.run(&tree, &check)).await?;
        if result.timed_out || result.exit_code != Some(0) {
            failures.push(Failure { name, result });
        }
    }
    Ok(failures)
}

/// The user turn sent when a worker ended its turn with the tree as it was
/// given: a model may announce a change and stop without calling an edit
/// tool, and a task whose checks are hidden shows no red check to say so.
const NO_CHANGE_FOLLOW_UP: &str = "You have changed no file yet. Make the change now by calling \
the edit tools; do not only describe it.";

/// Whether the worker has left `tree` as `baseline` laid it out.
async fn tree_unchanged(
    env: &WorkspaceEnvironment,
    tree: &Path,
    baseline: &Baseline,
) -> Result<bool, SandboxError> {
    let (env, tree, baseline) = (env.clone(), tree.to_path_buf(), baseline.clone());
    let patch = blocking("reading the change back", move || {
        env.diff_since(&tree, &baseline, &DEFAULT_EXCLUDED)
    })
    .await?;
    Ok(patch.diff.is_empty())
}

/// Runs the blocking `work` off the async executor.
async fn blocking<T: Send + 'static>(
    what: &str,
    work: impl FnOnce() -> Result<T, SandboxError> + Send + 'static,
) -> Result<T, SandboxError> {
    tokio::task::spawn_blocking(work)
        .await
        .map_err(|e| SandboxError::Workspace {
            what: what.to_string(),
            detail: e.to_string(),
        })?
}

/// The user turn that tells a worker its visible checks are still red.
fn follow_up(failures: &[Failure]) -> String {
    let mut text = String::from(
        "The checks shown with the task still fail on your change. Find the cause and fix it.\n",
    );
    for Failure { name, result } in failures {
        let how = if result.timed_out {
            "timed out".to_string()
        } else {
            result.exit_code.map_or_else(
                || "was killed".to_string(),
                |c| format!("failed with exit code {c}"),
            )
        };
        let output = format!("{}{}", result.stdout, result.stderr);
        text.push_str(&format!("\nCheck `{name}` {how}:\n{}\n", tail(&output)));
    }
    text
}

/// The end of `output`: its last `FEEDBACK_LINES` lines, and of those at
/// most `FEEDBACK_CHARS` characters. What a follow-up shows of a failing
/// check, and what a supervisor puts in its own feedback.
#[must_use]
pub fn tail(output: &str) -> String {
    let lines: Vec<&str> = output.lines().collect();
    let kept = lines[lines.len().saturating_sub(FEEDBACK_LINES)..].join("\n");
    let skip = kept.chars().count().saturating_sub(FEEDBACK_CHARS);
    kept.chars().skip(skip).collect()
}
