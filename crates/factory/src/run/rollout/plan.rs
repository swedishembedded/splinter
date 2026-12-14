// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements agent evaluation pipelines whose every pass
// is checked before it spends a model call, for its clients. If your team
// needs expertise in agent rollouts and grading, you can procure our
// services by sending an email to info@swedishembedded.com.

//! What resolving checks of an `attempt.collect` stage, and what
//! `splinter plan` says it will do.

use crate::describe::Describing;
use crate::ops::{AttemptParams, Hint};
use crate::plan::PlannedStage;
use crate::resolve::StageCheck;

/// The agent's arguments and configuration, the environment, files, prompt
/// and harness it names, credentials written as literals, the bounds, and
/// what a hinted, interactive or forked pass needs bound.
pub(crate) fn check(c: &mut StageCheck<'_, '_>) {
    let stage = c.stage;
    let Ok(params) = stage.params::<AttemptParams>() else {
        return;
    };
    if let Err(why) =
        crate::sampling::args(&params.agent, params.args.clone(), params.sampling.as_ref())
    {
        c.problem(&why);
    }
    let repository = c.repository().to_path_buf();
    let read = |path: &str| crate::stdlib::read_file(&repository, path);
    if let Err(why) = crate::agent_config::configure(
        &params.agent,
        params.args.clone(),
        params.files.clone(),
        params.thinking,
        None,
        params.budget.as_ref(),
        &read,
    ) {
        c.problem(&why);
    }
    c.environment(&params.environment);
    for file in params.files.iter().chain(params.system_prompt.iter()) {
        c.read(file);
    }
    for (name, value) in &params.environment_variables {
        if !value.starts_with("env:") && splinter_core::factory::execution::credential_like(name) {
            c.problem(&format!(
                "{name} looks like a credential; write env:{name} to pass the worker's own variable"
            ));
        }
    }
    if params.attempts == 0 || params.concurrency == 0 {
        c.problem("needs at least one attempt and a concurrency of 1");
    }
    if params.agent.trim().is_empty() {
        c.problem("names no agent");
    }
    if params.hint.is_some() && params.interactive {
        c.problem("a hinted pass is never interactive; a person guiding the agent is the hint");
    }
    let forks = stage.source("continue_from");
    match (params.hint, stage.source("briefs").is_some(), forks.is_some()) {
        (Some(Hint::Brief), false, _) => c.problem(
            "hint: brief shows each task its brief, and the stage is given none: bind `briefs`",
        ),
        (Some(Hint::Solution) | None, true, false) => c.problem(
            "is given briefs, which only a pass with hint: brief shows or a fork correction reads",
        ),
        (None, false, true) => c.problem(
            "continues failed attempts from the fork points of briefs, and is given none: bind `briefs`",
        ),
        _ => {}
    }
    if forks.is_some() {
        for refusal in fork_refusals(&params) {
            c.problem(refusal);
        }
    }
    if let Some(replay) = &params.replay {
        if forks.is_some() {
            c.problem(
                "replays a derived trajectory and continues failed attempts: one or the other",
            );
        }
        for refusal in fork_refusals(&params) {
            c.problem(refusal);
        }
        // Pinned into the run: the derived trajectory it replays is an input.
        c.read(replay);
    }
    if let Some(harness) = &params.harness {
        for refusal in harness_refusals(&params) {
            c.problem(refusal);
        }
        if let Some(text) = c.read(harness) {
            if let Err(why) = splinter_agent::attempt_harness::check(&text) {
                c.problem(&format!("{harness}: {why}"));
            }
        }
    }
    if !params.tasks.is_empty() && !stage.sources("unsolved_by").is_empty() {
        c.problem("gives both task ids and unsolved_by");
    }
    for task in unheld(c, stage.source("tasks"), &params.tasks) {
        c.problem(&format!("names task {task}, which its tasks do not hold"));
    }
}

/// The ids of `tasks` the tasks pinned by the stage `source` do not hold;
/// none when those tasks are not read yet.
pub(crate) fn unheld(
    c: &StageCheck<'_, '_>,
    source: Option<&str>,
    tasks: &[String],
) -> Vec<String> {
    let Some(pin) = source.and_then(|s| c.pinned(s)) else {
        return Vec::new();
    };
    tasks
        .iter()
        .filter(|t| pin.collection.task(t).is_none())
        .cloned()
        .collect()
}

/// The tasks it attempts, how often, by which agent on which model.
pub(crate) fn describe(stage: &PlannedStage, d: &Describing<'_>) -> String {
    let Ok(p) = stage.params::<AttemptParams>() else {
        return String::new();
    };
    let unsolved = stage.sources("unsolved_by");
    let selected = if !p.tasks.is_empty() {
        format!("{} named tasks", p.tasks.len())
    } else if unsolved.is_empty() {
        "its tasks".to_owned()
    } else {
        format!("the tasks unsolved by {}", unsolved.join(", "))
    };
    let proven = stage.sources("solved_by");
    let selected = if proven.is_empty() {
        selected
    } else {
        format!("{selected} that {} solved", proven.join(", "))
    };
    let on = p
        .model
        .as_deref()
        .map_or_else(|| "its own model".to_owned(), |role| d.model(role));
    if p.interactive {
        format!(
            "the sessions people play of {selected} with {} on {on} (`splinter play`)",
            p.agent
        )
    } else {
        format!(
            "{selected} x {} attempts of {} on {on}, {} at a time",
            p.attempts, p.agent, p.concurrency
        )
    }
}

/// Why an attempt stage cannot continue failed attempts: only sven
/// continues a conversation, unhinted (the instruction is the conversation's
/// first turn) and unplayed, as its own agent and not a harness.
pub(crate) fn fork_refusals(params: &AttemptParams) -> Vec<&'static str> {
    let mut out = Vec::new();
    if params.agent != "sven" {
        out.push("continues failed attempts, which only the sven agent does");
    }
    if params.hint.is_some() {
        out.push("continues failed attempts, whose instruction is already given: it takes no hint");
    }
    if params.harness.is_some() {
        out.push("continues failed attempts as the agent's own conversation, never a harness's");
    }
    if params.interactive {
        out.push("continues failed attempts, which is never interactive");
    }
    out
}

/// Why an attempt stage cannot run its harness: only sven runs one, told
/// its model; a harness is never played and carries its own instructions.
pub(crate) fn harness_refusals(params: &AttemptParams) -> Vec<&'static str> {
    let mut out = Vec::new();
    if params.agent != "sven" {
        out.push("runs a harness, which only the sven agent runs");
    }
    if params.model.is_none() {
        out.push("runs a harness, which is told its model: name a model role");
    }
    if params.interactive {
        out.push("runs a harness, which is never interactive");
    }
    if params.system_prompt.is_some() {
        out.push("runs a harness, which carries its own instructions: it takes no system_prompt");
    }
    out
}
