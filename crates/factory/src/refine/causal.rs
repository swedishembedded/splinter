// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements training data refined from agent
// trajectories one message at a time, with the original kept untouched and
// every decision recorded, for its clients. If your team needs expertise in
// curating agent trajectories for fine-tuning, you can procure our services
// by sending an email to info@swedishembedded.com.

//! Causal validation: whether a refinement changed the environment history
//! the kept actions ran in, so that they are no longer what was recorded
//! until a replay shows them to hold.
//!
//! **What is detected.** An action is changed when it is omitted, replaced,
//! or written by a person (an added message with tool calls). For each
//! changed recorded action:
//!
//! - its calls are read for effects: a call of a tool whose name reads
//!   (`read`, `view`, `list`, `grep`, `glob`, `search`, `find`, `cat`,
//!   `show`, `stat`) and does not write is read-only; a shell-like call
//!   (`cmd`, `command`, `commands`, `script` arguments) is read-only when
//!   every command of it runs a reading program (`cat`, `ls`, `head`,
//!   `tail`, `grep`, `rg`, `find`, `wc`, `pwd`, `echo`, `printf`, `stat`,
//!   `file`, `which`, `diff`, `tree`, `sort`, `uniq`, `cut`, `true`, and
//!   `git status|log|diff|show|branch`) with no output redirection; every
//!   other call changes the environment (`changes-environment`);
//! - the paths it may write are the path-like arguments (`path`, `file`,
//!   `file_path`, `filename`, `target`, `destination`) and the path-like
//!   words of its commands; a later kept action whose arguments or text name
//!   one (whole, or by its file name) depends on it (`reads-written-path`);
//! - the exit status its results report (`exit status N`, `exit code N`)
//!   named again by a later kept action (`refers-to-exit-status`), and a
//!   line of its output of 20 or more characters quoted by a later kept
//!   action (`quotes-output`), make that action depend on what it returned.
//!
//! A written action is never executed (`synthetic-action`). A replay is
//! required when any finding stands.
//!
//! **What is not detected.** Effects the arguments do not name: a program
//! that writes a file it chooses itself, environment variables, background
//! processes, network services, installed packages, the clock; a later
//! action that depends on an effect without naming its path or quoting its
//! output; an omitted reading action whose result the agent used without
//! repeating it. These are why a replay, not this check, upgrades a derived
//! trajectory: an omission it finds harmless keeps the trajectory a
//! recorded execution only while no such effect is at play.

use std::collections::BTreeSet;

use serde::{Deserialize, Serialize};
use serde_json::Value;

use super::{Disposition, Edit, Refinement};

/// What a causal finding says.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum FindingKind {
    /// A changed action changed the environment.
    ChangesEnvironment,
    /// A later kept action names a path a changed action may have written.
    ReadsWrittenPath,
    /// A later kept action names the exit status a changed action reported.
    RefersToExitStatus,
    /// A later kept action quotes a changed action's output.
    QuotesOutput,
    /// An action a person wrote, never executed.
    SyntheticAction,
}

/// One reason a refinement needs a replay.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CausalFinding {
    /// What it is.
    pub kind: FindingKind,
    /// The changed step (or the step a written message follows).
    pub step: u64,
    /// The later kept step that depends on it, when one does.
    pub later: Option<u64>,
    /// What links them, for a person: a path, a status, a quoted line.
    pub detail: String,
}

/// The causal validation of a refinement.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CausalReport {
    /// Every finding, in step order.
    pub findings: Vec<CausalFinding>,
    /// Whether the refinement needs a replay before its record is evidence
    /// of a real execution: any finding stands.
    pub replay_required: bool,
}

/// Programs whose commands only read.
const READING_PROGRAMS: &[&str] = &[
    "cat", "ls", "head", "tail", "grep", "rg", "find", "wc", "pwd", "echo", "printf", "stat",
    "file", "which", "diff", "tree", "sort", "uniq", "cut", "true",
];
/// `git` subcommands that only read.
const READING_GIT: &[&str] = &["status", "log", "diff", "show", "branch"];
/// Words of a tool's name that say it reads.
const READING_TOOLS: &[&str] = &[
    "read", "view", "list", "grep", "glob", "search", "find", "cat", "show", "stat",
];
/// Words of a tool's name that say it writes or runs something.
const WRITING_TOOLS: &[&str] = &[
    "write", "edit", "create", "delete", "remove", "apply", "patch", "move", "rename", "append",
    "replace", "exec", "run", "shell", "bash", "command", "terminal", "vim",
];
/// Arguments that hold a command.
const COMMAND_KEYS: &[&str] = &["cmd", "command", "commands", "script"];
/// Arguments that name a path.
const PATH_KEYS: &[&str] = &[
    "path",
    "file",
    "file_path",
    "filename",
    "target",
    "destination",
];

/// The causal validation of `refinement` over `trajectory`.
#[must_use]
pub fn analyse(trajectory: &atif::Trajectory, refinement: &Refinement) -> CausalReport {
    let replaced: BTreeSet<u64> = refinement
        .edits
        .iter()
        .filter_map(|e| match e {
            Edit::Replace { step, .. } => Some(*step),
            Edit::Insert { .. } => None,
        })
        .collect();
    let omitted: BTreeSet<u64> = refinement
        .dispositions
        .iter()
        .filter(|(_, d)| **d == Disposition::Omit)
        .map(|(s, _)| *s)
        .collect();
    let changed = |step: u64| omitted.contains(&step) || replaced.contains(&step);
    let mut findings = Vec::new();
    for (index, edit) in refinement.edits.iter().enumerate() {
        findings.push(CausalFinding {
            kind: FindingKind::SyntheticAction,
            step: edit.step(),
            later: None,
            detail: format!(
                "edit {index} {} a message a person wrote, never executed",
                match edit {
                    Edit::Replace { .. } => "replaces it with",
                    Edit::Insert { .. } => "adds after it",
                }
            ),
        });
    }
    let agents: Vec<&atif::TraceStep> = trajectory
        .steps
        .iter()
        .filter(|s| s.source == atif::StepOrigin::Agent)
        .collect();
    for step in agents.iter().filter(|s| changed(s.step_id)) {
        let calls = step.tool_calls.as_deref().unwrap_or_default();
        if calls.is_empty() {
            continue;
        }
        let mut written = BTreeSet::new();
        let mut mutates = false;
        for call in calls {
            let effect = effect_of(call);
            mutates |= effect.mutates;
            written.extend(effect.paths);
        }
        if mutates {
            findings.push(CausalFinding {
                kind: FindingKind::ChangesEnvironment,
                step: step.step_id,
                later: None,
                detail: format!(
                    "it ran {} and is {}",
                    calls
                        .iter()
                        .map(|c| c.function_name.as_str())
                        .collect::<Vec<_>>()
                        .join(", "),
                    if omitted.contains(&step.step_id) {
                        "omitted"
                    } else {
                        "replaced"
                    }
                ),
            });
        }
        let ids: BTreeSet<&str> = calls.iter().map(|c| c.tool_call_id.as_str()).collect();
        let output = results_of(trajectory, &ids);
        let statuses = exit_statuses(&output);
        let quotable: Vec<&str> = output
            .lines()
            .map(str::trim)
            .filter(|l| l.chars().count() >= 20)
            .collect();
        for later in agents
            .iter()
            .filter(|s| s.step_id > step.step_id && !changed(s.step_id))
        {
            let said = said_by(later);
            let mut push = |kind: FindingKind, detail: String| {
                findings.push(CausalFinding {
                    kind,
                    step: step.step_id,
                    later: Some(later.step_id),
                    detail,
                });
            };
            if mutates {
                if let Some(path) = written.iter().find(|p| names_path(&said, p)) {
                    push(FindingKind::ReadsWrittenPath, path.clone());
                }
            }
            if let Some(status) = exit_statuses(&said).intersection(&statuses).next() {
                push(
                    FindingKind::RefersToExitStatus,
                    format!("exit status {status}"),
                );
            }
            if let Some(line) = quotable.iter().find(|l| said.contains(*l)) {
                push(FindingKind::QuotesOutput, (*line).to_owned());
            }
        }
    }
    findings.sort_by_key(|f| (f.step, f.later));
    CausalReport {
        replay_required: !findings.is_empty(),
        findings,
    }
}

/// What a call may do: whether it changes the environment, and the paths it
/// may write.
struct Effect {
    mutates: bool,
    paths: BTreeSet<String>,
}

fn effect_of(call: &atif::ToolInvocation) -> Effect {
    let name = call.function_name.to_lowercase();
    let mut commands = Vec::new();
    let mut paths = BTreeSet::new();
    if let Value::Object(arguments) = &call.arguments {
        for (key, value) in arguments {
            let key = key.to_lowercase();
            if COMMAND_KEYS.contains(&key.as_str()) {
                strings(value, &mut commands);
            } else if PATH_KEYS.contains(&key.as_str()) {
                let mut named = Vec::new();
                strings(value, &mut named);
                paths.extend(named.into_iter().map(|p| p.trim().to_owned()));
            }
        }
    }
    let writes_by_name = WRITING_TOOLS.iter().any(|w| name.contains(w));
    let reads_by_name = READING_TOOLS.iter().any(|w| name.contains(w));
    let mutates = if commands.is_empty() {
        writes_by_name || !reads_by_name
    } else {
        !commands.iter().all(|c| reads_only(c))
    };
    for command in &commands {
        paths.extend(path_words(command));
    }
    Effect { mutates, paths }
}

/// Every string in `value`, nested ones included, in order.
fn strings(value: &Value, out: &mut Vec<String>) {
    match value {
        Value::String(s) => out.push(s.clone()),
        Value::Array(items) => items.iter().for_each(|v| strings(v, out)),
        Value::Object(map) => map.values().for_each(|v| strings(v, out)),
        _ => {}
    }
}

/// Whether every command of the shell text `command` only reads.
fn reads_only(command: &str) -> bool {
    if command.contains('>') {
        return false;
    }
    command
        .split(['\n', ';', '|', '&'])
        .map(str::trim)
        .filter(|segment| !segment.is_empty())
        .all(|segment| {
            let mut words = segment
                .split_whitespace()
                .skip_while(|w| w.contains('=') && !w.starts_with('-'));
            match words.next() {
                Some("git") => words.next().is_some_and(|sub| READING_GIT.contains(&sub)),
                Some(program) => READING_PROGRAMS.contains(&program),
                None => true,
            }
        })
}

/// The words of `command` that look like paths: holding a `/` or a file
/// name's dot, not an option.
fn path_words(command: &str) -> Vec<String> {
    command
        .split(|c: char| c.is_whitespace() || matches!(c, '>' | '<' | ';' | '|' | '&' | '(' | ')'))
        .map(|w| w.trim_matches(|c: char| matches!(c, '\'' | '"' | '`' | ',' | ':')))
        .filter(|w| !w.is_empty() && !w.starts_with('-') && !w.contains('='))
        .filter(|w| {
            w.contains('/')
                || w.rsplit_once('.').is_some_and(|(stem, ext)| {
                    !stem.is_empty()
                        && !ext.is_empty()
                        && ext.chars().all(|c| c.is_ascii_alphanumeric())
                        && !stem.chars().all(|c| c.is_ascii_digit())
                })
        })
        .map(str::to_owned)
        .collect()
}

/// Whether `said` names `path`: whole, or by its file name when that is a
/// name of its own (three characters or more).
fn names_path(said: &str, path: &str) -> bool {
    if said.contains(path) {
        return true;
    }
    let name = path.rsplit('/').next().unwrap_or(path);
    name != path && name.chars().count() >= 3 && said.contains(name)
}

/// What a step says and asks: its text, its reasoning and its calls'
/// arguments.
fn said_by(step: &atif::TraceStep) -> String {
    let mut out = match &step.message {
        atif::MessageBody::Text(text) => text.clone(),
        atif::MessageBody::Segments(parts) => parts
            .iter()
            .filter_map(|p| match p {
                atif::ContentSegment::Text { text } => Some(text.as_str()),
                atif::ContentSegment::Image { .. } => None,
            })
            .collect::<Vec<_>>()
            .join("\n"),
    };
    if let Some(reasoning) = &step.reasoning_content {
        out.push('\n');
        out.push_str(reasoning);
    }
    for call in step.tool_calls.iter().flatten() {
        out.push('\n');
        let mut texts = Vec::new();
        strings(&call.arguments, &mut texts);
        out.push_str(&texts.join("\n"));
    }
    out
}

/// The text of every result answering one of `ids`, wherever recorded.
fn results_of(trajectory: &atif::Trajectory, ids: &BTreeSet<&str>) -> String {
    trajectory
        .steps
        .iter()
        .filter_map(|s| s.observation.as_ref())
        .flat_map(|o| &o.results)
        .filter(|r| {
            r.source_call_id
                .as_deref()
                .is_some_and(|id| ids.contains(id))
        })
        .filter_map(|r| match r.content.as_ref()? {
            atif::MessageBody::Text(text) => Some(text.clone()),
            atif::MessageBody::Segments(parts) => Some(
                parts
                    .iter()
                    .filter_map(|p| match p {
                        atif::ContentSegment::Text { text } => Some(text.as_str()),
                        atif::ContentSegment::Image { .. } => None,
                    })
                    .collect::<Vec<_>>()
                    .join("\n"),
            ),
        })
        .collect::<Vec<_>>()
        .join("\n")
}

/// The exit statuses `text` names (`exit status N`, `exit code N`, with an
/// optional `:` or `=`).
fn exit_statuses(text: &str) -> BTreeSet<u32> {
    let lower = text.to_lowercase();
    let mut out = BTreeSet::new();
    for marker in ["exit status", "exit code"] {
        let mut rest = lower.as_str();
        while let Some(at) = rest.find(marker) {
            rest = &rest[at + marker.len()..];
            let digits: String = rest
                .trim_start_matches([' ', ':', '='])
                .chars()
                .take_while(char::is_ascii_digit)
                .collect();
            if let Ok(status) = digits.parse() {
                out.insert(status);
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_command_reads_only_when_every_program_of_it_reads() {
        assert!(reads_only("cat a.txt | grep x && git status"));
        assert!(!reads_only("echo hi > a.txt"));
        assert!(!reads_only("make"));
        assert!(!reads_only("git commit -m x"));
        assert!(reads_only("LANG=C ls -la"));
    }

    #[test]
    fn paths_and_statuses_are_read_from_text() {
        assert_eq!(
            path_words("sed -i 's/a/b/' src/main.rs > out.log"),
            vec!["s/a/b/", "src/main.rs", "out.log"]
        );
        assert_eq!(
            exit_statuses("Exit status: 2\nexit code=0"),
            BTreeSet::from([0, 2])
        );
        assert!(names_path("now cat main.txt", "/workspace/repo/main.txt"));
        assert!(!names_path("nothing here", "/workspace/repo/main.txt"));
    }
}
