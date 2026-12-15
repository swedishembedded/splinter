// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements editors that refine agent trajectories into
// training records one message at a time, with every decision recorded and
// the original untouched, for its clients. If your team needs expertise in
// curating agent trajectories for fine-tuning, you can procure our services
// by sending an email to info@swedishembedded.com.

//! A trial's refinement changed through the SDK, each request the operation
//! its `splinter trajectories` verb performs: a disposition appended to the
//! project's annotation file (`annotate`, with the markings that undo it
//! read from the effective dispositions before it), a note (`note`), a
//! commit (`commit`, the messages the latest commit replaced or added
//! carried on), a message replaced or added in the editor and committed,
//! two revisions compared as the SDK projects each, and a replay started
//! as a detached job (`replay`). The author is the machine configuration's
//! owner name, as the review file records reviewers.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use splinter_sdk::jobs::Jobs;
use splinter_sdk::project::ControllerCommand;
use splinter_sdk::query;
use splinter_sdk::trajectories::{
    self, AnnotateRequest, CommitRequest, Disposition, Edit, Marking, MessageId, NewCall,
    NewMessage, Preview, ReplayRequest, Subject, TrialName,
};
use splinter_sdk::vocabulary::digest::Digest;
use splinter_sdk::Config;

use super::{AnnotateAsk, Outcome, Undo};
use crate::document::DocField;
use crate::model::{marking_word, TrialKey};
use crate::sanitize::{clean, clean_line};

fn text(e: impl ToString) -> String {
    clean_line(&e.to_string())
}

/// The first hex digits of `digest`, enough to tell revisions apart.
fn short(digest: &str) -> String {
    let hex = digest.split_once(':').map_or(digest, |(_, hex)| hex);
    hex.chars().take(12).collect()
}

/// The SDK's name of `trial` in the project `root`.
fn name(root: &Path, trial: &TrialKey) -> Result<TrialName, String> {
    let run = root.join(&trial.run.0);
    let slot = crate::slots::slot_of(&run, trial)?;
    Ok(TrialName {
        run,
        stage: trial.stage.clone(),
        slot,
    })
}

fn steps(messages: &[MessageId]) -> String {
    let steps: Vec<String> = messages.iter().map(|m| m.step.to_string()).collect();
    match steps.as_slice() {
        [one] => format!("step {one}"),
        many => format!("steps {}", many.join(", ")),
    }
}

/// The markings that set `messages` back to what `effective` says they
/// were, grouped by marking.
fn reverse(
    effective: &BTreeMap<MessageId, Disposition>,
    messages: &[MessageId],
) -> Vec<(Marking, Vec<MessageId>)> {
    let mut groups: Vec<(Marking, Vec<MessageId>)> = Vec::new();
    for message in messages {
        let marking = match effective.get(message) {
            Some(Disposition::Supervise) => Marking::Supervise,
            Some(Disposition::ContextOnly) => Marking::ContextOnly,
            Some(Disposition::Omit) => Marking::Omit,
            None => Marking::Restore,
        };
        match groups.iter_mut().find(|(m, _)| *m == marking) {
            Some((_, list)) => list.push(message.clone()),
            None => groups.push((marking, vec![message.clone()])),
        }
    }
    groups
}

/// Sets the messages `ask` names to its marking; what undoes it, unless it
/// is an undo itself.
pub(super) fn annotate(config: &Config, ask: &AnnotateAsk) -> Result<Outcome, String> {
    let root = &config.working_dir;
    let trial = name(root, &ask.trial)?;
    let before = trajectories::annotations(root, &trial).map_err(text)?;
    trajectories::annotate(
        root,
        &AnnotateRequest {
            trial,
            messages: ask.messages.clone(),
            disposition: ask.marking,
            reason: ask.reason.clone(),
            author: config.jobs.owner.clone(),
        },
    )
    .map_err(text)?;
    let word = marking_word(ask.marking);
    let (notice, undo) = if ask.undoing {
        (
            format!("undone: {} set to {word}", steps(&ask.messages)),
            None,
        )
    } else {
        (
            format!(
                "{} set to {word}, appended to {}; Z undoes it before a commit",
                steps(&ask.messages),
                trajectories::ANNOTATIONS_FILE
            ),
            Some(Undo {
                trial: ask.trial.clone(),
                reverse: reverse(&before.effective, &ask.messages),
            }),
        )
    };
    Ok(Outcome::Refined {
        trial: ask.trial.clone(),
        notice,
        undo,
        committed: false,
    })
}

/// Appends a note about `messages` of `trial`.
pub(super) fn note(
    config: &Config,
    trial: &TrialKey,
    messages: &[MessageId],
    note: &str,
) -> Result<Outcome, String> {
    let root = &config.working_dir;
    trajectories::note(
        root,
        &name(root, trial)?,
        messages,
        note,
        &config.jobs.owner,
    )
    .map_err(text)?;
    Ok(Outcome::Refined {
        trial: trial.clone(),
        notice: format!("noted on {}", steps(messages)),
        undo: None,
        committed: false,
    })
}

/// The messages the latest commit of `trial` replaced or added.
fn carried(root: &Path, trial: &TrialName) -> Result<Vec<Edit>, String> {
    let annotations = trajectories::annotations(root, trial).map_err(text)?;
    match annotations.committed {
        Some((id, _)) => Ok(trajectories::derived(root, &id)
            .map_err(text)?
            .refinement
            .edits),
        None => Ok(Vec::new()),
    }
}

/// Commits `trial`'s effective dispositions with `edits`.
fn commit_with(
    config: &Config,
    trial: &TrialKey,
    named: TrialName,
    edits: Vec<Edit>,
) -> Result<(Outcome, String), String> {
    let committed = trajectories::commit(
        &config.working_dir,
        &CommitRequest {
            trial: named,
            edits,
            author: config.jobs.owner.clone(),
        },
    )
    .map_err(text)?;
    let id = committed.id.to_string();
    let notice = format!(
        "committed as {} ({}/{}.json); the recorded trajectory is unchanged",
        short(&id),
        trajectories::DERIVED_DIR,
        committed.id.hex()
    );
    Ok((
        Outcome::Refined {
            trial: trial.clone(),
            notice: notice.clone(),
            undo: None,
            committed: true,
        },
        notice,
    ))
}

/// Commits `trial`'s dispositions, the latest commit's edits carried on.
pub(super) fn commit(config: &Config, trial: &TrialKey) -> Result<Outcome, String> {
    let named = name(&config.working_dir, trial)?;
    let edits = carried(&config.working_dir, &named)?;
    commit_with(config, trial, named, edits).map(|(outcome, _)| outcome)
}

/// The fields of a message's form.
pub(super) fn message_fields() -> Vec<DocField> {
    vec![
        DocField::new(&["role"], "assistant or user", "who says it", false),
        DocField::new(&["content"], "text", "what it says", false),
        DocField::new(
            &["tool_calls"],
            "list of {name, arguments, result}",
            "the calls an assistant message makes, each with the result it is answered with",
            true,
        ),
    ]
}

/// The recorded agent message of step `step` of `trial`, as a person
/// writes one.
pub(super) fn recorded_message(
    root: &Path,
    trial: &TrialKey,
    step: u64,
) -> Result<NewMessage, String> {
    let named = name(root, trial)?;
    let page = query::Page::new(0, query::MAX_PAGE_SIZE).map_err(text)?;
    let detail = query::trial(&named.run, &named.stage, &named.slot, None, page).map_err(text)?;
    let recorded = detail
        .trace
        .and_then(|t| t.steps.items.into_iter().find(|s| s.step_id == step))
        .ok_or_else(|| format!("the trajectory has no step {step}"))?;
    Ok(NewMessage {
        role: "assistant".into(),
        content: recorded.content,
        tool_calls: recorded
            .tool_calls
            .into_iter()
            .map(|c| NewCall {
                name: c.name,
                arguments: c.arguments,
                result: c.result,
            })
            .collect(),
    })
}

/// The document a message's form starts from: the recorded agent message
/// it replaces, or an empty one to add.
pub(super) fn message_starter(
    root: &Path,
    trial: &TrialKey,
    step: u64,
    insert: bool,
) -> Result<String, String> {
    if insert {
        return Ok("role: assistant\ncontent: ''\ntool_calls: []\n".to_owned());
    }
    let message = recorded_message(root, trial, step)?;
    serde_yaml::to_string(&message)
        .map(|t| clean(&t))
        .map_err(text)
}

/// The message `text` holds, every problem with it at once.
fn message_of(text: &str, insert: bool) -> Result<NewMessage, Vec<String>> {
    let message: NewMessage =
        serde_yaml::from_str(text).map_err(|e| vec![format!("the message does not read: {e}")])?;
    let mut problems = Vec::new();
    match message.role.as_str() {
        "assistant" => {}
        "user" if insert => {}
        "user" => problems.push("a replaced agent message stays an assistant message".into()),
        other => problems.push(format!("role {other:?}: assistant or user")),
    }
    if message.role == "user" && !message.tool_calls.is_empty() {
        problems.push("a user message makes no tool calls".into());
    }
    if message.content.trim().is_empty() && message.tool_calls.is_empty() {
        problems.push("the message says nothing and calls nothing".into());
    }
    if message.tool_calls.iter().any(|c| c.result.is_none()) {
        problems.push("every call needs the result it is answered with".into());
    }
    if problems.is_empty() {
        Ok(message)
    } else {
        Err(problems)
    }
}

/// The edits a commit of the message `text` makes: the latest commit's,
/// with this one in place of any of the same kind at the same step.
fn edits_with(carried: Vec<Edit>, step: u64, insert: bool, message: NewMessage) -> Vec<Edit> {
    let same = |e: &Edit| match e {
        Edit::Replace { step: s, .. } => !insert && *s == step,
        Edit::Insert { after, .. } => insert && *after == step,
    };
    let mut edits: Vec<Edit> = carried.into_iter().filter(|e| !same(e)).collect();
    edits.push(if insert {
        Edit::Insert {
            after: step,
            message,
        }
    } else {
        Edit::Replace { step, message }
    });
    edits
}

/// The check of a message's document: its problems, or what committing it
/// makes.
pub(super) fn message_check(
    root: &Path,
    trial: &TrialKey,
    step: u64,
    insert: bool,
    text: &str,
) -> (Vec<String>, Vec<String>) {
    let message = match message_of(text, insert) {
        Ok(message) => message,
        Err(problems) => return (problems, Vec::new()),
    };
    let carried = match name(root, trial).and_then(|named| carried(root, &named)) {
        Ok(carried) => carried,
        Err(why) => return (vec![why], Vec::new()),
    };
    let edits = edits_with(carried, step, insert, message);
    let mut preview = vec![format!(
        "commits a derived trajectory of {} with its dispositions and {} edits:",
        trial.label(),
        edits.len()
    )];
    preview.extend(edits.iter().map(|e| match e {
        Edit::Replace { step, .. } => format!("  step {step} replaced"),
        Edit::Insert { after, .. } => format!("  a message added after step {after}"),
    }));
    preview.push("the recorded trajectory is unchanged".into());
    (Vec::new(), preview)
}

/// Commits the message `text` as a replacement of, or an addition after,
/// step `step` of `trial`.
pub(super) fn message_save(
    config: &Config,
    trial: &TrialKey,
    step: u64,
    insert: bool,
    text: &str,
) -> Result<String, String> {
    let message = message_of(text, insert).map_err(|p| p.join("; "))?;
    let named = name(&config.working_dir, trial)?;
    let edits = edits_with(carried(&config.working_dir, &named)?, step, insert, message);
    commit_with(config, trial, named, edits).map(|(_, notice)| notice)
}

fn subject_of(revision: Option<&str>, otherwise: Subject) -> Result<Subject, String> {
    match revision {
        Some(id) => Digest::parse(id).map(Subject::Derived).map_err(text),
        None => Ok(otherwise),
    }
}

fn side(preview: &Preview) -> String {
    let what = match &preview.subject {
        Subject::Original => "the recorded trajectory".to_owned(),
        Subject::Draft => "the draft".to_owned(),
        Subject::Derived(id) => short(&id.to_string()),
    };
    let tokens = preview.tokens.map_or_else(
        || "tokens not counted".to_owned(),
        |t| format!("{} tokens", t.projected),
    );
    format!(
        "{what}: {} messages, {} supervised, {} omitted, {tokens}, evidence {}",
        preview.messages.len(),
        preview.supervised_messages,
        preview.omitted_messages,
        preview.validation.evidence
    )
}

fn mask(supervised: bool) -> &'static str {
    if supervised {
        "supervised"
    } else {
        "context"
    }
}

fn decided(disposition: Option<Disposition>) -> &'static str {
    disposition.map_or("none", crate::model::disposition_word)
}

/// The messages of `from` and `to` compared: each recorded message by its
/// step, a written one by its place.
fn diff(from: &Preview, to: &Preview) -> Vec<String> {
    let key = |m: &trajectories::PreviewMessage| {
        m.message_id.as_ref().map(|id| (id.step, m.role.clone()))
    };
    let mut lines = vec![
        format!("from {}", side(from)),
        format!("to   {}", side(to)),
        String::new(),
    ];
    for m in &to.messages {
        let earlier = key(m).and_then(|k| from.messages.iter().find(|f| key(f) == Some(k.clone())));
        let at = format!("#{} {} ({:?})", m.index, m.role, m.origin).to_lowercase();
        match earlier {
            None => lines.push(format!("+ {at}: added, {}", mask(m.supervised))),
            Some(f) => {
                let mut changes = Vec::new();
                if f.supervised != m.supervised {
                    changes.push(format!("{} -> {}", mask(f.supervised), mask(m.supervised)));
                }
                if f.disposition != m.disposition {
                    changes.push(format!(
                        "disposition {} -> {}",
                        decided(f.disposition),
                        decided(m.disposition)
                    ));
                }
                if f.content != m.content || f.tool_calls != m.tool_calls {
                    changes.push("its text or calls changed".into());
                }
                if !changes.is_empty() {
                    lines.push(format!("~ {at}: {}", changes.join(", ")));
                }
            }
        }
    }
    for f in &from.messages {
        let kept = key(f).is_some_and(|k| to.messages.iter().any(|m| key(m) == Some(k.clone())));
        if !kept && f.message_id.is_some() {
            let at = format!("#{} {} ({:?})", f.index, f.role, f.origin).to_lowercase();
            lines.push(format!("- {at}: left out"));
        }
    }
    if lines.len() == 3 {
        lines.push("no message differs".into());
    }
    lines.iter().map(|l| clean_line(l)).collect()
}

/// `from` and `to` of `trial` compared, each projected by the SDK.
pub(super) fn compare(
    config: &Config,
    trial: &TrialKey,
    from: Option<&str>,
    to: Option<&str>,
) -> Result<Outcome, String> {
    let named = name(&config.working_dir, trial)?;
    let project = |subject| {
        trajectories::preview_as_built(config, &named, subject)
            .map(|(_, p)| p)
            .map_err(text)
    };
    let earlier = project(subject_of(from, Subject::Original)?)?;
    let later = project(subject_of(to, Subject::Draft)?)?;
    Ok(Outcome::Report {
        title: format!("revisions of {} compared", trial.label()),
        lines: diff(&earlier, &later),
        failed: false,
    })
}

/// A run directory beside `source` named for the replay of `derived` that
/// is not there yet.
fn replay_dir(source: &Path, derived: &Digest) -> PathBuf {
    let name = source
        .file_name()
        .map_or_else(|| "run".into(), |n| n.to_string_lossy().into_owned());
    let base = format!("{name}-replay-{}", &derived.hex()[..8]);
    let parent = source.parent().unwrap_or(source);
    (1..)
        .map(|n| match n {
            1 => parent.join(&base),
            n => parent.join(format!("{base}-{n}")),
        })
        .find(|dir| !dir.exists())
        .unwrap_or_else(|| parent.join(base))
}

/// Starts the replay of `derived` of `trial` as a detached job.
pub(super) fn replay(
    config: &Config,
    jobs: &Jobs<'_>,
    controller: &ControllerCommand,
    trial: &TrialKey,
    derived: &str,
) -> Result<Outcome, String> {
    let id = Digest::parse(derived).map_err(text)?;
    let out = replay_dir(&config.working_dir.join(&trial.run.0), &id);
    let seed = splinter_sdk::model::seed::draw().value();
    let request = ReplayRequest {
        derived: id,
        out: out.clone(),
        model: None,
        seed,
        author: config.jobs.owner.clone(),
        teacher: None,
    };
    let submitted = trajectories::start_replay(config, jobs, controller, &request).map_err(text)?;
    let shown = out
        .strip_prefix(&config.working_dir)
        .unwrap_or(&out)
        .display()
        .to_string();
    Ok(Outcome::Done(clean_line(&format!(
        "replay of {} started as job {} into {shown}; drew the replay's seed = {seed}; its verdict shows in the projected record when it ends",
        short(derived),
        short(&submitted.job.spec.to_string())
    ))))
}
