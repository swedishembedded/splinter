// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements editors that refine agent trajectories into
// training records one message at a time, with every decision recorded and
// the original untouched, for its clients. If your team needs expertise in
// curating agent trajectories for fine-tuning, you can procure our services
// by sending an email to info@swedishembedded.com.

//! The conversation viewer's refinement, as lines: the recorded trajectory
//! with each message's disposition and marks (an omitted message struck),
//! or the projected record the SDK made of it, with its counts, tokens,
//! loss mask, validation, evidence class, replays and the record line.
//! Every value shown is the SDK's; nothing is computed here.

use std::collections::{BTreeMap, BTreeSet};

use super::cells::{Tone, PENDING};
use super::conversation::{notice, push, Line, LineKind, BODY_INDENT, TEXT_INDENT};
use crate::model::{
    disposition_word, Disposition, MessageId, ProjectedRecord, Refinement, Step, Tokens,
};
use crate::state::CurationDraft;
use crate::value::Slot;

/// The step id of `step`, when its trajectory numbers it.
#[must_use]
pub fn step_id(step: &Step) -> Option<u64> {
    step.id.parse().ok()
}

/// Marks the recorded trajectory's lines with the refinement: each step's
/// heading names its disposition, an omitted step's lines are struck, a
/// marked message's lines are marked; a first line says where the
/// refinement stands. A curation proposal's change being made on the
/// trajectory (`draft`) shows its dispositions in place of the
/// refinement's.
pub fn mark(
    lines: &mut Vec<Line>,
    steps: &[Step],
    refinement: Option<&Refinement>,
    marked: &BTreeSet<MessageId>,
    draft: Option<&CurationDraft>,
) {
    let Some(refinement) = refinement else {
        return;
    };
    let drafted: BTreeMap<u64, Disposition>;
    let effective = match draft {
        Some(draft) => {
            drafted = draft
                .dispositions
                .iter()
                .map(|(step, (d, _))| (*step, *d))
                .collect();
            &drafted
        }
        None => &refinement.effective,
    };
    let mut headed = BTreeSet::new();
    for line in lines.iter_mut() {
        let Some(step) = steps.iter().find(|s| s.index == line.step) else {
            continue;
        };
        let Some(id) = step_id(step) else {
            continue;
        };
        line.marked = refinement.message(id).is_ok_and(|m| marked.contains(&m));
        let Some(disposition) = effective.get(&id) else {
            continue;
        };
        if line.kind == LineKind::Header && headed.insert(line.step) {
            line.text = format!("{}  [{}]", line.text, disposition_word(*disposition));
        }
        if *disposition == Disposition::Omit {
            line.tone = Tone::Struck;
        }
    }
    let standing = match draft {
        Some(draft) => format!(
            "a draft of the curation proposal's change: {} dispositions; S, X, D and U change a \
             message, W writes it as your decision",
            draft.dispositions.len()
        ),
        None => standing(refinement, marked),
    };
    lines.insert(0, notice(standing, Tone::Dim));
}

/// Where the refinement stands, in one line.
fn standing(refinement: &Refinement, marked: &BTreeSet<MessageId>) -> String {
    let marks = marked
        .iter()
        .filter(|m| m.trace.to_string() == refinement.trace)
        .count();
    let state = match (&refinement.committed, refinement.committed_current) {
        (Some(id), true) => format!("committed as {}", short(id)),
        (Some(id), false) => format!("a draft since the commit {} (W commits it)", short(id)),
        (None, _) if refinement.effective.is_empty() => "original (no disposition)".into(),
        (None, _) => "a draft (W commits it)".into(),
    };
    format!(
        "refinement: {state}; {} dispositions, {marks} marked; P shows the projected record",
        refinement.effective.len()
    )
}

/// The first hex digits of `digest`, enough to tell revisions apart.
fn short(digest: &str) -> String {
    let hex = digest.split_once(':').map_or(digest, |(_, hex)| hex);
    hex.chars().take(12).collect()
}

fn count(value: Option<u64>) -> String {
    value.map_or_else(|| "not counted".to_owned(), |v| v.to_string())
}

fn tokens_line(tokens: Option<Tokens>, unavailable: Option<&str>) -> String {
    match tokens {
        Some(t) => format!(
            "tokens: original {}, projected {}, supervised {}, context {}",
            t.original,
            t.projected,
            count(t.supervised),
            count(t.context)
        ),
        None => format!(
            "tokens: not counted ({})",
            unavailable.unwrap_or("no reason was given")
        ),
    }
}

/// The step index of the recorded step `id`, for a line to select.
fn index_of(steps: &[Step], id: Option<u64>) -> Option<usize> {
    let id = id?;
    steps
        .iter()
        .find(|s| step_id(s) == Some(id))
        .map(|s| s.index)
}

/// The lines of the projected record of `refinement` at `width` cells: a
/// summary, then each message with its supervision, then the record line.
#[must_use]
pub fn projected(refinement: Option<&Slot<Refinement>>, steps: &[Step], width: u16) -> Vec<Line> {
    let refinement = match refinement {
        Some(Slot::Ready(r) | Slot::Stale(r, _)) => r,
        Some(Slot::Failed(why)) => {
            return vec![notice(
                format!("the refinement cannot be read: {why}"),
                Tone::Bad,
            )]
        }
        _ => {
            return vec![notice(
                format!("projecting the record {PENDING}"),
                Tone::Missing,
            )]
        }
    };
    let record = match &refinement.record {
        Ok(record) => record,
        Err(why) => {
            let mut out = vec![notice(format!("no record is projected: {why}"), Tone::Bad)];
            counterfactual_lines(refinement, width, &mut out);
            return out;
        }
    };
    let mut out = Vec::new();
    summary(refinement, record, width, &mut out);
    for m in &record.messages {
        let at = index_of(steps, m.step);
        let (step, kind) = at.map_or((usize::MAX, LineKind::Notice), |i| (i, LineKind::Header));
        let mask = if m.supervised {
            "supervised"
        } else {
            "context"
        };
        let decided = m
            .disposition
            .map(|d| format!("  [{}]", disposition_word(d)))
            .unwrap_or_default();
        let heading = format!(
            "#{} {}  {mask}  from {}{decided}",
            m.index, m.role, m.origin
        );
        let tone = if m.supervised {
            Tone::Good
        } else {
            Tone::Accent
        };
        push(&mut out, step, kind, 0, &heading, tone, width);
        let body = if at.is_some() {
            LineKind::Text
        } else {
            LineKind::Notice
        };
        if !m.content.trim().is_empty() {
            push(
                &mut out,
                step,
                body,
                TEXT_INDENT,
                m.content.trim_end(),
                Tone::Plain,
                width,
            );
        }
        for call in &m.calls {
            push(
                &mut out,
                step,
                body,
                BODY_INDENT,
                &format!("call {call}"),
                Tone::Dim,
                width,
            );
        }
    }
    out.push(notice(String::new(), Tone::Plain));
    out.push(notice(
        "record line, as the dataset writes it:".into(),
        Tone::Dim,
    ));
    push(
        &mut out,
        usize::MAX,
        LineKind::Notice,
        TEXT_INDENT,
        &record.line,
        Tone::Plain,
        width,
    );
    out
}

fn summary(refinement: &Refinement, record: &ProjectedRecord, width: u16, out: &mut Vec<Line>) {
    let mut say = |text: String, tone: Tone| {
        push(out, usize::MAX, LineKind::Notice, 0, &text, tone, width);
    };
    let what = match &record.derived {
        Some(id) => format!("the derived trajectory {}", short(id)),
        None => "the draft (dispositions not committed; edits show once committed)".into(),
    };
    say(
        format!(
            "projected record of {what}, under {} for {}",
            record.dataset, record.target
        ),
        Tone::Accent,
    );
    say(
        format!(
            "messages: {} of {} recorded, {} omitted, {} supervised, {} context",
            record.messages.len(),
            record.original_messages,
            record.omitted_messages,
            record.supervised_messages,
            record.context_messages
        ),
        Tone::Plain,
    );
    say(
        tokens_line(record.tokens, record.tokens_unavailable.as_deref()),
        if record.tokens.is_some() {
            Tone::Plain
        } else {
            Tone::Missing
        },
    );
    let mask: Vec<&str> = record
        .loss_mask
        .iter()
        .map(|s| if *s { "s" } else { "c" })
        .collect();
    say(
        format!(
            "loss mask by message (s supervised, c context): {}",
            mask.join(" ")
        ),
        Tone::Plain,
    );
    rendering(record, &mut say);
    let (evidence, tone) = match record.evidence.as_str() {
        "verified-derived" => (
            "verified by a replay the task's verifier passed",
            Tone::Good,
        ),
        "original" => ("the original recorded execution", Tone::Good),
        "invalid" => ("invalid", Tone::Bad),
        _ => ("unverified: it needs a replay (@ replays it)", Tone::Warn),
    };
    say(format!("evidence: {} ({evidence})", record.evidence), tone);
    if record.structural.is_empty() {
        say("structure: sound".into(), Tone::Good);
    }
    for problem in &record.structural {
        say(format!("structure: {problem}"), Tone::Bad);
    }
    if record.causal.is_empty() {
        say(
            "causal: nothing it changed altered what ran".into(),
            Tone::Dim,
        );
    }
    for finding in &record.causal {
        say(format!("causal: {finding}"), Tone::Warn);
    }
    for exclusion in &record.exclusions {
        say(
            format!("the dataset leaves it out: {exclusion}"),
            Tone::Warn,
        );
    }
    if !refinement.revisions.is_empty() {
        let shown: Vec<String> = refinement
            .revisions
            .iter()
            .map(|r| {
                if refinement.committed.as_ref() == Some(r) {
                    format!("{} (latest)", short(r))
                } else {
                    short(r)
                }
            })
            .collect();
        say(format!("revisions: {}", shown.join(", ")), Tone::Dim);
    }
    for replay in &refinement.replays {
        say(
            format!(
                "replay of {} in {}: {} ({})",
                short(&replay.derived),
                replay.run,
                if replay.passed { "passed" } else { "failed" },
                replay.detail
            ),
            if replay.passed { Tone::Good } else { Tone::Bad },
        );
    }
    counterfactual_lines(refinement, width, out);
    push(out, usize::MAX, LineKind::Notice, 0, "", Tone::Plain, width);
}

/// The trajectory's counterfactuals, each with its transformation, branch
/// point, run, evidence and what trains, and the proposals a model made.
fn counterfactual_lines(refinement: &Refinement, width: u16, out: &mut Vec<Line>) {
    let mut say = |text: String, tone: Tone| {
        push(out, usize::MAX, LineKind::Notice, 0, &text, tone, width);
    };
    for made in &refinement.counterfactuals {
        let at = made
            .branch_point
            .map(|s| format!(" at step {s}"))
            .unwrap_or_default();
        let (ran, tone) = match &made.run {
            Some((run, true)) => (format!("ran in {run}, passed"), Tone::Good),
            Some((run, false)) => (format!("ran in {run}, not passed"), Tone::Bad),
            None => ("not run yet".to_owned(), Tone::Dim),
        };
        let trains = made
            .trains
            .as_ref()
            .map(|t| format!("; trains {t}"))
            .unwrap_or_default();
        say(
            format!(
                "counterfactual {} {}{at}: {ran}; evidence {}{trains}",
                short(&made.id),
                made.transformation,
                made.evidence
            ),
            tone,
        );
    }
    for proposal in &refinement.proposals {
        say(
            format!("proposal {} by {}", short(&proposal.id), proposal.model),
            Tone::Accent,
        );
        for problem in &proposal.problems {
            say(format!("  refused: {problem}"), Tone::Bad);
        }
        for line in &proposal.transformations {
            say(format!("  {line}"), Tone::Plain);
        }
    }
}

/// The record as brain rendered it, each run of one loss-mask value on its
/// own line (`s` supervised, `c` context, its tokens, its text); or why it
/// was not rendered.
fn rendering(record: &ProjectedRecord, say: &mut impl FnMut(String, Tone)) {
    if let Some(why) = &record.template_unavailable {
        say(format!("per-token mask: {why}"), Tone::Dim);
    }
    for (index, runs) in record.rendered.iter().enumerate() {
        let count = |trained: bool| -> usize {
            runs.iter()
                .filter(|r| r.trained == trained)
                .map(|r| r.tokens)
                .sum()
        };
        let example = if record.rendered.len() > 1 {
            format!(" (example {})", index + 1)
        } else {
            String::new()
        };
        say(
            format!(
                "per-token mask from brain's chat template{example}: {} tokens, {} supervised",
                count(true) + count(false),
                count(true)
            ),
            Tone::Accent,
        );
        for run in runs {
            let (mark, tone) = if run.trained {
                ("s", Tone::Good)
            } else {
                ("c", Tone::Dim)
            };
            say(format!("  {mark} {}  {}", run.tokens, run.text), tone);
        }
    }
}
