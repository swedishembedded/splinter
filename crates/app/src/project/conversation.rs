// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements trace viewers that make an agent's
// conversation, tool calls and results readable at any length, for its
// clients. If your team needs expertise in agent observability, you can
// procure our services by sending an email to info@swedishembedded.com.

//! A conversation as the lines a pane of a given width draws: a chat (who
//! spoke, what they said, their reasoning, each tool call folded or
//! unfolded with its arguments and result), or every step as recorded
//! (JSON) or as YAML. Only the lines in the viewport are drawn, so a long
//! transcript costs its visible part.

use std::collections::BTreeSet;

use unicode_width::{UnicodeWidthChar, UnicodeWidthStr};

use super::cells::{Tone, PENDING};
use crate::model::{Conversation, RecordLink, Role, Step};
use crate::state::RawMode;

/// What a line is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LineKind {
    /// A step's heading: who and which step.
    Header,
    /// What the step says.
    Text,
    /// The reasoning recorded with it.
    Reasoning,
    /// A tool call's heading, with its fold marker.
    Call {
        /// The call within the step.
        call: usize,
        /// Whether its arguments and result are shown.
        unfolded: bool,
    },
    /// A tool call's arguments or result.
    CallBody,
    /// A line of the step as recorded.
    Raw,
    /// Between steps.
    Blank,
    /// Not a step: a pending or failed read.
    Notice,
}

/// One drawn line.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Line {
    /// The step it belongs to.
    pub step: usize,
    /// What it is.
    pub kind: LineKind,
    /// Cells left empty before it (a fold marker is drawn in the last two).
    pub indent: u16,
    /// What it says (fits the width after the indent).
    pub text: String,
    /// How it is drawn.
    pub tone: Tone,
    /// Whether its message is marked for an action on several at once.
    pub marked: bool,
}

pub(crate) const TEXT_INDENT: u16 = 2;
pub(crate) const BODY_INDENT: u16 = 6;

/// Marks the heading of each step a record's supervised message renders:
/// `supervised in DATASET SPLIT#LINE`, drawn as a success.
pub fn mark_supervised(lines: &mut [Line], steps: &[Step], records: &[RecordLink]) {
    let mut marked = BTreeSet::new();
    for line in lines.iter_mut().filter(|l| l.kind == LineKind::Header) {
        // A heading wrapped over lines is marked on its first.
        if !marked.insert(line.step) {
            continue;
        }
        let Some(step) = steps.iter().find(|s| s.index == line.step) else {
            continue;
        };
        let became: Vec<String> = records
            .iter()
            .filter(|r| r.steps.iter().any(|id| id.to_string() == step.id))
            .map(|r| format!("{} {}#{}", r.dataset, r.split.as_str(), r.line))
            .collect();
        if !became.is_empty() {
            line.text = format!("{}  supervised in {}", line.text, became.join(", "));
            line.tone = Tone::Good;
        }
    }
}

/// The lines of `conversation` at `width` cells.
#[must_use]
pub fn lines(
    conversation: Option<&Conversation>,
    raw: RawMode,
    unfolded: &BTreeSet<(usize, usize)>,
    width: u16,
) -> Vec<Line> {
    let Some(conversation) = conversation else {
        return vec![notice(
            format!("reading the trajectory {PENDING}"),
            Tone::Missing,
        )];
    };
    let mut out = Vec::new();
    for step in &conversation.steps {
        match raw {
            RawMode::Chat => chat(step, unfolded, width, &mut out),
            RawMode::Json | RawMode::Yaml => {
                push(
                    &mut out,
                    step.index,
                    LineKind::Header,
                    0,
                    &header(step),
                    Tone::Accent,
                    width,
                );
                let text = if raw == RawMode::Json {
                    &step.raw_json
                } else {
                    &step.raw_yaml
                };
                push(
                    &mut out,
                    step.index,
                    LineKind::Raw,
                    TEXT_INDENT,
                    text,
                    Tone::Plain,
                    width,
                );
            }
        }
        out.push(Line {
            step: step.index,
            kind: LineKind::Blank,
            indent: 0,
            text: String::new(),
            tone: Tone::Plain,
            marked: false,
        });
    }
    if let Some(error) = &conversation.error {
        out.push(notice(
            format!("the trajectory cannot be read: {error}"),
            Tone::Bad,
        ));
    } else if !conversation.complete() {
        let total = conversation
            .total
            .map_or_else(|| "?".to_owned(), |t| t.to_string());
        out.push(notice(
            format!(
                "{} of {total} steps read {PENDING}",
                conversation.steps.len()
            ),
            Tone::Missing,
        ));
    }
    out
}

pub(crate) fn notice(text: String, tone: Tone) -> Line {
    Line {
        step: usize::MAX,
        kind: LineKind::Notice,
        indent: 0,
        text,
        tone,
        marked: false,
    }
}

fn role_word(role: &Role) -> &str {
    match role {
        Role::User => "user",
        Role::Agent => "agent",
        Role::System => "system",
        Role::Other(s) => s,
    }
}

fn header(step: &Step) -> String {
    let who = if step.intervention.is_some() {
        "person's intervention"
    } else {
        role_word(&step.role)
    };
    let mut text = format!("{who} - step {}", step.id);
    if let Some(model) = &step.model {
        text.push_str(&format!(" ({model})"));
    }
    if let Some(how) = &step.intervention {
        text.push_str(&format!(" - {how}"));
    } else if let Some(at) = &step.after_intervention {
        text.push_str(&format!(" - after the intervention at step {at}"));
    }
    text
}

fn chat(step: &Step, unfolded: &BTreeSet<(usize, usize)>, width: u16, out: &mut Vec<Line>) {
    let tone = match step.role {
        _ if step.intervention.is_some() => Tone::Warn,
        Role::User => Tone::Accent,
        Role::Agent => Tone::Good,
        Role::System | Role::Other(_) => Tone::Warn,
    };
    push(
        out,
        step.index,
        LineKind::Header,
        0,
        &header(step),
        tone,
        width,
    );
    if let Some(reasoning) = &step.reasoning {
        push(
            out,
            step.index,
            LineKind::Reasoning,
            TEXT_INDENT,
            reasoning,
            Tone::Dim,
            width,
        );
    }
    if !step.text.trim().is_empty() {
        push(
            out,
            step.index,
            LineKind::Text,
            TEXT_INDENT,
            step.text.trim_end(),
            Tone::Plain,
            width,
        );
    }
    for (i, call) in step.calls.iter().enumerate() {
        let open = unfolded.contains(&(step.index, i));
        let kind = LineKind::Call {
            call: i,
            unfolded: open,
        };
        let title = format!("tool {} ({})", call.name, call.id);
        push(
            out,
            step.index,
            kind,
            TEXT_INDENT + 2,
            &title,
            Tone::Accent,
            width,
        );
        if open {
            push(
                out,
                step.index,
                LineKind::CallBody,
                BODY_INDENT - 2,
                "arguments:",
                Tone::Dim,
                width,
            );
            push(
                out,
                step.index,
                LineKind::CallBody,
                BODY_INDENT,
                &call.arguments,
                Tone::Plain,
                width,
            );
            let result = call.result.as_deref().unwrap_or("(no result recorded)");
            push(
                out,
                step.index,
                LineKind::CallBody,
                BODY_INDENT - 2,
                "result:",
                Tone::Dim,
                width,
            );
            push(
                out,
                step.index,
                LineKind::CallBody,
                BODY_INDENT,
                result,
                Tone::Plain,
                width,
            );
        }
    }
}

pub(crate) fn push(
    out: &mut Vec<Line>,
    step: usize,
    kind: LineKind,
    indent: u16,
    text: &str,
    tone: Tone,
    width: u16,
) {
    let room = usize::from(width.saturating_sub(indent)).max(1);
    for line in text.split('\n') {
        for piece in wrap(line, room) {
            out.push(Line {
                step,
                kind,
                indent,
                text: piece,
                tone,
                marked: false,
            });
            // A wrapped call heading continues as plain body lines.
            if matches!(kind, LineKind::Call { .. }) {
                return;
            }
        }
    }
}

/// `text` broken into lines of at most `width` cells, at spaces where it
/// can be, inside a word where a word is wider than a line.
#[must_use]
pub fn wrap(text: &str, width: usize) -> Vec<String> {
    let width = width.max(1);
    if text.width() <= width {
        return vec![text.to_owned()];
    }
    let mut lines = Vec::new();
    let mut line = String::new();
    let mut used = 0;
    for word in text.split_inclusive(' ') {
        let w = word.width();
        if used + w.saturating_sub(usize::from(word.ends_with(' '))) > width && used > 0 {
            lines.push(line.trim_end().to_owned());
            line.clear();
            used = 0;
        }
        if w > width {
            for c in word.chars() {
                // A character wider than the whole line is shown as one
                // replacement character rather than overflow it.
                let (c, cw) = match c.width().unwrap_or(0) {
                    w if w > width => ('\u{fffd}', 1),
                    w => (c, w),
                };
                if used + cw > width {
                    lines.push(std::mem::take(&mut line));
                    used = 0;
                }
                line.push(c);
                used += cw;
            }
        } else {
            line.push_str(word);
            used += w;
        }
    }
    if !line.trim_end().is_empty() || lines.is_empty() {
        lines.push(line.trim_end().to_owned());
    }
    lines
}

/// The first line of each step, by step index.
#[must_use]
pub fn step_starts(lines: &[Line]) -> Vec<(usize, usize)> {
    let mut starts = Vec::new();
    for (i, line) in lines.iter().enumerate() {
        if line.kind == LineKind::Header && starts.last().is_none_or(|(s, _)| *s != line.step) {
            starts.push((line.step, i));
        }
    }
    starts
}
