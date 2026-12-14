// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! What is drawn over the views while the workbench acts on the project:
//! the new-run form (its fields beside the bindings document, the run's
//! directory, and below the problems or the plan of the last check), a
//! question that waits for a yes, and a result read whole.

use ratatui::text::{Line, Span};
use ratatui::widgets::{Clear, Paragraph};
use ratatui::Frame;
use splinter_app::editor::TextEditor;
use splinter_app::form::{default_of, Check, FormFocus, Purpose, RunForm};
use splinter_app::geometry::Area;
use splinter_app::input::Hit;
use splinter_app::project::cells::Tone;
use splinter_app::state::{Confirm, Report};
use splinter_app::value::Slot;

use super::overlay::centred;
use super::{block, fit, pad, rect};
use crate::hits::HitMap;
use crate::theme;

/// One line of `text` in `tone` at row `y` of `area`, cut to fit.
pub(super) fn line(
    frame: &mut Frame<'_>,
    area: Area,
    y: u16,
    text: &str,
    tone: Tone,
    selected: bool,
) {
    if y >= area.y + area.height {
        return;
    }
    let at = Area {
        y,
        height: 1,
        ..area
    };
    let mut paragraph = Paragraph::new(Span::styled(
        pad(text, usize::from(area.width)),
        theme::tone(tone),
    ));
    if selected {
        paragraph = paragraph.style(theme::selected(true));
    }
    frame.render_widget(paragraph, rect(at));
}

/// A heading that shows whether its part has the keys.
pub(super) fn heading(name: &str, focused: bool) -> (String, Tone) {
    let marker = if focused { ">" } else { " " };
    (
        format!("{marker} {name}"),
        if focused { Tone::Accent } else { Tone::Dim },
    )
}

pub(super) fn form(frame: &mut Frame<'_>, form: &RunForm, size: (u16, u16), hits: &mut HitMap) {
    let area = centred(size, size.0.saturating_sub(4), size.1.saturating_sub(2));
    hits.modal = Some(area);
    let title = match &form.purpose {
        Purpose::New => " New run (Tab moves, Esc closes) ".to_owned(),
        Purpose::Fork(run) => format!(" Fork {} (Tab moves, Esc closes) ", run.0),
    };
    frame.render_widget(Clear, rect(area));
    frame.render_widget(block(Line::from(title), true), rect(area));
    let inner = area.inner();
    let below = (inner.height / 3)
        .max(4)
        .min(inner.height.saturating_sub(6));
    let top = inner.height.saturating_sub(below + 3);
    let half = inner.width / 2;
    let left = Area {
        width: half.saturating_sub(1),
        height: top,
        ..inner
    };
    let right = Area {
        x: inner.x + half + 1,
        width: inner.width.saturating_sub(half + 1),
        height: top,
        ..inner
    };
    fields(frame, form, left);
    document(frame, form, right, hits);
    let footer = Area {
        y: inner.y + top,
        height: 3,
        ..inner
    };
    controls(frame, form, footer);
    let check = Area {
        y: inner.y + top + 3,
        height: below,
        ..inner
    };
    checked(frame, form, check);
}

fn fields(frame: &mut Frame<'_>, form: &RunForm, area: Area) {
    let mut y = area.y;
    let (text, tone) = heading("Recipe (j/k chooses)", form.focus == FormFocus::Recipe);
    line(frame, area, y, &text, tone, false);
    y += 1;
    let recipe = match &form.recipes {
        Slot::Pending => "...".to_owned(),
        Slot::Failed(e) | Slot::Stale(_, e) if form.chosen().is_none() => e.clone(),
        _ => form.chosen().map_or_else(
            || "the project has no recipe".to_owned(),
            |r| match &r.name {
                Some(name) => format!("{} ({name})", r.path),
                None => r.path.clone(),
            },
        ),
    };
    line(frame, area, y, &format!("  {recipe}"), Tone::Plain, false);
    y += 2;
    let (text, tone) = heading("Fields (Enter edits)", form.focus == FormFocus::Fields);
    line(frame, area, y, &text, tone, false);
    y += 1;
    let fields = match &form.fields {
        Slot::Ready(f) | Slot::Stale(f, _) => f,
        Slot::Pending => {
            line(frame, area, y, "  ...", Tone::Dim, false);
            return;
        }
        Slot::Failed(e) => {
            line(frame, area, y, &format!("  {e}"), Tone::Bad, false);
            return;
        }
    };
    if fields.is_empty() {
        line(
            frame,
            area,
            y,
            "  the recipe leaves nothing to bind",
            Tone::Dim,
            false,
        );
    }
    for (i, field) in fields.iter().enumerate() {
        let selected = i == form.field && form.focus == FormFocus::Fields;
        let value = match (&form.editing, selected) {
            (Some(text), true) => format!("{text}_"),
            _ => form
                .value_of(field)
                .unwrap_or_else(|| match default_of(field) {
                    Some(d) => format!("{d} (default)"),
                    None if field.required => "(required)".into(),
                    None => "(unbound)".into(),
                }),
        };
        let text = format!(
            "  {}.{}: {} = {value}",
            field.kind.section(),
            field.name,
            field.type_name
        );
        let tone = if field.required && form.value_of(field).is_none() {
            Tone::Warn
        } else {
            Tone::Plain
        };
        line(frame, area, y, &text, tone, selected);
        y += 1;
    }
    // What the selected field means.
    if let Some(field) = fields.get(form.field) {
        y += 1;
        if let Some(about) = &field.description {
            line(frame, area, y, &format!("  {about}"), Tone::Dim, false);
            y += 1;
        }
        if !field.allowed.is_empty() {
            let allowed: Vec<String> = field.allowed.iter().map(ToString::to_string).collect();
            line(
                frame,
                area,
                y,
                &format!("  one of: {}", allowed.join(", ")),
                Tone::Dim,
                false,
            );
            y += 1;
        }
        if !field.used_by.is_empty() {
            line(
                frame,
                area,
                y,
                &format!("  used by {}", field.used_by.join(", ")),
                Tone::Dim,
                false,
            );
        }
    }
}

fn document(frame: &mut Frame<'_>, form: &RunForm, area: Area, hits: &mut HitMap) {
    editor(
        frame,
        &form.editor,
        "Bindings",
        form.focus == FormFocus::Document,
        area,
        hits,
    );
}

/// A document's text under a heading naming it and the keys that edit it:
/// the cursor and the selection drawn, every cell a character takes a place
/// the mouse can put the cursor.
pub(super) fn editor(
    frame: &mut Frame<'_>,
    editor: &TextEditor,
    name: &str,
    focused: bool,
    area: Area,
    hits: &mut HitMap,
) {
    let (text, tone) = heading(
        &format!("{name} (typed here; S-arrows select, C-x C-c C-v, C-z undo, C-y redo)"),
        focused,
    );
    line(frame, area, area.y, &text, tone, false);
    let body = Area {
        y: area.y + 1,
        height: area.height.saturating_sub(1),
        ..area
    };
    let cursor = editor.cursor();
    let selection = editor.selection();
    let skip = cursor
        .0
        .saturating_sub(usize::from(body.height).saturating_sub(1));
    // The text starts two cells in, past the margin.
    let left = body.x + 2;
    let width = usize::from(body.width.saturating_sub(2));
    for (i, text) in editor
        .lines()
        .iter()
        .enumerate()
        .skip(skip)
        .take(usize::from(body.height))
    {
        let y = body.y + (i - skip) as u16;
        let chars: Vec<char> = text.chars().collect();
        let selected = |c: usize| selection.is_some_and(|(from, to)| (i, c) >= from && (i, c) < to);
        let mut spans = vec![Span::raw("  ")];
        let mut drawn = 0;
        let mut x = left;
        for (c, ch) in chars.iter().enumerate() {
            let w = unicode_width::UnicodeWidthChar::width(*ch).unwrap_or(0);
            if drawn + w > width {
                break;
            }
            let style = if selected(c) {
                theme::selected(true)
            } else {
                theme::tone(Tone::Plain)
            };
            spans.push(Span::styled(ch.to_string(), style));
            // Each cell a character takes is a place to click or drag to.
            for _ in 0..w {
                hits.push(
                    Area {
                        x,
                        y,
                        width: 1,
                        height: 1,
                    },
                    Hit::Text { line: i, column: c },
                );
                x += 1;
            }
            drawn += w;
        }
        // A line ended inside the selection shows its end selected.
        if selected(chars.len()) && drawn < width {
            spans.push(Span::styled(" ", theme::selected(true)));
        }
        frame.render_widget(
            Paragraph::new(Line::from(spans)),
            rect(Area {
                y,
                height: 1,
                ..body
            }),
        );
        // Past its end, a press lands at the end of the line.
        let rest = (body.x + body.width).saturating_sub(x);
        hits.push(
            Area {
                x,
                y,
                width: rest,
                height: 1,
            },
            Hit::Text {
                line: i,
                column: chars.len(),
            },
        );
        if focused && i == cursor.0 {
            let column: usize = chars
                .iter()
                .take(cursor.1)
                .map(|c| unicode_width::UnicodeWidthChar::width(*c).unwrap_or(0))
                .sum();
            let at = left + column as u16;
            if at < body.x + body.width {
                frame.set_cursor_position((at, y));
            }
        }
    }
}

fn controls(frame: &mut Frame<'_>, form: &RunForm, area: Area) {
    let (text, tone) = heading("Run directory", form.focus == FormFocus::Out);
    line(
        frame,
        area,
        area.y,
        &format!("{text}: {}", form.out),
        tone,
        false,
    );
    let save = match form.save_path() {
        Some(path) => format!(
            "[{}] write the bindings to {path} first (Space)",
            if form.save { "x" } else { " " }
        ),
        None => "[ ] write the bindings into the project first".to_owned(),
    };
    let (text, tone) = heading(&save, form.focus == FormFocus::Save);
    line(frame, area, area.y + 1, &text, tone, false);
    let what = match form.purpose {
        Purpose::New => "Start it as a detached job (Enter)",
        Purpose::Fork(_) => "Fork it as a detached job (Enter)",
    };
    let (text, tone) = heading(what, form.focus == FormFocus::Start);
    line(
        frame,
        area,
        area.y + 2,
        &text,
        tone,
        form.focus == FormFocus::Start,
    );
}

fn checked(frame: &mut Frame<'_>, form: &RunForm, area: Area) {
    let width = usize::from(area.width);
    let mut lines: Vec<(String, Tone)> = match &form.check {
        Check::Pending => vec![("checking as `splinter validate` does...".into(), Tone::Dim)],
        Check::Problems(problems) => {
            let mut lines = vec![(
                format!(
                    "{} problem(s), as `splinter validate` says:",
                    problems.len()
                ),
                Tone::Bad,
            )];
            lines.extend(problems.iter().map(|p| (format!("  {p}"), Tone::Bad)));
            lines
        }
        Check::Valid(plan) => {
            let mut lines = vec![(
                format!("valid; the run computes {} stages:", plan.len()),
                Tone::Good,
            )];
            lines.extend(plan.iter().map(|stage| {
                let mut from: Vec<String> = stage.inputs.values().flatten().cloned().collect();
                from.extend(stage.after.iter().map(|a| format!("after {a}")));
                let from = if from.is_empty() {
                    String::new()
                } else {
                    format!(" <- {}", from.join(", "))
                };
                let each = stage
                    .foreach
                    .as_ref()
                    .map_or_else(String::new, |f| format!(" per item of {f}"));
                (
                    format!("  {} {}{each}{from}", stage.key, stage.operation),
                    Tone::Plain,
                )
            }));
            lines
        }
    };
    lines.truncate(usize::from(area.height));
    for (i, (text, tone)) in lines.into_iter().enumerate() {
        line(
            frame,
            area,
            area.y + i as u16,
            &fit(&text, width),
            tone,
            false,
        );
    }
}

pub(super) fn confirm(
    frame: &mut Frame<'_>,
    confirm: &Confirm,
    size: (u16, u16),
    hits: &mut HitMap,
) {
    let widest = confirm
        .lines
        .iter()
        .map(String::len)
        .chain([confirm.title.len()])
        .max()
        .unwrap_or(0);
    let area = centred(
        size,
        (widest as u16 + 6).max(40),
        confirm.lines.len() as u16 + 4,
    );
    hits.modal = Some(area);
    frame.render_widget(Clear, rect(area));
    frame.render_widget(
        block(Line::from(format!(" {} ", confirm.title)), true),
        rect(area),
    );
    let inner = area.inner();
    for (i, text) in confirm.lines.iter().enumerate() {
        line(
            frame,
            inner,
            inner.y + 1 + i as u16,
            &format!(" {text}"),
            Tone::Plain,
            false,
        );
    }
}

pub(super) fn report(frame: &mut Frame<'_>, report: &Report, size: (u16, u16), hits: &mut HitMap) {
    let area = centred(size, 90, size.1.saturating_sub(6));
    hits.modal = Some(area);
    frame.render_widget(Clear, rect(area));
    frame.render_widget(
        block(Line::from(format!(" {} (q closes) ", report.title)), true),
        rect(area),
    );
    let inner = area.inner();
    let tone = if report.failed { Tone::Bad } else { Tone::Good };
    let skip = report
        .scroll
        .min(report.lines.len().saturating_sub(usize::from(inner.height)));
    for (i, text) in report
        .lines
        .iter()
        .skip(skip)
        .take(usize::from(inner.height))
        .enumerate()
    {
        line(
            frame,
            inner,
            inner.y + i as u16,
            &format!(" {text}"),
            tone,
            false,
        );
    }
}
