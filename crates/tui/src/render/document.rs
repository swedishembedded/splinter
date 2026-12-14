// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements terminal forms that show a definition's
// fields beside its YAML and every problem at once, for its clients. If your
// team needs expertise in terminal user interfaces for research tooling, you
// can procure our services by sending an email to info@swedishembedded.com.

//! A document form drawn over the views: its fields beside its YAML, the
//! button that saves it, and below every problem of the last check or what
//! saving it makes.

use ratatui::text::Line;
use ratatui::widgets::Clear;
use ratatui::Frame;
use splinter_app::document::{DocCheck, DocFocus, DocumentForm};
use splinter_app::geometry::Area;
use splinter_app::project::cells::Tone;
use splinter_app::value::Slot;

use super::dialogs::{editor, heading, line};
use super::overlay::centred;
use super::{block, fit, rect};
use crate::hits::HitMap;

pub(super) fn form(
    frame: &mut Frame<'_>,
    form: &DocumentForm,
    read_only: bool,
    size: (u16, u16),
    hits: &mut HitMap,
) {
    let area = centred(size, size.0.saturating_sub(4), size.1.saturating_sub(2));
    hits.modal = Some(area);
    let title = if form.origin.is_empty() {
        format!(" {} (Tab moves, Esc closes) ", form.kind.title())
    } else {
        format!(
            " {} of {} (Tab moves, Esc closes) ",
            form.kind.title(),
            form.origin
        )
    };
    frame.render_widget(Clear, rect(area));
    frame.render_widget(block(Line::from(title), true), rect(area));
    let mut inner = area.inner();
    if form.kind.named() {
        let focused = form.focus == DocFocus::Name;
        let (text, tone) = heading(
            &format!(
                "Task id: {}{}  (ID, or COLLECTION:ID with the collection's file)",
                form.name,
                if focused { "_" } else { "" }
            ),
            focused,
        );
        line(frame, inner, inner.y, &text, tone, false);
        inner.y += 2;
        inner.height = inner.height.saturating_sub(2);
    }
    let below = (inner.height / 3)
        .max(3)
        .min(inner.height.saturating_sub(4));
    let top = inner.height.saturating_sub(below + 1);
    let half = inner.width / 2;
    fields(
        frame,
        form,
        Area {
            width: half.saturating_sub(1),
            height: top,
            ..inner
        },
    );
    editor(
        frame,
        &form.editor,
        "Document",
        form.focus == DocFocus::Document,
        Area {
            x: inner.x + half + 1,
            width: inner.width.saturating_sub(half + 1),
            height: top,
            ..inner
        },
        hits,
    );
    let submit = if read_only {
        format!("{} - refused: read-only session", form.kind.submit())
    } else {
        form.kind.submit().to_owned()
    };
    let (text, tone) = heading(&submit, form.focus == DocFocus::Submit);
    line(
        frame,
        inner,
        inner.y + top,
        &text,
        tone,
        form.focus == DocFocus::Submit,
    );
    checked(
        frame,
        form,
        Area {
            y: inner.y + top + 1,
            height: below,
            ..inner
        },
    );
}

fn fields(frame: &mut Frame<'_>, form: &DocumentForm, area: Area) {
    let mut y = area.y;
    let (text, tone) = heading("Fields (Enter edits)", form.focus == DocFocus::Fields);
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
    for (i, field) in fields.iter().enumerate() {
        let selected = i == form.field && form.focus == DocFocus::Fields;
        let value = match (&form.editing, selected) {
            (Some(text), true) => format!("{text}_"),
            _ => form
                .value_of(field)
                .unwrap_or_else(|| "(not set)".to_owned()),
        };
        let text = format!("  {}: {} = {value}", field.name(), field.type_name);
        line(frame, area, y, &text, Tone::Plain, selected);
        y += 1;
    }
    // What the selected field means.
    if let Some(field) = form.selected_field() {
        line(
            frame,
            area,
            y + 1,
            &format!("  {}", field.about),
            Tone::Dim,
            false,
        );
    }
}

fn checked(frame: &mut Frame<'_>, form: &DocumentForm, area: Area) {
    let width = usize::from(area.width);
    let mut lines: Vec<(String, Tone)> = match &form.check {
        DocCheck::Pending => vec![("checking...".into(), Tone::Dim)],
        DocCheck::Problems(problems) => {
            let mut lines = vec![(format!("{} problem(s):", problems.len()), Tone::Bad)];
            lines.extend(problems.iter().map(|p| (format!("  {p}"), Tone::Bad)));
            lines
        }
        DocCheck::Valid(preview) => {
            let mut lines = vec![("valid; saving it makes:".to_owned(), Tone::Good)];
            lines.extend(preview.iter().map(|p| (format!("  {p}"), Tone::Plain)));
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
