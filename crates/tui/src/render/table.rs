// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! A table drawn by viewport: the columns that fit the width by priority,
//! a clickable header that shows the sort, and only the rows on screen.

use ratatui::text::{Line, Span};
use ratatui::widgets::Paragraph;
use ratatui::Frame;
use splinter_app::geometry::{self, Area};
use splinter_app::ids::{Pane, RowId};
use splinter_app::input::Hit;
use splinter_app::project::cells::Cell;
use splinter_app::project::{self, Column};
use splinter_app::state::PaneState;

use super::{block, pad, rect};
use crate::glyphs;
use crate::hits::HitMap;
use crate::theme;

/// What one table draws.
pub(crate) struct Table<'r, T> {
    /// The pane it fills.
    pub pane: Pane,
    /// Its columns.
    pub columns: &'static [Column],
    /// Every row, in order (only those on screen are drawn).
    pub rows: &'r [T],
    /// A row's identity.
    pub id: &'r dyn Fn(&T) -> RowId,
    /// A row's cell in a column drawn `width` cells wide.
    pub cell: &'r dyn Fn(&T, &str, u16) -> Cell,
    /// What the pane shows when it has no rows.
    pub empty: Option<Cell>,
}

/// Draws `table` into `area` with `title`.
pub(crate) fn draw<T>(
    frame: &mut Frame<'_>,
    table: &Table<'_, T>,
    title: Line<'static>,
    area: Area,
    state: &PaneState,
    focused: bool,
    hits: &mut HitMap,
) {
    frame.render_widget(block(title, focused), rect(area));
    let inner = area.inner();
    if inner.width == 0 || inner.height == 0 {
        return;
    }
    let fitted = project::fit(table.columns, inner.width);
    let mut x = inner.x;
    let mut header = Vec::new();
    for (i, (column, width)) in fitted.iter().enumerate() {
        if i > 0 {
            header.push(Span::raw(" "));
            x += 1;
        }
        let marker = match state.sort {
            Some(s) if s.column == column.id && s.descending => glyphs::DESCENDING,
            Some(s) if s.column == column.id => glyphs::ASCENDING,
            _ => "",
        };
        let label = format!("{}{marker}", column.title);
        header.push(Span::styled(
            pad(&label, usize::from(*width)),
            theme::header(),
        ));
        hits.push(
            Area {
                x,
                y: inner.y,
                width: *width,
                height: 1,
            },
            Hit::Header {
                pane: table.pane,
                column: column.id,
            },
        );
        x += width;
    }
    frame.render_widget(
        Paragraph::new(Line::from(header)),
        rect(Area { height: 1, ..inner }),
    );
    let rows = geometry::rows_area(table.pane, area);
    if table.rows.is_empty() {
        if let Some(empty) = &table.empty {
            let line = Line::from(Span::styled(
                pad(&empty.text, usize::from(rows.width)),
                theme::tone(empty.tone),
            ));
            frame.render_widget(Paragraph::new(line), rect(Area { height: 1, ..rows }));
        }
        return;
    }
    for line in 0..rows.height {
        let index = state.offset + usize::from(line);
        let Some(row) = table.rows.get(index) else {
            break;
        };
        let id = (table.id)(row);
        let selected = state.selected.as_ref() == Some(&id);
        let mut spans = Vec::new();
        for (i, (column, width)) in fitted.iter().enumerate() {
            if i > 0 {
                spans.push(Span::raw(" "));
            }
            let cell = (table.cell)(row, column.id, *width);
            spans.push(Span::styled(
                pad(&cell.text, usize::from(*width)),
                theme::tone(cell.tone),
            ));
        }
        let at = Area {
            y: rows.y + line,
            height: 1,
            ..rows
        };
        let mut paragraph = Paragraph::new(Line::from(spans));
        if selected {
            paragraph = paragraph.style(theme::selected(focused));
        }
        frame.render_widget(paragraph, rect(at));
        hits.push(
            at,
            Hit::Row {
                pane: table.pane,
                row: id,
            },
        );
    }
}
