// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements terminal interfaces whose drawing, paging
// and mouse handling agree on every cell, for its clients. If your team
// needs expertise in terminal layout, you can procure our services by
// sending an email to info@swedishembedded.com.

//! Where each pane is, from the terminal's size and the splitters alone.
//!
//! The renderer draws into these areas and the reducer pages by them, so a
//! page down moves exactly as many rows as are drawn.

use crate::ids::{Pane, SplitId, View};

/// The narrowest terminal the views are drawn in.
pub const MIN_WIDTH: u16 = 40;
/// The shortest.
pub const MIN_HEIGHT: u16 = 10;
/// The fewest cells a pane is squeezed to by a splitter.
const MIN_PANE: u16 = 4;

/// A rectangle of cells.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Area {
    /// Left column.
    pub x: u16,
    /// Top row.
    pub y: u16,
    /// Columns.
    pub width: u16,
    /// Rows.
    pub height: u16,
}

impl Area {
    /// The area inside a one-cell border.
    #[must_use]
    pub fn inner(self) -> Area {
        Area {
            x: self.x.saturating_add(1),
            y: self.y.saturating_add(1),
            width: self.width.saturating_sub(2),
            height: self.height.saturating_sub(2),
        }
    }

    /// Whether the cell is inside.
    #[must_use]
    pub fn contains(self, x: u16, y: u16) -> bool {
        x >= self.x
            && y >= self.y
            && x < self.x.saturating_add(self.width)
            && y < self.y.saturating_add(self.height)
    }
}

/// How the panes of a split are stacked.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Axis {
    /// Side by side: the border moves left and right.
    Horizontal,
    /// One above the other: the border moves up and down.
    Vertical,
}

/// A draggable border, as laid out.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Splitter {
    /// Which.
    pub id: SplitId,
    /// How its panes are stacked.
    pub axis: Axis,
    /// The cells that grab it: the first pane's last line and the second
    /// pane's first line.
    pub line: Area,
    /// Where the layout it divides starts, along the axis.
    pub start: u16,
    /// How long that layout is.
    pub len: u16,
}

impl Splitter {
    /// The position, in thousandths of the layout, that puts the second
    /// pane's start at `boundary` (clamped so neither pane vanishes).
    #[must_use]
    pub fn permille_at(&self, boundary: i32) -> u16 {
        let len = i32::from(self.len.max(1));
        let offset = (boundary - i32::from(self.start)).clamp(0, len);
        clamp_permille(((offset * 1000 + len / 2) / len) as u16)
    }
}

/// A splitter position kept away from either edge.
#[must_use]
pub fn clamp_permille(permille: u16) -> u16 {
    permille.clamp(100, 900)
}

/// Whether the terminal is too small to draw the views in.
#[must_use]
pub fn too_small(size: (u16, u16)) -> bool {
    size.0 < MIN_WIDTH || size.1 < MIN_HEIGHT
}

/// The header row.
#[must_use]
pub fn header(size: (u16, u16)) -> Area {
    Area {
        x: 0,
        y: 0,
        width: size.0,
        height: 1,
    }
}

/// The status row.
#[must_use]
pub fn status(size: (u16, u16)) -> Area {
    Area {
        x: 0,
        y: size.1.saturating_sub(1),
        width: size.0,
        height: 1,
    }
}

/// Between the header and the status row.
#[must_use]
pub fn body(size: (u16, u16)) -> Area {
    Area {
        x: 0,
        y: 1,
        width: size.0,
        height: size.1.saturating_sub(2),
    }
}

/// Where the boundary of a split falls along a layout of `len` cells.
fn cut(len: u16, permille: u16) -> u16 {
    let at = (u32::from(len) * u32::from(clamp_permille(permille)) + 500) / 1000;
    // Neither pane is squeezed below its least, nor past half when the
    // layout is too short for both to have it.
    let least = MIN_PANE.min(len / 2);
    (at as u16).clamp(least, len - least)
}

/// The panes of `view`, with their areas (borders included).
#[must_use]
pub fn panes(view: View, size: (u16, u16), split: impl Fn(SplitId) -> u16) -> Vec<(Pane, Area)> {
    let body = body(size);
    match view {
        View::Runs => {
            let left = cut(body.width, split(SplitId::Runs));
            vec![
                (
                    Pane::Runs,
                    Area {
                        width: left,
                        ..body
                    },
                ),
                (
                    Pane::Stages,
                    Area {
                        x: body.x + left,
                        width: body.width - left,
                        ..body
                    },
                ),
            ]
        }
        View::Trials => stacked(body, split(SplitId::Trials), Pane::Trials, Pane::Preview),
        View::Conversation => vec![(Pane::Conversation, body)],
        View::Events => vec![(Pane::Events, body)],
        View::Trajectories => vec![(Pane::Trajectories, body)],
        View::Training => stacked(body, split(SplitId::Training), Pane::Series, Pane::Plot),
        View::Overview => {
            let (next, rest) = overview_top(body);
            let mut panes = vec![(Pane::Next, next)];
            panes.extend(stacked(
                rest,
                split(SplitId::Overview),
                Pane::Verdicts,
                Pane::Findings,
            ));
            panes
        }
        View::Evaluations => stacked(
            body,
            split(SplitId::Evaluations),
            Pane::Evaluations,
            Pane::Evaluation,
        ),
        View::Models => stacked(body, split(SplitId::Models), Pane::Models, Pane::Lineage),
        View::Jobs => stacked(body, split(SplitId::Jobs), Pane::Jobs, Pane::Job),
        View::Tasks => {
            let mut panes = stacked(body, split(SplitId::Tasks), Pane::Tasks, Pane::TaskAttempts);
            // The lower half side by side: the attempts, then the proposed
            // tasks.
            if let Some((_, lower)) = panes.pop() {
                let left = lower.width / 2;
                panes.push((
                    Pane::TaskAttempts,
                    Area {
                        width: left,
                        ..lower
                    },
                ));
                panes.push((
                    Pane::Proposals,
                    Area {
                        x: lower.x + left,
                        width: lower.width - left,
                        ..lower
                    },
                ));
            }
            panes
        }
        View::Capabilities => stacked(
            body,
            split(SplitId::Capabilities),
            Pane::Capabilities,
            Pane::Evidence,
        ),
        View::Attempts => stacked(body, split(SplitId::Attempts), Pane::Attempts, Pane::Live),
        View::Curation => {
            let mut panes = stacked(body, split(SplitId::Curation), Pane::Queue, Pane::Curated);
            // The upper half side by side: the policies, then the queue.
            if let Some((_, upper)) = panes.first().copied() {
                let left = upper.width / 3;
                panes[0] = (
                    Pane::Queue,
                    Area {
                        x: upper.x + left,
                        width: upper.width - left,
                        ..upper
                    },
                );
                panes.push((
                    Pane::Policies,
                    Area {
                        width: left,
                        ..upper
                    },
                ));
            }
            panes
        }
        View::Datasets => {
            let mut panes = stacked(
                body,
                split(SplitId::Datasets),
                Pane::Datasets,
                Pane::Waterfall,
            );
            // The lower half side by side: the waterfall, then the records.
            if let Some((_, lower)) = panes.pop() {
                let left = lower.width * 2 / 5;
                panes.push((
                    Pane::Waterfall,
                    Area {
                        width: left,
                        ..lower
                    },
                ));
                panes.push((
                    Pane::Records,
                    Area {
                        x: lower.x + left,
                        width: lower.width - left,
                        ..lower
                    },
                ));
            }
            panes
        }
    }
}

/// The overview's project pane (its nine lines, header and border, at
/// most half the body) and what is left below it for the runs and findings.
fn overview_top(body: Area) -> (Area, Area) {
    let height = (body.height / 2).clamp(MIN_PANE.min(body.height), 12);
    (
        Area { height, ..body },
        Area {
            y: body.y + height,
            height: body.height - height,
            ..body
        },
    )
}

/// `top` above `bottom` in `body`, the border at `permille`.
fn stacked(body: Area, permille: u16, top: Pane, bottom: Pane) -> Vec<(Pane, Area)> {
    let at = cut(body.height, permille);
    vec![
        (top, Area { height: at, ..body }),
        (
            bottom,
            Area {
                y: body.y + at,
                height: body.height - at,
                ..body
            },
        ),
    ]
}

/// The area of `pane` in `view`, if the view shows it.
#[must_use]
pub fn pane_area(
    view: View,
    pane: Pane,
    size: (u16, u16),
    split: impl Fn(SplitId) -> u16,
) -> Option<Area> {
    panes(view, size, split)
        .into_iter()
        .find_map(|(p, a)| (p == pane).then_some(a))
}

/// Whether `pane` draws a column header above its rows.
#[must_use]
pub fn has_header(pane: Pane) -> bool {
    matches!(
        pane,
        Pane::Runs
            | Pane::Trials
            | Pane::Events
            | Pane::Series
            | Pane::Verdicts
            | Pane::Findings
            | Pane::Evaluations
            | Pane::Models
            | Pane::Jobs
            | Pane::Datasets
            | Pane::Waterfall
            | Pane::Records
            | Pane::Tasks
            | Pane::TaskAttempts
            | Pane::Proposals
            | Pane::Next
            | Pane::Capabilities
            | Pane::Evidence
            | Pane::Attempts
            | Pane::Live
            | Pane::Trajectories
            | Pane::Policies
            | Pane::Queue
    )
}

/// Where `pane`'s rows (or lines) go inside its area.
#[must_use]
pub fn rows_area(pane: Pane, area: Area) -> Area {
    let inner = area.inner();
    if has_header(pane) {
        Area {
            y: inner.y.saturating_add(1),
            height: inner.height.saturating_sub(1),
            ..inner
        }
    } else {
        inner
    }
}

/// The splitter of `view`, if it has one.
#[must_use]
pub fn splitter(view: View, size: (u16, u16), split: impl Fn(SplitId) -> u16) -> Option<Splitter> {
    let body = body(size);
    let panes = panes(view, size, split);
    match view {
        View::Runs => {
            let right = panes.get(1)?.1;
            Some(Splitter {
                id: SplitId::Runs,
                axis: Axis::Horizontal,
                line: Area {
                    x: right.x.saturating_sub(1),
                    y: body.y,
                    width: 2,
                    height: body.height,
                },
                start: body.x,
                len: body.width,
            })
        }
        View::Trials
        | View::Training
        | View::Overview
        | View::Evaluations
        | View::Models
        | View::Jobs
        | View::Tasks
        | View::Capabilities
        | View::Attempts
        | View::Curation
        | View::Datasets => {
            // The overview's border divides what its project pane leaves.
            let (bottom, layout) = match view {
                View::Overview => (panes.get(2)?.1, overview_top(body).1),
                _ => (panes.get(1)?.1, body),
            };
            Some(Splitter {
                id: match view {
                    View::Trials => SplitId::Trials,
                    View::Training => SplitId::Training,
                    View::Overview => SplitId::Overview,
                    View::Evaluations => SplitId::Evaluations,
                    View::Models => SplitId::Models,
                    View::Datasets => SplitId::Datasets,
                    View::Tasks => SplitId::Tasks,
                    View::Capabilities => SplitId::Capabilities,
                    View::Attempts => SplitId::Attempts,
                    View::Curation => SplitId::Curation,
                    _ => SplitId::Jobs,
                },
                axis: Axis::Vertical,
                line: Area {
                    x: body.x,
                    y: bottom.y.saturating_sub(1),
                    width: body.width,
                    height: 2,
                },
                start: layout.y,
                len: layout.height,
            })
        }
        View::Conversation | View::Events | View::Trajectories => None,
    }
}
