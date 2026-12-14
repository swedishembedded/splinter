// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements terminal interfaces whose mouse acts on
// exactly what the person saw, for its clients. If your team needs
// expertise in mouse-driven terminal tools, you can procure our services by
// sending an email to info@swedishembedded.com.

//! Raw mouse events made into actions on what the last frame drew: a click,
//! a double click on the same thing, a right click, the wheel over a pane,
//! a splitter dragged (a second press soon after resets it), and a drag
//! over anything else (what it passes over).

use std::time::{Duration, Instant};

use crossterm::event::{KeyModifiers, MouseButton, MouseEvent, MouseEventKind};
use splinter_app::geometry::{Axis, Splitter};
use splinter_app::ids::SplitId;
use splinter_app::input::{Hit, MouseAction};

use crate::hits::HitMap;

/// The longest gap between the two presses of a double click.
pub const DOUBLE_CLICK: Duration = Duration::from_millis(400);
/// Lines one wheel notch scrolls.
pub const WHEEL_LINES: i32 = 3;

/// A press on a splitter, a drag once the pointer moves.
#[derive(Clone, Copy, Debug)]
struct Drag {
    splitter: Splitter,
    /// The boundary less the pressed cell, so the grabbed line stays under
    /// the pointer.
    grab: i32,
    moved: bool,
}

impl Drag {
    fn along(&self, x: u16, y: u16) -> i32 {
        i32::from(match self.splitter.axis {
            Axis::Horizontal => x,
            Axis::Vertical => y,
        })
    }

    fn resize(&mut self, x: u16, y: u16) -> MouseAction {
        self.moved = true;
        MouseAction::Resize {
            split: self.splitter.id,
            permille: self.splitter.permille_at(self.along(x, y) + self.grab),
        }
    }
}

/// Remembers what a double click and a drag need between events.
#[derive(Debug, Default)]
pub struct MouseTracker {
    last_click: Option<(Instant, Hit)>,
    last_border: Option<(Instant, SplitId)>,
    drag: Option<Drag>,
}

impl MouseTracker {
    /// What `event`, at `now`, does on the frame `hits` describes.
    pub fn translate(
        &mut self,
        event: MouseEvent,
        hits: &HitMap,
        now: Instant,
    ) -> Option<MouseAction> {
        let (x, y) = (event.column, event.row);
        if hits.modal.is_some()
            && !hits.in_modal(x, y)
            && matches!(event.kind, MouseEventKind::Down(_))
        {
            return Some(MouseAction::Dismiss);
        }
        match event.kind {
            MouseEventKind::Down(MouseButton::Left) => {
                self.drag = None;
                if event.modifiers == KeyModifiers::NONE {
                    if let Some(splitter) = hits.splitter_at(x, y) {
                        return self.press_border(splitter, x, y, now);
                    }
                }
                let hit = hits.at(x, y)?.clone();
                if event.modifiers.contains(KeyModifiers::CONTROL) {
                    return Some(MouseAction::MarkToggle(hit));
                }
                if event.modifiers.contains(KeyModifiers::SHIFT) {
                    return Some(MouseAction::MarkRange(hit));
                }
                let double = self.last_click.as_ref().is_some_and(|(at, last)| {
                    *last == hit && now.duration_since(*at) < DOUBLE_CLICK
                });
                if double {
                    self.last_click = None;
                    Some(MouseAction::DoubleClick(hit))
                } else {
                    self.last_click = Some((now, hit.clone()));
                    Some(MouseAction::Click(hit))
                }
            }
            MouseEventKind::Drag(MouseButton::Left) => match self.drag.as_mut() {
                Some(drag) => Some(drag.resize(x, y)),
                None => Some(MouseAction::Drag(hits.at(x, y)?.clone())),
            },
            MouseEventKind::Up(MouseButton::Left) => {
                let mut drag = self.drag.take()?;
                drag.moved.then(|| drag.resize(x, y))
            }
            MouseEventKind::Down(MouseButton::Right) => {
                Some(MouseAction::RightClick(hits.at(x, y)?.clone()))
            }
            MouseEventKind::ScrollDown => Some(MouseAction::Scroll {
                pane: hits.pane_at(x, y),
                lines: WHEEL_LINES,
            }),
            MouseEventKind::ScrollUp => Some(MouseAction::Scroll {
                pane: hits.pane_at(x, y),
                lines: -WHEEL_LINES,
            }),
            _ => None,
        }
    }

    /// A press on a splitter begins a drag; a second soon after resets it.
    fn press_border(
        &mut self,
        splitter: Splitter,
        x: u16,
        y: u16,
        now: Instant,
    ) -> Option<MouseAction> {
        self.last_click = None;
        if self
            .last_border
            .is_some_and(|(at, id)| id == splitter.id && now.duration_since(at) < DOUBLE_CLICK)
        {
            self.last_border = None;
            return Some(MouseAction::ResetSplit(splitter.id));
        }
        self.last_border = Some((now, splitter.id));
        let along = match splitter.axis {
            Axis::Horizontal => x,
            Axis::Vertical => y,
        };
        // The boundary is the second pane's first cell: the line's second.
        let boundary = match splitter.axis {
            Axis::Horizontal => splitter.line.x + 1,
            Axis::Vertical => splitter.line.y + 1,
        };
        self.drag = Some(Drag {
            splitter,
            grab: i32::from(boundary) - i32::from(along),
            moved: false,
        });
        None
    }
}

#[cfg(test)]
mod tests {
    use splinter_app::geometry::Area;
    use splinter_app::ids::{Pane, RowId};

    use super::*;

    fn event(kind: MouseEventKind, column: u16, row: u16) -> MouseEvent {
        MouseEvent {
            kind,
            column,
            row,
            modifiers: KeyModifiers::NONE,
        }
    }

    #[test]
    fn a_second_press_on_the_same_thing_soon_after_is_a_double_click() {
        let mut hits = HitMap::default();
        let row = Hit::Row {
            pane: Pane::Runs,
            row: RowId::Line(0),
        };
        hits.push(
            Area {
                x: 0,
                y: 0,
                width: 10,
                height: 1,
            },
            row.clone(),
        );
        let mut mouse = MouseTracker::default();
        let now = Instant::now();
        let press = || event(MouseEventKind::Down(MouseButton::Left), 2, 0);
        assert_eq!(
            mouse.translate(press(), &hits, now),
            Some(MouseAction::Click(row.clone()))
        );
        assert_eq!(
            mouse.translate(press(), &hits, now + Duration::from_millis(100)),
            Some(MouseAction::DoubleClick(row.clone()))
        );
        assert_eq!(
            mouse.translate(press(), &hits, now + Duration::from_secs(2)),
            Some(MouseAction::Click(row))
        );
    }

    #[test]
    fn a_drag_over_anything_but_a_splitter_names_what_it_passes_over() {
        let mut hits = HitMap::default();
        let text = Hit::Text { line: 2, column: 5 };
        hits.push(
            Area {
                x: 0,
                y: 0,
                width: 10,
                height: 1,
            },
            text.clone(),
        );
        let mut mouse = MouseTracker::default();
        let now = Instant::now();
        mouse.translate(
            event(MouseEventKind::Down(MouseButton::Left), 1, 0),
            &hits,
            now,
        );
        assert_eq!(
            mouse.translate(
                event(MouseEventKind::Drag(MouseButton::Left), 4, 0),
                &hits,
                now
            ),
            Some(MouseAction::Drag(text))
        );
        assert_eq!(
            mouse.translate(
                event(MouseEventKind::Drag(MouseButton::Left), 40, 9),
                &hits,
                now
            ),
            None
        );
    }

    #[test]
    fn a_dragged_splitter_follows_the_pointer_and_a_double_press_resets_it() {
        let mut hits = HitMap::default();
        hits.splitter(Splitter {
            id: SplitId::Runs,
            axis: Axis::Horizontal,
            line: Area {
                x: 49,
                y: 1,
                width: 2,
                height: 20,
            },
            start: 0,
            len: 100,
        });
        let mut mouse = MouseTracker::default();
        let now = Instant::now();
        assert_eq!(
            mouse.translate(
                event(MouseEventKind::Down(MouseButton::Left), 50, 5),
                &hits,
                now
            ),
            None
        );
        assert_eq!(
            mouse.translate(
                event(MouseEventKind::Drag(MouseButton::Left), 70, 5),
                &hits,
                now
            ),
            Some(MouseAction::Resize {
                split: SplitId::Runs,
                permille: 700
            })
        );
        assert_eq!(
            mouse.translate(
                event(MouseEventKind::Up(MouseButton::Left), 70, 5),
                &hits,
                now
            ),
            Some(MouseAction::Resize {
                split: SplitId::Runs,
                permille: 700
            })
        );
        let later = now + Duration::from_secs(5);
        mouse.translate(
            event(MouseEventKind::Down(MouseButton::Left), 50, 5),
            &hits,
            later,
        );
        assert_eq!(
            mouse.translate(
                event(MouseEventKind::Down(MouseButton::Left), 50, 5),
                &hits,
                later + Duration::from_millis(100)
            ),
            Some(MouseAction::ResetSplit(SplitId::Runs))
        );
    }
}
