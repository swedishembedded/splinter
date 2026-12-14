// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements terminal interfaces where a click acts on
// exactly what was drawn, for its clients. If your team needs expertise in
// mouse-driven terminal tools, you can procure our services by sending an
// email to info@swedishembedded.com.

//! The hit map: what each region of the last frame showed, by identity.
//! It is rebuilt with every frame, so the mouse is resolved against what
//! the person saw, never against rows that have moved since.

use splinter_app::geometry::{Area, Splitter};
use splinter_app::ids::Pane;
use splinter_app::input::Hit;

/// The clickable regions of one frame.
#[derive(Clone, Debug, Default)]
pub struct HitMap {
    hits: Vec<(Area, Hit)>,
    panes: Vec<(Area, Pane)>,
    splitters: Vec<Splitter>,
    /// The open overlay: a press outside it dismisses it, and it covers
    /// what is beneath.
    pub modal: Option<Area>,
}

impl HitMap {
    /// Forgets the last frame.
    pub fn clear(&mut self) {
        self.hits.clear();
        self.panes.clear();
        self.splitters.clear();
        self.modal = None;
    }

    /// Registers a region; later registrations lie on top.
    pub fn push(&mut self, area: Area, hit: Hit) {
        if area.width > 0 && area.height > 0 {
            self.hits.push((area, hit));
        }
    }

    /// Registers a pane's area.
    pub fn pane(&mut self, area: Area, pane: Pane) {
        self.panes.push((area, pane));
    }

    /// Registers a splitter.
    pub fn splitter(&mut self, splitter: Splitter) {
        self.splitters.push(splitter);
    }

    /// The topmost region at a cell.
    #[must_use]
    pub fn at(&self, x: u16, y: u16) -> Option<&Hit> {
        if self.modal.is_some_and(|m| !m.contains(x, y)) {
            return None;
        }
        self.hits
            .iter()
            .rev()
            .find(|(a, _)| a.contains(x, y))
            .map(|(_, h)| h)
    }

    /// The pane at a cell.
    #[must_use]
    pub fn pane_at(&self, x: u16, y: u16) -> Option<Pane> {
        self.panes
            .iter()
            .rev()
            .find(|(a, _)| a.contains(x, y))
            .map(|(_, p)| *p)
    }

    /// The splitter at a cell; an overlay covers the splitters beneath.
    #[must_use]
    pub fn splitter_at(&self, x: u16, y: u16) -> Option<Splitter> {
        if self.modal.is_some() {
            return None;
        }
        self.splitters
            .iter()
            .copied()
            .find(|s| s.line.contains(x, y))
    }

    /// Whether the cell is inside the open overlay.
    #[must_use]
    pub fn in_modal(&self, x: u16, y: u16) -> bool {
        self.modal.is_some_and(|m| m.contains(x, y))
    }

    /// Every region, bottom first.
    pub fn iter(&self) -> impl Iterator<Item = &(Area, Hit)> {
        self.hits.iter()
    }

    /// Every splitter.
    pub fn splitters(&self) -> impl Iterator<Item = &Splitter> {
        self.splitters.iter()
    }
}
