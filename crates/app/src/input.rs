// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements keyboard- and mouse-driven research tools
// for its clients. If your team needs expertise in terminal interaction
// design, you can procure our services by sending an email to
// info@swedishembedded.com.

//! Input, independent of any terminal: keys, and the mouse as actions on
//! what the last frame drew. The terminal layer translates raw events into
//! these; the reducer never sees a coordinate except inside a [`Hit`].

use crate::ids::{ColumnId, Pane, RowId, SplitId, View};

/// A key without its modifiers.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum KeyCode {
    /// A printable character.
    Char(char),
    /// Return.
    Enter,
    /// Escape.
    Esc,
    /// Backspace.
    Backspace,
    /// Tab (also Ctrl+I, which terminals send the same).
    Tab,
    /// Shift+Tab.
    BackTab,
    /// Arrow up.
    Up,
    /// Arrow down.
    Down,
    /// Arrow left.
    Left,
    /// Arrow right.
    Right,
    /// Home.
    Home,
    /// End.
    End,
    /// Page up.
    PageUp,
    /// Page down.
    PageDown,
    /// Delete.
    Delete,
    /// A function key.
    F(u8),
}

/// A key with its modifiers.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Key {
    /// The key.
    pub code: KeyCode,
    /// Control was held.
    pub ctrl: bool,
    /// Alt was held.
    pub alt: bool,
    /// Shift was held with a key that is not a character (a character
    /// carries its own case).
    pub shift: bool,
}

impl Key {
    /// A plain key.
    #[must_use]
    pub const fn plain(code: KeyCode) -> Self {
        Self {
            code,
            ctrl: false,
            alt: false,
            shift: false,
        }
    }

    /// Shift and a key that is not a character.
    #[must_use]
    pub const fn shift(code: KeyCode) -> Self {
        Self {
            code,
            ctrl: false,
            alt: false,
            shift: true,
        }
    }

    /// A printable character.
    #[must_use]
    pub const fn ch(c: char) -> Self {
        Self::plain(KeyCode::Char(c))
    }

    /// Control and a character.
    #[must_use]
    pub const fn ctrl(c: char) -> Self {
        Self {
            code: KeyCode::Char(c),
            ctrl: true,
            alt: false,
            shift: false,
        }
    }

    /// How the help screen writes it.
    #[must_use]
    pub fn label(&self) -> String {
        let base = match self.code {
            KeyCode::Char(' ') => "Space".to_owned(),
            KeyCode::Char(c) => c.to_string(),
            KeyCode::Enter => "Enter".to_owned(),
            KeyCode::Esc => "Esc".to_owned(),
            KeyCode::Backspace => "Backspace".to_owned(),
            KeyCode::Tab => "Tab".to_owned(),
            KeyCode::BackTab => "S-Tab".to_owned(),
            KeyCode::Up => "Up".to_owned(),
            KeyCode::Down => "Down".to_owned(),
            KeyCode::Left => "Left".to_owned(),
            KeyCode::Right => "Right".to_owned(),
            KeyCode::Home => "Home".to_owned(),
            KeyCode::End => "End".to_owned(),
            KeyCode::PageUp => "PgUp".to_owned(),
            KeyCode::PageDown => "PgDn".to_owned(),
            KeyCode::Delete => "Del".to_owned(),
            KeyCode::F(n) => format!("F{n}"),
        };
        match (self.ctrl, self.alt, self.shift) {
            (true, ..) => format!("C-{base}"),
            (_, true, _) => format!("M-{base}"),
            (.., true) => format!("S-{base}"),
            _ => base,
        }
    }
}

/// What the pointer was over, as the frame registered it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Hit {
    /// A header tab.
    Tab(View),
    /// A pane's free area or title.
    Pane(Pane),
    /// A row of a pane.
    Row {
        /// The pane.
        pane: Pane,
        /// The row.
        row: RowId,
    },
    /// A column header.
    Header {
        /// The pane.
        pane: Pane,
        /// The column.
        column: ColumnId,
    },
    /// An item of the open menu, by position.
    MenuItem(usize),
    /// The fold marker of a step's tool call.
    Fold {
        /// The step.
        step: usize,
        /// The call within it.
        call: usize,
    },
    /// A place in the text of the form's bindings document.
    Text {
        /// The line.
        line: usize,
        /// The character within it (its end, past the last).
        column: usize,
    },
}

/// What the mouse did, resolved against the frame it acted on.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MouseAction {
    /// A left click.
    Click(Hit),
    /// A second left click on the same thing, soon after the first.
    DoubleClick(Hit),
    /// A right click.
    RightClick(Hit),
    /// A left click with ctrl held: marks or unmarks what it hits.
    MarkToggle(Hit),
    /// A left click with shift held: marks everything from the selection
    /// to what it hits.
    MarkRange(Hit),
    /// The wheel over a pane: lines down (positive) or up.
    Scroll {
        /// The pane under the pointer, if any.
        pane: Option<Pane>,
        /// Lines.
        lines: i32,
    },
    /// A splitter dragged to a position, in thousandths of its layout.
    Resize {
        /// The splitter.
        split: SplitId,
        /// Where it is now.
        permille: u16,
    },
    /// A splitter double-clicked: back to where it sits by default.
    ResetSplit(SplitId),
    /// The left button moved while held over what is not a splitter.
    Drag(Hit),
    /// A press outside the open overlay.
    Dismiss,
}
