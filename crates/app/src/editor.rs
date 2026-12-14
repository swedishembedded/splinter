// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements operator tools where a configuration is
// typed, cut, pasted and taken back as in any editor, for its clients. If
// your team needs expertise in terminal interfaces for machine-learning
// pipelines, you can procure our services by sending an email to
// info@swedishembedded.com.

//! A small text editor held as plain state, changed only by the reducer:
//! lines, a cursor, a selection between an anchor and the cursor, and an
//! undo and redo history of whole edits, bounded to [`UNDO_DEPTH`].
//!
//! Positions are `(line, character)`. A word typed is one edit (each
//! space starts another), so an undo takes back a word, not a letter. Cut,
//! copy and paste exchange text with a clipboard the caller holds; nothing
//! here reaches outside the process.

/// The most edits an editor can take back.
pub const UNDO_DEPTH: usize = 256;

/// A position: line, and character within it.
pub type Position = (usize, usize);

/// The text and cursor an edit started from.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Snapshot {
    lines: Vec<String>,
    cursor: Position,
}

/// What the last edit was, so a word typed is taken back whole.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Last {
    /// A character of a word was typed.
    Word,
    /// Anything else.
    Other,
}

/// Lines of text with a cursor, a selection and their history.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TextEditor {
    lines: Vec<String>,
    cursor: Position,
    /// Where the selection started; it runs to the cursor.
    anchor: Option<Position>,
    undo: Vec<Snapshot>,
    redo: Vec<Snapshot>,
    last: Last,
}

impl Default for TextEditor {
    fn default() -> Self {
        Self {
            lines: vec![String::new()],
            cursor: (0, 0),
            anchor: None,
            undo: Vec::new(),
            redo: Vec::new(),
            last: Last::Other,
        }
    }
}

fn lines_of(text: &str) -> Vec<String> {
    let mut lines: Vec<String> = text.lines().map(str::to_owned).collect();
    if lines.is_empty() {
        lines.push(String::new());
    }
    lines
}

fn byte_of(line: &str, character: usize) -> usize {
    line.char_indices()
        .nth(character)
        .map_or(line.len(), |(i, _)| i)
}

impl TextEditor {
    /// An editor holding `text`, its cursor at the start, with no history.
    #[must_use]
    pub fn new(text: &str) -> Self {
        Self {
            lines: lines_of(text),
            ..Self::default()
        }
    }

    /// The lines.
    #[must_use]
    pub fn lines(&self) -> &[String] {
        &self.lines
    }

    /// The cursor.
    #[must_use]
    pub fn cursor(&self) -> Position {
        self.cursor
    }

    /// The text, each line ended by a newline.
    #[must_use]
    pub fn text(&self) -> String {
        let mut text = self.lines.join("\n");
        text.push('\n');
        text
    }

    /// The selection, from its first position to the one after its last;
    /// `None` when nothing is selected.
    #[must_use]
    pub fn selection(&self) -> Option<(Position, Position)> {
        let anchor = self.anchor?;
        (anchor != self.cursor).then(|| {
            if anchor < self.cursor {
                (anchor, self.cursor)
            } else {
                (self.cursor, anchor)
            }
        })
    }

    /// The selected text, lines joined by newlines.
    #[must_use]
    pub fn selected_text(&self) -> Option<String> {
        let ((l0, c0), (l1, c1)) = self.selection()?;
        if l0 == l1 {
            let line = &self.lines[l0];
            return Some(line[byte_of(line, c0)..byte_of(line, c1)].to_owned());
        }
        let mut out = self.lines[l0][byte_of(&self.lines[l0], c0)..].to_owned();
        for line in &self.lines[l0 + 1..l1] {
            out.push('\n');
            out.push_str(line);
        }
        out.push('\n');
        out.push_str(&self.lines[l1][..byte_of(&self.lines[l1], c1)]);
        Some(out)
    }

    fn clamp(&self, (line, character): Position) -> Position {
        let line = line.min(self.lines.len() - 1);
        (line, character.min(self.lines[line].chars().count()))
    }

    /// Records the state an edit of kind `last` starts from, unless it
    /// continues the word the last edit typed.
    fn record(&mut self, last: Last) {
        if !(last == Last::Word && self.last == Last::Word) {
            self.undo.push(Snapshot {
                lines: self.lines.clone(),
                cursor: self.cursor,
            });
            if self.undo.len() > UNDO_DEPTH {
                self.undo.remove(0);
            }
        }
        self.redo.clear();
        self.last = last;
    }

    /// Removes the selection's text, the cursor where it began; whether
    /// there was one.
    fn remove_selection(&mut self) -> bool {
        let Some(((l0, c0), (l1, c1))) = self.selection() else {
            self.anchor = None;
            return false;
        };
        let tail = self.lines[l1][byte_of(&self.lines[l1], c1)..].to_owned();
        let at = byte_of(&self.lines[l0], c0);
        self.lines[l0].truncate(at);
        self.lines[l0].push_str(&tail);
        self.lines.drain(l0 + 1..=l1);
        self.cursor = (l0, c0);
        self.anchor = None;
        true
    }

    /// Replaces the whole text with `text` as one edit, the cursor kept
    /// where it still fits.
    pub fn replace(&mut self, text: &str) {
        if self.text() == text {
            return;
        }
        self.record(Last::Other);
        self.lines = lines_of(text);
        self.anchor = None;
        self.cursor = self.clamp(self.cursor);
    }

    /// Types `c` at the cursor, over the selection.
    pub fn insert(&mut self, c: char) {
        let kind = if c.is_whitespace() || self.selection().is_some() {
            Last::Other
        } else {
            Last::Word
        };
        self.record(kind);
        self.remove_selection();
        let (line, character) = self.cursor;
        let at = byte_of(&self.lines[line], character);
        self.lines[line].insert(at, c);
        self.cursor.1 += 1;
    }

    /// Puts `text` (it may hold newlines) at the cursor, over the
    /// selection, the cursor after it.
    pub fn paste(&mut self, text: &str) {
        if text.is_empty() && self.selection().is_none() {
            return;
        }
        self.record(Last::Other);
        self.remove_selection();
        let (line, character) = self.cursor;
        let at = byte_of(&self.lines[line], character);
        let tail = self.lines[line].split_off(at);
        let mut parts = text.split('\n');
        self.lines[line].push_str(parts.next().unwrap_or_default());
        let mut last = line;
        for part in parts {
            last += 1;
            self.lines.insert(last, part.to_owned());
        }
        self.cursor = (last, self.lines[last].chars().count());
        self.lines[last].push_str(&tail);
    }

    /// Breaks the line at the cursor (over the selection), keeping its
    /// indentation.
    pub fn newline(&mut self) {
        self.record(Last::Other);
        self.remove_selection();
        let (line, character) = self.cursor;
        let at = byte_of(&self.lines[line], character);
        let rest = self.lines[line].split_off(at);
        let indent: String = self.lines[line].chars().take_while(|c| *c == ' ').collect();
        let width = indent.chars().count();
        self.lines.insert(line + 1, format!("{indent}{rest}"));
        self.cursor = (line + 1, width);
    }

    /// Deletes the selection, or the character before the cursor (joining
    /// lines at a line's start).
    pub fn backspace(&mut self) {
        if self.selection().is_some() {
            self.record(Last::Other);
            self.remove_selection();
            return;
        }
        let (line, character) = self.cursor;
        if character == 0 && line == 0 {
            return;
        }
        self.record(Last::Other);
        if character > 0 {
            let at = byte_of(&self.lines[line], character - 1);
            self.lines[line].remove(at);
            self.cursor.1 -= 1;
        } else {
            let joined = self.lines.remove(line);
            self.cursor = (line - 1, self.lines[line - 1].chars().count());
            self.lines[line - 1].push_str(&joined);
        }
    }

    /// Deletes the selection, or the character at the cursor (joining the
    /// next line at a line's end).
    pub fn delete(&mut self) {
        if self.selection().is_some() {
            self.backspace();
            return;
        }
        let (line, character) = self.cursor;
        let len = self.lines[line].chars().count();
        if character == len && line + 1 == self.lines.len() {
            return;
        }
        self.record(Last::Other);
        if character < len {
            let at = byte_of(&self.lines[line], character);
            self.lines[line].remove(at);
        } else {
            let joined = self.lines.remove(line + 1);
            self.lines[line].push_str(&joined);
        }
    }

    /// Takes the selection out, as the text to put on the clipboard.
    pub fn cut(&mut self) -> Option<String> {
        let text = self.selected_text()?;
        self.record(Last::Other);
        self.remove_selection();
        Some(text)
    }

    /// Moves the cursor to `to` (kept inside the text), extending the
    /// selection when `extend`, dropping it otherwise.
    pub fn place(&mut self, to: Position, extend: bool) {
        if extend {
            self.anchor.get_or_insert(self.cursor);
        } else {
            self.anchor = None;
        }
        self.cursor = self.clamp(to);
        self.last = Last::Other;
    }

    /// Moves the cursor by `lines` and `characters`, staying in the text;
    /// extends the selection when `extend`.
    pub fn move_by(&mut self, lines: isize, characters: isize, extend: bool) {
        let last = self.lines.len() as isize - 1;
        let line = (self.cursor.0 as isize)
            .saturating_add(lines)
            .clamp(0, last) as usize;
        let len = self.lines[line].chars().count() as isize;
        let character = (self.cursor.1.min(len as usize) as isize)
            .saturating_add(characters)
            .clamp(0, len) as usize;
        self.place((line, character), extend);
    }

    /// Selects the whole text.
    pub fn select_all(&mut self) {
        let last = self.lines.len() - 1;
        self.anchor = Some((0, 0));
        self.cursor = (last, self.lines[last].chars().count());
        self.last = Last::Other;
    }

    /// Takes the last edit back; whether there was one.
    pub fn undo(&mut self) -> bool {
        self.step(true)
    }

    /// Does again the last edit taken back; whether there was one.
    pub fn redo(&mut self) -> bool {
        self.step(false)
    }

    fn step(&mut self, back: bool) -> bool {
        let (from, to) = if back {
            (&mut self.undo, &mut self.redo)
        } else {
            (&mut self.redo, &mut self.undo)
        };
        let Some(snapshot) = from.pop() else {
            return false;
        };
        to.push(Snapshot {
            lines: std::mem::replace(&mut self.lines, snapshot.lines),
            cursor: self.cursor,
        });
        self.cursor = snapshot.cursor;
        self.anchor = None;
        self.last = Last::Other;
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_history_is_bounded_and_keeps_the_newest_edits() {
        let mut editor = TextEditor::new("");
        for _ in 0..UNDO_DEPTH + 10 {
            editor.insert(' ');
        }
        let mut undone = 0;
        while editor.undo() {
            undone += 1;
        }
        assert_eq!(undone, UNDO_DEPTH);
        assert_eq!(editor.text(), format!("{}\n", " ".repeat(10)));
    }

    #[test]
    fn positions_count_characters_not_bytes() {
        let mut editor = TextEditor::new("näme: å");
        editor.place((0, 1), false);
        editor.place((0, 4), true);
        assert_eq!(editor.selected_text().as_deref(), Some("äme"));
        editor.insert('x');
        assert_eq!(editor.text(), "nx: å\n");
        editor.place((0, 99), false);
        editor.backspace();
        assert_eq!(editor.text(), "nx: \n");
    }
}
