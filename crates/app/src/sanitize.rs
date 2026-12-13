// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements interfaces that show untrusted agent output
// without letting it drive the terminal, for its clients. If your team needs
// expertise in terminal security for agent tooling, you can procure our
// services by sending an email to info@swedishembedded.com.

//! Untrusted text made safe to draw.
//!
//! Traces, tool output and task text come from models and programs. Drawn
//! as they are, an escape sequence in them could move the cursor, rewrite
//! the screen, set the window title or the clipboard, and a bidirectional
//! override could make text read differently from what it is. Every string
//! read from a run passes [`clean`] (multi-line) or [`clean_line`] (one
//! line) before it reaches a projection.

/// The width a tab expands to.
const TAB_WIDTH: usize = 4;

/// `text` with every escape sequence removed, every other control character
/// (C0 but newline, C1, DEL) and every bidirectional control replaced by
/// U+FFFD, tabs expanded to spaces and carriage returns dropped.
#[must_use]
pub fn clean(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut chars = text.chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            '\u{1b}' => skip_escape(&mut chars),
            // C1 CSI and OSC introducers start sequences of their own.
            '\u{9b}' => skip_csi(&mut chars),
            '\u{9d}' | '\u{90}' | '\u{9e}' | '\u{9f}' => skip_string(&mut chars),
            '\n' => out.push('\n'),
            '\r' => {}
            '\t' => out.push_str(&" ".repeat(TAB_WIDTH)),
            c if is_unsafe(c) => out.push('\u{fffd}'),
            c => out.push(c),
        }
    }
    out
}

/// [`clean`], on one line: newlines and tabs become single spaces.
#[must_use]
pub fn clean_line(text: &str) -> String {
    clean(text)
        .chars()
        .map(|c| if c == '\n' { ' ' } else { c })
        .collect()
}

/// A control character, DEL, or a bidirectional embedding, override or
/// isolate.
fn is_unsafe(c: char) -> bool {
    c.is_control()
        || matches!(c, '\u{202a}'..='\u{202e}' | '\u{2066}'..='\u{2069}' | '\u{200e}' | '\u{200f}')
}

type Chars<'a> = std::iter::Peekable<std::str::Chars<'a>>;

/// After ESC: a CSI, an OSC/DCS/APC/PM/SOS string, or a two-character
/// sequence, consumed whole.
fn skip_escape(chars: &mut Chars<'_>) {
    match chars.next() {
        Some('[') => skip_csi(chars),
        Some(']' | 'P' | '_' | '^' | 'X') => skip_string(chars),
        // Intermediate bytes, then one final byte.
        Some(c) if ('\u{20}'..='\u{2f}').contains(&c) => {
            while let Some(&n) = chars.peek() {
                chars.next();
                if !('\u{20}'..='\u{2f}').contains(&n) {
                    break;
                }
            }
        }
        _ => {}
    }
}

/// A CSI's parameters and intermediates up to its final byte.
fn skip_csi(chars: &mut Chars<'_>) {
    for c in chars.by_ref() {
        if ('\u{40}'..='\u{7e}').contains(&c) {
            break;
        }
    }
}

/// A control string up to BEL or ST (ESC \ or U+9C).
fn skip_string(chars: &mut Chars<'_>) {
    while let Some(c) = chars.next() {
        match c {
            '\u{7}' | '\u{9c}' => break,
            '\u{1b}' => {
                if chars.peek() == Some(&'\\') {
                    chars.next();
                }
                break;
            }
            _ => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn escape_sequences_are_removed_and_controls_replaced() {
        assert_eq!(clean("a\u{1b}[31mred\u{1b}[0m"), "ared");
        assert_eq!(clean("x\u{1b}]0;title\u{7}y"), "xy");
        assert_eq!(clean("x\u{1b}]52;c;Zm9v\u{1b}\\y"), "xy");
        assert_eq!(clean("a\u{9b}2Jb"), "ab");
        assert_eq!(clean("a\u{8}b\u{7f}c"), "a\u{fffd}b\u{fffd}c");
        assert_eq!(clean("l\u{202e}r"), "l\u{fffd}r");
        assert_eq!(clean("a\r\nb\tc"), "a\nb    c");
        assert_eq!(clean_line("a\nb"), "a b");
        assert_eq!(clean("tail\u{1b}"), "tail");
        assert_eq!(
            clean("plain text, unicode: \u{e9}"),
            "plain text, unicode: \u{e9}"
        );
    }
}
