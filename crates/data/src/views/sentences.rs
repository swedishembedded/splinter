// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! Sentence boundaries of a section, shared by the views that cut a text
//! where a sentence ends: the voice view's chunks and the continued
//! pretraining view's blocks.

use std::ops::Range;

/// `section`'s sentences as byte ranges in it: a sentence ends at `.`, `?`
/// or `!` followed by space and a capital, a digit or a quote, unless the
/// word it ends is an abbreviation or an initial (a capitalised word of up
/// to three letters: `Mr.`, `Esq.`, `E.`).
pub(in crate::views) fn sentences_of(section: &str) -> Vec<Range<usize>> {
    let bytes = section.as_bytes();
    let mut out = Vec::new();
    let mut start = 0;
    let mut i = 0;
    while i < bytes.len() {
        if matches!(bytes[i], b'.' | b'?' | b'!') {
            let mut end = i + 1;
            while end < bytes.len() && matches!(bytes[end], b'"' | b'\'' | b')') {
                end += 1;
            }
            let rest = &section[end..];
            let spaced = rest.starts_with(char::is_whitespace);
            let next = rest.trim_start().chars().next();
            let opens = next.is_none_or(|c| c.is_uppercase() || c.is_ascii_digit() || c == '"');
            if spaced && opens && !abbreviation_before(&section[start..i]) {
                out.push(start..end);
                start = end + (rest.len() - rest.trim_start().len());
                i = start;
                continue;
            }
        }
        i += 1;
    }
    if start < section.len() {
        out.push(start..section.len());
    }
    out.retain(|r| !section[r.clone()].trim().is_empty());
    out
}

/// Whether the word that ends `before` is an abbreviation or an initial.
fn abbreviation_before(before: &str) -> bool {
    let word = before
        .rsplit(char::is_whitespace)
        .next()
        .unwrap_or("")
        .trim_start_matches(['(', '"', '\'']);
    let letters = word.chars().count();
    letters > 0
        && letters <= 3
        && word.chars().next().is_some_and(char::is_uppercase)
        && word.chars().all(char::is_alphabetic)
        && !matches!(word, "I" | "A")
        || matches!(word, "i.e" | "e.g" | "viz" | "etc" | "St" | "Mrs" | "No")
}
