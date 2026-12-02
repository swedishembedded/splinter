// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements task generation that turns a source into
// verifiable training tasks, for its clients. If your team needs expertise
// in synthetic task generation or verifier design, you can procure our
// services by sending an email to info@swedishembedded.com.

//! How many things a text has to ask about: the sentences of its prose, and
//! each line of a list or a table.

/// The fewest words a sentence or a line must have to be asked about.
const MIN_WORDS: usize = 3;

/// The things `text` has to ask about. A sentence of prose ends at `.`, `!`
/// or `?` followed by white space or the end (so `3.3 V` is not two), a
/// paragraph's lines are one run of prose, and a line of a list (`-`, `*`,
/// `+`, `1.`, `1)`) or a table (`|`) is one thing, however it ends.
pub(super) fn units(text: &str) -> usize {
    let (mut count, mut prose) = (0, String::new());
    for line in text.lines().map(str::trim) {
        let row = row_words(line);
        if line.is_empty() || row.is_some() {
            count += sentences(&prose);
            prose.clear();
        }
        match row {
            Some(words) => count += usize::from(words >= MIN_WORDS),
            None if !line.is_empty() => {
                prose.push_str(line);
                prose.push(' ');
            }
            None => {}
        }
    }
    count + sentences(&prose)
}

/// The words of `line` when it is a list item or a table row; `None` for
/// prose. A table's rule row has none.
fn row_words(line: &str) -> Option<usize> {
    let cells = |rest: &str| {
        rest.replace('|', " ")
            .split_whitespace()
            .filter(|word| word.chars().any(char::is_alphanumeric))
            .count()
    };
    if line.starts_with('|') {
        return Some(cells(line));
    }
    let numbered = line
        .split_once(['.', ')'])
        .filter(|(number, rest)| {
            !number.is_empty()
                && number.chars().all(|c| c.is_ascii_digit())
                && rest.starts_with(char::is_whitespace)
        })
        .map(|(_, rest)| rest);
    let bulleted = ["- ", "* ", "+ "]
        .iter()
        .find_map(|marker| line.strip_prefix(marker));
    numbered.or(bulleted).map(cells)
}

/// The sentences of `prose` with at least [`MIN_WORDS`] words.
fn sentences(prose: &str) -> usize {
    let chars: Vec<(usize, char)> = prose.char_indices().collect();
    let mut runs = Vec::new();
    let mut start = 0;
    for (at, &(index, c)) in chars.iter().enumerate() {
        let ends = matches!(c, '.' | '!' | '?')
            && chars
                .get(at + 1)
                .is_none_or(|(_, next)| next.is_whitespace());
        if ends {
            runs.push(&prose[start..index]);
            start = index + c.len_utf8();
        }
    }
    runs.push(&prose[start..]);
    runs.iter()
        .filter(|run| run.split_whitespace().count() >= MIN_WORDS)
        .count()
}
