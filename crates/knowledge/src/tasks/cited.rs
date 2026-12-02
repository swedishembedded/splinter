// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements admission gates that keep ungrounded and
// unverifiable model-written tasks out of training data, for its clients.
// If your team needs expertise in synthetic data quality or verifier
// design, you can procure our services by sending an email to
// info@swedishembedded.com.

//! The evidence a candidate cites: its quotes found in the sections it was
//! shown, and whether a reference is a passage of them word for word.

use std::collections::BTreeSet;

use splinter_core::experience::Span;

use super::admit::{Context, Refusal};
use super::reply::Candidate;
use super::Rejection;

/// The candidate's evidence as spans of the source part.
pub(super) fn evidence(context: &Context<'_>, candidate: &Candidate) -> Result<Vec<Span>, Refusal> {
    let source = context.source;
    if candidate.evidence.is_empty() {
        return Err((Rejection::UnknownSection, "no evidence is cited".into()));
    }
    let mut spans = Vec::with_capacity(candidate.evidence.len());
    let mut sections = BTreeSet::new();
    for citation in &candidate.evidence {
        let position = citation.section;
        let (Some(section), Some(text)) =
            (source.sections.get(position), source.section_text(position))
        else {
            return Err((
                Rejection::UnknownSection,
                format!("section {position} of {}", source.sections.len()),
            ));
        };
        let (start, end) = match citation.quote.as_deref().filter(|q| !q.trim().is_empty()) {
            // A kind whose reference is the writer's own passage has the
            // passage as its evidence: the generator writes it once, and the
            // section it cites is narrowed to where the passage lies.
            None if context.kind.reference_verbatim => {
                match locate_passage(&candidate.reference, text) {
                    Some(found) => (
                        section.range.start + found.start,
                        section.range.start + found.end,
                    ),
                    None => {
                        return Err((
                            Rejection::NotQuoted,
                            format!(
                            "the reference is not a passage of section {position} word for word"
                        ),
                        ))
                    }
                }
            }
            None => (section.range.start, section.range.end),
            Some(quote) => match text.find(quote) {
                Some(at) => (
                    section.range.start + at,
                    section.range.start + at + quote.len(),
                ),
                None => {
                    return Err((
                        Rejection::QuoteNotFound,
                        format!("{quote:?} is not in section {position}"),
                    ))
                }
            },
        };
        let span = Span::in_part(
            source.part.clone(),
            source.content.clone(),
            start as u64,
            end as u64,
        )
        .map_err(|e| (Rejection::Invalid, e.to_string()))?;
        sections.insert(position);
        spans.push(span);
    }
    if sections.len() < context.kind.min_sections {
        return Err((
            Rejection::TooFewSections,
            format!(
                "{} distinct section(s) cited; the kind needs {}",
                sections.len(),
                context.kind.min_sections
            ),
        ));
    }
    Ok(spans)
}

/// The words of `text`, lower-cased, each with the byte range it occupies.
fn placed_words(text: &str) -> Vec<(String, std::ops::Range<usize>)> {
    let mut words = Vec::new();
    let mut start: Option<usize> = None;
    for (at, c) in text.char_indices() {
        if c.is_alphanumeric() {
            start.get_or_insert(at);
        } else if let Some(from) = start.take() {
            words.push((text[from..at].to_lowercase(), from..at));
        }
    }
    if let Some(from) = start {
        words.push((text[from..].to_lowercase(), from..text.len()));
    }
    words
}

/// Where `reference` lies in `text` as a run of whole words, ignoring case,
/// punctuation and line breaks: the bytes from its first word to its last,
/// with the punctuation that closes the last word. `None` when it is not a
/// passage of `text`.
fn locate_passage(reference: &str, text: &str) -> Option<std::ops::Range<usize>> {
    let wanted: Vec<String> = placed_words(reference)
        .into_iter()
        .map(|(word, _)| word)
        .collect();
    if wanted.is_empty() {
        return None;
    }
    let placed = placed_words(text);
    placed
        .windows(wanted.len())
        .find(|run| {
            run.iter()
                .zip(&wanted)
                .all(|((word, _), want)| word == want)
        })
        .map(|run| {
            let last = run[run.len() - 1].1.end;
            let closing: usize = text[last..]
                .chars()
                .take_while(|c| !c.is_whitespace() && !c.is_alphanumeric())
                .map(char::len_utf8)
                .sum();
            run[0].1.start..last + closing
        })
}

/// Whether `reference` is a run of whole words of one of `texts`, ignoring
/// case, punctuation and line breaks: it was copied, not reworded.
pub(super) fn is_passage_of(reference: &str, texts: &[String]) -> bool {
    texts
        .iter()
        .any(|text| locate_passage(reference, text).is_some())
}
