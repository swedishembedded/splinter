// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! The cpt view: the raw text of source parts, for continued pretraining.
//!
//! Every part of every source in the corpus, in corpus order and each
//! source's part order, is a candidate. A part whose content digest was
//! already projected is a [`Exclusion::Duplicate`] - one content shared by
//! many sources is trained on once; content that is not UTF-8 text is
//! [`Exclusion::NotText`], empty content [`Exclusion::Empty`]. There is no
//! student input, so no strip policy, and no verdict is read.
//!
//! A text longer than a trainer's block is a record the trainer refuses, so
//! a view given a [`TextBlock`] ([`Cpt::within`]) cuts each text into
//! consecutive records of at most the block ([`cut_text`]): at section
//! boundaries where it can, else at paragraph ends, else at sentence ends,
//! else anywhere, so a text of any length is trained on, every byte of it
//! in exactly one record and the records joined are the text.

use std::collections::HashSet;
use std::ops::Range;

use splinter_core::digest::Digest;
use splinter_store::sources::SourceStore;

use super::sentences::sentences_of;
use super::source_text;
use super::voice::{chars_as_tokens, whole_text, Measure, Sectioner};
use crate::{Corpus, Exclusion, Objective, Projection, Provenance, RecordBody, View, ViewError};

/// What a record of the cpt view may hold, and how a text is measured and
/// divided to stay within it.
#[derive(Clone, Copy)]
pub struct TextBlock<'m> {
    /// The most tokens a record's text holds, as `measure` counts them.
    pub tokens: usize,
    /// How many tokens a text is.
    pub measure: Measure<'m>,
    /// How a text is divided into sections: a record closes where one does
    /// when it can.
    pub sectioner: Sectioner<'m>,
}

impl<'m> TextBlock<'m> {
    /// A block of `tokens` measured in characters (as
    /// [`chars_as_tokens`] counts them), a whole text one section.
    #[must_use]
    pub fn of(tokens: usize) -> Self {
        Self {
            tokens,
            measure: &chars_as_tokens,
            sectioner: &whole_text,
        }
    }

    /// The same block with its texts measured by `measure`.
    #[must_use]
    pub fn measured_by(self, measure: Measure<'m>) -> Self {
        Self { measure, ..self }
    }

    /// The same block with its texts divided into sections by `sectioner`.
    #[must_use]
    pub fn sectioned_by(self, sectioner: Sectioner<'m>) -> Self {
        Self { sectioner, ..self }
    }
}

/// `text` of `media_type` as consecutive byte ranges that cover it exactly
/// once, each within `block` (a single character that alone exceeds the
/// block is the one range that cannot be). A range closes at the end of a
/// section when the next section would not fit with it; a section longer
/// than the block is cut at paragraph ends, then at sentence ends, then at
/// character boundaries.
#[must_use]
pub fn cut_text(text: &str, media_type: &str, block: &TextBlock<'_>) -> Vec<Range<usize>> {
    let whole = 0..text.len();
    if whole.is_empty() {
        return Vec::new();
    }
    let cutter = Cutter { text, block };
    if cutter.fits(&whole) {
        return vec![whole];
    }
    let mut starts: Vec<usize> = (block.sectioner)(text, media_type)
        .iter()
        .map(|r| r.start)
        .filter(|&at| at < text.len() && text.is_char_boundary(at))
        .collect();
    starts.push(0);
    starts.sort_unstable();
    starts.dedup();
    cutter.pack(covering(&starts, text.len()), Level::Sections)
}

/// The ranges that start at `starts` (ascending, the first at the start of
/// the range) and run to `end`: together they cover it.
fn covering(starts: &[usize], end: usize) -> Vec<Range<usize>> {
    starts
        .iter()
        .zip(starts.iter().skip(1).chain([&end]))
        .map(|(&a, &b)| a..b)
        .collect()
}

/// The divisions of a text, from the coarsest.
#[derive(Clone, Copy)]
enum Level {
    Sections,
    Paragraphs,
    Sentences,
    Characters,
}

impl Level {
    fn finer(self) -> Self {
        match self {
            Self::Sections => Self::Paragraphs,
            Self::Paragraphs => Self::Sentences,
            Self::Sentences | Self::Characters => Self::Characters,
        }
    }
}

struct Cutter<'t, 'b, 'm> {
    text: &'t str,
    block: &'b TextBlock<'m>,
}

impl Cutter<'_, '_, '_> {
    fn fits(&self, range: &Range<usize>) -> bool {
        (self.block.measure)(&self.text[range.clone()]) <= self.block.tokens
    }

    /// `units` (consecutive, covering) joined into ranges that fit: a unit
    /// that fits alone is never cut, one that does not is cut at the next
    /// finer level.
    fn pack(&self, units: Vec<Range<usize>>, level: Level) -> Vec<Range<usize>> {
        let mut out = Vec::new();
        let mut open: Option<Range<usize>> = None;
        for unit in units {
            let joined = open
                .as_ref()
                .map_or_else(|| unit.clone(), |o| o.start..unit.end);
            if self.fits(&joined) {
                open = Some(joined);
                continue;
            }
            out.extend(open.take());
            if self.fits(&unit) {
                open = Some(unit);
            } else {
                out.extend(self.split(unit, level.finer()));
            }
        }
        out.extend(open);
        out
    }

    /// `range`, which does not fit, as ranges that do, cut at `level` when
    /// that divides it and at a finer one when it does not.
    fn split(&self, range: Range<usize>, level: Level) -> Vec<Range<usize>> {
        let units = match level {
            Level::Sections => {
                unreachable!("sections are the top level: every range is within one")
            }
            Level::Paragraphs => self.paragraphs(&range),
            Level::Sentences => self.sentences(&range),
            Level::Characters => return self.characters(range),
        };
        if units.len() < 2 {
            return self.split(range, level.finer());
        }
        self.pack(units, level)
    }

    /// `range` as paragraphs: each runs through the blank lines after it.
    fn paragraphs(&self, range: &Range<usize>) -> Vec<Range<usize>> {
        let mut starts = vec![range.start];
        let mut at = range.start;
        let mut after_blank = false;
        for line in self.text[range.clone()].split_inclusive('\n') {
            let blank = line.trim().is_empty();
            if after_blank && !blank {
                starts.push(at);
            }
            after_blank = blank;
            at += line.len();
        }
        starts.dedup();
        covering(&starts, range.end)
    }

    /// `range` as sentences: each runs through the space after it.
    fn sentences(&self, range: &Range<usize>) -> Vec<Range<usize>> {
        let mut starts: Vec<usize> = sentences_of(&self.text[range.clone()])
            .iter()
            .map(|s| range.start + s.start)
            .collect();
        starts.insert(0, range.start);
        starts.dedup();
        covering(&starts, range.end)
    }

    /// `range` as the longest runs of characters that fit, each at least
    /// one character.
    fn characters(&self, range: Range<usize>) -> Vec<Range<usize>> {
        let mut out = Vec::new();
        let mut start = range.start;
        while start < range.end {
            if self.fits(&(start..range.end)) {
                out.push(start..range.end);
                break;
            }
            let offsets: Vec<usize> = self.text[start..range.end]
                .char_indices()
                .map(|(at, _)| start + at)
                .skip(1)
                .chain([range.end])
                .collect();
            // The largest count of characters that fit, by bisection: the
            // measure grows with the text.
            let (mut fit, mut over) = (0, offsets.len());
            while over - fit > 1 {
                let middle = fit + (over - fit) / 2;
                if self.fits(&(start..offsets[middle - 1])) {
                    fit = middle;
                } else {
                    over = middle;
                }
            }
            let end = offsets[fit.max(1) - 1];
            out.push(start..end);
            start = end;
        }
        out
    }
}

/// Raw source text for continued pretraining.
#[derive(Clone)]
pub struct Cpt<'s, 'm> {
    sources: &'s SourceStore,
    block: Option<TextBlock<'m>>,
}

impl<'s> Cpt<'s, '_> {
    /// The name every cpt record carries.
    pub const NAME: &'static str = "cpt";

    /// The view reading source content from `sources`, a text one record
    /// however long.
    #[must_use]
    pub fn new(sources: &'s SourceStore) -> Self {
        Self {
            sources,
            block: None,
        }
    }
}

impl<'s, 'm> Cpt<'s, 'm> {
    /// The same view cutting each text into records within `block`.
    #[must_use]
    pub fn within(self, block: TextBlock<'m>) -> Cpt<'s, 'm> {
        Cpt {
            block: Some(block),
            ..self
        }
    }
}

impl View for Cpt<'_, '_> {
    fn name(&self) -> &str {
        Self::NAME
    }

    fn objective(&self) -> Objective {
        Objective::Cpt
    }

    fn project(&self, corpus: &Corpus) -> Result<Projection, ViewError> {
        let mut projection = self.projection(None, None);
        let mut seen: HashSet<Digest> = HashSet::new();
        for id in corpus.sources() {
            let source = self.sources.get_source(id)?;
            for part in &source.parts {
                if !seen.insert(part.content.clone()) {
                    projection.exclude(Exclusion::Duplicate);
                    continue;
                }
                let text = match source_text(self.sources.read_blob(&part.content))? {
                    Ok(text) => text,
                    Err(reason) => {
                        projection.exclude(reason);
                        continue;
                    }
                };
                let ranges = self.block.as_ref().map_or_else(
                    || std::iter::once(0..text.len()).collect(),
                    |b| cut_text(&text, &part.media_type, b),
                );
                for range in ranges {
                    projection.push(
                        RecordBody::Text {
                            text: text[range].to_owned(),
                        },
                        Provenance {
                            sources: vec![part.content.clone()],
                            ..Provenance::default()
                        },
                    );
                }
            }
        }
        Ok(projection)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn words(text: &str) -> usize {
        text.split_whitespace().count()
    }

    fn headings(text: &str, _: &str) -> Vec<Range<usize>> {
        let mut starts: Vec<usize> = text.match_indices("\n# ").map(|(at, _)| at + 1).collect();
        starts.insert(0, 0);
        starts
            .iter()
            .zip(starts.iter().skip(1).chain([&text.len()]))
            .map(|(a, b)| *a..*b)
            .collect()
    }

    fn pieces<'t>(text: &'t str, block: &TextBlock<'_>) -> Vec<&'t str> {
        cut_text(text, "text/markdown", block)
            .into_iter()
            .map(|r| &text[r])
            .collect()
    }

    /// Whatever the block, the pieces are the text: every byte once, in
    /// order.
    fn assert_exact(text: &str, pieces: &[&str]) {
        assert_eq!(pieces.concat(), text);
        assert!(pieces.iter().all(|p| !p.is_empty()));
    }

    fn sentence(n: usize) -> String {
        format!("Sentence number {n} holds exactly seven words.")
    }

    fn section(heading: &str, sentences: std::ops::Range<usize>) -> String {
        let body: Vec<String> = sentences.map(sentence).collect();
        format!("# {heading}\n\n{}\n\n", body.join(" "))
    }

    /// A text that fits is one record, untouched.
    #[test]
    fn a_text_within_the_block_is_one_piece() {
        let text = "  Short text.\n";
        let block = TextBlock::of(100).measured_by(&words);
        assert_eq!(pieces(text, &block), [text]);
    }

    /// A text longer than the block is cut where sections end: no piece
    /// breaks a section that fits, each piece fits and they join to the text.
    #[test]
    fn a_long_text_is_cut_at_section_boundaries() {
        let text = [
            section("One", 0..3),
            section("Two", 3..6),
            section("Three", 6..9),
        ]
        .concat();
        let block = TextBlock::of(40)
            .measured_by(&words)
            .sectioned_by(&headings);
        let cut = pieces(&text, &block);
        assert_exact(&text, &cut);
        assert!(cut.len() > 1, "{cut:?}");
        assert!(cut.iter().all(|p| words(p) <= 40), "{cut:?}");
        assert!(
            cut.iter().all(|p| p.starts_with("# ")),
            "each piece opens on a section: {cut:?}"
        );
    }

    /// A section longer than the block is cut at paragraph ends, and a
    /// paragraph longer than it at sentence ends.
    #[test]
    fn a_section_longer_than_the_block_is_cut_at_paragraphs_then_sentences() {
        let paragraphs: Vec<String> = (0..3)
            .map(|p| {
                (p * 4..p * 4 + 4)
                    .map(sentence)
                    .collect::<Vec<_>>()
                    .join(" ")
            })
            .collect();
        let text = paragraphs.join("\n\n");
        // 28 words a paragraph: two never fit in 40, each does.
        let block = TextBlock::of(40).measured_by(&words);
        let cut = pieces(&text, &block);
        assert_exact(&text, &cut);
        assert_eq!(cut.len(), 3, "{cut:?}");
        assert!(cut[0].ends_with("\n\n"), "a paragraph end: {:?}", cut[0]);

        // 16 words fit a sentence-sized block of 14: two sentences each.
        let block = TextBlock::of(14).measured_by(&words);
        let cut = pieces(&text, &block);
        assert_exact(&text, &cut);
        assert!(cut.iter().all(|p| words(p) <= 14), "{cut:?}");
        assert!(
            cut.iter().all(|p| p.trim_end().ends_with("words.")),
            "each piece ends where a sentence does: {cut:?}"
        );
    }

    /// Text with no boundary at all is cut anywhere, on characters, and
    /// loses none.
    #[test]
    fn text_with_no_boundary_is_cut_on_characters() {
        let text = "ö".repeat(1000);
        let block = TextBlock::of(64);
        let cut = pieces(&text, &block);
        assert_exact(&text, &cut);
        assert!(cut.len() >= 1000usize.div_ceil(64 * 3));
        assert!(cut.iter().all(|p| chars_as_tokens(p) <= 64), "over block");
    }
}
