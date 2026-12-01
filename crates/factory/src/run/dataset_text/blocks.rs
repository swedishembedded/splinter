// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements continued pretraining on an organisation's
// own documents, for its clients. If your team needs expertise in fitting
// long documents into a trainer's block without losing a word of them, you
// can procure our services by sending an email to info@swedishembedded.com.

//! How long a text record is, and the block that keeps each within
//! `max_block`.
//!
//! The target's own count is the authority: the trainer measures every line
//! of the dataset in the target's tokens. A cut needs a measure of pieces of
//! text, which the trainer gives per line and not per call, so the cut is
//! calibrated: the tokens a record takes beyond its text (the chat frame and
//! the metadata it carries) are measured on a record of one character, the
//! tokens a byte of text takes are the highest rate among the records that
//! are too long, and the block keeps [`HEADROOM_PERCENT`] of the room back.
//! The records are then measured again, and one still over the limit is left
//! out and listed, never trained cut short.
//!
//! Without a trainer nothing can be measured: a token is taken to be
//! [`ESTIMATED_BYTES_PER_TOKEN`] bytes of text at most (fewer than prose
//! takes, so the bound holds for text that tokenizes badly) and the frame
//! [`ESTIMATED_FRAME_TOKENS`], and the dataset says it was estimated.

use splinter_data::{dataset_line, Objective, Record, RecordBody, TextBlock};
use splinter_knowledge::sections::sections;

use crate::recipe::ModelRef;
use crate::training::Trainer;

/// The share of the room a cut leaves unused, in percent, for the error of
/// a rate calibrated on other text.
pub(super) const HEADROOM_PERCENT: u64 = 5;

/// How many bytes of text a token is at most, when no tokenizer counts them.
pub(super) const ESTIMATED_BYTES_PER_TOKEN: u64 = 2;

/// The tokens a record takes beyond its text, when none is measured.
pub(super) const ESTIMATED_FRAME_TOKENS: u64 = 32;

/// What brain's chat template says of a conversation that has no user turn.
const NO_USER_TURN: &str = "No user query found";

/// How the length of a record is counted.
pub(super) struct Counting<'a> {
    pub(super) trainer: Option<&'a dyn Trainer>,
    pub(super) target: &'a ModelRef,
}

/// What a text of `bytes` bytes costs beyond the frame of its record.
#[derive(Clone, Copy, Debug)]
pub(super) struct Rate {
    /// The tokens a record takes beyond its text.
    pub(super) frame: u64,
    /// The tokens a byte of text takes.
    pub(super) per_byte: f64,
}

impl Counting<'_> {
    /// What the counting is, as the dataset says it.
    pub(super) fn describe(&self) -> String {
        match self.trainer {
            Some(trainer) => format!(
                "the target's tokenizer, through trainer {}; cuts keep {HEADROOM_PERCENT}% of the room back",
                trainer.identity()
            ),
            None => format!(
                "an estimate of {ESTIMATED_BYTES_PER_TOKEN} bytes a token and {ESTIMATED_FRAME_TOKENS} tokens of frame, \
                 no tokenizer being at hand; cuts keep {HEADROOM_PERCENT}% of the room back"
            ),
        }
    }

    /// Whether the lengths are the target's own.
    pub(super) fn is_measured(&self) -> bool {
        self.trainer.is_some()
    }

    /// The length of each record, in tokens.
    pub(super) fn lengths(&self, records: &[Record]) -> Result<Vec<u64>, String> {
        let Some(trainer) = self.trainer else {
            return Ok(records.iter().map(estimate).collect());
        };
        let lines = lines_of(records)?;
        trainer
            .measure(self.target, &lines)
            .map_err(|e| self.explained(&e.to_string()))
    }

    /// Why a measurement failed, said so a person can act on it: a target
    /// whose chat template wants a user turn refuses a record that is only
    /// text, and the way out is a run without continued pretraining. No user
    /// turn is made up to get past it, which would train on text no document
    /// holds.
    fn explained(&self, why: &str) -> String {
        if why.contains(NO_USER_TURN) {
            return format!(
                "the target {} cannot be continued-pretrained on raw text: its chat template refuses a \
                 conversation without a user turn ({why}); give --param cpt=false to train on the \
                 answers alone",
                self.target.model
            );
        }
        why.to_owned()
    }

    /// What a byte of text costs, from `records` whose `lengths` are known:
    /// the highest rate among those longer than `limit`.
    pub(super) fn rate(
        &self,
        records: &[Record],
        lengths: &[u64],
        limit: u64,
    ) -> Result<Rate, String> {
        let Some(trainer) = self.trainer else {
            return Ok(Rate {
                frame: ESTIMATED_FRAME_TOKENS,
                per_byte: 1.0 / ESTIMATED_BYTES_PER_TOKEN as f64,
            });
        };
        let mut probe = records.first().cloned().ok_or("no record to measure")?;
        probe.body = RecordBody::Text { text: ".".into() };
        let frame = trainer
            .measure(self.target, &lines_of(std::slice::from_ref(&probe))?)
            .map_err(|e| self.explained(&e.to_string()))?
            .first()
            .map_or(0, |n| n.saturating_sub(1));
        let per_byte = records
            .iter()
            .zip(lengths)
            .filter(|(_, &length)| length > limit)
            .map(|(record, &length)| {
                let bytes = text_of(record).len().max(1) as f64;
                length.saturating_sub(frame) as f64 / bytes
            })
            .fold(0.0_f64, f64::max);
        Ok(Rate { frame, per_byte })
    }
}

fn lines_of(records: &[Record]) -> Result<Vec<String>, String> {
    records
        .iter()
        .map(|r| dataset_line(Objective::Cpt, r).map_err(|e| e.to_string()))
        .collect()
}

fn text_of(record: &Record) -> &str {
    match &record.body {
        RecordBody::Text { text } => text,
        _ => "",
    }
}

fn estimate(record: &Record) -> u64 {
    (text_of(record).len() as u64).div_ceil(ESTIMATED_BYTES_PER_TOKEN) + ESTIMATED_FRAME_TOKENS
}

impl Rate {
    /// The tokens of the longest text a record may hold at `limit`, headroom
    /// kept back.
    pub(super) fn room(&self, limit: u64) -> usize {
        let room = limit.saturating_sub(self.frame) * (100 - HEADROOM_PERCENT) / 100;
        room.max(1) as usize
    }

    /// The tokens `text` takes.
    pub(super) fn tokens(&self, text: &str) -> usize {
        (text.len() as f64 * self.per_byte).ceil() as usize
    }
}

/// Sections of a text, as the document readers of the learning factory
/// divide it: at headings of Markdown, at blank lines otherwise.
pub(super) fn sectioned(text: &str, media_type: &str) -> Vec<std::ops::Range<usize>> {
    sections(text, media_type)
        .into_iter()
        .map(|s| s.range)
        .collect()
}

/// A block of `rate`'s room at `limit`.
pub(super) fn block<'m>(
    rate: &'m Rate,
    limit: u64,
    measure: &'m (dyn Fn(&str) -> usize + 'm),
) -> TextBlock<'m> {
    TextBlock::of(rate.room(limit))
        .measured_by(measure)
        .sectioned_by(&sectioned)
}
