// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements training datasets measured in the target
// model's own tokens before anything trains on them, for its clients. If
// your team needs expertise in fine-tuning data for local models, you can
// procure our services by sending an email to info@swedishembedded.com.

//! A record's length in a target's tokens, as brain's dataset check counts
//! it: in all, as context, and supervised; and, rendered, its examples as
//! brain's chat template and tokenizer make them, in runs of one loss-mask
//! value.

use serde::{Deserialize, Serialize};
use splinter_model::endpoint::BrainEndpoints;
use splinter_model::served_train::{check_dataset, CheckSpec, DatasetReport, RenderedExample};

use super::{error, TrainError};
use crate::recipe::ModelRef;

/// One record's length in a target's tokens.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TokenCount {
    /// Every token of the record.
    pub total: u64,
    /// Of them, the tokens read but not trained on; absent when not counted.
    pub context: Option<u64>,
    /// Of them, the supervised tokens; absent when not counted.
    pub supervised: Option<u64>,
}

impl TokenCount {
    /// Lengths counted in all, their parts not counted.
    #[must_use]
    pub fn totals(lengths: Vec<u64>) -> Vec<Self> {
        lengths
            .into_iter()
            .map(|total| Self {
                total,
                context: None,
                supervised: None,
            })
            .collect()
    }

    /// The lengths in all of `counts`.
    #[must_use]
    pub fn lengths(counts: &[Self]) -> Vec<u64> {
        counts.iter().map(|c| c.total).collect()
    }
}

/// One record as brain renders it for a target.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RenderedLine {
    /// Its length in the target's tokens (its longest example).
    pub tokens: TokenCount,
    /// Each example it trains as, in runs of one loss-mask value; empty when
    /// its rendering was too large to return.
    pub examples: Vec<RenderedExample>,
    /// The bytes its rendering would take, when it was too large to return.
    pub omitted_bytes: Option<u64>,
}

/// Each of `lines`, a chat record, counted in `target`'s tokens by the
/// brain service `endpoints`.
///
/// # Errors
/// The check fails, or brain refuses or does not count a record.
pub(super) fn token_counts(
    endpoints: &BrainEndpoints,
    target: &ModelRef,
    lines: &[String],
) -> Result<Vec<TokenCount>, TrainError> {
    checked_lines(endpoints, target, lines)?
        .into_iter()
        .enumerate()
        .map(|(record, checked)| {
            checked.map_err(|why| TrainError(format!("brain refused record {record}: {why}")))
        })
        .collect()
}

/// Each of `lines`, a chat record, as brain's dataset check reads it for
/// `target`: its token counts, or why brain refused it.
///
/// # Errors
/// The check itself fails.
pub(super) fn checked_lines(
    endpoints: &BrainEndpoints,
    target: &ModelRef,
    lines: &[String],
) -> Result<Vec<Result<TokenCount, String>>, TrainError> {
    let report = checked(
        endpoints,
        lines,
        &CheckSpec::chat(&target.model, false, true),
    )?;
    Ok((0..lines.len())
        .map(|record| counted(&report, record))
        .collect())
}

/// Each of `lines`, a chat record, rendered by brain's dataset check for
/// `target` (as a run that keeps reasoning when `thinking`): its counts and
/// its examples' runs of one loss-mask value, or why brain refused it.
///
/// # Errors
/// The check itself fails.
pub(super) fn rendered_lines(
    endpoints: &BrainEndpoints,
    target: &ModelRef,
    lines: &[String],
    thinking: bool,
) -> Result<Vec<Result<RenderedLine, String>>, TrainError> {
    let mut spec = CheckSpec::chat(&target.model, thinking, true);
    spec.render = true;
    let report = checked(endpoints, lines, &spec)?;
    Ok((0..lines.len())
        .map(|record| {
            let tokens = counted(&report, record)?;
            let rendered = report
                .rendered
                .iter()
                .find(|r| r.line == record + 1)
                .ok_or_else(|| "brain returned no rendering of it".to_owned())?;
            Ok(RenderedLine {
                tokens,
                examples: rendered.examples.clone(),
                omitted_bytes: rendered.omitted_bytes,
            })
        })
        .collect())
}

/// `lines` written as one dataset and checked by brain as `spec` says.
fn checked(
    endpoints: &BrainEndpoints,
    lines: &[String],
    spec: &CheckSpec<'_>,
) -> Result<DatasetReport, TrainError> {
    let dir = tempfile::tempdir().map_err(error)?;
    let path = dir.path().join("measure.jsonl");
    std::fs::write(&path, lines.join("\n")).map_err(error)?;
    check_dataset(endpoints, &path, spec).map_err(error)
}

/// The counts of record `record` (its 0-based index) in `report`, or why
/// brain refused it. Brain numbers the file's lines from 1.
fn counted(report: &DatasetReport, record: usize) -> Result<TokenCount, String> {
    let line = record + 1;
    report
        .per_record
        .binary_search_by_key(&line, |r| r.line)
        .ok()
        .map(|i| {
            let length = &report.per_record[i];
            TokenCount {
                total: length.tokens as u64,
                context: Some(length.prompt as u64),
                supervised: Some(length.trained as u64),
            }
        })
        .ok_or_else(|| match report.refused.iter().find(|r| r.line == line) {
            Some(refusal) => refusal.error.clone(),
            None => "brain gave no length for it".to_owned(),
        })
}
