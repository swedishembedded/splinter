// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements training datasets every record of which can
// be traced to the trial it came from, for its clients. If your team needs
// expertise in auditable fine-tuning data, you can procure our services by
// sending an email to info@swedishembedded.com.

//! A run's datasets through the SDK's dataset description and its paged
//! record query: what each admitted and excluded and why, a page of records
//! with their provenance, and the records one trial became. Files are read a
//! line at a time and every listing is bounded.

use std::io::BufRead as _;
use std::path::Path;

use serde_json::Value;
use splinter_sdk::factory::view;
use splinter_sdk::query::{self, Page, Paged, Record, Split};
use splinter_sdk::vocabulary::factory::product::DatasetProduct;

use crate::model::{
    DatasetSummary, ExcludedTrial, RecordLink, RecordPage, RecordRow, RecordSplit, Stage,
    StageState, TrialKey, TrialRecords,
};
use crate::sanitize::clean_line;

/// The most excluded trials read of one dataset; the rest are counted.
pub const MAX_EXCLUDED: usize = 5_000;
/// How many records a page holds.
pub const RECORD_PAGE: u64 = 200;
/// The most records searched for the ones a trial became.
pub const MAX_SEARCHED: u64 = 50_000;
/// The longest request kept of a record.
const REQUEST_CHARS: usize = 160;

fn split(s: RecordSplit) -> Split {
    match s {
        RecordSplit::Train => Split::Train,
        RecordSplit::Validation => Split::Validation,
    }
}

/// Whether `stage` is a committed dataset: its view describes one.
fn dataset_view(run: &Path, stage: &Stage) -> Option<DatasetProduct> {
    if stage.state != StageState::Completed {
        return None;
    }
    let dir = view::confined(run, &stage.key).ok()?;
    view::dataset_of(&dir).ok()
}

/// The committed datasets among `stages` of the run in `run`.
pub(super) fn datasets(run: &Path, stages: &[Stage]) -> Vec<DatasetSummary> {
    stages
        .iter()
        .filter_map(|stage| Some((stage, dataset_view(run, stage)?)))
        .map(|(stage, product)| {
            let count = |file: &str| {
                view::confined(run, &format!("{}/{file}", stage.key))
                    .ok()
                    .and_then(|p| view::records_in(&p).ok())
            };
            let mut exclusions: Vec<(String, u64)> = product
                .exclusions
                .iter()
                .map(|(reason, n)| (clean_line(reason), *n))
                .collect();
            exclusions.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            let (excluded, excluded_unread) = excluded(run, &stage.key, &product.excluded.path);
            DatasetSummary {
                stage: stage.key.clone(),
                objective: clean_line(&product.objective),
                projection: clean_line(&product.projection),
                admission: clean_line(&product.admission),
                target: clean_line(&product.target),
                train: count(&product.train.path),
                validation: count(&product.validation.path),
                waterfall: product
                    .waterfall
                    .iter()
                    .map(|w| (clean_line(&w.step), w.remaining))
                    .collect(),
                exclusions,
                excluded,
                excluded_unread,
            }
        })
        .collect()
}

/// The excluded trials of a dataset, the first [`MAX_EXCLUDED`] read and the
/// rest counted; a line that is not one is skipped.
fn excluded(run: &Path, dataset: &str, file: &str) -> (Vec<ExcludedTrial>, u64) {
    let Ok(path) = view::confined(run, &format!("{dataset}/{file}")) else {
        return (Vec::new(), 0);
    };
    let Ok(handle) = std::fs::File::open(path) else {
        return (Vec::new(), 0);
    };
    let mut kept = Vec::new();
    let mut unread = 0;
    for line in std::io::BufReader::new(handle)
        .lines()
        .map_while(Result::ok)
    {
        if line.trim().is_empty() {
            continue;
        }
        if kept.len() >= MAX_EXCLUDED {
            unread += 1;
            continue;
        }
        let Ok(row) = serde_json::from_str::<Value>(&line) else {
            continue;
        };
        let text = |name: &str| clean_line(row[name].as_str().unwrap_or(""));
        kept.push(ExcludedTrial {
            pass: text("pass"),
            slot: text("slot"),
            task: text("task"),
            reason: text("reason"),
            detail: text("detail"),
        });
    }
    (kept, unread)
}

/// The first message from the person or the task, cut short.
fn request(record: &Value) -> String {
    let text = record["messages"]
        .as_array()
        .into_iter()
        .flatten()
        .find(|m| m["role"] == "user")
        .and_then(|m| m["content"].as_str())
        .unwrap_or("");
    clean_line(&text.chars().take(REQUEST_CHARS).collect::<String>())
}

/// The attempt of the trial of an attempt stage (`pass`) whose trace is
/// `trace`, when it is found.
pub(super) type AttemptOf<'a> = dyn Fn(&str, &str) -> Option<u32> + 'a;

/// A page of the records of `dataset` of the run in `run`, each record's
/// trial's attempt found by `attempt_of`.
pub(super) fn records(
    run: &Path,
    dataset: &str,
    which: RecordSplit,
    offset: u64,
    attempt_of: &AttemptOf<'_>,
) -> Result<RecordPage, String> {
    let page = Page::new(offset, RECORD_PAGE).map_err(|e| e.to_string())?;
    let paged = query::records(run, dataset, split(which), page).map_err(|e| e.to_string())?;
    Ok(record_page(paged, attempt_of))
}

/// A page of records as the query verbs return it, as the datasets view
/// shows it, each record's trial's attempt found by `attempt_of`.
pub(super) fn record_page(paged: Paged<Record>, attempt_of: &AttemptOf<'_>) -> RecordPage {
    RecordPage {
        offset: paged.offset,
        total: paged.total,
        records: paged
            .items
            .into_iter()
            .map(|r| {
                let provenance = r.provenance.unwrap_or_default();
                RecordRow {
                    line: r.line,
                    pass: provenance.pass.as_deref().map(clean_line),
                    slot: provenance.slot.as_deref().map(clean_line),
                    task: provenance.task.as_deref().map(clean_line),
                    messages: r.record["messages"].as_array().map_or(0, Vec::len),
                    attempt: provenance
                        .pass
                        .as_deref()
                        .zip(provenance.trace.as_deref())
                        .and_then(|(pass, trace)| attempt_of(pass, trace)),
                    supervised: provenance.supervised_messages,
                    request: request(&r.record),
                    reviews: Vec::new(),
                }
            })
            .collect(),
    }
}

/// A page of a dataset's records as the query verbs read it: from the
/// run's files, or through its endpoint.
pub(super) type RecordsOf<'a> =
    dyn Fn(&str, RecordSplit, Page) -> Result<Paged<Record>, String> + 'a;

/// The records of the run in `run`'s files, as [`RecordsOf`] reads them.
pub(super) fn records_in(
    run: &Path,
) -> impl Fn(&str, RecordSplit, Page) -> Result<Paged<Record>, String> + '_ {
    move |dataset, which, page| {
        query::records(run, dataset, split(which), page).map_err(|e| e.to_string())
    }
}

/// The records `trial` became in the datasets `datasets` (stage keys),
/// read by `records_of`, searching at most [`MAX_SEARCHED`] records.
pub(super) fn trial_records(
    datasets: &[String],
    records_of: &RecordsOf<'_>,
    trial: &TrialKey,
) -> TrialRecords {
    let slot = format!("{}/{}/{}", trial.stage, trial.task, trial.slot);
    let mut found = Vec::new();
    let mut searched = 0;
    for dataset in datasets {
        for which in [RecordSplit::Train, RecordSplit::Validation] {
            let mut offset = 0;
            while searched < MAX_SEARCHED {
                let Ok(page) = Page::new(offset, query::MAX_PAGE_SIZE) else {
                    break;
                };
                let Ok(paged) = records_of(dataset, which, page) else {
                    break;
                };
                searched += paged.items.len() as u64;
                for record in paged.items {
                    let Some(p) = record.provenance else {
                        continue;
                    };
                    let same = p.slot.as_deref() == Some(slot.as_str())
                        || (p.slot.is_none()
                            && p.pass.as_deref() == Some(trial.stage.as_str())
                            && p.task.as_deref() == Some(trial.task.as_str()));
                    if same {
                        found.push(RecordLink {
                            dataset: dataset.clone(),
                            split: which,
                            line: record.line,
                            supervised: p.supervised_messages,
                            steps: p
                                .supervised_steps
                                .unwrap_or_default()
                                .into_iter()
                                .flatten()
                                .collect(),
                        });
                    }
                }
                match paged.next {
                    Some(next) => offset = next,
                    None => break,
                }
            }
        }
    }
    TrialRecords {
        trial: trial.clone(),
        records: found,
    }
}

/// The committed datasets among `stages` of the run in `run`, by key.
pub(super) fn dataset_keys(run: &Path, stages: &[Stage]) -> Vec<String> {
    stages
        .iter()
        .filter(|s| dataset_view(run, s).is_some())
        .map(|s| s.key.clone())
        .collect()
}
