// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements training datasets every record of which can
// be traced back to the trial and step it was made from, for its clients. If
// your team needs expertise in auditable fine-tuning data, you can procure
// our services by sending an email to info@swedishembedded.com.

//! A dataset's records by page, each with the provenance the dataset product
//! recorded for it: `supervision.jsonl` names, per split and line, the pass,
//! slot, task and trace a record was made from and which of its messages are
//! supervised. Both files are read a line at a time.

use std::collections::BTreeMap;
use std::io::BufRead as _;
use std::path::Path;

use serde::{Deserialize, Serialize};
use serde_json::Value;

use super::{sealed, Page, Paged, Pager, QueryError};

/// Which records of a dataset.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Split {
    /// The training records.
    #[default]
    Train,
    /// The validation records.
    Validation,
}

impl Split {
    fn name(self) -> &'static str {
        match self {
            Self::Train => "train",
            Self::Validation => "validation",
        }
    }
}

/// Where a record came from, as its dataset recorded it; a field the dataset
/// did not record is absent.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct RecordProvenance {
    /// The attempt stage (pass) of its trial.
    pub pass: Option<String>,
    /// Its trial's slot (`pass/task/index`).
    pub slot: Option<String>,
    /// Its task.
    pub task: Option<String>,
    /// Its trial's trace, relative to the attempt stage's view.
    pub trace: Option<String>,
    /// The indexes of the record's messages that are supervised.
    pub supervised_messages: Vec<u64>,
    /// For each supervised message, in the same order, the id of the step of
    /// its trial's trace it renders (`null` where none matched); absent when
    /// the dataset did not record it, as a dataset made before the
    /// projection recorded it did not.
    pub supervised_steps: Option<Vec<Option<u64>>>,
    /// Everything else the dataset recorded for it (the trials of a merged
    /// record, the request it answers, what was withheld).
    pub other: BTreeMap<String, Value>,
}

/// One record of a dataset.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Record {
    /// Its split.
    pub split: Split,
    /// Its line in the split's file, from 0.
    pub line: u64,
    /// The training record, as written (untrusted text inside).
    pub record: Value,
    /// Where it came from, when the dataset recorded it.
    pub provenance: Option<RecordProvenance>,
}

fn provenance(mut row: serde_json::Map<String, Value>) -> RecordProvenance {
    let mut text = |name: &str| row.remove(name).and_then(|v| v.as_str().map(str::to_owned));
    let (pass, slot, task, trace) = (text("pass"), text("slot"), text("task"), text("trace"));
    let supervised_messages = row
        .remove("supervised_messages")
        .and_then(|v| v.as_array().cloned())
        .unwrap_or_default()
        .iter()
        .filter_map(Value::as_u64)
        .collect();
    let supervised_steps = row
        .remove("supervised_steps")
        .and_then(|v| serde_json::from_value(v).ok());
    row.remove("split");
    row.remove("line");
    RecordProvenance {
        pass,
        slot,
        task,
        trace,
        supervised_messages,
        supervised_steps,
        other: row.into_iter().collect(),
    }
}

/// The records of `split` of the dataset stage `dataset` of `run`, by
/// `page`, each with its provenance.
///
/// # Errors
/// The stage is outside the run, sealed, or not a committed dataset; a file
/// cannot be read or a line is not JSON.
pub fn records(
    run: &Path,
    dataset: &str,
    split: Split,
    page: Page,
) -> Result<Paged<Record>, QueryError> {
    sealed::refuse(run, dataset)?;
    let view = super::stage_dir(run, dataset)?;
    let product = crate::view::dataset_of(&view)
        .map_err(|_| QueryError::NotFound(format!("{dataset} is not a committed dataset stage")))?;
    let file = match split {
        Split::Train => &product.train,
        Split::Validation => &product.validation,
    };
    let path = crate::view::confined(run, &format!("{dataset}/{}", file.path))
        .map_err(|e| QueryError::Refused(e.to_string()))?;
    let mut pager = Pager::new(page);
    let lines = std::io::BufReader::new(
        std::fs::File::open(&path).map_err(|e| QueryError::read(&path, e))?,
    )
    .lines();
    let mut index = 0u64;
    for line in lines {
        let line = line.map_err(|e| QueryError::read(&path, e))?;
        if line.trim().is_empty() {
            continue;
        }
        let at = index;
        index += 1;
        pager.push_with(|| {
            Ok(Record {
                split,
                line: at,
                record: serde_json::from_str(&line).map_err(|e| QueryError::read(&path, e))?,
                provenance: None,
            })
        })?;
    }
    let mut paged = pager.finish();
    let supervision =
        crate::view::confined(run, &format!("{dataset}/{}", product.supervision.path))
            .map_err(|e| QueryError::Refused(e.to_string()))?;
    if let (Some(first), Ok(file)) = (
        paged.items.first().map(|r| r.line),
        std::fs::File::open(&supervision),
    ) {
        let last = first + paged.items.len() as u64;
        for line in std::io::BufReader::new(file).lines() {
            let line = line.map_err(|e| QueryError::read(&supervision, e))?;
            let Ok(Value::Object(row)) = serde_json::from_str::<Value>(&line) else {
                continue;
            };
            let (Some(name), Some(at)) = (
                row.get("split").and_then(Value::as_str),
                row.get("line").and_then(Value::as_u64),
            ) else {
                continue;
            };
            if name == split.name() && (first..last).contains(&at) {
                paged.items[(at - first) as usize].provenance = Some(provenance(row));
            }
        }
    }
    Ok(paged)
}
