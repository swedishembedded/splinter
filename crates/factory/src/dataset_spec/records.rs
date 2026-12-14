// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements reproducible training datasets curated
// across many agent runs, each snapshot immutable and checked before it is
// trusted, for its clients. If your team needs expertise in building
// auditable fine-tuning data from agent trajectories, you can procure our
// services by sending an email to info@swedishembedded.com.

//! A snapshot's records by page, each with the trial it was made from: the
//! pass (`RUN/STAGE`), slot and task its `metadata.trial` names, and which
//! of its messages are supervised. The files are read a line at a time and
//! only the page is held.

use std::io::BufRead as _;

use serde_json::Value;

use super::{Snapshot, SpecError};
use crate::query::{Page, Paged, Pager, Record, RecordProvenance, Split};
use crate::run::dataset::{TRAIN_FILE, VALIDATION_FILE};

/// The task of a record whose trial's slot is `slot` (`STAGE/TASK/INDEX`)
/// in the pass `pass` (`RUN/STAGE`); absent when the slot does not name it.
fn task_of(pass: &str, slot: &str) -> Option<String> {
    let (stage_and_task, _) = slot.rsplit_once('/')?;
    let stage = pass.rsplit_once('/').map_or(pass, |(_, stage)| stage);
    [pass, stage]
        .iter()
        .find_map(|prefix| stage_and_task.strip_prefix(&format!("{prefix}/")))
        .map(str::to_owned)
}

/// The indexes of the messages a chat-shaped record supervises; empty for
/// a record of another shape.
fn supervised(record: &Value) -> Vec<u64> {
    record["messages"]
        .as_array()
        .into_iter()
        .flatten()
        .enumerate()
        .filter(|(_, m)| m["train"] == true)
        .map(|(at, _)| at as u64)
        .collect()
}

fn provenance(record: &Value) -> Option<RecordProvenance> {
    let trial = record["metadata"]["trial"].as_object()?;
    let text = |name: &str| trial.get(name).and_then(Value::as_str).map(str::to_owned);
    let (pass, slot) = (text("pass"), text("slot"));
    let task = pass
        .as_deref()
        .zip(slot.as_deref())
        .and_then(|(pass, slot)| task_of(pass, slot));
    Some(RecordProvenance {
        pass,
        slot,
        task,
        trace: None,
        supervised_messages: supervised(record),
        supervised_steps: None,
        other: Default::default(),
    })
}

/// The records of `split` of `snapshot` by `page`, each with the trial it
/// was made from.
///
/// # Errors
/// The split's file cannot be read or a line is not JSON.
pub fn records(snapshot: &Snapshot, split: Split, page: Page) -> Result<Paged<Record>, SpecError> {
    let file = match split {
        Split::Train => TRAIN_FILE,
        Split::Validation => VALIDATION_FILE,
    };
    let path = snapshot.dir.join(file);
    let refused = |e: &dyn std::fmt::Display| SpecError::one(format!("{}: {e}", path.display()));
    let lines =
        std::io::BufReader::new(std::fs::File::open(&path).map_err(|e| refused(&e))?).lines();
    let mut pager = Pager::new(page);
    let mut at = 0u64;
    for line in lines {
        let line = line.map_err(|e| refused(&e))?;
        if line.trim().is_empty() {
            continue;
        }
        let line_no = at;
        at += 1;
        pager
            .push_with(|| {
                let record: Value = serde_json::from_str(&line)
                    .map_err(|e| crate::query::QueryError::read(&path, e))?;
                Ok(Record {
                    split,
                    line: line_no,
                    provenance: provenance(&record),
                    record,
                })
            })
            .map_err(|e| SpecError::one(e.to_string()))?;
    }
    Ok(pager.finish())
}

#[cfg(test)]
mod tests {
    use super::task_of;

    #[test]
    fn a_task_is_what_lies_between_the_stage_and_the_slot_index() {
        assert_eq!(
            task_of("runs/vim/local", "local/train/001-first/2").as_deref(),
            Some("train/001-first")
        );
        assert_eq!(
            task_of("local", "local/train/001-first/2").as_deref(),
            Some("train/001-first")
        );
        assert_eq!(task_of("runs/vim/local", "other/task/0"), None);
        assert_eq!(task_of("local", "no-index"), None);
    }
}
