// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements training datasets every record of which can
// be traced to the trial it came from, for its clients. If your team needs
// expertise in auditable fine-tuning data, you can procure our services by
// sending an email to info@swedishembedded.com.

//! The project's dataset snapshots through the SDK's dataset specifications
//! (`splinter_sdk::dataset_specs`): each snapshot with what it was built
//! from, and a page of its records with the trial each was made from,
//! named by its run as the project names it.

use splinter_sdk::dataset_specs::Snapshot;
use splinter_sdk::query::{Page, Paged, Record};

use super::datasets::record_page;
use super::RunDirectories;
use crate::model::{
    RecordPage, RecordSplit, RunId, SnapshotCheck, SnapshotCuration, SnapshotRecordsAt,
    SnapshotSource, SnapshotSummary,
};
use crate::sanitize::clean_line;

/// How many records a page of a snapshot holds.
pub const SNAPSHOT_RECORD_PAGE: u64 = super::datasets::RECORD_PAGE;

/// A digest's first twelve hexadecimal digits.
fn short(hex: &str) -> String {
    hex.chars().take(SnapshotSummary::SHORT).collect()
}

impl RunDirectories {
    /// The run the project knows as `named` (a path as a specification or a
    /// record spells it, relative to the project or absolute), or `named`
    /// as written when no run of the project is there.
    fn run_named(&self, named: &str) -> RunId {
        let wanted = self.root.join(named).canonicalize().ok();
        self.listed()
            .ok()
            .and_then(|runs| {
                runs.into_iter().find_map(|(id, dir)| {
                    (dir.canonicalize().ok().is_some_and(|d| Some(d) == wanted)).then_some(id)
                })
            })
            .unwrap_or_else(|| RunId(clean_line(named)))
    }

    /// `snapshot` as the datasets view lists it.
    pub(super) fn snapshot_summary(&self, snapshot: &Snapshot) -> SnapshotSummary {
        let r = &snapshot.record;
        SnapshotSummary {
            id: snapshot.id.hex().to_owned(),
            name: clean_line(&r.name),
            objective: clean_line(&r.objective),
            projection: clean_line(&r.projection),
            target: clean_line(&r.target),
            train: r.train_records as u64,
            validation: r.validation_records as u64,
            created: clean_line(&snapshot.created_at),
            sources: r
                .sources
                .iter()
                .map(|s| SnapshotSource {
                    run: self.run_named(&s.run),
                    stage: clean_line(&s.stage),
                    product: short(s.product.hex()),
                    slots: s.slots.iter().map(|slot| clean_line(slot)).collect(),
                })
                .collect(),
            curation: r.curation.as_ref().map(|c| SnapshotCuration {
                policy: clean_line(&c.policy.name),
                version: c.policy.version,
                accepted: c.accepted.len(),
            }),
            annotations: r.annotations.as_ref().map(|d| short(d.hex())),
            reviews: r.reviews.as_ref().map(|d| short(d.hex())),
            seed: r.seed,
            split: r
                .validation
                .as_ref()
                .map(|v| clean_line(&format!("{}% of the groups, by {}", v.percent, v.group_by))),
            held_out: r.held_out.iter().map(|g| clean_line(g)).collect(),
            trainer: r.trainer.as_deref().map(clean_line),
            checks: r
                .checks
                .iter()
                .map(|c| SnapshotCheck {
                    check: clean_line(&c.check),
                    passed: c.passed,
                    note: c.note.as_deref().map(clean_line),
                })
                .collect(),
        }
    }

    /// A page of snapshot records as the datasets view shows it: each
    /// record's pass names its run as the project does.
    pub(super) fn snapshot_page(&self, paged: Paged<Record>) -> RecordPage {
        let mut page = record_page(paged, &|_, _| None);
        for row in &mut page.records {
            if let Some((run, stage)) = row.pass.as_deref().and_then(|p| p.rsplit_once('/')) {
                row.pass = Some(format!("{}/{stage}", self.run_named(run).0));
            }
        }
        page
    }
}

/// The page of `RecordSplit` the SDK reads.
pub(super) fn split(which: RecordSplit) -> splinter_sdk::query::Split {
    match which {
        RecordSplit::Train => splinter_sdk::query::Split::Train,
        RecordSplit::Validation => splinter_sdk::query::Split::Validation,
    }
}

/// The page `at` asks for.
pub(super) fn page_of(at: &SnapshotRecordsAt) -> Result<Page, String> {
    Page::new(at.offset, SNAPSHOT_RECORD_PAGE).map_err(|e| e.to_string())
}
