// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements reproducible training datasets curated
// across many agent runs, each snapshot immutable and checked before it is
// trusted, for its clients. If your team needs expertise in building
// auditable fine-tuning data from agent trajectories, you can procure our
// services by sending an email to info@swedishembedded.com.

//! The Datasets view with the project's snapshots as drawn: a snapshot is a
//! row beside the run's datasets, its provenance and records are drawn
//! below it, each row registered where it is drawn.

use splinter_app::ids::{Pane, RowId};
use splinter_app::input::{Hit, Key};

use super::{model, screen};

#[test]
fn a_snapshot_is_a_row_beside_the_runs_datasets_with_its_provenance_and_records() {
    let mut s = screen(140, 30);
    s.keys(&[Key::ch('G'), Key::ch('9')]);
    let id = model().snapshots.value().unwrap()[0].id.clone();
    // The run's dataset and the project's snapshot are rows of one table.
    let text = s.text();
    assert!(
        text.contains("Datasets of runs/vim and the project's snapshots"),
        "{text}"
    );
    let (x, y) = s.find("vim-sft").unwrap();
    assert_eq!(
        s.hits.at(x, y),
        Some(&Hit::Row {
            pane: Pane::Datasets,
            row: RowId::Snapshot(id.clone())
        }),
        "{text}"
    );
    assert!(
        text.contains(&id[..12]) && text.contains("snapshot"),
        "{text}"
    );

    // Selected, it shows what it was built from and its records.
    s.keys(&[Key::ch('j')]);
    let text = s.text();
    assert!(text.contains("Snapshot"), "{text}");
    assert!(text.contains("source runs/vim/local"), "{text}");
    assert!(text.contains("checks: 8 of 8 passed"), "{text}");
    assert!(text.contains("seed 3"), "{text}");
    assert!(text.contains("train 0-1 of 1"), "{text}");
    let (x, y) = s.find("train/001-first").unwrap();
    assert_eq!(
        s.hits.at(x, y),
        Some(&Hit::Row {
            pane: Pane::Records,
            row: RowId::Record(0)
        }),
        "{text}"
    );
}
