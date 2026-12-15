// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements storage engines that can erase what a
// person withdrew without losing anything else, for its clients. If your
// team needs expertise in deletion obligations on content-addressed,
// append-only stores, you can procure our services by sending an email to
// info@swedishembedded.com.

//! Spec: erasure takes a record and the blob entries only it reaches out of
//! every file, keeps everything else, and leaves nothing that holds them.
//!
//! * An erased record is found by no lookup, from a fresh snapshot or from
//!   one a pin held before the erasure; every other record still reads.
//! * Its blob is gone from every file on disk (in the loose layout, where a
//!   removed object is a deleted file; the packed layout keeps a removed
//!   object's bytes in its pack file until the database is repacked, which
//!   copies only what is live); a blob it shares with a surviving record
//!   still reads, and is counted as kept.
//! * The database verifies sound afterwards, and erasing again does nothing.
#![allow(clippy::unwrap_used)]

use std::collections::BTreeSet;
use std::path::Path;

use crate::common::{noise, Scratch};
use splinter_expdb::backend::Layout;
use splinter_expdb::compact::ErasePlan;
use splinter_expdb::model::Entity;
use splinter_expdb::{Compression, Config, Database, Session, WriterIdentity};

/// Whether any file under `dir` holds `needle`.
fn any_file_holds(dir: &Path, needle: &[u8]) -> bool {
    walkdir(dir).iter().any(|file| {
        std::fs::read(file)
            .map(|bytes| bytes.windows(needle.len()).any(|w| w == needle))
            .unwrap_or(false)
    })
}

fn walkdir(dir: &Path) -> Vec<std::path::PathBuf> {
    let mut out = Vec::new();
    for entry in std::fs::read_dir(dir).unwrap().flatten() {
        let path = entry.path();
        if path.is_dir() {
            out.extend(walkdir(&path));
        } else {
            out.push(path);
        }
    }
    out
}

#[test]
fn an_erased_record_and_its_own_blob_are_gone_and_nothing_else_is() {
    let scratch = Scratch::new();
    let db = Database::open_as(
        scratch.dir.path(),
        Layout::Loose,
        Config {
            compression: Compression::None,
            ..Config::default()
        },
    )
    .unwrap();
    // seed: fixed bytes, so the files can be searched for them
    let withdrawn_bytes = noise(4096, 7);
    // seed: fixed bytes, so the files can be searched for them
    let shared_bytes = noise(2048, 11);
    let mut session = Session::open(&db, &WriterIdentity::new("exp", "erase", "node", 0)).unwrap();
    let own = session.put_blob(&withdrawn_bytes).unwrap();
    let shared = session.put_blob(&shared_bytes).unwrap();
    let withdrawn = session
        .put_entity(
            &Entity::new("session", serde_json::json!({ "said": "withdrawn" }))
                .with_blobs(vec![own, shared]),
        )
        .unwrap();
    let kept = session
        .put_entity(
            &Entity::new("session", serde_json::json!({ "said": "kept" })).with_blobs(vec![shared]),
        )
        .unwrap();
    session.close().unwrap();
    db.snapshot().unwrap().pin("dataset-before").unwrap();
    assert!(any_file_holds(scratch.dir.path(), &withdrawn_bytes));

    let record = db.snapshot().unwrap().entity(&withdrawn).unwrap().unwrap();
    let plan = ErasePlan {
        records: BTreeSet::from([record]),
        ..ErasePlan::default()
    };
    let erased = db.erase(&plan).unwrap();
    assert_eq!(erased.records, 1);
    assert_eq!(erased.blob_entries, 1, "its own blob, not the shared one");
    assert_eq!(erased.shared_entries_kept, 1);
    assert_eq!(erased.pins_moved, 1);

    let head = db.snapshot().unwrap();
    assert!(head.entity_body(&withdrawn).unwrap().is_none());
    assert!(head.entity_body(&kept).unwrap().is_some());
    assert!(head.read_blob(&own.id).is_err());
    assert_eq!(head.read_blob(&shared.id).unwrap(), shared_bytes);
    let (_, pinned) = db
        .pins()
        .unwrap()
        .into_iter()
        .find(|(holder, _)| holder == "dataset-before")
        .unwrap();
    let held = db.snapshot_at(pinned).unwrap();
    assert!(held.entity_body(&withdrawn).unwrap().is_none());
    assert!(held.entity_body(&kept).unwrap().is_some());
    assert!(
        !any_file_holds(scratch.dir.path(), &withdrawn_bytes),
        "no file on disk holds the erased blob"
    );
    assert!(any_file_holds(scratch.dir.path(), &shared_bytes));

    let verified = db.verify(true).unwrap();
    assert!(verified.problems.is_empty(), "{:?}", verified.problems);
    let again = db.erase(&plan).unwrap();
    assert_eq!((again.records, again.blob_entries), (0, 0));
}
