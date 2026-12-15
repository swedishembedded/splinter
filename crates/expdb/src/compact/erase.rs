// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements storage engines that can erase what a
// person withdrew without losing anything else, for its clients. If your
// team needs expertise in deletion obligations on content-addressed,
// append-only stores, you can procure our services by sending an email to
// info@swedishembedded.com.

//! Erasure: records and the blob entries only they reach, physically gone.
//!
//! Everything else in the database is append-only; erasure is the one
//! operation that takes something out, and it is built from the same steps
//! compaction is. Every segment holding an erased record is written again
//! without it (and without the edges that touch it), every blob pack holding
//! an entry only erased records reach is written again without that entry,
//! and one manifest publishes the new files in place of the old. An entry a
//! surviving record still reaches (identical content is stored once) is kept
//! and counted.
//!
//! Then nothing may keep the old files alive: every pin is moved to the new
//! head, so a pinned snapshot reads everything it read before except what
//! was erased; the history is checkpointed; and exactly the files the
//! manifest replaced are deleted at once, without the grace period that
//! protects a writer's unpublished files, which these are not. A compaction
//! running in another process at the same time may have copied an erased
//! record into a file of its own; the head is scanned again after the
//! erasure and that file is erased too, a bounded number of times.
//!
//! What is gone cannot be read: a lookup of an erased record finds nothing.
//! Index runs keep only record ids and content ids, never content; they are
//! merged afterwards, which drops the entries of the replaced segments.

use std::collections::{BTreeSet, HashMap, HashSet};

use serde::Serialize;

use crate::blob::{BlobStore, PackEntry};
use crate::database::Database;
use crate::error::{Error, Result};
use crate::format::{seal_segment, Segment};
use crate::id::{ContentId, RecordId};
use crate::manifest::ObjectRef;
use crate::model::{Body, Record, Target};

/// How many times the head is scanned again for an erased record that a
/// concurrent compaction copied: a guard, far past any real overlap.
const MAX_PASSES: usize = 4;

/// What to erase.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ErasePlan {
    /// Records to erase.
    pub records: BTreeSet<RecordId>,
    /// Attempts to erase whole: the attempt record and every record that
    /// belongs to it.
    pub attempts: BTreeSet<RecordId>,
    /// Blob objects to erase, beyond those the erased records name.
    pub blobs: BTreeSet<ContentId>,
}

impl ErasePlan {
    /// Whether nothing is asked for.
    pub fn is_empty(&self) -> bool {
        self.records.is_empty() && self.attempts.is_empty() && self.blobs.is_empty()
    }
}

/// What an erasure did.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
pub struct Erased {
    /// Records erased: those asked for, the records of erased attempts, and
    /// the evaluations of any of them.
    pub records: usize,
    /// Blob entries erased (objects and the chunks only they held).
    pub blob_entries: usize,
    /// Blob entries an erased record named that a surviving record still
    /// reaches, and so were kept.
    pub shared_entries_kept: usize,
    /// Segments written again.
    pub segments_rewritten: usize,
    /// Blob packs written again.
    pub packs_rewritten: usize,
    /// Pins moved to the head.
    pub pins_moved: usize,
    /// Files deleted.
    pub files_removed: usize,
}

impl Database {
    /// Erases what `plan` names (see the module documentation).
    ///
    /// # Errors
    /// A file cannot be read or written, or an erased record is still in the
    /// head after every pass.
    pub fn erase(&self, plan: &ErasePlan) -> Result<Erased> {
        let mut erased = Erased::default();
        if plan.is_empty() {
            return Ok(erased);
        }
        let mut doomed: HashSet<RecordId> = plan.records.iter().copied().collect();
        let mut replaced: Vec<ObjectRef> = Vec::new();
        for _ in 0..MAX_PASSES {
            let pass = self.erase_pass(plan, &mut doomed)?;
            if pass.replaced.is_empty() {
                break;
            }
            erased.records += pass.records;
            erased.blob_entries += pass.blob_entries;
            erased.shared_entries_kept = erased.shared_entries_kept.max(pass.shared_kept);
            erased.segments_rewritten += pass.segments;
            erased.packs_rewritten += pass.packs;
            replaced.extend(pass.replaced);
        }
        if self.holds_any(&doomed)? {
            return Err(Error::invalid(
                "erasure",
                format!(
                    "erased records are still in the head after {MAX_PASSES} passes: another \
                     process keeps writing them back; erase again when it is done"
                ),
            ));
        }
        let head = self.snapshot()?;
        for (holder, _) in self.pins()? {
            head.pin(&holder)?;
            erased.pins_moved += 1;
        }
        self.checkpoint()?;
        erased.files_removed = self.remove_unneeded(&replaced)?;
        self.build_indexes()?;
        self.compact_indexes()?;
        Ok(erased)
    }

    /// Whether any live segment of the head holds one of `records`.
    fn holds_any(&self, records: &HashSet<RecordId>) -> Result<bool> {
        for object in self.snapshot()?.segments() {
            let segment = Segment::open(self.backend_arc(), object.id)?;
            if segment.records()?.iter().any(|r| records.contains(&r.id)) {
                return Ok(true);
            }
        }
        Ok(false)
    }

    /// One pass over the head: finds what is erased (growing `doomed` with
    /// the records of erased attempts and their evaluations), writes the
    /// files again without it, and publishes them.
    fn erase_pass(&self, plan: &ErasePlan, doomed: &mut HashSet<RecordId>) -> Result<Pass> {
        let snapshot = self.snapshot()?;
        let mut segments: Vec<(ObjectRef, Vec<Record>, Vec<crate::model::Edge>)> = Vec::new();
        for object in snapshot.segments() {
            let segment = Segment::open(self.backend_arc(), object.id)?;
            segments.push((object, segment.records()?, segment.edges()?));
        }
        // An attempt's records, then whatever evaluates an erased record,
        // until nothing more is reached.
        loop {
            let before = doomed.len();
            for (_, records, _) in &segments {
                for record in records {
                    let belongs = plan.attempts.contains(&record.id)
                        || record.attempt.is_some_and(|a| plan.attempts.contains(&a));
                    let judges = match &record.body {
                        Body::Evaluation(e) => matches!(
                            &e.target,
                            Target::Record(target) if doomed.contains(target)
                        ),
                        _ => false,
                    };
                    if belongs || judges {
                        doomed.insert(record.id);
                    }
                }
            }
            if doomed.len() == before {
                break;
            }
        }

        let mut named: HashSet<String> = plan.blobs.iter().map(ToString::to_string).collect();
        let mut reached: HashSet<String> = HashSet::new();
        for (_, records, _) in &segments {
            for record in records {
                let into = if doomed.contains(&record.id) {
                    &mut named
                } else {
                    &mut reached
                };
                let value = serde_json::to_value(record).map_err(|source| Error::Encode {
                    what: "record",
                    source,
                })?;
                content_ids_in(&value, into);
            }
        }

        let mut packs: Vec<(ObjectRef, Vec<PackEntry>)> = Vec::new();
        for object in snapshot.blob_packs() {
            packs.push((object.clone(), BlobStore::pack_entries(self, &object.id)?));
        }
        let entries: HashMap<String, &PackEntry> = packs
            .iter()
            .flat_map(|(_, e)| e.iter())
            .map(|entry| (entry.id.to_string(), entry))
            .collect();
        let reached = close_over(reached, &entries, true);
        let named = close_over(named, &entries, false);
        let shared_kept = named.iter().filter(|id| reached.contains(*id)).count();
        let drop: HashSet<ContentId> = named
            .iter()
            .filter(|id| !reached.contains(*id) && entries.contains_key(*id))
            .filter_map(|id| ContentId::parse(id).ok())
            .collect();

        let mut pass = Pass {
            shared_kept,
            ..Pass::default()
        };
        let mut added = Vec::new();
        for (object, records, edges) in &segments {
            if !records.iter().any(|r| doomed.contains(&r.id)) {
                continue;
            }
            let kept: Vec<Record> = records
                .iter()
                .filter(|r| !doomed.contains(&r.id))
                .cloned()
                .collect();
            let kept_edges: Vec<crate::model::Edge> = edges
                .iter()
                .filter(|e| !doomed.contains(&e.from) && !doomed.contains(&e.to))
                .cloned()
                .collect();
            pass.records += records.len() - kept.len();
            if !kept.is_empty() {
                let id = seal_segment(self.backend(), &kept, &kept_edges, self.config())?;
                added.push(Segment::open(self.backend_arc(), id)?.object_ref()?);
            }
            pass.replaced.push(object.clone());
            pass.segments += 1;
        }
        for (object, contents) in &packs {
            let dropped = contents.iter().filter(|e| drop.contains(&e.id)).count();
            if dropped == 0 {
                continue;
            }
            if let Some(rewritten) = BlobStore::repack_without(self, &object.id, &drop)? {
                added.push(rewritten);
            }
            pass.replaced.push(object.clone());
            pass.packs += 1;
            pass.blob_entries += dropped;
        }
        if !pass.replaced.is_empty() {
            self.publish_once("eraser", added, pass.replaced.clone())?;
        }
        Ok(pass)
    }
}

/// What one pass wrote.
#[derive(Default)]
struct Pass {
    replaced: Vec<ObjectRef>,
    records: usize,
    segments: usize,
    packs: usize,
    blob_entries: usize,
    shared_kept: usize,
}

/// Every string in `value` that is a content id (64 hexadecimal digits):
/// a blob reference, an entity, a tree root. Taking every one is safe in
/// both directions: on the surviving side it keeps more, and on the erased
/// side an id that is no blob entry erases nothing.
fn content_ids_in(value: &serde_json::Value, into: &mut HashSet<String>) {
    match value {
        serde_json::Value::String(text) => {
            if text.len() == 64 && text.bytes().all(|b| b.is_ascii_hexdigit()) {
                into.insert(text.to_ascii_lowercase());
            }
        }
        serde_json::Value::Array(items) => {
            for item in items {
                content_ids_in(item, into);
            }
        }
        serde_json::Value::Object(map) => {
            for item in map.values() {
                content_ids_in(item, into);
            }
        }
        _ => {}
    }
}

/// `ids` with every blob entry they reach: the chunks a chunk list names
/// and, when `trees` is set, the ids a JSON entry (a directory of a tree)
/// names, transitively.
fn close_over(
    ids: HashSet<String>,
    entries: &HashMap<String, &PackEntry>,
    trees: bool,
) -> HashSet<String> {
    let mut out = HashSet::new();
    let mut queue: Vec<String> = ids.into_iter().collect();
    while let Some(id) = queue.pop() {
        if !out.insert(id.clone()) {
            continue;
        }
        let Some(entry) = entries.get(&id) else {
            continue;
        };
        match &entry.chunks {
            Some(chunks) => queue.extend(chunks.iter().map(ToString::to_string)),
            None if trees && entry.data.first() == Some(&b'{') => {
                if let Ok(value) = serde_json::from_slice::<serde_json::Value>(&entry.data) {
                    let mut named = HashSet::new();
                    content_ids_in(&value, &mut named);
                    queue.extend(named);
                }
            }
            None => {}
        }
    }
    out
}
