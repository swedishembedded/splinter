// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements consent-bound learning from customer
// records, including erasure of what a customer withdrew, for its clients.
// If your team needs expertise in deletion obligations for model
// improvement, you can procure our services by sending an email to
// info@swedishembedded.com.

//! Erasing stored experiences, sources and artifacts for good
//! ([`Workspace::erase`]).
//!
//! An experience is its record, the record of its place in the graph and its
//! attempt with every record of it (which hold its messages); its
//! annotations are evaluations of those records and go with them. A source
//! is its record and the content of its parts. The database takes them out
//! of every file and moves every pin past them
//! (`splinter_expdb::Database::erase`); an artifact is deleted and written off
//! as erased. A database in the packed layout keeps a removed object's bytes
//! in its pack file until it is repacked, so it is repacked: that needs a
//! process with no database open, which is why erasing retires this
//! workspace's handle (see [`Workspace::erase`]).

use std::collections::BTreeSet;

use serde::Serialize;
use splinter_core::digest::Digest;
use splinter_core::experience::ExperienceId;
use splinter_core::source::SourceId;
use splinter_expdb::backend::Layout;
use splinter_expdb::compact::{ErasePlan, Erased};

use crate::artifacts::ArtifactStore;
use crate::error::StoreError;
use crate::projection::{projection_address, projection_of};
use crate::recovery::Loss;
use crate::workspace::{content_id, StatePacked, Workspace};

/// What to erase.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Erasure {
    /// Experiences, with their graph and annotations.
    pub experiences: Vec<ExperienceId>,
    /// Sources, with their parts' content.
    pub sources: Vec<SourceId>,
    /// Artifacts to delete and write off, each with why.
    pub artifacts: Vec<(Digest, String)>,
}

/// What an erasure did.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct StoreErased {
    /// What the database took out.
    pub database: Erased,
    /// Artifacts deleted (those already written off are not counted).
    pub artifacts: usize,
    /// The repack of a packed database; `None` for a loose one, whose
    /// removed objects are deleted files already.
    pub repacked: Option<StatePacked>,
}

impl Workspace {
    /// Erases what `erasure` names (see the module documentation).
    ///
    /// The database is repacked when its layout is packed, from a handle of
    /// its own: this workspace's open handle names the old files afterwards,
    /// so the caller opens a new workspace to go on.
    ///
    /// # Errors
    /// A store cannot be read or written; the repack was refused because
    /// another process wrote to the database while it was copied (the erased
    /// records are gone from the live files either way, and `state pack`
    /// drops their bytes once the state is idle).
    pub fn erase(&self, erasure: &Erasure) -> Result<StoreErased, StoreError> {
        let mut plan = ErasePlan::default();
        for id in &erasure.experiences {
            let entity = content_id(&id.0)?;
            let projection = content_id(&projection_address(id))?;
            let attempt = projection_of(self, id).ok().map(|p| p.attempt);
            let records = self.read_or_default(|s| {
                let snapshot = s.snapshot()?;
                Ok([snapshot.entity(&entity)?, snapshot.entity(&projection)?])
            })?;
            plan.records.extend(records.into_iter().flatten());
            plan.attempts.extend(attempt);
        }
        for id in &erasure.sources {
            let entity = content_id(&id.0)?;
            let record = self.read_or_default(|s| s.snapshot()?.entity(&entity))?;
            plan.records.extend(record);
        }
        let artifacts = ArtifactStore::new(self, self.root());
        let mut erased_artifacts = 0;
        let mut seen = BTreeSet::new();
        for (digest, why) in &erasure.artifacts {
            if !seen.insert(digest.clone()) || artifacts.written_off(digest)? {
                continue;
            }
            // Written off first: from then on every use of it is refused with
            // its digest, as for a loss, and verification does not report it
            // missing; then the file goes.
            artifacts.get(digest)?;
            self.write_off(
                &crate::workspace::loss_name("artifact", digest.hex()),
                &Loss {
                    kind: "artifact".into(),
                    id: digest.to_string(),
                    detail: format!("erased: {why}"),
                    records: 0,
                },
            )?;
            artifacts.delete_file(digest)?;
            erased_artifacts += 1;
        }
        self.commit()?;
        let database = if plan.is_empty() {
            Erased::default()
        } else {
            let erased = self.database()?.erase(&plan)?;
            self.refresh()?;
            erased
        };
        let packed = Layout::of_root(&self.root().expdb())? == Some(Layout::Packed);
        let repacked = if packed && database != Erased::default() {
            Some(Workspace::at(self.root()).pack_state()?)
        } else {
            None
        };
        Ok(StoreErased {
            database,
            artifacts: erased_artifacts,
            repacked,
        })
    }
}
