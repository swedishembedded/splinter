// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements model releases promoted only on an
// independent, pre-registered verdict, for its clients. If your team needs
// expertise in safe model release processes, you can procure our services
// by sending an email to info@swedishembedded.com.

//! The champion a release records: its base, and the adapter or checkpoint
//! it is served with, copied into the release product with their digests.

use std::path::PathBuf;

use splinter_core::digest::Digest;
use splinter_store::factory::products::Staging;

use super::super::{io, RunError};
use crate::champion::{ChampionRecord, CheckpointRecord, ADAPTER_FILE, CHECKPOINT_DIR};
use crate::recipe::ModelRef;

/// What a champion is served with beside its base.
pub(super) enum Weights {
    /// The base alone.
    None,
    /// An adapter file and its SHA-256.
    Adapter(PathBuf, Digest),
    /// A checkpoint's files: each where it is now, and its path in the
    /// checkpoint (`checkpoint/<path>` in a candidate's product, `<path>` in
    /// a kept champion's) with its SHA-256.
    Checkpoint(Vec<(PathBuf, splinter_core::factory::execution::FileRef)>),
}

/// A kept champion's checkpoint file under the name a candidate's product
/// gives it, so both are kept by one rule.
pub(super) fn kept_file(
    file: &splinter_core::factory::execution::FileRef,
) -> splinter_core::factory::execution::FileRef {
    splinter_core::factory::execution::FileRef {
        path: format!(
            "{}{}",
            splinter_core::factory::product::CHECKPOINT_PREFIX,
            file.path
        ),
        digest: file.digest.clone(),
    }
}

pub(super) fn champion_record(
    staging: &Staging,
    base: ModelRef,
    weights: Weights,
    candidate: Option<String>,
) -> Result<ChampionRecord, RunError> {
    let copy = |source: &std::path::Path, relative: &str| -> Result<(), RunError> {
        let target = staging.path().join(relative);
        if let Some(parent) = target.parent() {
            std::fs::create_dir_all(parent).map_err(io(parent))?;
        }
        std::fs::copy(source, &target).map_err(io(source))?;
        Ok(())
    };
    let (mut adapter, mut adapter_digest, mut checkpoint) = (None, None, None);
    match weights {
        Weights::None => {}
        Weights::Adapter(source, digest) => {
            copy(&source, ADAPTER_FILE)?;
            adapter = Some(ADAPTER_FILE.to_owned());
            adapter_digest = Some(digest);
        }
        Weights::Checkpoint(files) => {
            let mut kept = Vec::with_capacity(files.len());
            for (source, file) in files {
                let path = file
                    .path
                    .strip_prefix(splinter_core::factory::product::CHECKPOINT_PREFIX)
                    .unwrap_or(&file.path)
                    .to_owned();
                copy(&source, &format!("{CHECKPOINT_DIR}/{path}"))?;
                kept.push(splinter_core::factory::execution::FileRef {
                    path,
                    digest: file.digest,
                });
            }
            checkpoint = Some(CheckpointRecord {
                dir: CHECKPOINT_DIR.to_owned(),
                files: kept,
            });
        }
    }
    Ok(ChampionRecord {
        base,
        adapter,
        adapter_digest,
        candidate,
        checkpoint,
    })
}
