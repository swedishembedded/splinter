// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements model releases that deploy without the
// system that trained them, every artifact verified and its evidence beside
// it, for its clients. If your team needs expertise in shipping fine-tuned
// local models, you can procure our services by sending an email to
// info@swedishembedded.com.

//! A release a run's `promotion` stage made, read for it to leave the run:
//! the champion it promoted (its adapter, or a full candidate's checkpoint,
//! verified against the record), the
//! promoted candidate's own record (what brain reported it was trained on,
//! the method and parameters), every candidate's evaluation as the release
//! judged it, and the dataset product the candidate was trained on.
//! A release that promoted nothing has no model of its own and is refused.

use std::path::{Path, PathBuf};

use serde_json::Value;
use splinter_core::digest::Digest;
use splinter_core::factory::product::{DatasetProduct, ModelCandidate};
use splinter_core::terms::Terms;

use crate::champion::{self, Champion, RELEASE_FILE};
use crate::recipe::ModelRef;
use crate::registry::Registry;
use crate::view::DATASET_FILE;

/// A run's release of a promoted candidate.
#[derive(Clone, Debug, PartialEq)]
pub struct PromotedRelease {
    /// How it was named: the run, or `RUN#STAGE`.
    pub name: String,
    /// The run that holds it.
    pub run: PathBuf,
    /// Its release stage.
    pub stage: String,
    /// Its record (`release.json`) as the stage wrote it.
    pub record: Value,
    /// The champion it promoted, its adapter or checkpoint verified.
    pub champion: Champion,
    /// The promoted candidate as its training stage recorded it.
    pub candidate: ModelCandidate,
    /// The base checkpoint's digest, as brain reported training on it; an
    /// adapter always records it, a full candidate when brain reported it.
    pub base_digest: Option<Digest>,
    /// The terms of the dataset the candidate was trained on; `None` when
    /// it stated none.
    pub terms: Option<Terms>,
    /// That dataset's product (its directory is the run's stage the
    /// release names); `None` when the release records no dataset.
    pub dataset: Option<DatasetProduct>,
}

impl PromotedRelease {
    /// The adapter file, verified against the record.
    #[must_use]
    pub fn adapter(&self) -> Option<&Path> {
        self.champion.adapter.as_deref()
    }

    /// A full candidate's checkpoint directory, every file verified
    /// against the record.
    #[must_use]
    pub fn checkpoint(&self) -> Option<&Path> {
        self.champion.checkpoint.as_deref()
    }

    /// The model the champion is served from: the base an adapter rides on,
    /// or the model a full candidate was installed as.
    #[must_use]
    pub fn base(&self) -> &ModelRef {
        &self.champion.record.base
    }
}

fn read_json<T: serde::de::DeserializeOwned>(path: &Path) -> Result<T, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    serde_json::from_slice(&bytes).map_err(|e| format!("{}: {e}", path.display()))
}

/// The release `name` names (a run directory under `repository`, its
/// champion's release, or `RUN#STAGE`), whose recipe is compiled against
/// `registry` to find its release.
///
/// # Errors
/// The run has no such release, it promoted no candidate, its adapter or
/// checkpoint is missing or changed, or the candidate's record cannot be
/// read or (for an adapter) names no base digest.
pub fn promoted(
    repository: &Path,
    name: &str,
    registry: &Registry,
) -> Result<PromotedRelease, String> {
    let reference: ModelRef = format!("{}:{name}", crate::recipe::CHAMPION)
        .parse()
        .map_err(|e| format!("{name}: {e}"))?;
    let champion = champion::load(repository, &reference, registry)?;
    let record: Value = read_json(&champion.release.join(RELEASE_FILE))?;
    let stage = champion
        .release
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default();
    let run = champion
        .release
        .parent()
        .map(Path::to_path_buf)
        .unwrap_or_default();
    let Some(promoted) = record["promoted"].as_str() else {
        return Err(format!(
            "{name}: the release {stage} promoted no candidate, so it holds no adapter of its \
             own (it keeps {}); name the release that promoted it",
            champion.record.base
        ));
    };
    if champion.adapter.is_none() && champion.checkpoint.is_none() {
        return Err(format!(
            "{name}: the release {stage} records no adapter or checkpoint for {promoted}"
        ));
    }
    let candidate: ModelCandidate = read_json(
        &run.join(promoted)
            .join(crate::run::training::CANDIDATE_FILE),
    )?;
    let base_digest = match candidate.report["base_digest"].as_str() {
        Some(d) => Some(Digest::parse(d).map_err(|e| format!("{name}: base digest {d}: {e}"))?),
        None if champion.adapter.is_some() => {
            return Err(format!(
                "{name}: the training of {promoted} recorded no base digest, so the base its \
                 adapter binds to is not known"
            ))
        }
        None => None,
    };
    let dataset = match record["trained_from"]["dataset"].as_str() {
        Some(dataset) => Some(read_json::<DatasetProduct>(
            &run.join(dataset).join(DATASET_FILE),
        )?),
        None => None,
    };
    let terms = dataset.as_ref().and_then(|d| d.terms.clone());
    Ok(PromotedRelease {
        name: name.to_owned(),
        run,
        stage,
        record,
        champion,
        candidate,
        base_digest,
        terms,
        dataset,
    })
}
