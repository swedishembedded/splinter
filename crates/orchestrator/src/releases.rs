// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements immutable, content-addressed model
// releases with full lineage, for its clients. If your team needs
// expertise in model release management, you can procure our services by
// sending an email to info@swedishembedded.com.

//! Releases, and the aliases that point at them.
//!
//! A release is a manifest in the experience database and the file it names (an
//! adapter or a full checkpoint), which is the artifact its candidate was
//! already kept as: nothing is copied, and one file is never two. A
//! [`ReleaseId`] is the digest of the manifest's canonical form, and the
//! manifest names the file by its digest, so one id pins both. The manifest and
//! the release's place in the lineage are made official in one commit; one that
//! already exists is refused. A manifest
//! records the terms of everything the release was made from and how widely it
//! may be handed on; the store refuses one that claims to be unrestricted when
//! those terms do not allow every use, so the rule holds for every caller.
//!
//! An alias is a pointer, so its history is kept: moving one is a
//! compare-and-set on its version ([`ReleaseStore::move_alias`]): it moves only
//! from the release its caller measured against, so two releases decided
//! against the same champion cannot both land, whichever processes decide
//! them, and there is no lock file to go stale. Rolling back is moving to the
//! older release.
//!
//! A server follows an alias through a manifest published beside it
//! ([`ReleaseStore::manifest_path`]): whenever an alias moves, whoever moves
//! it, the manifest `brain serve --adapter-manifest` reads is rewritten to
//! name the adapter the alias now points at and its digest, so the server
//! swaps onto a release and back off it on a rollback without a restart. An
//! alias that points at a full checkpoint has no adapter to name (a
//! checkpoint is a base, which a server is started on), so its manifest is
//! withdrawn rather than left naming an adapter the alias no longer means.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use splinter_core::dataset::DatasetId;
use splinter_core::digest::Digest;
use splinter_core::release::ReleaseId;
use splinter_eval::metric_gate::Evidence;
use splinter_eval::predictive_gate::PredictiveReport;
use splinter_store::artifacts::ArtifactStore;
use splinter_store::experiences::StoreError;
use splinter_store::workspace::Workspace;
use splinter_store::StateRoot;

use crate::error::{io, OrchestratorError};
use crate::release_manifest::ManifestDocument;
pub use crate::release_manifest::{
    ArtifactKind, CertifiedHorizon, FactoryDataset, FactoryPromotion, Provenance, ReleaseGate,
    ReleaseManifest, ReleasedArtifact, MANIFEST_V2, MANIFEST_V3, MANIFEST_V4, RELEASE_FORMAT,
};
use splinter_core::model_ref::is_alias_name;
use splinter_core::terms::Distribution;

const RELEASE: &str = "release";
const REJECTION: &str = "release_rejection";
const ALIAS_PREFIX: &str = "alias-";

/// The longest lineage walked: a guard against a corrupt store, far past
/// any real history.
const MAX_LINEAGE: usize = 10_000;

/// A predictive candidate the gate refused: kept so that "why was it not
/// released" has an answer after the process that decided it is gone. It is
/// content-addressed, so deciding the same candidate on the same numbers again
/// records nothing new, and it never touches an alias.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Rejection {
    /// The candidate's id.
    pub candidate: String,
    /// The alias it was to replace its champion on.
    pub alias: String,
    /// The champion it was measured against; `None` before any release.
    pub champion: Option<ReleaseId>,
    /// The datasets it was trained on.
    pub datasets: Vec<DatasetId>,
    /// The SHA-256 of the checkpoint file it would have released.
    pub checkpoint: Digest,
    /// How widely the release was asked to be handed on.
    pub distribution: Distribution,
    /// The gate, with every number it decided on.
    pub report: PredictiveReport,
    /// What was measured.
    pub metrics: Evidence,
}

/// A release as stored and verified. A release stored in an older format is
/// read as the current one with what it never recorded stated as unknown
/// (see [`MANIFEST_V2`], [`MANIFEST_V3`] and [`MANIFEST_V4`]).
#[derive(Clone, Debug, PartialEq)]
pub struct StoredRelease {
    /// Its id.
    pub id: ReleaseId,
    /// Its file (an adapter or a full checkpoint), a real file at this path.
    pub artifact: PathBuf,
    /// Its manifest.
    pub manifest: ReleaseManifest,
}

impl StoredRelease {
    /// The generation it belongs to: 0 for a release that records none.
    #[must_use]
    pub fn epoch(&self) -> u32 {
        self.manifest.generation.as_ref().map_or(0, |g| g.epoch)
    }

    /// The consolidation release whose checkpoint the weights are built on:
    /// itself when it is a consolidation, else the base its generation mark
    /// names. `None` is the configured base.
    #[must_use]
    pub fn base_release(&self) -> Option<ReleaseId> {
        let mark = self.manifest.generation.as_ref()?;
        if self.is_consolidation() {
            Some(self.id.clone())
        } else {
            mark.base.clone()
        }
    }

    /// Whether it is a consolidation: a full checkpoint that is the base of
    /// the generation it opens.
    #[must_use]
    pub fn is_consolidation(&self) -> bool {
        self.manifest.artifact.kind() == ArtifactKind::FullCheckpoint
            && self.manifest.generation.is_some()
    }

    /// The adapter file brain loads on a base; refused for a release that is
    /// not an adapter, which has none.
    pub fn adapter(&self) -> Result<&Path, OrchestratorError> {
        match self.manifest.artifact.kind() {
            ArtifactKind::Adapter => Ok(&self.artifact),
            kind => Err(OrchestratorError::Refused(format!(
                "release {} is a {kind:?}, not an adapter: it has no adapter file to load on a base",
                self.id
            ))),
        }
    }
}

/// The releases of one state root.
#[derive(Clone, Debug)]
pub struct ReleaseStore {
    workspace: Workspace,
    artifacts: ArtifactStore,
    serving: PathBuf,
}

impl ReleaseStore {
    /// The store over `workspace`, with its files under `root`.
    #[must_use]
    pub fn new(workspace: &Workspace, root: &StateRoot) -> Self {
        Self {
            workspace: workspace.clone(),
            artifacts: ArtifactStore::new(workspace, root),
            serving: root.serving(),
        }
    }

    /// Stores `manifest`, whose adapter must already be kept as an artifact
    /// whose SHA-256 is the manifest's adapter digest, and records where the
    /// release came from, in one commit. Refused when the release already
    /// exists: a release is written once.
    pub fn put(&self, manifest: &ReleaseManifest) -> Result<StoredRelease, OrchestratorError> {
        if manifest.format != RELEASE_FORMAT {
            return Err(OrchestratorError::Refused(format!(
                "release of candidate {}: format {:?} is not {RELEASE_FORMAT}, the only format \
                 written",
                manifest.candidate, manifest.format
            )));
        }
        if manifest.distribution == Distribution::Unrestricted {
            manifest
                .terms
                .permits_unrestricted_release()
                .map_err(|why| {
                    OrchestratorError::Refused(format!(
                        "release of candidate {} cannot be unrestricted: {why}; release it as \
                         restricted to keep it local",
                        manifest.candidate
                    ))
                })?;
        }
        if let ReleasedArtifact::FullCheckpoint { architecture, .. } = &manifest.artifact {
            if architecture.trim().is_empty() {
                return Err(OrchestratorError::Refused(format!(
                    "release of candidate {}: a full checkpoint must name its architecture",
                    manifest.candidate
                )));
            }
        }
        let kept = self.artifacts.get(manifest.artifact.stored())?;
        let expected = manifest.artifact.content_digest();
        if kept.sha256.as_ref() != Some(expected) {
            return Err(OrchestratorError::Refused(format!(
                "release of candidate {}: the {:?} {} is kept with SHA-256 {}, not the {expected} \
                 the manifest names",
                manifest.candidate,
                manifest.artifact.kind(),
                kept.digest,
                kept.sha256
                    .as_ref()
                    .map_or_else(|| "none".to_string(), ToString::to_string),
            )));
        }
        let id = ReleaseId(self.workspace.record_release(
            manifest,
            "release",
            &manifest.candidate,
            manifest.parent.as_ref().map(|p| &p.0),
        )?);
        self.get(&id)
    }

    /// The release `id`, verified: the manifest hashes to `id`, and its
    /// adapter is there at the size that was kept.
    pub fn get(&self, id: &ReleaseId) -> Result<StoredRelease, OrchestratorError> {
        let manifest = self.manifest(id)?;
        let artifact = self.artifacts.path(manifest.artifact.stored())?;
        Ok(StoredRelease {
            id: id.clone(),
            artifact,
            manifest,
        })
    }

    /// The manifest of release `id`, checked against `id`, without its
    /// artifact: what listing, lineage and withdrawal checks read, which hold
    /// for a release whose artifact was erased.
    pub fn manifest(&self, id: &ReleaseId) -> Result<ReleaseManifest, OrchestratorError> {
        let document: ManifestDocument =
            self.workspace
                .get_document(RELEASE, &id.0)?
                .ok_or_else(|| OrchestratorError::NotFound {
                    what: "release",
                    id: id.to_string(),
                })?;
        Ok(document.into_manifest())
    }

    /// Every stored release's id, in id order.
    pub fn list(&self) -> Result<Vec<ReleaseId>, OrchestratorError> {
        Ok(self
            .workspace
            .document_ids(RELEASE)?
            .into_iter()
            .map(ReleaseId)
            .collect())
    }

    /// Records that the gate refused a candidate. Recording the same
    /// rejection again changes nothing; returns its address.
    pub fn record_rejection(&self, rejection: &Rejection) -> Result<Digest, OrchestratorError> {
        Ok(self.workspace.put_document(REJECTION, rejection)?)
    }

    /// Every recorded rejection, in the order they were recorded.
    pub fn rejections(&self) -> Result<Vec<Rejection>, OrchestratorError> {
        self.workspace
            .documents_in_order(REJECTION)?
            .into_iter()
            .map(|id| {
                self.workspace.get_document(REJECTION, &id)?.ok_or_else(|| {
                    OrchestratorError::NotFound {
                        what: "release rejection",
                        id: id.to_string(),
                    }
                })
            })
            .collect()
    }

    /// The release made from `candidate`, if one was made: a candidate is
    /// released at most once.
    pub fn of_candidate(
        &self,
        candidate: &str,
    ) -> Result<Option<StoredRelease>, OrchestratorError> {
        for id in self.list()? {
            let release = self.get(&id)?;
            if release.manifest.candidate == candidate {
                return Ok(Some(release));
            }
        }
        Ok(None)
    }

    /// The release `alias` points at; `None` when it points nowhere yet.
    pub fn alias(&self, alias: &str) -> Result<Option<ReleaseId>, OrchestratorError> {
        let name = self.pointer(alias)?;
        self.workspace.refresh()?;
        match self.workspace.pointer(&name)? {
            None => Ok(None),
            Some((_, value)) => Digest::parse(&value)
                .map(|digest| Some(ReleaseId(digest)))
                .map_err(|e| OrchestratorError::Refused(format!("alias {alias} is corrupt: {e}"))),
        }
    }

    /// Every alias and the release it points at.
    pub fn aliases(&self) -> Result<BTreeMap<String, ReleaseId>, OrchestratorError> {
        self.workspace.refresh()?;
        let mut aliases = BTreeMap::new();
        for (name, value) in self.workspace.pointers(ALIAS_PREFIX)? {
            let Some(alias) = name.strip_prefix(ALIAS_PREFIX).filter(|a| is_alias_name(a)) else {
                continue;
            };
            let digest = Digest::parse(&value).map_err(|e| {
                OrchestratorError::Refused(format!("alias {alias} is corrupt: {e}"))
            })?;
            aliases.insert(alias.to_string(), ReleaseId(digest));
        }
        Ok(aliases)
    }

    /// Points `alias` at `to`, provided it still points at `from` (`None`:
    /// nowhere yet); refused otherwise, naming where it points now. `to` must
    /// be a stored release. `at` stamps the move.
    pub fn move_alias(
        &self,
        alias: &str,
        from: Option<&ReleaseId>,
        to: &ReleaseId,
        at: &str,
    ) -> Result<(), OrchestratorError> {
        self.get(to)?;
        let pointer = self.pointer(alias)?;
        match self
            .workspace
            .move_pointer(&pointer, from.map(|id| id.0.as_str()), to.0.as_str(), at)
        {
            Ok(_) => self.publish_manifest(alias).map_err(|e| {
                OrchestratorError::Refused(format!(
                    "alias {alias} moved to {to}, but the manifest a server follows was not \
                     updated: {e}; it is rewritten by the next move of the alias, or by \
                     `publish_manifest`"
                ))
            }),
            Err(StoreError::PointerConflict {
                found, expected, ..
            }) => Err(OrchestratorError::Refused(format!(
                "alias {alias} moved to {} while this was decided against {}; decide again",
                found.unwrap_or_else(|| "nothing".into()),
                expected.unwrap_or_else(|| "nothing".into()),
            ))),
            Err(other) => Err(other.into()),
        }
    }

    /// The manifest a server following `alias` reads
    /// (`brain serve --adapter-manifest <this>`).
    pub fn manifest_path(&self, alias: &str) -> Result<PathBuf, OrchestratorError> {
        self.pointer(alias)?;
        Ok(self.serving.join(format!("{alias}.json")))
    }

    /// Rewrites the manifest of `alias` to name what it points at now: the
    /// adapter of that release and its digest, atomically. An alias that
    /// points nowhere, or at a full checkpoint, has its manifest withdrawn.
    /// Idempotent; every move of an alias does it, and a caller that
    /// finds an alias already at the release it wants (a release resumed
    /// after its process died) does it to repair a manifest the death left
    /// behind.
    pub fn publish_manifest(&self, alias: &str) -> Result<(), OrchestratorError> {
        let path = self.manifest_path(alias)?;
        let Some(id) = self.alias(alias)? else {
            return splinter_model::manifest::withdraw_adapter_manifest(&path).map_err(io(&path));
        };
        let release = self.get(&id)?;
        match release.manifest.artifact.kind() {
            ArtifactKind::Adapter => {
                let adapter =
                    std::path::absolute(&release.artifact).map_err(io(&release.artifact))?;
                splinter_model::manifest::write_adapter_manifest(
                    &path,
                    &adapter,
                    release.manifest.artifact.content_digest(),
                )
                .map_err(io(&path))
            }
            ArtifactKind::FullCheckpoint => {
                splinter_model::manifest::withdraw_adapter_manifest(&path).map_err(io(&path))
            }
        }
    }

    /// Where an alias has pointed, oldest first: the release and when it was
    /// moved there.
    pub fn alias_history(
        &self,
        alias: &str,
    ) -> Result<Vec<(ReleaseId, String)>, OrchestratorError> {
        let pointer = self.pointer(alias)?;
        self.workspace.refresh()?;
        self.workspace
            .pointer_history(&pointer)?
            .into_iter()
            .map(|m| {
                Digest::parse(&m.value)
                    .map(|d| (ReleaseId(d), m.at))
                    .map_err(|e| {
                        OrchestratorError::Refused(format!("alias {alias} is corrupt: {e}"))
                    })
            })
            .collect()
    }

    /// `id` and the releases it descends from, newest first.
    pub fn lineage(&self, id: &ReleaseId) -> Result<Vec<StoredRelease>, OrchestratorError> {
        let mut lineage: Vec<StoredRelease> = Vec::new();
        let mut next = Some(id.clone());
        while let Some(id) = next {
            if lineage.len() >= MAX_LINEAGE || lineage.iter().any(|r| r.id == id) {
                return Err(OrchestratorError::Refused(format!(
                    "the lineage of release {id} does not end; the release store is corrupt"
                )));
            }
            let release = self.get(&id)?;
            next = release.manifest.parent.clone();
            lineage.push(release);
        }
        Ok(lineage)
    }

    fn pointer(&self, alias: &str) -> Result<String, OrchestratorError> {
        if !is_alias_name(alias) {
            return Err(OrchestratorError::Refused(format!(
                "{alias:?} is not an alias name: a lowercase letter, then up to 63 lowercase \
                 letters, digits, - or _"
            )));
        }
        Ok(format!("{ALIAS_PREFIX}{alias}"))
    }
}
