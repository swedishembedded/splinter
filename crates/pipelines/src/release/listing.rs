// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements gated self-improvement loops where a model
// update is adopted only on held-out evidence. If your team needs expertise
// in evaluation-gated fine-tuning, you can procure our services by sending
// an email to info@swedishembedded.com.

//! `release list` and `rollback`: what has been released, and moving an
//! alias back along the lineage it came by.

use serde::Serialize;
use splinter_core::digest::Digest;
use splinter_core::release::ReleaseId;
use splinter_orchestrator::context::Context;
use splinter_orchestrator::error::OrchestratorError;
use splinter_orchestrator::releases::ArtifactKind;

/// One release, as `release list` shows it.
#[derive(Clone, Debug, Serialize)]
pub struct ReleaseLine {
    /// Its id.
    pub id: ReleaseId,
    /// When it was released.
    pub created_at: String,
    /// The candidate it was.
    pub candidate: String,
    /// The release it was trained from.
    pub parent: Option<ReleaseId>,
    /// What kind of file it is.
    pub kind: ArtifactKind,
    /// Its file's digest: an adapter's, or a full checkpoint's.
    pub artifact_digest: Digest,
    /// The aliases pointing at it.
    pub aliases: Vec<String>,
    /// The learning-factory run's release it was admitted from
    /// (`RUN#STAGE`); `None` for a release one of Splinter's gates decided.
    pub run: Option<String>,
    /// It was trained on data withdrawn since, or continues a release that
    /// was: it still holds what it learned from it, and training does not
    /// continue it.
    pub holds_withdrawn: bool,
    /// Its artifact was deleted on request (`release delete-artifact`): it
    /// stays listed as lineage, and nothing can load it.
    pub artifact_deleted: bool,
}

/// What `release list` reports.
#[derive(Clone, Debug, Serialize)]
pub struct ReleaseList {
    /// Every release, oldest first.
    pub releases: Vec<ReleaseLine>,
}

/// Every release under the state root, each manifest checked against its
/// id, oldest first. A release whose artifact was deleted is listed as
/// such.
pub fn list(ctx: &Context) -> Result<ReleaseList, OrchestratorError> {
    let store = ctx.releases();
    let aliases = store.aliases()?;
    let mut held = crate::withdrawals::Held::new(ctx)?;
    let artifacts = ctx.artifacts();
    let mut releases = Vec::new();
    for id in store.list()? {
        let manifest = store.manifest(&id)?;
        let artifact_deleted = artifacts.written_off(manifest.artifact.stored())?;
        if !artifact_deleted {
            // Its file is there at the size kept.
            store.get(&id)?;
        }
        releases.push(ReleaseLine {
            artifact_deleted,
            holds_withdrawn: held.release(&id)?,
            aliases: aliases
                .iter()
                .filter(|(_, target)| **target == id)
                .map(|(name, _)| name.clone())
                .collect(),
            run: manifest
                .gate
                .factory()
                .map(|f| format!("{}#{}", f.run, f.stage)),
            kind: manifest.artifact.kind(),
            artifact_digest: manifest.artifact.content_digest().clone(),
            created_at: manifest.created_at,
            candidate: manifest.candidate,
            parent: manifest.parent,
            id,
        });
    }
    releases.sort_by(|a, b| (&a.created_at, &a.id).cmp(&(&b.created_at, &b.id)));
    Ok(ReleaseList { releases })
}

/// A rollback to make: the alias, the release to move it to (the one its
/// current release was trained from when `None`), and whether it was
/// approved. An unapproved rollback is checked and planned, not made.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, serde::Deserialize)]
pub struct RollbackRequest {
    /// The alias.
    pub alias: String,
    /// The earlier release, by id or a unique prefix of its digits.
    pub to: Option<String>,
    /// The person approved moving the alias.
    pub approved: bool,
}

/// What `rollback` reports.
#[derive(Clone, Debug, Serialize)]
pub struct RolledBack {
    /// The alias.
    pub alias: String,
    /// The release it pointed at.
    pub from: ReleaseId,
    /// The release it points at now, or would on approval.
    pub to: ReleaseId,
    /// The digest of the artifact of `to`, checked against its file.
    pub artifact_digest: Digest,
    /// Whether the alias moved (only on approval).
    pub moved: bool,
    /// Where the alias has pointed, oldest first, with when; the move made
    /// last when it moved.
    pub history: Vec<(ReleaseId, String)>,
}

/// The release `wanted` names among `ids`: the whole id or a unique prefix
/// of its digits.
fn named(ids: &[ReleaseId], wanted: &str) -> Result<ReleaseId, OrchestratorError> {
    let digits = wanted.split_once(':').map_or(wanted, |(_, hex)| hex);
    let found: Vec<&ReleaseId> = ids
        .iter()
        .filter(|id| !digits.is_empty() && id.0.hex().starts_with(digits))
        .collect();
    match found.as_slice() {
        [one] => Ok((*one).clone()),
        [] => Err(OrchestratorError::Refused(format!(
            "no release {wanted} under this state root"
        ))),
        many => Err(OrchestratorError::Refused(format!(
            "{} releases match {wanted}; name more of its digits",
            many.len()
        ))),
    }
}

/// Points `request.alias` at an earlier release: one it pointed at before
/// or one its current release descends from (by default the release the
/// current one was trained from), whose artifact is checked present and
/// unchanged. Without approval nothing moves and the plan is reported.
/// Moving keeps the alias's history: the rollback is one more move.
///
/// # Errors
/// The alias points at no release, there is no earlier release, the one
/// named is not earlier on this alias, its artifact is missing or changed,
/// or the alias moved meanwhile.
pub fn rollback(ctx: &Context, request: &RollbackRequest) -> Result<RolledBack, OrchestratorError> {
    let alias = request.alias.as_str();
    let store = ctx.releases();
    let Some(from) = store.alias(alias)? else {
        return Err(OrchestratorError::Refused(format!(
            "alias {alias} points at no release; there is nothing to roll back"
        )));
    };
    let lineage: Vec<ReleaseId> = store.lineage(&from)?.into_iter().map(|r| r.id).collect();
    let history = store.alias_history(alias)?;
    let to = match &request.to {
        None => store.get(&from)?.manifest.parent.ok_or_else(|| {
            OrchestratorError::Refused(format!(
                "release {from} is the first {alias} has had; there is no previous release to \
                 roll back to"
            ))
        })?,
        Some(wanted) => {
            let mut earlier: Vec<ReleaseId> = lineage.iter().skip(1).cloned().collect();
            earlier.extend(
                history
                    .iter()
                    .map(|(id, _)| id.clone())
                    .filter(|id| *id != from),
            );
            earlier.sort();
            earlier.dedup();
            named(&earlier, wanted).map_err(|_| {
                OrchestratorError::Refused(format!(
                    "{wanted} is not a release {alias} pointed at before, nor one {from} descends \
                     from; a rollback moves an alias only back"
                ))
            })?
        }
    };
    let artifact_digest = super::standalone::verified_artifact(&store.get(&to)?)?;
    if request.approved {
        store.move_alias(alias, Some(&from), &to, &ctx.clock().utc_now())?;
        ctx.repin_policy(alias);
    }
    Ok(RolledBack {
        alias: alias.into(),
        from,
        to,
        artifact_digest,
        moved: request.approved,
        history: store.alias_history(alias)?,
    })
}
