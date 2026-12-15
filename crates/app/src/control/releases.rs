// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements model releases that deploy without the
// system that trained them, every artifact verified and its evidence beside
// it, for its clients. If your team needs expertise in shipping fine-tuned
// local models, you can procure our services by sending an email to
// info@swedishembedded.com.

//! The Models view's release actions, through the SDK's release tools: a
//! release (an adapter, or a full candidate's checkpoint) exported as a
//! directory plain brain serves (`release::standalone::export_release`), an
//! adapter merged into its base through brain (`release::merge::merge`),
//! written as one quantized GGUF by brain's export job (an adapter's merge, or
//! the checkpoint itself: `release::gguf::export_gguf`), published to a model repository
//! (`hub::publish_model`, private unless approved public) and an alias
//! rolled back (`release::rollback`). A run's promoted release is named
//! `RUN#STAGE`, a stored one by its id. A public publication and a rollback
//! are first planned and checked, the plan shown for a yes; the approved
//! request carries the identity the plan drew, and is refused when the
//! release or the alias is another by then.

use std::path::{Path, PathBuf};

use splinter_sdk::hub::{plan_model_publication, publish_model, Hub, ModelPublishRequest};
use splinter_sdk::release::{self, RollbackRequest};
use splinter_sdk::Splinter;

use super::{Outcome, Request};
use crate::sanitize::clean_line;

/// A release action asked from the Models view.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ReleaseAsk {
    /// The release written as a directory plain brain serves.
    Export {
        /// The release: `RUN#STAGE`, or a stored release's id.
        release: String,
        /// A new or empty directory inside the project.
        out: String,
    },
    /// The adapter folded into its base through brain.
    Merge {
        /// The release.
        release: String,
        /// A new directory inside the project.
        out: String,
    },
    /// The release merged and written as one quantized GGUF through brain.
    Gguf {
        /// The release.
        release: String,
        /// The quantized tier (`Q8_0`, `Q4_K`, ...).
        tier: String,
        /// A new directory inside the project.
        out: String,
    },
    /// The release published to a model repository.
    Publish {
        /// The release.
        release: String,
        /// The model repository, `owner/name`.
        repo: String,
        /// The model's licence; the base's own when not named.
        license: Option<String>,
        /// Public, on approval.
        public: bool,
        /// A file holding the Hub's access token, inside the project or
        /// absolute (read, never shown).
        token_file: Option<String>,
        /// The Hub; the public one when not named.
        endpoint: Option<String>,
        /// The identity the approved plan drew; `None` until approved.
        approved: Option<String>,
    },
    /// An alias moved back to an earlier release.
    Rollback {
        /// The alias.
        alias: String,
        /// The release it moves to; the one its release was trained from
        /// when not named.
        to: Option<String>,
        /// The release the alias pointed at when the plan was approved;
        /// `None` until approved.
        approved: Option<String>,
    },
}

impl ReleaseAsk {
    /// What it does, for a notice that it failed.
    #[must_use]
    pub fn what(&self) -> String {
        match self {
            ReleaseAsk::Export { release, out } => format!("exporting {release} into {out}"),
            ReleaseAsk::Merge { release, out } => format!("merging {release} into {out}"),
            ReleaseAsk::Gguf { release, tier, out } => {
                format!("exporting {release} as a {tier} GGUF into {out}")
            }
            ReleaseAsk::Publish { release, repo, .. } => format!("publishing {release} to {repo}"),
            ReleaseAsk::Rollback { alias, .. } => format!("rolling {alias} back"),
        }
    }

    /// Whether it writes: a read-only session does none of them.
    #[must_use]
    pub fn command(&self) -> String {
        match self {
            ReleaseAsk::Export { release, out } => {
                format!("`splinter release export '{release}' --out {out}` exports it")
            }
            ReleaseAsk::Merge { release, out } => {
                format!("`splinter release merge '{release}' --out {out}` merges it")
            }
            ReleaseAsk::Gguf { release, tier, out } => format!(
                "`splinter release export '{release}' --out {out} --gguf {tier}` exports it"
            ),
            ReleaseAsk::Publish { release, repo, .. } => {
                format!("`splinter publish model '{release}' --repo {repo}` publishes it")
            }
            ReleaseAsk::Rollback { alias, .. } => {
                format!("`splinter rollback {alias}` rolls it back")
            }
        }
    }
}

fn text(e: impl ToString) -> String {
    clean_line(&e.to_string())
}

/// Performs `ask` with `splinter`, a directory it writes at `out` (checked
/// inside the project) and the project `root`.
pub(super) fn perform(
    splinter: &Splinter,
    root: &Path,
    out: Option<PathBuf>,
    ask: &ReleaseAsk,
) -> Result<Outcome, String> {
    let ctx = splinter.context();
    match ask {
        ReleaseAsk::Export { release, .. } => {
            let dir = out.ok_or("an export names a directory")?;
            let done = release::standalone::export_release(&ctx, release, &dir).map_err(text)?;
            Ok(Outcome::Done(clean_line(&format!(
                "exported {} ({}) into {}; serve it with brain alone: {}",
                done.release,
                done.model.describe(),
                dir.strip_prefix(root).unwrap_or(&dir).display(),
                done.serve
            ))))
        }
        ReleaseAsk::Merge { release, .. } => {
            let dir = out.ok_or("a merge names a directory")?;
            let merged = release::merge::merge(
                &ctx,
                splinter.trainer(),
                release,
                &dir,
                &splinter_sdk::agent::CancelToken::new(),
            )
            .map_err(text)?;
            Ok(Outcome::Done(clean_line(&format!(
                "merged {} into {} through brain: weights {} ({})",
                merged.release,
                merged.base_model,
                merged.weights.display(),
                merged.weights_digest
            ))))
        }
        ReleaseAsk::Gguf { release, tier, .. } => {
            let dir = out.ok_or("an export names a directory")?;
            let done = release::gguf::export_gguf(
                &ctx,
                splinter.trainer(),
                release,
                tier,
                &dir,
                &splinter_sdk::agent::CancelToken::new(),
            )
            .map_err(text)?;
            let made_from = match &done.checkpoint_digest {
                Some(digest) => format!(
                    "from its checkpoint {digest}, trained from {}",
                    done.base_model
                ),
                None => format!("its merge into {} recorded beside it", done.base_model),
            };
            Ok(Outcome::Done(clean_line(&format!(
                "exported {} as {} through brain: {} bytes ({}), {made_from}",
                done.release,
                done.file.strip_prefix(root).unwrap_or(&done.file).display(),
                done.bytes,
                done.artifact_digest,
            ))))
        }
        ReleaseAsk::Publish {
            release,
            repo,
            license,
            public,
            token_file,
            endpoint,
            approved,
        } => {
            let request = ModelPublishRequest {
                release: release.clone(),
                repo: repo.clone(),
                license: license.clone(),
                public: *public,
            };
            if *public && approved.is_none() {
                return plan_public(&ctx, ask, &request);
            }
            if let Some(drawn) = approved {
                let now = release::model::named(&ctx, release).map_err(text)?;
                if &now.identity.to_string() != drawn {
                    return Err(format!(
                        "{release} is another release than the one approved ({drawn}); nothing \
                         was published"
                    ));
                }
            }
            let hub = hub(root, token_file.as_deref(), endpoint.as_deref())?;
            let published = publish_model(&ctx, &hub, &request).map_err(text)?;
            Ok(Outcome::Done(clean_line(&format!(
                "{} {} to {} ({}), tagged {}",
                if published.committed {
                    "published"
                } else {
                    "already published"
                },
                published.release,
                published.repo,
                if published.private {
                    "private"
                } else {
                    "public"
                },
                published.tag
            ))))
        }
        ReleaseAsk::Rollback {
            alias,
            to,
            approved,
        } => {
            let mut request = RollbackRequest {
                alias: alias.clone(),
                to: to.clone(),
                approved: false,
            };
            let plan = release::rollback(&ctx, &request).map_err(text)?;
            match approved {
                None => Ok(Outcome::Ask {
                    title: format!("Roll {alias} back?"),
                    lines: vec![
                        clean_line(&format!("{} points at {} now.", plan.alias, plan.from)),
                        clean_line(&format!("It moves back to {}.", plan.to)),
                        clean_line(&format!(
                            "That release's artifact is present and hashes to {}, the digest \
                             it was released under.",
                            plan.artifact_digest
                        )),
                        "The alias's history keeps every move; a server following it swaps.".into(),
                    ],
                    request: Request::Release(Box::new(ReleaseAsk::Rollback {
                        alias: alias.clone(),
                        to: Some(plan.to.to_string()),
                        approved: Some(plan.from.to_string()),
                    })),
                }),
                Some(from) if &plan.from.to_string() != from => Err(format!(
                    "{alias} points at {} now, not the {from} the rollback was approved from; \
                     nothing moved",
                    plan.from
                )),
                Some(_) => {
                    request.approved = true;
                    let moved = release::rollback(&ctx, &request).map_err(text)?;
                    Ok(Outcome::Done(clean_line(&format!(
                        "{} now points at {} (was {}); its artifact {} is present and unchanged",
                        moved.alias, moved.to, moved.from, moved.artifact_digest
                    ))))
                }
            }
        }
    }
}

/// The plan of a public publication, checked, shown for a yes.
fn plan_public(
    ctx: &splinter_sdk::Context,
    ask: &ReleaseAsk,
    request: &ModelPublishRequest,
) -> Result<Outcome, String> {
    let plan = plan_model_publication(ctx, request).map_err(text)?;
    let ReleaseAsk::Publish {
        release,
        repo,
        license,
        token_file,
        endpoint,
        ..
    } = ask
    else {
        return Err("only a publication is planned here".into());
    };
    let licence = match (&plan.license, plan.license_from_base) {
        (Some(l), true) => format!("licence {l}, the base's own as its model metadata states it"),
        (Some(l), false) => format!("licence {l}, as named"),
        (None, _) => "no licence".into(),
    };
    Ok(Outcome::Ask {
        title: format!("Publish {release} PUBLICLY to {repo}?"),
        lines: vec![
            clean_line(&format!(
                "Anyone can download it from {repo} once it is made public."
            )),
            clean_line(&format!(
                "{licence}; the data's terms: {}; made for unrestricted distribution.",
                plan.terms
            )),
            clean_line(&format!(
                "Screened, nothing found: no recognised secret and no item-level evaluation \
                 material in {}.",
                plan.files.join(", ")
            )),
            clean_line(&format!("Release identity {}.", plan.identity)),
        ],
        request: Request::Release(Box::new(ReleaseAsk::Publish {
            release: release.clone(),
            repo: repo.clone(),
            license: license.clone(),
            public: true,
            token_file: token_file.clone(),
            endpoint: endpoint.clone(),
            approved: Some(plan.identity),
        })),
    })
}

/// The Hub at `endpoint` (the public one when `None`), authenticated by the
/// token in `token_file` (relative to `root`, or absolute) when named.
fn hub(root: &Path, token_file: Option<&str>, endpoint: Option<&str>) -> Result<Hub, String> {
    let token = match token_file {
        Some(file) => {
            let path = root.join(file);
            Some(
                std::fs::read_to_string(&path)
                    .map_err(|e| clean_line(&format!("{}: {e}", path.display())))?
                    .trim()
                    .to_owned(),
            )
        }
        None => None,
    };
    let endpoint = endpoint.unwrap_or(splinter_sdk::hub::DEFAULT_ENDPOINT);
    Hub::new(endpoint, token).map(Hub::for_models).map_err(text)
}
