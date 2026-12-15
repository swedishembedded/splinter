// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements model releases published with their
// evidence and nothing they must not carry, for its clients. If your team
// needs expertise in distributing fine-tuned models responsibly, you can
// procure our services by sending an email to info@swedishembedded.com.

//! `publish model`: a release written to a Hugging Face model repository,
//! private unless its publication was approved public.
//!
//! In order, nothing sent before the step that needs it:
//!
//! 1. The release, the release store's or a run's promotion
//!    ([`crate::release::model`]), is resolved and its weights verified: an
//!    adapter, or a full candidate's checkpoint (the store's single-file
//!    checkpoints are bases, published by brain's own tools).
//! 2. Its terms are checked: a model is published only from data whose
//!    terms allow training on it and do not forbid passing it on; a public
//!    one only from a release made for unrestricted distribution, with a
//!    model licence: the one named, else the base's own as its model
//!    metadata states it (recorded with the release).
//! 3. It is staged as the standalone directory plain brain serves
//!    ([`crate::release::standalone`]), with a model card generated from the
//!    recorded evidence: training, datasets and their terms, every gate
//!    check and metric with its interval, what it continues and its limits.
//! 4. Every file but the model's own (the adapter, or the checkpoint's
//!    files) is screened for recognised secrets and for item-level
//!    evaluation material: one finding refuses the publish.
//! 5. The repository is created private when it is missing and its flag
//!    read back; a public repository is refused unless public publication
//!    was approved.
//! 6. One commit, tagged with the release's identity; a release published
//!    before is not committed again. Only then, and only when approved, is
//!    the repository made public.

use std::path::Path;

use serde::Serialize;
use serde_json::Value;
use splinter_core::terms::{Distribution, Permission};
use splinter_hub::{CommitId, Hub, RepoId, RepoKind, RepoPath, Upload};
use splinter_orchestrator::context::Context;
use splinter_orchestrator::error::OrchestratorError;

use super::withhold::ITEM_LEVEL_FIELDS;
use super::{Scratch, BRANCH};
use crate::release::model::{ModelRelease, ReleasedWeights};
use crate::release::standalone::{export, ADAPTER_FILE};

/// The card of a published model.
pub const CARD_FILE: &str = "README.md";

/// A model publication to make.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, serde::Deserialize)]
pub struct ModelPublishRequest {
    /// The release: an alias, its id, or a unique prefix of its digits; or
    /// a run directory, or `RUN#STAGE`, for a run's release.
    pub release: String,
    /// The model repository, `owner/name`.
    pub repo: String,
    /// The model's licence, as the Hub's card names it (an SPDX id, or
    /// `other`); the base's own licence from its model metadata when not
    /// named. A public publication needs one of the two.
    pub license: Option<String>,
    /// Publish it public: approved by the person, never a default.
    pub public: bool,
}

/// What a model publication did.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct ModelPublished {
    /// The repository.
    pub repo: String,
    /// The release.
    pub release: String,
    /// The tag naming its revision.
    pub tag: String,
    /// The commit that holds it.
    pub commit: CommitId,
    /// Whether this publication made the commit; `false` when the release
    /// was published before and nothing was sent.
    pub committed: bool,
    /// Whether the repository is private after it.
    pub private: bool,
    /// The files published.
    pub files: Vec<String>,
}

fn refused(why: impl Into<String>) -> OrchestratorError {
    OrchestratorError::Refused(why.into())
}

/// The model's licence: the one the person named, else the base's own as
/// its model metadata states it; `None` when neither says.
fn licence_of(release: &ModelRelease, request: &ModelPublishRequest) -> Option<String> {
    request
        .license
        .clone()
        .filter(|l| !l.trim().is_empty())
        .or_else(|| release.base_license.clone())
}

/// Why the terms of `release` do not allow the publication asked for.
fn terms_problems(release: &ModelRelease, request: &ModelPublishRequest) -> Vec<String> {
    let terms = &release.terms;
    let mut out = Vec::new();
    if terms.training != Permission::Allowed {
        out.push(format!(
            "the terms it was trained under ({}) do not state that training on the data is \
             allowed",
            terms.name
        ));
    }
    if terms.redistribution == Permission::Forbidden {
        out.push(format!(
            "the terms it was trained under ({}) forbid passing on what is built from the data",
            terms.name
        ));
    }
    if request.public {
        if release.distribution != Distribution::Unrestricted {
            out.push(
                "it was released for restricted distribution: only a release made for \
                 unrestricted distribution is published public"
                    .into(),
            );
        }
        if licence_of(release, request).is_none() {
            out.push(
                "a public model names its licence: the base's model metadata states none, so \
                 name it (--license)"
                    .into(),
            );
        }
    }
    out
}

/// The model card of `release`, from what it recorded.
fn card(release: &ModelRelease, request: &ModelPublishRequest) -> String {
    let license = licence_of(release, request).unwrap_or_else(|| "other".into());
    let base_model = release.base_model();
    let mut text = match &release.weights {
        ReleasedWeights::Adapter(adapter) => format!(
            "---\nlicense: {license}\nbase_model: {base_model}\ntags:\n- lora\n- brain\n---\n\n\
             # {repo}\n\nA LoRA adapter on `{base_model}` (base checkpoint {base_digest}), release \
             `{id}` of the candidate `{candidate}`, released {created}. The adapter's digest is \
             {adapter_digest}; brain refuses to serve it on another base.\n\n",
            repo = request.repo,
            base_digest = adapter.base_digest,
            id = release.id,
            candidate = release.candidate,
            created = release.created_at,
            adapter_digest = adapter.adapter_digest,
        ),
        ReleasedWeights::Checkpoint(_) => format!(
            "---\nlicense: {license}\nbase_model: {base_model}\ntags:\n- brain\n---\n\n\
             # {repo}\n\nEvery weight of the candidate `{candidate}`, trained from `{base_model}`, \
             release `{id}`, released {created}. `{manifest}` names every file of the checkpoint \
             with its SHA-256.\n\n",
            repo = request.repo,
            id = release.id,
            candidate = release.candidate,
            created = release.created_at,
            manifest = crate::release::standalone::CHECKPOINT_MANIFEST_FILE,
        ),
    };
    let section = |text: &mut String, title: &str, lines: &[String]| {
        text.push_str(&format!("## {title}\n\n"));
        for line in lines {
            text.push_str(line);
            text.push('\n');
        }
    };
    text.push_str(&match &release.base_license {
        Some(licence) => {
            format!("The base model's licence, as its metadata states it: {licence}.\n\n")
        }
        None => "The base model's metadata states no licence.\n\n".to_owned(),
    });
    section(&mut text, "Training", &release.card.training);
    text.push('\n');
    section(&mut text, "Datasets", &release.card.datasets);
    let t = &release.terms;
    text.push_str(&format!(
        "\nTerms of the data, combined: {} (training {:?}, commercial use {:?}, redistribution \
         {:?}){}.\n",
        t.name,
        t.training,
        t.commercial_use,
        t.redistribution,
        if t.conditions.is_empty() {
            String::new()
        } else {
            format!("; conditions: {}", t.conditions.join("; "))
        }
    ));
    text.push_str("\n## Evaluation\n\nEvery check as it was decided (an unmeasured check is said to be one, never given a number):\n\n");
    for line in &release.card.evaluation {
        text.push_str(line);
        text.push('\n');
    }
    text.push_str(
        "\n## Limits\n\n- Measured only by the evaluation above; nothing else was evaluated.\n\
         - Item-level evaluation material is not published.\n",
    );
    text.push_str(match &release.weights {
        ReleasedWeights::Adapter(_) => {
            "- Serve it on its base alone: `brain serve --openai --checkpoint <base> \
             --serve-adapters <this repository>`.\n"
        }
        ReleasedWeights::Checkpoint(_) => {
            "- Serve it alone: `brain serve --openai --checkpoint <this repository>`.\n"
        }
    });
    text
}

/// The first key of `value`, at any depth, that names item-level records.
fn item_level_field(value: &Value) -> Option<String> {
    match value {
        Value::Object(map) => map.iter().find_map(|(key, child)| {
            if ITEM_LEVEL_FIELDS.contains(&key.as_str()) && !child.is_null() {
                Some(key.clone())
            } else {
                item_level_field(child)
            }
        }),
        Value::Array(items) => items.iter().find_map(item_level_field),
        _ => None,
    }
}

/// Why the staged file `path` may not be published: a recognised secret, or
/// item-level evaluation material.
fn screen(path: &Path) -> Result<(), OrchestratorError> {
    let name = path.file_name().map(|n| n.to_string_lossy().into_owned());
    let text = std::fs::read_to_string(path).map_err(|source| OrchestratorError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    let found = splinter_knowledge::redact::redact(&text).found;
    if !found.is_empty() {
        let kinds: Vec<String> = found.iter().map(|(k, n)| format!("{n} {k}")).collect();
        return Err(refused(format!(
            "{} holds {}: nothing was published",
            name.unwrap_or_default(),
            kinds.join(", ")
        )));
    }
    if path.extension().is_some_and(|e| e == "json") {
        let value: Value = serde_json::from_str(&text).map_err(|e| refused(e.to_string()))?;
        if let Some(field) = item_level_field(&value) {
            return Err(refused(format!(
                "{} carries the item-level field {field:?}: protected evaluation material is \
                 never published",
                name.unwrap_or_default()
            )));
        }
    }
    Ok(())
}

/// A publication staged and screened, nothing sent.
struct Staged {
    release: ModelRelease,
    _scratch: Scratch,
    dir: std::path::PathBuf,
    files: Vec<String>,
}

/// The release `request` names, its terms checked, staged as it would be
/// published with its card, every file but the weights screened.
fn stage(ctx: &Context, request: &ModelPublishRequest) -> Result<Staged, OrchestratorError> {
    let release = crate::release::model::named(ctx, &request.release)?;
    let problems = terms_problems(&release, request);
    if !problems.is_empty() {
        return Err(refused(format!(
            "release {} is not published: {}",
            release.id,
            problems.join("; ")
        )));
    }
    let scratch = Scratch::new(ctx, "publish-model")?;
    let staged = scratch.path().join("model");
    export(&release, &staged)?;
    std::fs::write(staged.join(CARD_FILE), card(&release, request)).map_err(|source| {
        OrchestratorError::Io {
            path: staged.join(CARD_FILE),
            source,
        }
    })?;
    let mut files = Vec::new();
    files_under(&staged, &staged, &mut files)?;
    files.sort();
    // The model's own files are weights brain wrote, not material.
    let weights: Vec<&str> = match &release.weights {
        ReleasedWeights::Adapter(_) => vec![ADAPTER_FILE],
        ReleasedWeights::Checkpoint(checkpoint) => {
            checkpoint.files.iter().map(|f| f.path.as_str()).collect()
        }
    };
    for file in files.iter().filter(|f| !weights.contains(&f.as_str())) {
        screen(&staged.join(file))?;
    }
    Ok(Staged {
        release,
        _scratch: scratch,
        dir: staged,
        files,
    })
}

/// Every file under `dir`, by its `/`-separated path relative to `root`.
fn files_under(root: &Path, dir: &Path, out: &mut Vec<String>) -> Result<(), OrchestratorError> {
    let io = |source| OrchestratorError::Io {
        path: dir.to_path_buf(),
        source,
    };
    for entry in std::fs::read_dir(dir).map_err(io)? {
        let path = entry.map_err(io)?.path();
        if path.is_dir() {
            files_under(root, &path, out)?;
        } else if let Ok(relative) = path.strip_prefix(root) {
            let parts: Vec<String> = relative
                .components()
                .map(|c| c.as_os_str().to_string_lossy().into_owned())
                .collect();
            out.push(parts.join("/"));
        }
    }
    Ok(())
}

/// What a model publication would do, checked as it would be and nothing
/// sent: what a person approves a public publication on.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct ModelPublicationPlan {
    /// The release.
    pub release: String,
    /// The identity it is drawn with: the publication approved on this plan
    /// is refused if the release it names is another by then.
    pub identity: String,
    /// The licence the card states, and where it comes from.
    pub license: Option<String>,
    /// Whether that licence is the base's own, from its model metadata.
    pub license_from_base: bool,
    /// The terms of everything it was made from.
    pub terms: String,
    /// The files that would be published, every one but the weights
    /// screened for secrets and item-level evaluation material.
    pub files: Vec<String>,
}

/// The publication `request` asks for, staged and checked as
/// [`publish_model`] checks it (terms, licence, secrets, item-level
/// material); nothing is sent to the Hub.
///
/// # Errors
/// As [`publish_model`], before anything is sent.
pub fn plan_model_publication(
    ctx: &Context,
    request: &ModelPublishRequest,
) -> Result<ModelPublicationPlan, OrchestratorError> {
    RepoId::parse(&request.repo)?;
    let staged = stage(ctx, request)?;
    let release = &staged.release;
    let named = request.license.clone().filter(|l| !l.trim().is_empty());
    Ok(ModelPublicationPlan {
        release: release.id.clone(),
        identity: release.identity.to_string(),
        license_from_base: named.is_none() && release.base_license.is_some(),
        license: licence_of(release, request),
        terms: release.terms.name.clone(),
        files: staged.files.clone(),
    })
}

/// Publishes the release `request.release` to the model repository
/// `request.repo` through `hub`, private unless `request.public`.
///
/// # Errors
/// The release cannot be found or verified, its terms do not allow the
/// publication, a staged file holds a secret or item-level material, the
/// repository is public when it should be private, or the Hub refuses.
pub fn publish_model(
    ctx: &Context,
    hub: &Hub,
    request: &ModelPublishRequest,
) -> Result<ModelPublished, OrchestratorError> {
    if hub.kind() != RepoKind::Model {
        return Err(refused("a model is published to a model repository"));
    }
    let repo = RepoId::parse(&request.repo)?;
    let Staged {
        release,
        _scratch,
        dir: staged,
        files,
    } = stage(ctx, request)?;

    // The repository: private until the publication is approved public.
    let info = match hub.repo_info(&repo)? {
        Some(info) => info,
        None => {
            hub.create_private_repo(&repo)?;
            hub.repo_info(&repo)?
                .ok_or_else(|| refused(format!("{repo} was created but cannot be read back")))?
        }
    };
    if info.private != Some(true) && !request.public {
        return Err(refused(format!(
            "{repo} is not stated private: a model goes public only when that is approved; \
             nothing was uploaded"
        )));
    }

    let tag = release.tag();
    let refs = hub.refs(&repo)?;
    let (commit, committed) = if refs.has_tag(&tag) {
        (hub.resolve(&repo, &tag)?, false)
    } else {
        let head = refs.branch(BRANCH).cloned();
        let uploads = files
            .iter()
            .map(|f| {
                Ok(Upload {
                    path: RepoPath::parse(f)?,
                    local: staged.join(f),
                })
            })
            .collect::<Result<Vec<_>, splinter_hub::HubError>>()?;
        let message = format!("splinter release {}", release.id);
        let made = hub.commit(&repo, BRANCH, head.as_ref(), &message, &uploads, &[])?;
        hub.create_tag(&repo, &made.commit, &tag, &message)?;
        (made.commit, true)
    };
    if request.public && info.private != Some(false) {
        hub.set_private(&repo, false)?;
    }
    let private = hub
        .repo_info(&repo)?
        .ok_or_else(|| refused(format!("{repo} cannot be read back")))?
        .private
        != Some(false);
    Ok(ModelPublished {
        repo: repo.to_string(),
        release: release.id.clone(),
        tag,
        commit,
        committed,
        private,
        files,
    })
}
