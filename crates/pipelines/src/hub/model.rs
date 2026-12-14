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
//! 1. The release is resolved and its artifact verified; a full checkpoint
//!    is refused (it is a base, published by brain's own tools).
//! 2. Its terms are checked: a model is published only from data whose
//!    terms allow training on it and do not forbid passing it on; a public
//!    one only from a release made for unrestricted distribution, with a
//!    model licence named.
//! 3. It is staged as the standalone directory plain brain serves
//!    ([`crate::release::standalone`]), with a model card generated from the
//!    recorded evidence: training, datasets and their terms, every gate
//!    check and metric with its interval, what it continues and its limits.
//! 4. Every file but the adapter's weights is screened for recognised
//!    secrets and for item-level evaluation material: one finding refuses
//!    the publish.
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
use splinter_orchestrator::releases::{ReleasedArtifact, StoredRelease};

use super::withhold::ITEM_LEVEL_FIELDS;
use super::{Scratch, BRANCH};
use crate::release::standalone::{export_release, named_release, ADAPTER_FILE};

/// The card of a published model.
pub const CARD_FILE: &str = "README.md";

/// A model publication to make.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, serde::Deserialize)]
pub struct ModelPublishRequest {
    /// The release: an alias, its id, or a unique prefix of its digits.
    pub release: String,
    /// The model repository, `owner/name`.
    pub repo: String,
    /// The model's licence, as the Hub's card names it (an SPDX id, or
    /// `other`); required for a public publication.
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

/// The tag a release is published under.
fn tag_of(release: &StoredRelease) -> String {
    format!("splinter-release-{}", &release.id.0.hex()[..20])
}

fn refused(why: impl Into<String>) -> OrchestratorError {
    OrchestratorError::Refused(why.into())
}

/// Why the terms of `release` do not allow the publication asked for.
fn terms_problems(release: &StoredRelease, request: &ModelPublishRequest) -> Vec<String> {
    let terms = &release.manifest.terms;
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
        if release.manifest.distribution != Distribution::Unrestricted {
            out.push(
                "it was released for restricted distribution: only a release made for \
                 unrestricted distribution is published public"
                    .into(),
            );
        }
        if request.license.as_deref().is_none_or(str::is_empty) {
            out.push("a public model names its licence (--license)".into());
        }
    }
    out
}

/// The checks of a gate, as `name: verdict (reason)` lines with what they
/// measured, from the gate's serialized form.
fn checks_of(value: &Value, name: &str, out: &mut Vec<String>) {
    let Some(map) = value.as_object() else {
        return;
    };
    if let Some(passed) = map.get("passed").and_then(Value::as_bool) {
        if map.contains_key("measured") || map.contains_key("reason") {
            let verdict = match (passed, map.get("measured")) {
                (_, Some(Value::Null)) | (_, None) => "unmeasured",
                (true, _) => "passed",
                (false, _) => "failed",
            };
            let mut line = format!("- {name}: {verdict}");
            if let Some(reason) = map.get("reason").and_then(Value::as_str) {
                line.push_str(&format!(" ({reason})"));
            }
            if let Some(measured) = map.get("measured").filter(|m| !m.is_null()) {
                line.push_str(&format!("; measured `{measured}`"));
            }
            out.push(line);
            return;
        }
    }
    for (key, child) in map {
        let path = if name.is_empty() {
            key.clone()
        } else {
            format!("{name}.{key}")
        };
        checks_of(child, &path, out);
    }
}

/// The model card of `release`, from what it recorded.
fn card(
    release: &StoredRelease,
    request: &ModelPublishRequest,
) -> Result<String, OrchestratorError> {
    let m = &release.manifest;
    let ReleasedArtifact::Adapter {
        base_model,
        base_digest,
        adapter_digest,
        ..
    } = &m.artifact
    else {
        return Err(refused("only an adapter release has a model card here"));
    };
    let license = request.license.clone().unwrap_or_else(|| "other".into());
    let gate = serde_json::to_value(&m.gate).map_err(|e| refused(e.to_string()))?;
    let mut checks = Vec::new();
    checks_of(&gate, "", &mut checks);
    let mut text = format!(
        "---\nlicense: {license}\nbase_model: {base_model}\ntags:\n- lora\n- brain\n---\n\n\
         # {repo}\n\nA LoRA adapter on `{base_model}` (base checkpoint {base_digest}), release \
         `{id}` of the candidate `{candidate}`, released {created}. The adapter's digest is \
         {adapter_digest}; brain refuses to serve it on another base.\n\n",
        repo = request.repo,
        id = release.id,
        candidate = m.candidate,
        created = m.created_at,
    );
    let t = &m.training;
    text.push_str(&format!(
        "## Training\n\n- regime: {:?}\n- from: {}\n- steps: {}\n- rank: {}\n- records: {}\n",
        t.regime, t.from, t.steps, t.rank, t.records
    ));
    if let Some(parent) = &m.parent {
        text.push_str(&format!("- continues release `{parent}`\n"));
    }
    text.push_str("\n## Datasets\n\n");
    for dataset in &m.datasets {
        text.push_str(&format!("- `{}`\n", dataset.0));
    }
    if let Some(replay) = &m.replay {
        text.push_str(&format!("- replayed: {} earlier records\n", replay.records));
    }
    text.push_str(&format!(
        "\nTerms of the data, combined: {} (training {:?}, commercial use {:?}, redistribution \
         {:?}){}.\n",
        m.terms.name,
        m.terms.training,
        m.terms.commercial_use,
        m.terms.redistribution,
        if m.terms.conditions.is_empty() {
            String::new()
        } else {
            format!("; conditions: {}", m.terms.conditions.join("; "))
        }
    ));
    text.push_str("\n## Evaluation\n\nThe release gate, every check as it was decided (an unmeasured check is said to be one, never given a number):\n\n");
    for line in &checks {
        text.push_str(line);
        text.push('\n');
    }
    if let Some(metrics) = &m.metrics {
        for (name, value) in &metrics.values {
            match metrics.intervals.get(name) {
                Some((lo, hi)) => text.push_str(&format!("- {name}: {value} [{lo}, {hi}]\n")),
                None => text.push_str(&format!("- {name}: {value}\n")),
            }
        }
    }
    text.push_str(
        "\n## Limits\n\n- Measured only by the gate above; nothing else was evaluated.\n\
         - Item-level evaluation material is not published.\n\
         - Serve it on its base alone: `brain serve --openai --checkpoint <base> \
         --serve-adapters <this repository>`.\n",
    );
    Ok(text)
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
    let release = named_release(ctx, &request.release)?;
    if !matches!(release.manifest.artifact, ReleasedArtifact::Adapter { .. }) {
        return Err(refused(format!(
            "release {} is a full checkpoint: only an adapter release is published here",
            release.id
        )));
    }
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
    export_release(&release, &staged)?;
    std::fs::write(staged.join(CARD_FILE), card(&release, request)?).map_err(|source| {
        OrchestratorError::Io {
            path: staged.join(CARD_FILE),
            source,
        }
    })?;
    let mut files: Vec<String> = std::fs::read_dir(&staged)
        .map_err(|source| OrchestratorError::Io {
            path: staged.clone(),
            source,
        })?
        .filter_map(Result::ok)
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .collect();
    files.sort();
    for file in files.iter().filter(|f| *f != ADAPTER_FILE) {
        screen(&staged.join(file))?;
    }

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

    let tag = tag_of(&release);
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
        release: release.id.to_string(),
        tag,
        commit,
        committed,
        private,
        files,
    })
}
