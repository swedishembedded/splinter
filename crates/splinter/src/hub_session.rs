// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements distribution of curated training data,
// adapters and evaluation verdicts as immutable, verifiable versions, for its
// clients. If your team needs expertise in sharing learning artifacts between
// machines without losing their provenance, you can procure our services by
// sending an email to info@swedishembedded.com.

//! `publish`, `publish model` and `experiences ingest-hf`: the client of the
//! Hub the arguments name, approval of a public publication, the recorded
//! run, and the report.

use std::fmt::Write as _;

use serde_json::json;
use splinter_sdk::hub::{
    ingest, publish as publish_bundle_to, publish_model, Hub, Ingested, ModelPublishRequest,
    ModelPublished, PublishRequest, Published,
};
use splinter_sdk::runs::record;
use splinter_sdk::{Context, Error};

use crate::cli::{HubArgs, IngestHfArgs, ModelPublishArgs, PublishArgs, PublishCommand};
use crate::exit::Exit;
use crate::output::{emit, Format, Report};

/// The client of the Hub `args` name, with the token its file holds.
fn hub_of(args: &HubArgs) -> Result<Hub, Error> {
    let token = match &args.token_file {
        Some(path) => Some(
            std::fs::read_to_string(path)
                .map_err(|source| Error::Io {
                    path: path.clone(),
                    source,
                })?
                .trim()
                .to_owned(),
        ),
        None => None,
    };
    Ok(Hub::new(&args.endpoint, token)?)
}

/// Runs `publish` or `publish model`.
pub fn publish(ctx: &Context, format: Format, args: PublishArgs) -> Result<Exit, Error> {
    match args.command {
        Some(PublishCommand::Model(model)) => publish_release(ctx, format, model),
        None => publish_bundle(ctx, format, args).map(|()| Exit::Ok),
    }
}

/// Runs `publish model`: a public publication only when approved.
fn publish_release(ctx: &Context, format: Format, args: ModelPublishArgs) -> Result<Exit, Error> {
    let approved = !args.public
        || args.yes
        || crate::release_session::confirmed(
            format,
            &format!(
                "Publish release {} PUBLICLY to {} (anyone can then download it)?",
                args.release, args.repo
            ),
        );
    if !approved {
        return Err(Error::Refused(format!(
            "release {} is not published: a public publication is approved with --yes or at a \
             terminal; without --public it goes to a private repository",
            args.release
        )));
    }
    let hub = hub_of(&args.hub)?.for_models();
    let request = ModelPublishRequest {
        release: args.release,
        repo: args.repo,
        license: args.license,
        public: args.public,
    };
    let arguments = json!({ "endpoint": hub.endpoint(), "request": request });
    let published = record(ctx, "publish model", &arguments, |_| {
        publish_model(ctx, &hub, &request)
    })?;
    emit(format, &published);
    Ok(Exit::Ok)
}

/// Runs `publish` of a bundle.
fn publish_bundle(ctx: &Context, format: Format, args: PublishArgs) -> Result<(), Error> {
    let hub = hub_of(&args.hub)?;
    let request = PublishRequest {
        repo: args.repo.unwrap_or_default(),
        sets: args.sets,
        datasets: args.datasets,
        candidates: args.candidates,
        verdicts: args.verdicts,
        examiner_key: args.examiner_key,
    };
    let arguments = json!({ "endpoint": hub.endpoint(), "request": request });
    let published = record(ctx, "publish", &arguments, |_| {
        publish_bundle_to(ctx, &hub, &request)
    })?;
    emit(format, &published);
    Ok(())
}

/// Runs `experiences ingest-hf`.
pub fn ingest_bundle(ctx: &Context, format: Format, args: IngestHfArgs) -> Result<(), Error> {
    let hub = hub_of(&args.hub)?;
    let arguments = json!({ "endpoint": hub.endpoint(), "source": args.source });
    let ingested = record(ctx, "experiences ingest-hf", &arguments, |_| {
        ingest(ctx, &hub, &args.source)
    })?;
    emit(format, &ingested);
    Ok(())
}

impl Report for ModelPublished {
    fn human(&self) -> String {
        format!(
            "{} release {} to the {} model repository {} at commit {} (tag {}): {}\n",
            if self.committed {
                "published"
            } else {
                "already published"
            },
            self.release,
            if self.private { "private" } else { "PUBLIC" },
            self.repo,
            self.commit,
            self.tag,
            self.files.join(", ")
        )
    }
}

impl Report for Published {
    fn human(&self) -> String {
        let mut out = String::new();
        let verb = if self.committed {
            "published"
        } else {
            "already published"
        };
        let _ = writeln!(
            out,
            "{verb} bundle {} to {} at commit {} (tag {})",
            self.content, self.repo, self.commit, self.tag
        );
        let _ = writeln!(
            out,
            "files: {} ({} bytes); sent: {} in the commit, {} through LFS, {} the hub held",
            self.files, self.bytes, self.regular, self.lfs_uploaded, self.lfs_present
        );
        out
    }
}

impl Report for Ingested {
    fn human(&self) -> String {
        let mut out = String::new();
        let _ = write!(out, "ingested bundle {} from {}", self.content, self.repo);
        if self.resolved {
            let _ = write!(out, "@{} (commit {})", self.requested, self.commit);
        } else {
            let _ = write!(out, "@{}", self.commit);
        }
        out.push('\n');
        for set in &self.experiences.sets {
            let _ = writeln!(out, "experience set {set}");
        }
        for dataset in &self.datasets {
            let _ = writeln!(out, "dataset {dataset}");
        }
        for (candidate, adapter) in &self.adapters {
            let _ = writeln!(out, "candidate {candidate}: adapter {}", adapter.display());
        }
        let _ = writeln!(
            out,
            "experiences: {} new, {} held; datasets: {} new, {} held; candidates: {}; artifacts: {} new; verdicts: {}",
            self.experiences.experiences_new,
            self.experiences.experiences_held,
            self.datasets_new,
            self.datasets_held,
            self.candidates.len(),
            self.artifacts_new,
            self.verdicts
        );
        out
    }
}
