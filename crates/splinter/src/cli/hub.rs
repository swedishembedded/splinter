// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements distribution of curated training data,
// adapters and evaluation verdicts as immutable, verifiable versions, for its
// clients. If your team needs expertise in sharing learning artifacts between
// machines without losing their provenance, you can procure our services by
// sending an email to info@swedishembedded.com.

//! The grammar of `publish` and `experiences ingest-hf`: bundles in a private
//! Hugging Face dataset repository, and releases in a model repository.

use std::path::PathBuf;

use clap::Args;
use splinter_sdk::hub::DEFAULT_ENDPOINT;

/// Where the Hub is and how to authenticate to it.
#[derive(Debug, Args)]
pub struct HubArgs {
    /// The Hub to talk to (a local emulator's `http://127.0.0.1:PORT` in a
    /// test).
    #[arg(long = "hub-endpoint", value_name = "URL", default_value = DEFAULT_ENDPOINT)]
    pub endpoint: String,
    /// A file holding the access token (name the `hf` CLI's own,
    /// `~/.cache/huggingface/token`, to use it); without it, calls are
    /// anonymous.
    #[arg(long = "token-file", value_name = "FILE")]
    pub token_file: Option<PathBuf>,
}

/// `publish`: a bundle of experience sets, datasets, candidates and signed
/// verdicts as one tagged revision of a private dataset repository; or, with
/// `publish model`, a release in a model repository.
#[derive(Debug, Args)]
#[command(args_conflicts_with_subcommands = true, subcommand_negates_reqs = true)]
pub struct PublishArgs {
    /// What else to publish.
    #[command(subcommand)]
    pub command: Option<PublishCommand>,
    /// The dataset repository, `owner/name`; created private when missing,
    /// and refused unless the Hub states it private.
    #[arg(long, value_name = "OWNER/NAME", required = true)]
    pub repo: Option<String>,
    /// An experience set, by id or unique prefix (repeatable).
    #[arg(long = "set", value_name = "SET")]
    pub sets: Vec<String>,
    /// A dataset, by id or unique prefix (repeatable).
    #[arg(long = "dataset", value_name = "DATASET")]
    pub datasets: Vec<String>,
    /// A trained candidate, by id or unique prefix (repeatable); its adapter,
    /// training record and the datasets it was trained on come along.
    #[arg(long = "candidate", value_name = "CANDIDATE")]
    pub candidates: Vec<String>,
    /// A signed aggregate verdict of the examiner (repeatable).
    #[arg(long = "verdict", value_name = "FILE", requires = "examiner_key")]
    pub verdicts: Vec<PathBuf>,
    /// The examiner's public key the verdicts verify under.
    #[arg(long = "examiner-key", value_name = "FILE")]
    pub examiner_key: Option<PathBuf>,
    /// The Hub.
    #[command(flatten)]
    pub hub: HubArgs,
}

/// `publish ...`.
#[derive(Debug, clap::Subcommand)]
pub enum PublishCommand {
    /// Publish a release to a Hugging Face model repository: the adapter
    /// (checked against its released digest), the files plain brain serves
    /// it from, and a model card generated from its evidence (training,
    /// datasets and their terms, every gate check with what it measured,
    /// limits). Private unless --public is approved; the release's terms
    /// must allow passing on what was built, and a recognised secret or
    /// item-level evaluation material in what would be sent refuses it.
    Model(ModelPublishArgs),
}

/// `publish model`.
#[derive(Debug, Args)]
pub struct ModelPublishArgs {
    /// The release: an alias, its id, or a unique prefix of its digits; or a
    /// run directory (its champion's release), or `RUN#STAGE`.
    #[arg(value_name = "RELEASE")]
    pub release: String,
    /// The model repository, `owner/name`; created private when missing.
    #[arg(long, value_name = "OWNER/NAME")]
    pub repo: String,
    /// The model's licence for its card (an SPDX id, or `other`); the base's
    /// own licence from its model metadata when left out. --public needs one
    /// of the two.
    #[arg(long, value_name = "LICENSE")]
    pub license: Option<String>,
    /// Make the repository public once the release is committed; asks for
    /// confirmation at a terminal, and needs --yes otherwise. Only a release
    /// made for unrestricted distribution is published public.
    #[arg(long)]
    pub public: bool,
    /// Approve --public without being asked.
    #[arg(long, requires = "public")]
    pub yes: bool,
    /// The Hub.
    #[command(flatten)]
    pub hub: HubArgs,
}

/// `experiences ingest-hf`: a published bundle read at a pinned revision.
#[derive(Debug, Args)]
pub struct IngestHfArgs {
    /// The bundle, `OWNER/NAME@REVISION`: a commit, or a branch or tag, which
    /// is resolved to the commit it names and recorded as that commit.
    #[arg(value_name = "REPO@REVISION")]
    pub source: String,
    /// The Hub.
    #[command(flatten)]
    pub hub: HubArgs,
}
