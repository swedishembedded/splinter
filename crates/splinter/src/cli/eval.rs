// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements model releases promoted only on measured
// improvement, for its clients. If your team needs expertise in model
// evaluation and release gating, you can procure our services by sending an
// email to info@swedishembedded.com.

//! `release list`, `eval`, `experiment` and `lineage`.

use std::path::PathBuf;

use clap::{Args, Subcommand};
use splinter_sdk::lineage::Direction;
use splinter_sdk::vocabulary::model_ref::{ModelRef, POLICY_DEFAULT};

use super::model_ref;

/// `release ...`.
#[derive(Debug, Subcommand)]
pub enum ReleaseCommand {
    /// List the releases and the aliases pointing at them.
    List {
        /// Each release with its lineage walked up, as `splinter lineage ID
        /// --up` walks it: the candidate, dataset, training and sources it
        /// came from.
        #[arg(long)]
        lineage: bool,
        /// With --lineage: the most edges walked from each release (to the
        /// end by default).
        #[arg(long, value_name = "N", requires = "lineage")]
        depth: Option<usize>,
    },
    /// Write a release as a directory plain brain serves without Splinter:
    /// an adapter (`brain serve --checkpoint BASE --serve-adapters DIR`)
    /// checked against the release with its manifest for
    /// `--adapter-manifest`, or a full candidate's checkpoint (`brain serve
    /// --checkpoint DIR`) with every file checked and listed by digest in
    /// `checkpoint-manifest.json`; beside it the release's manifest and
    /// evaluation report, and a card. With `--gguf TIER`, the release as one
    /// quantized GGUF instead, written by brain's export job (an adapter
    /// merged into its base by brain first, a checkpoint exported from its
    /// digest), the file checked against brain's digest, and `exported.json`
    /// relating it to the release, candidate and merge or checkpoint.
    Export {
        /// The release: an alias, its id, or a unique prefix of its digits;
        /// or a run directory (its champion's release), or `RUN#STAGE`.
        #[arg(value_name = "RELEASE")]
        release: String,
        /// A new or empty directory to write into; one already holding this
        /// release's whole export is left as it is, and one holding an
        /// interrupted GGUF export of it carries it on.
        #[arg(long, required = true, value_name = "DIR")]
        out: PathBuf,
        /// Export a quantized GGUF at this tier (`Q8_0`, `Q4_0`, `Q4_1`,
        /// `Q5_0`, `Q5_1`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_K`, as
        /// brain's export takes them).
        #[arg(long, value_name = "TIER")]
        gguf: Option<String>,
    },
    /// Take a learning-factory run's release into the release store: the
    /// promoted adapter kept under its digest, the run's promotion recorded
    /// as the release's gate (no number the run did not measure), and ALIAS
    /// moved to it, so `rollback` moves back along it and a server following
    /// the alias swaps onto it. Admitting the same release again stores
    /// nothing new. Refused for a run trained on withdrawn data, and for a
    /// full candidate (a directory of files; export or publish it instead).
    Admit {
        /// The run's release: a run directory (its champion's release), or
        /// `RUN#STAGE`.
        #[arg(value_name = "RUN")]
        run: String,
        /// The alias moved to it.
        #[arg(long, required = true, value_name = "ALIAS")]
        alias: String,
        /// Release it unrestricted; refused unless the terms of its dataset
        /// allow every use. Restricted (kept where it was made) by default.
        #[arg(long)]
        unrestricted: bool,
    },
    /// Delete the artifact (adapter or checkpoint) of a release trained on
    /// withdrawn data, as `release list` flags it. The file is written off
    /// as erased, so every later use of it is refused with its digest; the
    /// release's manifest and lineage stay, and `withdraw affected` still
    /// finds it. Nothing is unlearned: copies exported, published or loaded
    /// by a server keep the model. Without --apply it only says what would
    /// be deleted. Refused for a release that holds no withdrawn data.
    DeleteArtifact {
        /// The release: an alias, its id, or a unique prefix of its digits.
        #[arg(value_name = "RELEASE")]
        release: String,
        /// Delete, rather than say what would be deleted.
        #[arg(long)]
        apply: bool,
    },
    /// Fold an adapter release into its base through brain's merge job; the
    /// merged checkpoint's weights are checked against the digest brain
    /// reports, and `merged.json` relates it to the release and candidate. A
    /// full candidate's release holds every weight already and is refused.
    Merge {
        /// The release: an alias, its id, or a unique prefix of its digits;
        /// or a run directory (its champion's release), or `RUN#STAGE`.
        #[arg(value_name = "RELEASE")]
        release: String,
        /// A new directory for the checkpoint and its record; the directory of
        /// an interrupted merge of the release carries it on, and one holding
        /// its record is answered from it.
        #[arg(long, required = true, value_name = "DIR")]
        out: PathBuf,
    },
}

/// `eval`.
#[derive(Debug, Args)]
#[command(args_conflicts_with_subcommands = true)]
pub struct EvalArgs {
    /// A factory run directory, whose candidates `--plan` evaluates; none
    /// shows the anchor suite, or grades a model with --suite.
    #[arg(value_name = "RUN")]
    pub run: Option<PathBuf>,
    /// Make these files' tasks (repeat the flag for several) the anchor
    /// suite's next version. JSON Lines: {"instruction", "reference",
    /// "kind"?}.
    #[arg(long, value_name = "FILE", conflicts_with = "run")]
    pub freeze: Vec<PathBuf>,
    /// Grade --policy closed-book on this file's tasks (the anchor format),
    /// keeping every item with its verdict; decides nothing.
    #[arg(long, value_name = "FILE", conflicts_with_all = ["run", "freeze"])]
    pub suite: Option<PathBuf>,
    /// With --suite: the model graded.
    #[arg(long, value_parser = model_ref, default_value_t = ModelRef::policy_default(),
        value_name = "REF", requires = "suite")]
    pub policy: ModelRef,
    /// The evaluation plan to evaluate the run's candidates under, reusing
    /// them (a fork of the run into --out with the recipe's plan replaced).
    #[arg(long, value_name = "PLAN", requires_all = ["out", "run"])]
    pub plan: Option<PathBuf>,
    /// With --plan: the new run directory.
    #[arg(long, value_name = "DIR")]
    pub out: Option<PathBuf>,
    /// `matrix`.
    #[command(subcommand)]
    pub command: Option<EvalCommand>,
}

/// `experiment ...`.
#[derive(Debug, Subcommand)]
pub enum ExperimentCommand {
    /// Validate a plan against the catalog of families and show its schedule:
    /// families disjoint by domain, no sealed family scheduled for training or
    /// retention, retention only on families an earlier generation trained.
    /// A plan that is not valid is refused with every violation. A valid plan
    /// records its sealed final exam in the state root, so a later run that is
    /// not given the plan cannot read those families either.
    Check {
        /// The plan file.
        #[arg(value_name = "PLAN")]
        plan: PathBuf,
        /// The catalog of families (default: catalog.toml beside the plan).
        #[arg(long, value_name = "FILE")]
        catalog: Option<PathBuf>,
    },
}

/// `eval ...`.
#[derive(Debug, Subcommand)]
pub enum EvalCommand {
    /// The continual-learning results matrix of a lineage: what each gate
    /// measured of each release on each earlier release's suite, with the
    /// metrics read from it. A cell no gate measured is shown absent.
    Matrix {
        /// The alias whose releases are the generations.
        #[arg(long, default_value = POLICY_DEFAULT, value_name = "NAME")]
        alias: String,
    },
}

/// `lineage`.
#[derive(Debug, Args)]
pub struct LineageArgs {
    /// Any artifact's id - a source, task, experience, dataset, candidate,
    /// release, answer, ... - or a unique prefix of it.
    #[arg(value_name = "ID")]
    pub id: String,
    /// Only where it came from.
    #[arg(long, conflicts_with_all = ["down", "both"])]
    pub up: bool,
    /// Only what came from it.
    #[arg(long, conflicts_with = "both")]
    pub down: bool,
    /// Both ways (the default).
    #[arg(long)]
    pub both: bool,
    /// The most edges walked from it (default: all the way).
    #[arg(long, value_name = "N")]
    pub depth: Option<usize>,
}

impl LineageArgs {
    /// The direction the flags ask for.
    pub fn direction(&self) -> Direction {
        match (self.up, self.down) {
            (true, _) => Direction::Up,
            (_, true) => Direction::Down,
            _ => Direction::Both,
        }
    }
}
