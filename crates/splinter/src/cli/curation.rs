// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements semi-autonomous curation of agent
// trajectories, where a model proposes and a person decides only where the
// model was not measured good enough, for its clients. If your team needs
// expertise in curating training data at scale, you can procure our services
// by sending an email to info@swedishembedded.com.

//! The grammar of `curation`: grading and curating the working directory's
//! project's recorded trajectories.

use std::path::PathBuf;

use clap::{Args, Subcommand, ValueEnum};

use super::proposals::TrainerArgs;
use super::trajectories::TrialArgs;

/// The trials a batch is over: the trials of one attempt stage of a run,
/// narrowed by a filter or to chosen slots.
#[derive(Clone, Debug, Args)]
pub struct SelectionArgs {
    /// The run directory.
    #[arg(long, value_name = "RUN")]
    pub run: PathBuf,
    /// The attempt stage.
    #[arg(long, value_name = "STAGE")]
    pub stage: String,
    /// Only the trials this filter matches, in `query trials`' grammar
    /// (`passed=true task~vim`).
    #[arg(long, value_name = "EXPR", default_value = "")]
    pub filter: String,
    /// Only this slot (`pass/task/index`); repeat for more.
    #[arg(long = "slot", value_name = "SLOT")]
    pub slots: Vec<String>,
}

/// How a batch asks its model.
#[derive(Clone, Debug, Args)]
pub struct AskArgs {
    /// The model reference the policy's role is bound to
    /// (`brain:Qwen/Qwen3-4B`, `hosted:org/name`; default: the decision
    /// model the policy was last released with).
    #[arg(long, value_name = "REF")]
    pub model: Option<String>,
    /// How many trajectories are asked about at once.
    #[arg(long, value_name = "N", default_value_t = splinter_sdk::curation::DEFAULT_CONCURRENCY)]
    pub concurrency: usize,
    /// The batch's run directory, relative to the project (default:
    /// `runs/curation/ID`).
    #[arg(long, value_name = "DIR")]
    pub out: Option<PathBuf>,
}

/// A queue group.
#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub enum GroupArg {
    /// Undecided, no person required.
    Unreviewed,
    /// Approved by a person.
    Approved,
    /// Rejected by a person.
    Rejected,
    /// Approved, a replay still needed.
    NeedsReplay,
    /// Its proposal must be reviewed by a person.
    NeedsPerson,
    /// A person's decision and the proposal disagree.
    Conflicting,
}

/// `curation ...`.
#[derive(Debug, Subcommand)]
pub enum CurationCommand {
    /// Grade trajectories under a grading policy (`policies/NAME.yaml`):
    /// the verifier and code criteria directly, or, when the policy grades
    /// a criterion by its model, a batch asking the model about each
    /// trajectory. Grades are appended to `curation/grades.jsonl`, never
    /// over an earlier one.
    Grade {
        /// The grading policy, by name or path.
        #[arg(long, value_name = "POLICY")]
        policy: String,
        #[command(flatten)]
        selection: SelectionArgs,
        /// The model reference the policy's role is bound to (a policy
        /// with model criteria needs one).
        #[arg(long, value_name = "REF")]
        model: Option<String>,
        /// How many trajectories are asked about at once.
        #[arg(long, value_name = "N", default_value_t = splinter_sdk::curation::DEFAULT_CONCURRENCY)]
        concurrency: usize,
        /// The batch's run directory, relative to the project.
        #[arg(long, value_name = "DIR")]
        out: Option<PathBuf>,
    },
    /// Record a person's grade of a trajectory, kept apart from the
    /// model's.
    PersonGrade {
        /// The grading policy, by name or path.
        #[arg(long, value_name = "POLICY")]
        policy: String,
        #[command(flatten)]
        trial: TrialArgs,
        /// A criterion's score, `CRITERION=VALUE`; repeat for more.
        #[arg(long = "score", value_name = "CRITERION=VALUE", required = true)]
        scores: Vec<String>,
        /// What the scores rest on.
        #[arg(long, value_name = "TEXT")]
        evidence: String,
        /// Who grades (default: this controller's owner name).
        #[arg(long, value_name = "NAME")]
        author: Option<String>,
    },
    /// Every grade of the project, of one trace when given.
    Grades {
        /// The trace's digest.
        #[arg(long, value_name = "DIGEST")]
        trace: Option<String>,
    },
    /// Where a person's and the model's latest grades under a grading
    /// policy disagree beyond its tolerance.
    Disagreements {
        /// The grading policy, by name or path.
        #[arg(long, value_name = "POLICY")]
        policy: String,
    },
    /// Keep a person's review of a trajectory (its latest approval or
    /// rejection and its messages' dispositions) as a curation example.
    Example {
        #[command(flatten)]
        trial: TrialArgs,
        /// An objective an approved trajectory suits (`sft`); repeat for
        /// more.
        #[arg(long = "objective", value_name = "OBJECTIVE")]
        objectives: Vec<String>,
        /// The grading policy it was graded under.
        #[arg(long, value_name = "POLICY")]
        grading: Option<String>,
        /// Who decided (default: this controller's owner name).
        #[arg(long, value_name = "NAME")]
        author: Option<String>,
    },
    /// Every curation example of the project.
    Examples,
    /// Check a grading or curation policy file, every problem named.
    Check {
        /// The policy file.
        #[arg(value_name = "FILE")]
        file: PathBuf,
    },
    /// Propose a decision for each selected trajectory by the curation
    /// policy's decision model: a batch, stored as each completes, that a
    /// run again continues without asking about a trajectory twice.
    Propose {
        /// The curation policy, by name or path.
        #[arg(long, value_name = "POLICY")]
        policy: String,
        #[command(flatten)]
        selection: SelectionArgs,
        #[command(flatten)]
        ask: AskArgs,
    },
    /// Calibrate a curation policy's decision model on a labelled
    /// collection none of its examples come from: false acceptance and false
    /// rejection apart, agreement on admission and dispositions, each with
    /// its interval, held to the policy's criteria.
    Calibrate {
        /// The curation policy, by name or path.
        #[arg(long, value_name = "POLICY")]
        policy: String,
        #[command(flatten)]
        selection: SelectionArgs,
        #[command(flatten)]
        ask: AskArgs,
    },
    /// The review queue of a curation policy, by group.
    Queue {
        /// The curation policy, by name or path.
        #[arg(long, value_name = "POLICY")]
        policy: String,
        /// Only this group.
        #[arg(long, value_enum, value_name = "GROUP")]
        group: Option<GroupArg>,
    },
    /// Accept a proposal, written through the review and annotation files;
    /// or, with --routine, every proposal of a policy no person must review.
    Accept {
        /// The proposal's identity.
        #[arg(value_name = "PROPOSAL", required_unless_present = "routine")]
        proposal: Option<String>,
        /// Accept every proposal no person must review.
        #[arg(long, requires = "policy", conflicts_with = "proposal")]
        routine: bool,
        /// The curation policy, for --routine.
        #[arg(long, value_name = "POLICY")]
        policy: Option<String>,
        /// Who accepts (default: this controller's owner name).
        #[arg(long, value_name = "NAME")]
        author: Option<String>,
    },
    /// Reject a proposal: the other admission is written as the person's
    /// decision and kept as a curation example.
    Reject {
        /// The proposal's identity.
        #[arg(value_name = "PROPOSAL")]
        proposal: String,
        /// Why.
        #[arg(long, value_name = "TEXT")]
        reason: String,
        /// Who rejects (default: this controller's owner name).
        #[arg(long, value_name = "NAME")]
        author: Option<String>,
    },
    /// Change a proposal: the person's own decision (a YAML or JSON file of
    /// `{admission: {decision, objectives}, messages: [{message,
    /// disposition, reason}], reason, needs_person}`) is written and kept as
    /// a curation example.
    Change {
        /// The proposal's identity.
        #[arg(value_name = "PROPOSAL")]
        proposal: String,
        /// The decision file.
        #[arg(long, value_name = "FILE")]
        decision: PathBuf,
        /// Who changes it (default: this controller's owner name).
        #[arg(long, value_name = "NAME")]
        author: Option<String>,
    },
    /// Project a policy's reviewed examples into chat records that train a
    /// separate decision model through brain (`dataset.import`, then
    /// `model.train`); trajectories a calibration measured are left out.
    Dataset {
        /// The curation policy, by name or path.
        #[arg(long, value_name = "POLICY")]
        policy: String,
        /// The directory the records are written to, relative to the
        /// project; it must not exist.
        #[arg(long, value_name = "DIR")]
        out: PathBuf,
        /// The share of examples held for validation.
        #[arg(long, value_name = "SHARE", default_value_t = splinter_sdk::curation::DEFAULT_VALIDATION_SHARE)]
        validation_share: f64,
        /// The seed of the split (drawn and printed when not given).
        #[arg(long, value_name = "N")]
        seed: Option<u64>,
    },
    /// Hold a candidate decision model's calibration to a policy's criteria
    /// beside the current model's: released only when it meets them all on
    /// trajectories outside its training set.
    Compare {
        /// The curation policy, by name or path.
        #[arg(long, value_name = "POLICY")]
        policy: String,
        /// The current model's reference.
        #[arg(long, value_name = "REF")]
        current: String,
        /// The candidate's reference.
        #[arg(long, value_name = "REF")]
        candidate: String,
        /// The candidate's training set (a directory `curation dataset`
        /// wrote).
        #[arg(long, value_name = "DIR")]
        dataset: PathBuf,
    },
    /// Train a decision model for a curation policy from its examples,
    /// without a recipe written by hand: the examples projected as `curation
    /// dataset` projects them (into `curation/decision-models/ID/`), and a
    /// generated recipe (`dataset.import`, then `model.train` from --base)
    /// started as a detached job; `curation release-decision-model --model
    /// DIR` takes the candidate once it ends.
    TrainDecisionModel {
        /// The curation policy, by name or path.
        #[arg(long, value_name = "POLICY")]
        policy: String,
        #[command(flatten)]
        trainer: TrainerArgs,
        /// The share of examples held for validation.
        #[arg(long, value_name = "SHARE", default_value_t = splinter_sdk::curation::DEFAULT_VALIDATION_SHARE)]
        validation_share: f64,
        /// The seed of the split into training and validation records
        /// (drawn and printed when not given).
        #[arg(long, value_name = "N")]
        split_seed: Option<u64>,
        /// Print the generated recipe and what brain checked, and run
        /// nothing.
        #[arg(long)]
        plan: bool,
    },
    /// Release a trained decision model as its policy's decision model:
    /// its adapter served as the policy's role (`champion:DIR#model`),
    /// calibrated on the labelled collection selected, compared with the
    /// current decision model, and released only when it meets every
    /// criterion on trajectories it was not trained on (exit 1 otherwise).
    ReleaseDecisionModel {
        /// The curation policy, by name or path.
        #[arg(long, value_name = "POLICY")]
        policy: String,
        /// The decision model's directory (`curation/decision-models/ID`).
        #[arg(long, value_name = "DIR")]
        model: PathBuf,
        #[command(flatten)]
        selection: SelectionArgs,
        /// The current decision model's reference (default: the one the
        /// policy was last released with).
        #[arg(long, value_name = "REF")]
        current: Option<String>,
        /// How many trajectories are asked about at once.
        #[arg(long, value_name = "N", default_value_t = splinter_sdk::curation::DEFAULT_CONCURRENCY)]
        concurrency: usize,
        /// Who releases it (default: this controller's owner name).
        #[arg(long, value_name = "NAME")]
        author: Option<String>,
    },
    /// The decision models a curation policy was released with, in order;
    /// the last is the one its batches ask when no model is named.
    DecisionModels {
        /// The curation policy, by name or path.
        #[arg(long, value_name = "POLICY")]
        policy: String,
    },
}
