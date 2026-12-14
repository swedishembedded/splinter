// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! The grammar of `session` and `claims`: learning from the sessions a person
//! holds with an agent, one stage per command.

use std::path::PathBuf;

use clap::Subcommand;
use splinter_sdk::absorb::generation::{
    DEFAULT_CONSOLIDATE_AFTER_RECORDS, DEFAULT_RETENTION_REPLAY_SHARE,
};
use splinter_sdk::absorb::kit::PARAPHRASES_WRITTEN;
use splinter_sdk::absorb::stance::{DEFAULT_PAIRS, DEFAULT_TRIES};
use splinter_sdk::absorb::DEFAULT_EPOCHS;
use splinter_sdk::claims::DEFAULT_EXTRACTION_PASSES;
use splinter_sdk::generation::ConsolidationMode;
use splinter_sdk::rehearsal::DEFAULT_REHEARSAL_SHARE;
use splinter_sdk::seed::Seed;
use splinter_sdk::sessions::DEFAULT_MAX_SESSION_BYTES;
use splinter_sdk::train::{DEFAULT_LORA_RANK, DEFAULT_REPLAY_FRACTION};
use splinter_sdk::vocabulary::model_ref::ModelRef;

use super::{model_ref, usage_policy};
use splinter_sdk::vocabulary::terms::UsagePolicy;

/// A positive, finite temperature.
fn positive_temperature(text: &str) -> Result<f32, String> {
    let value: f32 = text
        .parse()
        .map_err(|_| format!("{text:?} is not a number"))?;
    if value.is_finite() && value > 0.0 {
        Ok(value)
    } else {
        Err(format!("{text:?} is not a positive number"))
    }
}

/// `session ...`.
#[derive(Debug, Subcommand)]
pub enum SessionCommand {
    /// Take recorded agent sessions in as sources: ATIF files, or directories
    /// searched for *.atif.json. Each is validated, refused with the reason
    /// when it cannot be rendered as training conversations, stripped of
    /// secrets (keys, tokens, passwords, private keys) and stored once by
    /// content; the same file again changes nothing. Exits 1 when any file
    /// was refused.
    Add {
        /// ATIF files, or directories of them.
        #[arg(required = true, num_args = 1.., value_name = "PATH")]
        paths: Vec<PathBuf>,
        /// The largest session file taken, in bytes.
        #[arg(long, default_value_t = DEFAULT_MAX_SESSION_BYTES, value_name = "BYTES")]
        max_bytes: u64,
        /// Remove the secrets recognised in a session before it is stored
        /// (private keys, values assigned to secret names, tokens known by
        /// their shape). Off unless given: the filter recognises shapes, and
        /// ordinary words about a password have one too.
        #[arg(long)]
        redact: bool,
        /// The usage policy of a session that carries no usage record, such
        /// as your own: redistributable, research_only, noncommercial,
        /// restricted_DUA or unknown. A session with a record keeps the
        /// record's terms, which this can only narrow. Without it a session
        /// is taken under unknown terms: it is stored, and nothing is trained
        /// on it. Part of the source's identity.
        #[arg(long, value_parser = usage_policy, value_name = "POLICY")]
        usage_policy: Option<UsagePolicy>,
    },
    /// List the stored sessions.
    List,
}

/// `claims ...`.
#[derive(Debug, Subcommand)]
pub enum ClaimsCommand {
    /// Have a model propose the claims each stored session teaches - a
    /// correction, a fact, a procedure - with the person's exact words that
    /// support each, into a claim set. Exits 1 when a session's reply stayed
    /// unusable.
    Extract {
        /// The sessions, by id or unique prefix, in the order they happened.
        #[arg(required = true, value_name = "SESSION-ID")]
        sessions: Vec<String>,
        /// The model that reads the sessions.
        #[arg(long, value_parser = model_ref, default_value_t = ModelRef::policy_default(), value_name = "REF")]
        generator: ModelRef,
        /// How many times each session is read, in different orders; only a
        /// claim every pass proposed is kept, the rest are listed as
        /// unconfirmed.
        #[arg(long, default_value_t = DEFAULT_EXTRACTION_PASSES, value_name = "N",
            value_parser = clap::value_parser!(u32).range(1..))]
        passes: u32,
    },
    /// Rule on a claim set: quotes verbatim in the person's words, the
    /// statement's numbers, names and quoted terms in them, the agent's
    /// sentences never evidence. Claims that name the same thing are paired:
    /// a later claim that contradicts the earlier supersedes it, one that
    /// says the same again reinforces it (recorded, never refused). Every
    /// ruling is kept, each refusal with its reason.
    Gate {
        /// The claim set, by id or unique prefix.
        #[arg(value_name = "CLAIMSET-ID")]
        claim_set: String,
        /// The model that decides whether a later claim supersedes,
        /// reinforces or is apart from an earlier one about the same thing;
        /// without one the statements decide.
        #[arg(long, value_parser = model_ref, value_name = "REF")]
        judge: Option<ModelRef>,
        /// Whether the judge also refuses a claim whose cited words do not
        /// assert its statement (`--entail=false` turns it off).
        #[arg(long, default_value_t = true, num_args = 0..=1, default_missing_value = "true",
            require_equals = true, value_name = "BOOL")]
        entail: bool,
        /// Files (JSON Lines of {"id", "terms"}) saying what the facts the
        /// sessions are known to be about (`extra.absorb_subject` of their
        /// trajectory) look like in a statement; the report then says
        /// whether the claims cover them.
        #[arg(long, num_args = 1.., value_name = "FILE")]
        subjects: Vec<PathBuf>,
    },
    /// Forget a live claim: it leaves the live set, so the next `absorb`
    /// trains again from the base without it, even when nothing else is new.
    /// The ruling and the claim's evidence stay in the ledger.
    Forget {
        /// The live claim, by id or unique prefix (`claims ledger` lists
        /// them).
        #[arg(value_name = "CLAIM-ID")]
        claim: String,
    },
    /// List the stored claim sets.
    List,
    /// Show a claim set: its proposals per session.
    Show {
        /// The claim set, by id or unique prefix.
        id: String,
    },
    /// Show the ledger: live claims with how often each was said again,
    /// superseded ones with by which, and refused proposals with their
    /// reasons.
    Ledger,
}

/// `absorb`: the sessions a person held with an agent become the next
/// release.
#[derive(Debug, clap::Args)]
pub struct AbsorbArgs {
    /// ATIF files, or directories searched for *.atif.json.
    #[arg(required = true, num_args = 1.., value_name = "SESSIONS")]
    pub sessions: Vec<PathBuf>,
    /// Remove the secrets recognised in the sessions before they are stored;
    /// off unless given.
    #[arg(long)]
    pub redact: bool,
    /// The usage policy of sessions that carry no usage record, such as your
    /// own (redistributable, research_only, noncommercial, restricted_DUA or
    /// unknown); a record's terms can only be narrowed by it. Without it
    /// such sessions are under unknown terms and nothing is trained on them.
    #[arg(long, value_parser = usage_policy, value_name = "POLICY")]
    pub usage_policy: Option<UsagePolicy>,
    /// The policy to update: a release is made under its alias.
    #[arg(long, value_parser = model_ref, default_value_t = ModelRef::policy_default(), value_name = "REF")]
    pub policy: ModelRef,
    /// The model that proposes claims and writes their paraphrases and forms
    /// (default: the policy).
    #[arg(long, value_parser = model_ref, value_name = "REF")]
    pub generator: Option<ModelRef>,
    /// The model that answers with the claim in front of it, as the policy
    /// would (default: the policy).
    #[arg(long, value_parser = model_ref, value_name = "REF")]
    pub teacher: Option<ModelRef>,
    /// A model that decides the answers the claim's terms cannot, whether a
    /// later claim supersedes, reinforces or is apart from an earlier one, and
    /// whether the person's words assert a claim's statement; another model
    /// than the teacher, the generator and the policy.
    #[arg(long, value_parser = model_ref, value_name = "REF")]
    pub judge: Option<ModelRef>,
    /// Whether the judge also refuses a claim whose cited words do not assert
    /// its statement (`--entail=false` turns it off); it applies when a judge
    /// is configured.
    #[arg(long, default_value_t = true, num_args = 0..=1, default_missing_value = "true",
        require_equals = true, value_name = "BOOL")]
    pub entail: bool,
    /// How many times each session is read for claims, in different orders;
    /// only a claim every pass proposed is ruled on.
    #[arg(long, default_value_t = DEFAULT_EXTRACTION_PASSES, value_name = "N",
        value_parser = clap::value_parser!(u32).range(1..))]
    pub passes: u32,
    /// Differently worded questions written per claim; a third of them are
    /// kept out of training as the claim's own stopping and gate set.
    #[arg(long, default_value_t = PARAPHRASES_WRITTEN as u32, value_name = "N",
        value_parser = clap::value_parser!(u32).range(3..))]
    pub paraphrases: u32,
    /// The share of the training draws that are the base's own answers to
    /// general tasks, in [0, 1); 0 turns it off.
    #[arg(long, default_value_t = DEFAULT_REHEARSAL_SHARE, value_name = "SHARE", value_parser = super::voice_share)]
    pub rehearsal_share: f64,
    /// The seed the rehearsal's form tasks are built with.
    #[arg(
        long,
        value_name = "N",
        help = "The seed the rehearsal's form tasks are built with \
        [default: drawn and printed]"
    )]
    pub rehearsal_seed: Option<Seed>,
    /// The most passes over the night's records.
    #[arg(long, default_value_t = DEFAULT_EPOCHS, value_name = "N",
        value_parser = clap::value_parser!(u32).range(1..))]
    pub epochs: u32,
    /// The step budget, in place of --epochs.
    #[arg(long, value_name = "N", value_parser = clap::value_parser!(u32).range(1..))]
    pub steps: Option<u32>,
    /// LoRA rank of the adapter.
    #[arg(long, default_value_t = DEFAULT_LORA_RANK, value_name = "N",
        value_parser = clap::value_parser!(u32).range(1..))]
    pub rank: u32,
    /// The learning rate, alpha and weight decay of the training.
    #[command(flatten)]
    pub optimiser: super::OptimiserArgs,
    /// Continue the current release on the claims not yet absorbed, with a
    /// replay of earlier releases' records, instead of training again from
    /// the base on every live claim. An ablation: the default makes
    /// supersession and forgetting exact.
    #[arg(long)]
    pub continue_from_release: bool,
    /// With --continue-from-release, the fraction of each earlier release's
    /// records replayed.
    #[arg(long, default_value_t = DEFAULT_REPLAY_FRACTION, value_name = "F",
        requires = "continue_from_release", value_parser = super::share)]
    pub replay_fraction: f64,
    /// Files (JSON Lines of {"id", "terms"}) saying what the facts the
    /// sessions are known to be about (`extra.absorb_subject` of their
    /// trajectory) look like in a statement; the report then says whether the
    /// claims cover them.
    #[arg(long, num_args = 1.., value_name = "FILE")]
    pub subjects: Vec<PathBuf>,
    /// Files of sealed probes (JSON Lines of {"question", "reference"?,
    /// "name"?}): a training record containing a probe's question, or an
    /// 8-word run of a probe beyond its claim's statement, is refused. The
    /// gate never reads them.
    #[arg(long, num_args = 1.., value_name = "FILE")]
    pub sealed_probes: Vec<PathBuf>,
    /// The preference pairs the stance pass trains on after the supervised
    /// candidate: facts held against a confident falsehood, a statement
    /// accepted without support invented for it, questions nobody could
    /// answer declined. Derived afresh each night from the live claims,
    /// split evenly over the three kinds and bounded to half the night's
    /// records.
    #[arg(long, default_value_t = DEFAULT_PAIRS as u32, value_name = "N", conflicts_with = "no_stance",
        value_parser = clap::value_parser!(u32).range(1..))]
    pub stance_pairs: u32,
    /// The DPO temperature of the stance pass [default: brain's].
    #[arg(long, value_name = "BETA", conflicts_with = "no_stance", value_parser = positive_temperature)]
    pub stance_beta: Option<f32>,
    /// The replies drawn before a stance pair is given up for want of a
    /// reply to reject.
    #[arg(long, default_value_t = DEFAULT_TRIES, value_name = "N", conflicts_with = "no_stance",
        value_parser = clap::value_parser!(u32).range(1..))]
    pub stance_tries: u32,
    /// Train no stance pass: the supervised candidate is the night's.
    #[arg(long)]
    pub no_stance: bool,
    /// Consolidate the generation into the weights once its claims hold more
    /// trained records than this: retraining the adapter from the base each
    /// night has become impractical, so a full checkpoint becomes the next
    /// generation's base and its claim set starts empty.
    #[arg(long, default_value_t = DEFAULT_CONSOLIDATE_AFTER_RECORDS as u64, value_name = "N",
        value_parser = clap::value_parser!(u64).range(1..), conflicts_with = "no_consolidate")]
    pub consolidate_after_records: u64,
    /// Never consolidate: the generation's claims accumulate.
    #[arg(long)]
    pub no_consolidate: bool,
    /// How a due consolidation takes the generation in: `full` trains every
    /// weight, `merge` folds the adapter in.
    #[arg(long, value_parser = super::consolidate::consolidation_mode, default_value = "full",
        value_name = "MODE")]
    pub consolidate_mode: ConsolidationMode,
    /// The share of the training draws that are records of the claims the
    /// generation's base already holds, in [0, 1).
    #[arg(long, default_value_t = DEFAULT_RETENTION_REPLAY_SHARE, value_name = "SHARE",
        value_parser = super::voice_share)]
    pub retention_replay_share: f64,
    /// Stop after the claims are extracted and ruled on; train nothing.
    #[arg(long)]
    pub dry_run: bool,
    /// Stop at the trained candidate: do not run the gate.
    #[arg(long)]
    pub no_release: bool,
}
