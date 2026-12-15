// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! `withdraw`, as a recorded run where it writes state.

use serde_json::json;
use splinter_sdk::erasure::{self, ErasureReport};
use splinter_sdk::lineage::{affected, Affected};
use splinter_sdk::runs::record;
use splinter_sdk::sources;
use splinter_sdk::vocabulary::digest::Digest;
use splinter_sdk::vocabulary::withdrawal::{Withdrawal, Withdrawn};
use splinter_sdk::withdrawals;
use splinter_sdk::{Context, Error};

use crate::cli::{WithdrawCommand, WithdrawNamed};
use crate::exit::Exit;
use crate::output::{emit, Format, Report};

/// Runs a `withdraw` command.
pub fn withdraw(ctx: &Context, format: Format, command: WithdrawCommand) -> Result<Exit, Error> {
    let (withdrawn, reason) = match command {
        WithdrawCommand::List => {
            emit(
                format,
                &WithdrawalList {
                    withdrawals: withdrawals::list(ctx)?.records().to_vec(),
                },
            );
            return Ok(Exit::Ok);
        }
        WithdrawCommand::Erase { apply } => {
            // Not recorded as a run: erasing a packed database repacks it,
            // after which this process's handle names the old files.
            emit(format, &erasure::erase(ctx, apply)?);
            return Ok(Exit::Ok);
        }
        WithdrawCommand::Affected(named) => {
            let named = match named {
                WithdrawNamed::Grant { grant_ref } => Withdrawn::Grant { grant_ref },
                WithdrawNamed::Session { target } => Withdrawn::Session {
                    sha256: session_digest(&target)?,
                },
                WithdrawNamed::Source { id } => Withdrawn::Source {
                    source: sources::resolve(ctx, &id)?,
                },
            };
            emit(format, &affected(ctx, &named)?);
            return Ok(Exit::Ok);
        }
        WithdrawCommand::Grant { grant_ref, reason } => (Withdrawn::Grant { grant_ref }, reason),
        WithdrawCommand::Session { target, reason } => (
            Withdrawn::Session {
                sha256: session_digest(&target)?,
            },
            reason,
        ),
        WithdrawCommand::Source { id, reason } => (
            Withdrawn::Source {
                source: sources::resolve(ctx, &id)?,
            },
            reason,
        ),
    };
    let arguments = json!({ "withdrawn": withdrawn, "reason": reason });
    let recorded = record(ctx, "withdraw", &arguments, |_| {
        withdrawals::withdraw(ctx, withdrawn.clone(), &reason)
    })?;
    emit(format, &recorded);
    Ok(Exit::Ok)
}

/// The SHA-256 a session file is known by: the digest given, or the digest of
/// the bytes of the file at `target`.
fn session_digest(target: &str) -> Result<Digest, Error> {
    if let Ok(digest) = Digest::parse(target) {
        return Ok(digest);
    }
    let file = std::fs::File::open(target).map_err(|e| {
        Error::Refused(format!(
            "{target} is neither a sha256:... digest nor a readable file: {e}"
        ))
    })?;
    Digest::sha256_of_reader(file).map_err(|e| Error::Refused(format!("{target}: {e}")))
}

/// What `withdraw list` prints.
#[derive(serde::Serialize)]
struct WithdrawalList {
    withdrawals: Vec<Withdrawal>,
}

fn named(withdrawn: &Withdrawn) -> String {
    match withdrawn {
        Withdrawn::Grant { grant_ref } => format!("grant {grant_ref}"),
        Withdrawn::Session { sha256 } => format!("session file {sha256}"),
        Withdrawn::Source { source } => format!("source {source}"),
    }
}

fn line(withdrawal: &Withdrawal) -> String {
    let what = named(&withdrawal.withdrawn);
    if withdrawal.reason.is_empty() {
        format!("{} {what}\n", withdrawal.at)
    } else {
        format!("{} {what}: {}\n", withdrawal.at, withdrawal.reason)
    }
}

impl Report for WithdrawalList {
    fn human(&self) -> String {
        if self.withdrawals.is_empty() {
            return "nothing is withdrawn\n".into();
        }
        self.withdrawals.iter().map(line).collect()
    }
}

impl Report for withdrawals::Recorded {
    fn human(&self) -> String {
        format!(
            "withdrawn: {}datasets built from now on leave it out; datasets and models made before keep what they hold\n",
            line(&self.withdrawal)
        )
    }
}

impl Report for Affected {
    fn human(&self) -> String {
        let what = self.named.as_ref().map_or_else(String::new, named);
        if self.is_clean() {
            return format!(
                "nothing was made from {what}: no dataset, candidate or release holds it\n"
            );
        }
        let mut out = format!("made from {what}:\n");
        for (kind, ids) in [
            ("dataset", &self.datasets),
            ("candidate", &self.candidates),
            ("release", &self.releases),
        ] {
            for id in ids {
                out.push_str(&format!("  {kind} {id}\n"));
            }
        }
        out
    }
}

impl Report for ErasureReport {
    fn human(&self) -> String {
        let plan = &self.plan;
        let mut out = String::new();
        if plan.is_empty() {
            out.push_str("nothing stored is covered by a withdrawal\n");
        } else {
            let verb = if self.erased.is_some() {
                "erased"
            } else {
                "would erase (pass --apply to erase)"
            };
            out.push_str(&format!(
                "{verb}: {} sources, {} experiences, the records files of {} datasets\n",
                plan.sources.len(),
                plan.experiences.len(),
                plan.datasets.len()
            ));
            for (kind, ids) in [
                (
                    "source",
                    plan.sources
                        .iter()
                        .map(ToString::to_string)
                        .collect::<Vec<_>>(),
                ),
                (
                    "experience",
                    plan.experiences.iter().map(ToString::to_string).collect(),
                ),
                (
                    "dataset",
                    plan.datasets.iter().map(ToString::to_string).collect(),
                ),
            ] {
                for id in ids {
                    out.push_str(&format!("  {kind} {id}\n"));
                }
            }
        }
        for id in &plan.releases {
            out.push_str(&format!(
                "  release {id} was trained on withdrawn data: flagged, never continued, not \
                 unlearned\n"
            ));
        }
        out.push_str(&format!("note: {}\n", self.beyond_reach));
        out
    }
}
