// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements model releases that deploy without the
// system that trained them, every artifact verified and its evidence beside
// it, for its clients. If your team needs expertise in shipping fine-tuned
// local models, you can procure our services by sending an email to
// info@swedishembedded.com.

//! `rollback`, `release admit`, `release export` (an adapter directory, or a
//! GGUF with `--gguf`), `release merge` and `release delete-artifact`:
//! argument handling, approval and output only; the work is
//! `splinter_sdk::release`'s and `splinter_sdk::erasure`'s.

use std::io::{BufRead, IsTerminal, Write};
use std::path::Path;

use serde_json::json;
use splinter_sdk::erasure::{self, ArtifactDeletion};
use splinter_sdk::release::admit::{AdmitRequest, Admitted};
use splinter_sdk::release::gguf::GgufRelease;
use splinter_sdk::release::merge::Merged;
use splinter_sdk::release::standalone::StandaloneExport;
use splinter_sdk::release::{self, RollbackRequest, RolledBack};
use splinter_sdk::runs::record;
use splinter_sdk::train::Trainer;
use splinter_sdk::vocabulary::terms::Distribution;
use splinter_sdk::{Context, Error};

use crate::exit::Exit;
use crate::output::{emit, Format, Report};

/// Whether the person at the terminal answers yes to `question`; `false`
/// when no person is there to ask.
pub fn confirmed(format: Format, question: &str) -> bool {
    if format.machine() || !std::io::stdin().is_terminal() {
        return false;
    }
    eprint!("{question} [y/N] ");
    let _ = std::io::stderr().flush();
    let mut answer = String::new();
    if std::io::stdin().lock().read_line(&mut answer).is_err() {
        return false;
    }
    matches!(answer.trim(), "y" | "Y" | "yes")
}

/// `rollback ALIAS [--to RELEASE] [--yes]`: the plan is checked and shown;
/// the alias moves only on approval.
pub fn rollback(
    ctx: &Context,
    format: Format,
    alias: String,
    to: Option<String>,
    yes: bool,
) -> Result<Exit, Error> {
    let mut request = RollbackRequest {
        alias,
        to,
        approved: false,
    };
    let plan = release::rollback(ctx, &request)?;
    let approved = yes
        || confirmed(
            format,
            &format!(
                "Move alias {} from release {} back to {}?",
                plan.alias, plan.from, plan.to
            ),
        );
    if !approved {
        emit(format, &plan);
        if !format.machine() {
            eprintln!("not moved: pass --yes (or answer y at a terminal) to approve");
        }
        return Ok(Exit::Refused);
    }
    request.approved = true;
    let arguments = json!({ "alias": request.alias, "to": request.to });
    let moved = record(ctx, "rollback", &arguments, |_| {
        release::rollback(ctx, &request)
    })?;
    emit(format, &moved);
    Ok(Exit::Ok)
}

/// `release admit RUN --alias ALIAS [--unrestricted]`, recorded as a run.
pub fn admit(
    ctx: &Context,
    format: Format,
    run: String,
    alias: String,
    unrestricted: bool,
) -> Result<(), Error> {
    let request = AdmitRequest {
        run,
        alias,
        distribution: if unrestricted {
            Distribution::Unrestricted
        } else {
            Distribution::Restricted
        },
    };
    let arguments = json!({ "run": request.run, "alias": request.alias,
                            "unrestricted": unrestricted });
    let admitted = record(ctx, "release admit", &arguments, |_| {
        release::admit::admit(ctx, &request)
    })?;
    emit(format, &admitted);
    Ok(())
}

/// `release delete-artifact RELEASE [--apply]`, recorded as a run when it
/// deletes.
pub fn delete_artifact(
    ctx: &Context,
    format: Format,
    wanted: &str,
    apply: bool,
) -> Result<(), Error> {
    if apply {
        let arguments = json!({ "release": wanted, "apply": true });
        let deleted = record(ctx, "release delete-artifact", &arguments, |_| {
            erasure::delete_artifact(ctx, wanted, true)
        })?;
        emit(format, &deleted);
    } else {
        emit(format, &erasure::delete_artifact(ctx, wanted, false)?);
    }
    Ok(())
}

impl Report for ArtifactDeletion {
    fn human(&self) -> String {
        let verb = if self.deleted {
            "deleted"
        } else if self.already_deleted {
            "already deleted"
        } else {
            "would delete (pass --apply to delete)"
        };
        let mut out = format!(
            "{verb}: the {:?} {} of release {}, trained on withdrawn data; its manifest and \
             lineage stay\n",
            self.kind, self.artifact, self.release
        );
        for candidate in &self.candidates {
            out.push_str(&format!("  candidate {candidate} has the same file\n"));
        }
        for alias in &self.aliases {
            out.push_str(&format!(
                "  alias {alias} points at it: nothing following it can load it; move it \
                 (splinter rollback {alias})\n"
            ));
        }
        out.push_str(&format!("note: {}\n", self.not_unlearned));
        out
    }
}

/// `release merge RELEASE --out DIR`, through the trainer the session has.
pub fn merge(
    ctx: &Context,
    trainer: &dyn Trainer,
    format: Format,
    wanted: &str,
    out: &Path,
) -> Result<Exit, Error> {
    let arguments = json!({ "release": wanted, "out": out });
    let merged = record(ctx, "release merge", &arguments, |run| {
        release::merge::merge(ctx, trainer, wanted, out, &run.cancel_token())
    })?;
    emit(format, &merged);
    Ok(Exit::Ok)
}

/// `release export RELEASE --out DIR --gguf TIER`, through the trainer the
/// session has.
pub fn export_gguf(
    ctx: &Context,
    trainer: &dyn Trainer,
    format: Format,
    (wanted, tier): (&str, &str),
    out: &Path,
) -> Result<Exit, Error> {
    let arguments = json!({ "release": wanted, "out": out, "gguf": tier });
    let exported = record(ctx, "release export", &arguments, |run| {
        release::gguf::export_gguf(ctx, trainer, wanted, tier, out, &run.cancel_token())
    })?;
    emit(format, &exported);
    Ok(Exit::Ok)
}

impl Report for RolledBack {
    fn human(&self) -> String {
        if self.moved {
            format!(
                "{} now points at {} (was {}); its artifact {} is present and unchanged\n",
                self.alias, self.to, self.from, self.artifact_digest
            )
        } else {
            format!(
                "{} would move from {} back to {}; its artifact {} is present and unchanged\n",
                self.alias, self.from, self.to, self.artifact_digest
            )
        }
    }
}

impl Report for StandaloneExport {
    fn human(&self) -> String {
        format!(
            "release {} written to {}: {}\nserve it with:\n  {}\n",
            self.release,
            self.out.display(),
            self.model.describe(),
            self.serve
        )
    }
}

impl Report for Admitted {
    fn human(&self) -> String {
        let was = self
            .from
            .as_ref()
            .map_or_else(|| "nowhere".to_owned(), ToString::to_string);
        let how = if self.stored {
            "stored as"
        } else {
            "already stored as"
        };
        format!(
            "{} (candidate {}) {how} release {}; {} points at it (was {was})\n",
            self.run, self.candidate, self.release, self.alias
        )
    }
}

impl Report for Merged {
    fn human(&self) -> String {
        format!(
            "release {} ({}) folded into {} by brain: {} ({}), recorded in {}\n",
            self.release,
            self.candidate,
            self.base_model,
            self.checkpoint.display(),
            self.weights_digest,
            self.record.display()
        )
    }
}

impl Report for GgufRelease {
    fn human(&self) -> String {
        let made_from = match (&self.merged, &self.checkpoint_digest) {
            (Some(merged), _) => format!(
                "merged into {} first ({})",
                self.base_model,
                merged.display()
            ),
            (None, Some(digest)) => format!(
                "from its checkpoint {digest}, trained from {}",
                self.base_model
            ),
            (None, None) => format!("of {}", self.base_model),
        };
        format!(
            "release {} ({}) written by brain as {} ({} GGUF, {} of {} tensors quantized, {} bytes, \
             {}), {made_from}; recorded in {}\n",
            self.release,
            self.candidate,
            self.file.display(),
            self.tier,
            self.quantized,
            self.tensors,
            self.bytes,
            self.artifact_digest,
            self.record.display()
        )
    }
}
