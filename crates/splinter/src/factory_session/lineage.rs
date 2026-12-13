// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements continual-learning loops that keep improving
// a model until the evidence says to stop, for its clients. If your team needs
// expertise in training successive model generations, you can procure our
// services by sending an email to info@swedishembedded.com.

//! `loop plan` and `loop run`: a lineage's recipe some generations on,
//! printed; or its generations run one after another, each a fork of the one
//! before, until its stop rule says.

use std::path::{Path, PathBuf};

use splinter_sdk::factory::external_input::BoundInputs;
use splinter_sdk::factory::lineage::{generation_device_seconds, Lineage, Spent};
use splinter_sdk::factory::{resolve_text, run};
use splinter_sdk::{Config, Error};

use super::{execute, report_fork};
use crate::cli::LoopCommand;
use crate::exit::Exit;
use crate::output::Format;

fn refused(e: impl ToString) -> Error {
    Error::Refused(e.to_string())
}

/// `loop ...`.
pub fn run(config: &Config, format: Format, command: LoopCommand) -> Result<Exit, Error> {
    match command {
        LoopCommand::Plan {
            lineage,
            generations,
        } => {
            let (lineage, base) = read(config, &lineage)?;
            print!("{}", lineage.extended(&base, generations).map_err(refused)?);
            Ok(Exit::Ok)
        }
        LoopCommand::Run { lineage, from, out } => {
            run_lineage(config, format, &lineage, &from, &out)
        }
    }
}

/// The lineage at `path` and the text of its recipe.
fn read(config: &Config, path: &Path) -> Result<(Lineage, String), Error> {
    let file = config.working_dir.join(path);
    let text =
        std::fs::read_to_string(&file).map_err(|e| refused(format!("{}: {e}", file.display())))?;
    let lineage = Lineage::parse(&text).map_err(refused)?;
    let recipe = config.working_dir.join(&lineage.recipe);
    let base = std::fs::read_to_string(&recipe)
        .map_err(|e| refused(format!("{}: {e}", recipe.display())))?;
    Ok((lineage, base))
}

/// `lineage run`.
fn run_lineage(
    config: &Config,
    format: Format,
    path: &Path,
    from: &Path,
    out: &Path,
) -> Result<Exit, Error> {
    let (lineage, base) = read(config, path)?;
    run::require_run(from).map_err(refused)?;
    let mut previous: PathBuf = from.to_path_buf();
    let mut failed = None;
    let promoted = lineage.drive(&base, |n, text| {
        let started = std::time::Instant::now();
        let dir = out.join(format!("g{n}"));
        let forked = run::fork_from(&[previous.as_path()], &dir).map_err(|e| e.to_string())?;
        report_fork(&forked, &[previous.as_path()]);
        let resolved = resolve_text(config, &config.working_dir, text, &BoundInputs::default())
            .map_err(|e| e.to_string())?;
        eprintln!("generation {n}");
        match execute(config, format, &resolved, &dir) {
            Ok(Exit::Ok) => {}
            Ok(exit) => {
                failed = Some(exit);
                return Err(format!("generation {n} did not finish"));
            }
            Err(e) => return Err(e.to_string()),
        }
        previous = dir.clone();
        let release = dir.join(format!("release-g{n}/release.json"));
        let record: serde_json::Value = serde_json::from_slice(
            &std::fs::read(&release).map_err(|e| format!("{}: {e}", release.display()))?,
        )
        .map_err(|e| format!("{}: {e}", release.display()))?;
        let spent = Spent {
            seconds: started.elapsed().as_secs_f64(),
            device_seconds: generation_device_seconds(&dir, n)?,
        };
        Ok((record["promoted"].is_string(), spent))
    });
    match (promoted, failed) {
        (Ok(promoted), _) => {
            eprintln!(
                "the lineage stopped after {} generation(s); promoted: {promoted:?}",
                promoted.len()
            );
            Ok(Exit::Ok)
        }
        (Err(_), Some(exit)) => Ok(exit),
        (Err(e), None) => Err(refused(e)),
    }
}
