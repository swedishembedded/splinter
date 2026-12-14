// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements training-data curation in which every
// derived trajectory leads back to the trial it came from, for its clients.
// If your team needs expertise in curating agent trajectories for training,
// you can procure our services by sending an email to
// info@swedishembedded.com.

//! `splinter derive`: what is derived from a run's trials, through the
//! SDK's `factory::derive`, printed as the value with `--json` or `--yaml`.

use splinter_sdk::factory::derive::{self, Exclusion};
use splinter_sdk::{Config, Error};

use crate::cli::DeriveCommand;
use crate::exit::Exit;
use crate::output::{emit, Format, Report};

fn refused(e: impl ToString) -> Error {
    Error::Refused(e.to_string())
}

/// Runs one `derive` verb in the working directory's task repository.
pub fn derive(config: &Config, format: Format, command: DeriveCommand) -> Result<Exit, Error> {
    match command {
        DeriveCommand::Exclude {
            run,
            stage,
            slot,
            reason,
            reviewer,
        } => {
            let reviewer = reviewer.unwrap_or_else(|| config.jobs.owner.clone());
            let exclusion =
                derive::exclude(&config.working_dir, &run, &stage, &slot, &reason, &reviewer)
                    .map_err(refused)?;
            emit(format, &Excluded(exclusion));
        }
    }
    Ok(Exit::Ok)
}

#[derive(serde::Serialize)]
#[serde(transparent)]
struct Excluded(Exclusion);

impl Report for Excluded {
    fn human(&self) -> String {
        format!(
            "excluded {} from datasets that read {} (exclusion {})\n",
            self.0.target,
            self.0.review.display(),
            self.0.id
        )
    }
}
