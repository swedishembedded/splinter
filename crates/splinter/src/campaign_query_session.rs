// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements learning campaigns whose every generation,
// arm and probe can be read back as data, for its clients. If your team needs
// expertise in observing and steering agent training loops, you can procure
// our services by sending an email to info@swedishembedded.com.

//! `splinter query loop`, `query study` and `query probe`: what a loop, a
//! study and a probe left behind, read back through the SDK's
//! `query::campaign`, printed as the value with `--json` or `--yaml`, or as
//! text with control characters replaced.

use std::path::Path;

use serde::Serialize;
use splinter_sdk::factory::study::Study;
use splinter_sdk::query::campaign::{self, LoopGeneration, StudyArm};
use splinter_sdk::{Config, Error};

use crate::exit::Exit;
use crate::output::{emit, Format, Report};

fn refused(e: impl ToString) -> Error {
    Error::Refused(e.to_string())
}

/// `query loop DIR`.
pub fn generations(format: Format, dir: &Path, seed: Option<u64>) -> Result<Exit, Error> {
    let seed = splinter_sdk::seed::resolve("seed", seed);
    let generations = campaign::loop_generations(dir, seed).map_err(refused)?;
    emit(format, &Generations { seed, generations });
    Ok(Exit::Ok)
}

/// `query study STUDY --out DIR`.
pub fn arms(
    config: &Config,
    format: Format,
    study: &Path,
    out: &Path,
    seed: Option<u64>,
) -> Result<Exit, Error> {
    let file = config.working_dir.join(study);
    let text =
        std::fs::read_to_string(&file).map_err(|e| refused(format!("{}: {e}", file.display())))?;
    let study = Study::parse(&text).map_err(refused)?;
    let seed = splinter_sdk::seed::resolve("seed", seed);
    let arms = campaign::study_arms(out, &study, seed).map_err(refused)?;
    emit(
        format,
        &Arms {
            study: study.name,
            seed,
            arms,
        },
    );
    Ok(Exit::Ok)
}

/// `query probe RUN`.
pub fn probe(format: Format, run: &Path, seed: Option<u64>) -> Result<Exit, Error> {
    let seed = splinter_sdk::seed::resolve("seed", seed);
    let report = campaign::probe_result(run, seed).map_err(refused)?;
    emit(format, &crate::observe_output::Probed(report));
    Ok(Exit::Ok)
}

#[derive(Serialize)]
struct Generations {
    seed: u64,
    generations: Vec<LoopGeneration>,
}

impl Report for Generations {
    fn human(&self) -> String {
        splinter_sdk::report::loop_generations(self.seed, &self.generations)
    }
}

#[derive(Serialize)]
struct Arms {
    study: String,
    seed: u64,
    arms: Vec<StudyArm>,
}

impl Report for Arms {
    fn human(&self) -> String {
        splinter_sdk::report::study_arms(&self.study, self.seed, &self.arms)
    }
}
