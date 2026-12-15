// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements learning experiments whose every result
// names the machines, jobs and devices that produced it, for its clients. If
// your team needs expertise in attributable machine-learning runs on shared
// clusters, you can procure our services by sending an email to
// info@swedishembedded.com.

//! `splinter query compute RUN`: where a run ran, read through the SDK's
//! `compute::of`, and `splinter query costs RUN`: what each candidate cost;
//! printed as the value with `--json` or `--yaml`, or as text with control
//! characters replaced.

use std::path::Path;

use serde::Serialize;
use splinter_sdk::compute::RunCompute;
use splinter_sdk::query::costs::{CandidateCost, RunCosts, Total};
use splinter_sdk::report::one_line;
use splinter_sdk::{Config, Error, Splinter};

use crate::exit::Exit;
use crate::output::{emit, Format, Report};

/// `query compute RUN`.
pub fn compute(
    splinter: &Splinter,
    config: &Config,
    format: Format,
    run: &Path,
) -> Result<Exit, Error> {
    let read = splinter_sdk::compute::of(&splinter.jobs(), run, &config.jobs.owner)?;
    emit(format, &ComputeReport(read));
    Ok(Exit::Ok)
}

#[derive(Serialize)]
#[serde(transparent)]
struct ComputeReport(RunCompute);

impl Report for ComputeReport {
    fn human(&self) -> String {
        splinter_sdk::report::compute(&self.0)
    }
}

/// `query costs RUN`.
pub fn costs(config: &Config, format: Format, run: &Path) -> Result<Exit, Error> {
    let read = splinter_sdk::query::costs::costs(run, &config.jobs.owner)
        .map_err(|e| Error::Refused(e.to_string()))?;
    emit(format, &CostsReport(read));
    Ok(Exit::Ok)
}

#[derive(Serialize)]
#[serde(transparent)]
struct CostsReport(RunCosts);

fn shown<T: std::fmt::Display + Copy + Default + std::ops::Add<Output = T>>(
    total: &Total<T>,
) -> String {
    total
        .get()
        .map_or_else(|| "unrecorded".to_owned(), |t| t.to_string())
}

fn candidate_line(c: &CandidateCost) -> String {
    let training = match &c.training {
        splinter_sdk::query::compute::Recorded::Recorded(d) => format!(
            "{} device-seconds on {}",
            d.device_seconds
                .map_or_else(|| "unrecorded".to_owned(), |s| format!("{s:.0}")),
            one_line(&d.devices.join(", "))
        ),
        splinter_sdk::query::compute::Recorded::Absent(why) => one_line(why),
    };
    let i = &c.inference;
    let mut line = format!(
        "{}\n  training: {training}\n  inference: {} trials over {}; tokens {} prompt, {} completion; cost {} USD; {} s\n",
        one_line(&c.candidate),
        i.trials,
        if i.evaluations.is_empty() { "no readable evaluation".to_owned() } else { one_line(&i.evaluations.join(", ")) },
        shown(&i.prompt_tokens),
        shown(&i.completion_tokens),
        shown(&i.cost_usd),
        shown(&i.seconds),
    );
    if !i.protected.is_empty() {
        line.push_str(&format!(
            "  protected (the examiner's trials): {}\n",
            one_line(&i.protected.join(", "))
        ));
    }
    line
}

impl Report for CostsReport {
    fn human(&self) -> String {
        if self.0.candidates.is_empty() {
            return "no candidate of this run was evaluated\n".into();
        }
        self.0.candidates.iter().map(candidate_line).collect()
    }
}
