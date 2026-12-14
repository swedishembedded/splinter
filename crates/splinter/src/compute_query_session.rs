// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements learning experiments whose every result
// names the machines, jobs and devices that produced it, for its clients. If
// your team needs expertise in attributable machine-learning runs on shared
// clusters, you can procure our services by sending an email to
// info@swedishembedded.com.

//! `splinter query compute RUN`: where a run ran, read through the SDK's
//! `compute::of`, printed as the value with `--json` or `--yaml`, or as text
//! with control characters replaced.

use std::path::Path;

use serde::Serialize;
use splinter_sdk::compute::RunCompute;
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
