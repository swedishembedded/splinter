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

use std::fmt::Write as _;
use std::path::Path;

use serde::Serialize;
use splinter_sdk::compute::RunCompute;
use splinter_sdk::query::compute::Recorded;
use splinter_sdk::{Config, Error, Splinter};

use crate::campaign_query_session::{clean, or_dash};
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

/// The heading of a kind, then what it recorded, or the line that says why
/// it has no record.
fn section<'k, T>(out: &mut String, heading: &str, kind: &'k Recorded<T>) -> Option<&'k T> {
    let _ = writeln!(out, "{heading}");
    match kind {
        Recorded::Recorded(value) => Some(value),
        Recorded::Absent(why) => {
            let _ = writeln!(out, "  not recorded: {}", clean(why));
            None
        }
    }
}

impl Report for ComputeReport {
    fn human(&self) -> String {
        let c = &self.0;
        let mut out = format!("{}\n", c.recorded.run.display());
        for job in section(&mut out, "jobs", &c.jobs).into_iter().flatten() {
            let workers = job.workers.as_ref();
            let _ = writeln!(
                out,
                "  {} on {}: {:?}  nodes {}  ranks per node {}  gpus per rank {}",
                job.spec.hex().get(..12).unwrap_or(job.spec.hex()),
                clean(&job.launcher),
                job.state,
                or_dash(workers.map(|w| w.nodes)),
                or_dash(workers.map(|w| w.ranks_per_node)),
                or_dash(workers.map(|w| w.gpus_per_rank)),
            );
            for a in &job.attempts {
                let _ = writeln!(
                    out,
                    "    attempt {}: {:?}  ranks {}  exit {}  {}",
                    a.attempt,
                    a.state,
                    or_dash(a.ranks),
                    or_dash(a.exit_code),
                    clean(&a.updated_at),
                );
            }
        }
        for s in section(&mut out, "stages", &c.recorded.stages)
            .into_iter()
            .flatten()
        {
            let _ = writeln!(
                out,
                "  {} ({}): {}  wall {} s  device {} s",
                clean(&s.key),
                clean(&s.operation),
                clean(&s.devices.join(", ")),
                or_dash(s.wall_seconds),
                or_dash(s.device_seconds),
            );
        }
        for s in section(&mut out, "servers", &c.recorded.servers)
            .into_iter()
            .flatten()
        {
            let _ = writeln!(
                out,
                "  {} ({}, {}): {}",
                clean(&s.endpoint),
                or_dash(s.engine.as_ref().map(|e| clean(&e.version))),
                or_dash(s.backend.as_deref().map(clean)),
                clean(&s.stages.join(", ")),
            );
        }
        if let Some(b) = section(&mut out, "baseline", &c.recorded.baseline) {
            for gpu in &b.hardware.gpus {
                let _ = writeln!(out, "  {} ({} MiB)", clean(&gpu.name), gpu.memory_mib);
            }
            let _ = writeln!(
                out,
                "  driver {}  cpu {}",
                or_dash(b.hardware.gpu_driver.as_deref().map(clean)),
                or_dash(b.hardware.cpu_model.as_deref().map(clean)),
            );
        }
        out
    }
}
