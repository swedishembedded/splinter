// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements learning runs that say what hardware and
// time they took, from their own records, for its clients. If your team
// needs expertise in accounting for machine-learning compute, you can
// procure our services by sending an email to info@swedishembedded.com.

//! A run's compute as its records say (`splinter_sdk::compute::of`), as the
//! lines the workbench shows: the jobs that ran its controller with every
//! attempt, its training stages' devices, the brain servers it reached and
//! its baseline record. A kind it has no record of says why; nothing is
//! sampled, and an unmeasured value is `-`.

use std::fmt::Display;

use splinter_sdk::compute::RunCompute;
use splinter_sdk::query::compute::Recorded;

use crate::sanitize::clean_line;

fn or_dash(value: Option<impl Display>) -> String {
    value.map_or_else(|| "-".to_owned(), |v| v.to_string())
}

/// Pushes `heading`, then why nothing is recorded, or the record.
fn section<'k, T>(out: &mut Vec<String>, heading: &str, kind: &'k Recorded<T>) -> Option<&'k T> {
    out.push(heading.to_owned());
    match kind {
        Recorded::Recorded(value) => Some(value),
        Recorded::Absent(why) => {
            out.push(format!("  not recorded: {why}"));
            None
        }
    }
}

/// `compute` in lines.
#[must_use]
pub fn lines(compute: &RunCompute) -> Vec<String> {
    let mut out = Vec::new();
    for job in section(&mut out, "jobs", &compute.jobs)
        .into_iter()
        .flatten()
    {
        let workers = job.workers.as_ref();
        out.push(format!(
            "  {} on {}: {:?}  nodes {}  ranks per node {}  gpus per rank {}",
            job.spec.hex().get(..12).unwrap_or(job.spec.hex()),
            job.launcher,
            job.state,
            or_dash(workers.map(|w| w.nodes)),
            or_dash(workers.map(|w| w.ranks_per_node)),
            or_dash(workers.map(|w| w.gpus_per_rank)),
        ));
        for a in &job.attempts {
            out.push(format!(
                "    attempt {}: {:?}  exit {}  {}",
                a.attempt,
                a.state,
                or_dash(a.exit_code),
                a.updated_at
            ));
        }
    }
    let recorded = &compute.recorded;
    for s in section(&mut out, "training stages", &recorded.stages)
        .into_iter()
        .flatten()
    {
        out.push(format!(
            "  {} ({}): {}  wall {} s  device {} s",
            s.key,
            s.operation,
            if s.devices.is_empty() {
                "-".to_owned()
            } else {
                s.devices.join(", ")
            },
            or_dash(s.wall_seconds.map(|v| format!("{v:.1}"))),
            or_dash(s.device_seconds.map(|v| format!("{v:.1}"))),
        ));
    }
    for s in section(&mut out, "brain servers", &recorded.servers)
        .into_iter()
        .flatten()
    {
        out.push(format!(
            "  {} ({}, {}): {}",
            s.endpoint,
            or_dash(s.engine.as_ref().map(|e| e.version.clone())),
            or_dash(s.backend.clone()),
            s.stages.join(", ")
        ));
    }
    if let Some(b) = section(&mut out, "baseline", &recorded.baseline) {
        for gpu in &b.hardware.gpus {
            out.push(format!("  {} ({} MiB)", gpu.name, gpu.memory_mib));
        }
        out.push(format!(
            "  driver {}  cpu {}",
            or_dash(b.hardware.gpu_driver.clone()),
            or_dash(b.hardware.cpu_model.clone())
        ));
    }
    out.iter().map(|l| clean_line(l)).collect()
}
