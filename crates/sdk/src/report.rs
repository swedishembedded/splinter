// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements learning campaigns whose comparisons,
// generations and compute read the same on a command line and in a
// terminal workbench, for its clients. If your team needs expertise in
// operator tooling for machine-learning pipelines, you can procure our
// services by sending an email to info@swedishembedded.com.

//! The text of the reports the command line prints and the workbench shows:
//! a comparison of runs, a loop's generations, a study's arms, a probe and a
//! run's compute. One rendering, so both read the same.
//!
//! Every string a run recorded is shown with its control characters
//! replaced; an unmeasured value is `-`, never `0`.

use std::fmt::Write as _;

use serde::Serialize;
use splinter_factory::observe::probe::{ProbeReport, Verdict};
use splinter_factory::observe::Share;
use splinter_factory::query::campaign::{CandidateReading, LoopGeneration, StudyArm};
use splinter_factory::query::compare::RunComparison;
use splinter_factory::query::compute::Recorded;

use crate::compute::RunCompute;

/// `text` on one line: every control character shown as a space.
#[must_use]
pub fn one_line(text: &str) -> String {
    text.chars()
        .map(|c| if c.is_control() { ' ' } else { c })
        .collect()
}

/// `text` safe to print: every control character but a newline or a tab
/// shown as a space.
fn printable(text: &str) -> String {
    text.chars()
        .map(|c| {
            if c.is_control() && c != '\n' && c != '\t' {
                ' '
            } else {
                c
            }
        })
        .collect()
}

/// `value` shown, or `-` when absent.
#[must_use]
pub fn or_dash<T: std::fmt::Display>(value: Option<T>) -> String {
    value.map_or_else(|| "-".to_owned(), |v| v.to_string())
}

/// A serializable value as a short word: a string as itself, anything else
/// as compact JSON.
fn word(value: &impl Serialize) -> String {
    match serde_json::to_value(value) {
        Ok(serde_json::Value::String(s)) => s,
        Ok(other) => other.to_string(),
        Err(_) => "?".into(),
    }
}

/// A comparison of runs (`query compare`): each run by its index, then per
/// evaluation each run's arms and each pair, comparable with the interval
/// of its per-task difference or incomparable with the aspects that differ.
#[must_use]
pub fn compare(c: &RunComparison) -> String {
    let mut out = format!("intervals bootstrapped from seed {}\n", c.seed);
    for (i, run) in c.runs.iter().enumerate() {
        let _ = writeln!(out, "  [{i}] {}", run.display());
    }
    if c.evaluations.is_empty() {
        out.push_str("no evaluations\n");
    }
    let rate = |share: Option<splinter_eval::pilot::Share>| {
        or_dash(share.map(|s| format!("{:.3} [{:.3}, {:.3}]", s.value, s.low, s.high)))
    };
    for e in &c.evaluations {
        let _ = writeln!(out, "{}", printable(&e.stage));
        for (i, side) in e.sides.iter().enumerate() {
            let _ = match &side.evaluation {
                Some(m) => writeln!(
                    out,
                    "  [{i}] candidate {}  baseline {}  {}",
                    rate(m.candidate_arm.pass_rate),
                    rate(m.baseline.pass_rate),
                    m.decision.as_deref().unwrap_or("-")
                ),
                None => writeln!(out, "  [{i}] no such evaluation"),
            };
        }
        for pair in &e.pairs {
            let head = format!("  [{}] vs [{}]", pair.left, pair.right);
            match &pair.paired {
                Some(p) => {
                    let interval = or_dash(
                        p.interval
                            .map(|i| format!("{:+.4} [{:+.4}, {:+.4}]", i.mean, i.low, i.high)),
                    );
                    let _ = writeln!(
                        out,
                        "{head}: comparable, difference {interval} over {} tasks",
                        p.tasks
                    );
                }
                None => {
                    let aspects: Vec<String> =
                        pair.differences.iter().map(|d| word(&d.aspect)).collect();
                    let _ = writeln!(out, "{head}: incomparable ({})", aspects.join(", "));
                }
            }
        }
    }
    out
}

/// A loop's generations (`query loop`), in order: each with its run, what
/// its release promoted and the champion it left, then its own measurement
/// and its release's other readings.
#[must_use]
pub fn loop_generations(seed: u64, generations: &[LoopGeneration]) -> String {
    let mut out = format!("intervals bootstrapped from seed {seed}\n");
    if generations.is_empty() {
        out.push_str("no generations\n");
    }
    for g in generations {
        let release = g.release.as_ref();
        let _ = writeln!(
            out,
            "g{:<4} {}{}  promoted {}  champion {}",
            g.number,
            g.run.display(),
            if g.finished { "" } else { " (unfinished)" },
            or_dash(release.and_then(|r| r.promoted.as_deref()).map(one_line)),
            or_dash(release.and_then(|r| r.champion.as_deref()).map(one_line)),
        );
        // The generation's own measurement as observed stands for its
        // release's reading of it.
        if let Some(e) = &g.measurement {
            let _ = writeln!(
                out,
                "      {} ({}) measured by {}: {}, difference {}, interval {}",
                one_line(&e.candidate),
                e.purpose.as_deref().unwrap_or("-"),
                one_line(&e.stage),
                e.decision.as_deref().unwrap_or("-"),
                or_dash(e.difference.map(|d| format!("{d:+.4}"))),
                or_dash(
                    e.interval
                        .map(|i| format!("[{:+.4}, {:+.4}]", i.low, i.high))
                ),
            );
        }
        let read = |r: &&CandidateReading| {
            g.measurement.as_ref().is_none_or(|e| {
                e.candidate != r.candidate || e.purpose.as_deref() != r.purpose.as_deref()
            })
        };
        for r in g.readings.iter().filter(read) {
            let _ = writeln!(
                out,
                "      {} ({}): {}, difference {}",
                one_line(&r.candidate),
                r.purpose.as_deref().unwrap_or("-"),
                r.decision.as_deref().unwrap_or("-"),
                or_dash(r.difference.map(|d| format!("{d:+.4}")))
            );
        }
    }
    out
}

/// A study's arms (`query study`), in the study's order: each cell with its
/// axis values and run, then its evaluations.
#[must_use]
pub fn study_arms(study: &str, seed: u64, arms: &[StudyArm]) -> String {
    let mut out = format!(
        "{}: intervals bootstrapped from seed {seed}\n",
        one_line(study)
    );
    for arm in arms {
        let values: Vec<String> = arm.values.iter().map(|(a, v)| format!("{a}={v}")).collect();
        let Some(run) = &arm.run else {
            let _ = writeln!(out, "{:<16} {}  not run", arm.cell, values.join(" "));
            continue;
        };
        let _ = writeln!(
            out,
            "{:<16} {}  {}{}",
            arm.cell,
            values.join(" "),
            run.display(),
            if arm.finished { "" } else { " (unfinished)" }
        );
        for e in &arm.evaluations {
            let _ = writeln!(
                out,
                "    {:<28} {:<14} difference {}",
                one_line(&e.stage),
                e.decision.as_deref().unwrap_or("-"),
                or_dash(e.difference.map(|d| format!("{d:+.4}")))
            );
        }
    }
    out
}

/// A probe (`query probe`): whether its knob moved what it should, then
/// each capability against the control run.
#[must_use]
pub fn probe(r: &ProbeReport) -> String {
    let number = |v: Option<f64>| v.map_or_else(|| "-".to_owned(), |v| format!("{v:.4}"));
    let mut out = String::new();
    let _ = writeln!(
        out,
        "knob {} ({} = {}) moves {}: generation {}, control {}, probe {}, change {} (least {}): {}",
        r.knob,
        r.set,
        r.value,
        r.moves,
        r.generation,
        number(r.control),
        number(r.probed),
        r.change.map_or("-".to_owned(), |c| format!("{c:+.4}")),
        r.min_change,
        match r.verdict {
            Verdict::Moved => "moved",
            Verdict::DidNotMove => "did not move: the knob is a defect",
            Verdict::Unmeasured => "unmeasured",
        }
    );
    let share = |s: Option<Share>| {
        s.map_or("-".to_owned(), |p| {
            format!("{}/{} {:.3}", p.successes, p.total, p.value)
        })
    };
    for c in &r.capability {
        let _ = writeln!(
            out,
            "  {:<18} {:<12} {:<26} control {:>14}  probe {:>14}  probe - control {} over {} tasks: {}",
            c.evaluation,
            c.purpose.as_deref().unwrap_or("measurement"),
            c.task_set,
            share(c.control),
            share(c.probed),
            c.interval.map_or("-".to_owned(), |i| format!("{:+.3} [{:+.3},{:+.3}]", i.mean, i.low, i.high)),
            c.tasks,
            match c.followed {
                Some(true) => "followed",
                Some(false) => "did not follow",
                None => "no interval",
            }
        );
    }
    out
}

/// The heading of a kind, then what it recorded, or the line that says why
/// it has no record.
fn section<'k, T>(out: &mut String, heading: &str, kind: &'k Recorded<T>) -> Option<&'k T> {
    let _ = writeln!(out, "{heading}");
    match kind {
        Recorded::Recorded(value) => Some(value),
        Recorded::Absent(why) => {
            let _ = writeln!(out, "  not recorded: {}", one_line(why));
            None
        }
    }
}

/// A run's compute (`query compute`): the jobs that ran its controller with
/// every attempt, its training stages' devices, the brain servers its
/// stages reached and its baseline record, each kind it has no record of
/// with why.
#[must_use]
pub fn compute(c: &RunCompute) -> String {
    let mut out = format!("{}\n", c.recorded.run.display());
    for job in section(&mut out, "jobs", &c.jobs).into_iter().flatten() {
        let workers = job.workers.as_ref();
        let _ = writeln!(
            out,
            "  {} on {}: {:?}  nodes {}  ranks per node {}  gpus per rank {}",
            job.spec.hex().get(..12).unwrap_or(job.spec.hex()),
            one_line(&job.launcher),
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
                one_line(&a.updated_at),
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
            one_line(&s.key),
            one_line(&s.operation),
            one_line(&s.devices.join(", ")),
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
            one_line(&s.endpoint),
            or_dash(s.engine.as_ref().map(|e| one_line(&e.version))),
            or_dash(s.backend.as_deref().map(one_line)),
            one_line(&s.stages.join(", ")),
        );
    }
    if let Some(b) = section(&mut out, "baseline", &c.recorded.baseline) {
        for gpu in &b.hardware.gpus {
            let _ = writeln!(out, "  {} ({} MiB)", one_line(&gpu.name), gpu.memory_mib);
        }
        let _ = writeln!(
            out,
            "  driver {}  cpu {}",
            or_dash(b.hardware.gpu_driver.as_deref().map(one_line)),
            or_dash(b.hardware.cpu_model.as_deref().map(one_line)),
        );
    }
    out
}

/// What `splinter tasks validate` found, as it prints it: each task's
/// verdict and revision, every check with what was seen, the runs the
/// attempts were made in and the seed that reproduces them.
#[must_use]
pub fn validated(v: &crate::authoring::Validated) -> String {
    use crate::authoring::CheckOutcome;
    let mut out = String::new();
    for task in &v.validations {
        let revision = task
            .revision
            .as_ref()
            .map_or_else(|| "no revision".to_owned(), ToString::to_string);
        let _ = writeln!(
            out,
            "{} {} ({revision})",
            if task.valid { "valid  " } else { "INVALID" },
            task.task
        );
        for check in &task.checks {
            let how = match check.outcome {
                CheckOutcome::Passed => "passed ",
                CheckOutcome::Failed => "FAILED ",
                CheckOutcome::NotRun => "not run",
            };
            let _ = writeln!(out, "  {how} {:<17} {}", check.name, check.detail);
        }
    }
    for run in &v.runs {
        let _ = writeln!(out, "attempts: {}", run.display());
    }
    if let Some(seed) = v.seed {
        let _ = writeln!(out, "seed {seed} (--seed {seed} reproduces the attempts)");
    }
    out
}
