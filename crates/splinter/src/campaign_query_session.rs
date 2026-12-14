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

use std::fmt::Write as _;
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

/// `text` on one line: every control character shown as a space.
pub(crate) fn clean(text: &str) -> String {
    text.chars()
        .map(|c| if c.is_control() { ' ' } else { c })
        .collect()
}

/// `value` shown, or `-` when absent.
pub(crate) fn or_dash<T: std::fmt::Display>(value: Option<T>) -> String {
    value.map_or_else(|| "-".to_owned(), |v| v.to_string())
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
        let mut out = format!("intervals bootstrapped from seed {}\n", self.seed);
        if self.generations.is_empty() {
            out.push_str("no generations\n");
        }
        for g in &self.generations {
            let release = g.release.as_ref();
            let _ = writeln!(
                out,
                "g{:<4} {}{}  promoted {}  champion {}",
                g.number,
                g.run.display(),
                if g.finished { "" } else { " (unfinished)" },
                or_dash(release.and_then(|r| r.promoted.as_deref()).map(clean)),
                or_dash(release.and_then(|r| r.champion.as_deref()).map(clean)),
            );
            // The generation's own measurement as observed stands for its
            // release's reading of it.
            if let Some(e) = &g.measurement {
                let _ = writeln!(
                    out,
                    "      {} ({}) measured by {}: {}, difference {}, interval {}",
                    clean(&e.candidate),
                    e.purpose.as_deref().unwrap_or("-"),
                    clean(&e.stage),
                    e.decision.as_deref().unwrap_or("-"),
                    or_dash(e.difference.map(|d| format!("{d:+.4}"))),
                    or_dash(
                        e.interval
                            .map(|i| format!("[{:+.4}, {:+.4}]", i.low, i.high))
                    ),
                );
            }
            let read = |r: &&splinter_sdk::query::campaign::CandidateReading| {
                g.measurement.as_ref().is_none_or(|e| {
                    e.candidate != r.candidate || e.purpose.as_deref() != r.purpose.as_deref()
                })
            };
            for r in g.readings.iter().filter(read) {
                let _ = writeln!(
                    out,
                    "      {} ({}): {}, difference {}",
                    clean(&r.candidate),
                    r.purpose.as_deref().unwrap_or("-"),
                    r.decision.as_deref().unwrap_or("-"),
                    or_dash(r.difference.map(|d| format!("{d:+.4}")))
                );
            }
        }
        out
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
        let mut out = format!(
            "{}: intervals bootstrapped from seed {}\n",
            clean(&self.study),
            self.seed
        );
        for arm in &self.arms {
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
                    clean(&e.stage),
                    e.decision.as_deref().unwrap_or("-"),
                    or_dash(e.difference.map(|d| format!("{d:+.4}")))
                );
            }
        }
        out
    }
}
