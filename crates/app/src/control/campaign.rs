// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements learning campaigns whose generations,
// arms and probes can be read back at a glance, for its clients. If your
// team needs expertise in running and reading machine-learning campaigns,
// you can procure our services by sending an email to
// info@swedishembedded.com.

//! What a loop, a study and a probe left behind (`query::campaign`), as the
//! lines the workbench shows: each generation with its release and its
//! readings, each study arm with its axis values and evaluations, and a
//! probe's knob against its control run. An unmeasured value is `-`.

use splinter_sdk::factory::observe::probe::{ProbeReport, Verdict};
use splinter_sdk::query::campaign::{LoopGeneration, StudyArm};

use crate::sanitize::clean_line;

fn or_dash(value: Option<String>) -> String {
    value.unwrap_or_else(|| "-".to_owned())
}

fn signed(value: Option<f64>) -> String {
    or_dash(value.map(|d| format!("{d:+.4}")))
}

/// A loop's generations, in order.
#[must_use]
pub fn generations(generations: &[LoopGeneration]) -> Vec<String> {
    let mut out = Vec::new();
    for g in generations {
        let release = g.release.as_ref();
        out.push(format!(
            "g{} {}{}  promoted {}  champion {}",
            g.number,
            g.run.display(),
            if g.finished { "" } else { " (unfinished)" },
            or_dash(release.and_then(|r| r.promoted.clone())),
            or_dash(release.and_then(|r| r.champion.clone())),
        ));
        // Its own measurement as observed stands for its release's reading
        // of it.
        if let Some(e) = &g.measurement {
            out.push(format!(
                "    {} ({}) measured by {}: {}, difference {}, interval {}",
                e.candidate,
                e.purpose.as_deref().unwrap_or("-"),
                e.stage,
                e.decision.as_deref().unwrap_or("-"),
                signed(e.difference),
                or_dash(
                    e.interval
                        .map(|i| format!("[{:+.4}, {:+.4}]", i.low, i.high))
                ),
            ));
        }
        for r in g.readings.iter().filter(|r| {
            g.measurement.as_ref().is_none_or(|e| {
                e.candidate != r.candidate || e.purpose.as_deref() != r.purpose.as_deref()
            })
        }) {
            out.push(format!(
                "    {} ({}): {}, difference {}",
                r.candidate,
                r.purpose.as_deref().unwrap_or("-"),
                r.decision.as_deref().unwrap_or("-"),
                signed(r.difference)
            ));
        }
    }
    if out.is_empty() {
        out.push("no generation (gN run) in the directory".into());
    }
    out.iter().map(|l| clean_line(l)).collect()
}

/// A study's arms, in the study's order.
#[must_use]
pub fn arms(arms: &[StudyArm]) -> Vec<String> {
    let mut out = Vec::new();
    for arm in arms {
        let values: Vec<String> = arm.values.iter().map(|(a, v)| format!("{a}={v}")).collect();
        let Some(run) = &arm.run else {
            out.push(format!("{} {}  not run", arm.cell, values.join(" ")));
            continue;
        };
        out.push(format!(
            "{} {}  {}{}",
            arm.cell,
            values.join(" "),
            run.display(),
            if arm.finished { "" } else { " (unfinished)" }
        ));
        for e in &arm.evaluations {
            out.push(format!(
                "    {} {} difference {}",
                e.stage,
                e.decision.as_deref().unwrap_or("-"),
                signed(e.difference)
            ));
        }
    }
    out.iter().map(|l| clean_line(l)).collect()
}

/// A probe compared with the run it forked.
#[must_use]
pub fn probe(r: &ProbeReport) -> Vec<String> {
    let number = |v: Option<f64>| or_dash(v.map(|v| format!("{v:.4}")));
    let mut out = vec![format!(
        "knob {} ({} = {}) moves {}: generation {}, control {}, probe {}, change {} (least {}): {}",
        r.knob,
        r.set,
        r.value,
        r.moves,
        r.generation,
        number(r.control),
        number(r.probed),
        signed(r.change),
        r.min_change,
        match r.verdict {
            Verdict::Moved => "moved",
            Verdict::DidNotMove => "did not move: the knob is a defect",
            Verdict::Unmeasured => "unmeasured",
        }
    )];
    for c in &r.capability {
        let share = |s: Option<(usize, usize, f64)>| {
            or_dash(s.map(|(n, of, v)| format!("{n}/{of} {v:.3}")))
        };
        out.push(format!(
            "    {} {} {}  control {}  probe {}  probe - control {} over {} tasks: {}",
            c.evaluation,
            c.purpose.as_deref().unwrap_or("measurement"),
            c.task_set,
            share(c.control.map(|s| (s.successes, s.total, s.value))),
            share(c.probed.map(|s| (s.successes, s.total, s.value))),
            or_dash(
                c.interval
                    .map(|i| format!("{:+.3} [{:+.3}, {:+.3}]", i.mean, i.low, i.high))
            ),
            c.tasks,
            match c.followed {
                Some(true) => "followed",
                Some(false) => "did not follow",
                None => "no interval",
            }
        ));
    }
    out.iter().map(|l| clean_line(l)).collect()
}
