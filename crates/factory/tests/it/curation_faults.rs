// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements semi-autonomous curation of agent
// trajectories that survives a crash at any point without asking a decided
// question twice, for its clients. If your team needs expertise in curating
// training data at scale, you can procure our services by sending an email
// to info@swedishembedded.com.

//! Spec: a curation batch killed mid-way, in a child process as a crash
//! would end it, and run again.
//!
//! * Killed after some of its trajectories were answered, the batch run
//!   again asks only about the trajectories nothing was decided for: every
//!   one the dead batch committed is kept and none is asked about again.
//! * Killed at each record it stores into the project, the same holds: the
//!   decisions its run committed are stored by the next batch, not asked
//!   for again.
//! * Either way the queue ends consistent: one proposal per trajectory, and
//!   a batch run once more asks nothing.

#![allow(clippy::unwrap_used)]

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;

use splinter_core::digest::Digest;
use splinter_factory::curate::{self, ExampleRequest};
use splinter_factory::curation::proposal::{self, Proposal};
use splinter_factory::curation::{file, PROPOSALS_FILE};
use splinter_factory::refine::TrialName;
use splinter_store::faults::injection;

use crate::curation::{batch_of, executor, project, resolver, trials_in, Project, Scripted};

const PROBE: &str = "curation_faults::probe";
const ROOT_ARG: &str = "curation-faults-root=";
const RANGE_ARG: &str = "curation-faults-range=";
const MODE_ARG: &str = "curation-faults-mode=";
const POINTS_ARG: &str = "curation-faults-points=";
/// The crash point after each record a batch stores into the project.
const STORED: &str = "curation batch: record stored";
/// The trajectories the batches ask about.
const ASKED: std::ops::RangeInclusive<usize> = 11..=22;

/// Run as a child: carry out the batch over the range, ended after some
/// answers (`answers:N`) or at a crash point (`at:K`), or recording the
/// crash points (`record`).
#[test]
#[ignore = "a child process of the curation fault specs, run by them"]
fn probe() {
    let args: Vec<String> = std::env::args().collect();
    let arg = |prefix: &str| {
        args.iter()
            .find_map(|a| a.strip_prefix(prefix))
            .unwrap_or_else(|| panic!("the specs pass {prefix}"))
            .to_owned()
    };
    let root = PathBuf::from(arg(ROOT_ARG));
    let (from, to) = arg(RANGE_ARG)
        .split_once('-')
        .map(|(a, b)| (a.parse().unwrap(), b.parse().unwrap()))
        .unwrap();
    let model = Arc::new(Scripted::default());
    let mode = arg(MODE_ARG);
    if let Some(n) = mode.strip_prefix("answers:") {
        *model.crash_after.lock().unwrap() = Some(n.parse().unwrap());
    } else if let Some(at) = mode.strip_prefix("at:") {
        injection::arm_process(at.parse().unwrap());
    } else {
        injection::record_process();
    }
    let trials = trials_in(&root);
    curate::run_batch(
        &root,
        &batch_of(&trials, from..=to),
        resolver(),
        executor(model.clone(), model),
    )
    .unwrap();
    if mode == "record" {
        std::fs::write(arg(POINTS_ARG), injection::seen_process().join("\n")).unwrap();
    }
}

/// The child batch over [`ASKED`] in `root`: its exit code and stderr.
fn child(root: &Path, mode: &str, points: &Path) -> (Option<i32>, String) {
    let output = Command::new(std::env::current_exe().unwrap())
        .args([
            "--ignored",
            "--exact",
            PROBE,
            "--test-threads=1",
            "--quiet",
            "--nocapture",
        ])
        .arg(format!("{ROOT_ARG}{}", root.display()))
        .arg(format!("{RANGE_ARG}{}-{}", ASKED.start(), ASKED.end()))
        .arg(format!("{MODE_ARG}{mode}"))
        .arg(format!("{POINTS_ARG}{}", points.display()))
        .output()
        .unwrap();
    (
        output.status.code(),
        String::from_utf8_lossy(&output.stderr).into_owned(),
    )
}

/// A project whose policy shows ten reviewed examples.
fn reviewed() -> Project {
    let p = project(ASKED.end() + 2);
    for n in 1..=10 {
        p.review(n);
        curate::record_example(
            p.root(),
            &ExampleRequest {
                trial: p.trials(n..=n)[0].clone(),
                objectives: vec![splinter_data::Objective::Sft],
                grading: None,
                author: "ann".into(),
            },
        )
        .unwrap();
    }
    p
}

/// The traces a decision is held for: stored in the project, or committed
/// by a batch run under `runs/curation/`.
fn decided(root: &Path) -> BTreeSet<Digest> {
    let mut traces: BTreeSet<Digest> = proposal::read(&file(root, PROPOSALS_FILE))
        .unwrap()
        .into_iter()
        .map(|p| p.trace)
        .collect();
    let runs = root.join(curate::BATCH_RUNS_DIR);
    for run in std::fs::read_dir(&runs).into_iter().flatten().flatten() {
        let items = run.path().join("_items/propose");
        for item in std::fs::read_dir(items).into_iter().flatten().flatten() {
            if let Ok(text) = std::fs::read(item.path().join("out/proposal.json")) {
                traces.insert(serde_json::from_slice::<Proposal>(&text).unwrap().trace);
            }
        }
    }
    traces
}

/// The trace of each trajectory of the project, by task number.
fn traces(p: &Project) -> BTreeMap<usize, Digest> {
    let trials: Vec<TrialName> = p.trials(ASKED);
    ASKED
        .zip(trials)
        .map(|(n, t)| (n, curate::item_of(p.root(), &t).unwrap().trace))
        .collect()
}

/// Runs the batch again in this process and checks that it asked about
/// exactly the trajectories nothing was decided for, and that the queue
/// ends with one proposal per trajectory.
fn resumed_without_asking_twice(p: &Project, what: &str) {
    let before = decided(p.root());
    let traces = traces(p);
    let model = Arc::new(Scripted::default());
    curate::run_batch(
        p.root(),
        &batch_of(&trials_in(p.root()), ASKED),
        resolver(),
        executor(model.clone(), model.clone()),
    )
    .unwrap_or_else(|e| panic!("{what}: the resumed batch: {e}"));
    let asked = model.answered.lock().unwrap().clone();
    for (n, times) in &asked {
        assert_eq!(*times, 1, "{what}: task {n} asked {times} times");
        assert!(
            !before.contains(&traces[n]),
            "{what}: task {n} was decided before the crash and asked again"
        );
    }
    for (n, trace) in &traces {
        assert!(
            before.contains(trace) || asked.contains_key(n),
            "{what}: task {n} was never asked about"
        );
    }
    let stored = proposal::read(&file(p.root(), PROPOSALS_FILE)).unwrap();
    let mut per_trace = BTreeMap::<&Digest, usize>::new();
    for proposal in &stored {
        *per_trace.entry(&proposal.trace).or_default() += 1;
    }
    for (n, trace) in &traces {
        assert_eq!(per_trace.get(trace), Some(&1), "{what}: task {n}");
    }
    let again = curate::run_batch(
        p.root(),
        &batch_of(&trials_in(p.root()), ASKED),
        resolver(),
        executor(model.clone(), model),
    )
    .unwrap();
    assert!(again.plan.pending.is_empty(), "{what}: {:?}", again.plan);
}

#[test]
fn a_batch_killed_after_some_answers_continues_without_asking_a_decided_trajectory_again() {
    let p = reviewed();
    let points = p.root().join("points.txt");
    let (code, stderr) = child(p.root(), "answers:5", &points);
    assert_eq!(code, Some(injection::CRASHED), "{stderr}");
    let committed = decided(p.root());
    assert!(
        !committed.is_empty() && committed.len() < ASKED.count(),
        "it died mid-way: {} decided",
        committed.len()
    );
    resumed_without_asking_twice(&p, "killed after five answers");
}

#[test]
fn a_batch_killed_at_any_record_it_stores_continues_without_asking_a_decided_trajectory_again() {
    let recording = reviewed();
    let points = recording.root().join("points.txt");
    let (code, stderr) = child(recording.root(), "record", &points);
    assert_eq!(code, Some(0), "the recording batch: {stderr}");
    let stored: Vec<usize> = std::fs::read_to_string(&points)
        .unwrap()
        .lines()
        .enumerate()
        .filter(|(_, name)| *name == STORED)
        .map(|(at, _)| at)
        .collect();
    assert_eq!(stored.len(), ASKED.count(), "one record per trajectory");
    // The first record, one in the middle and the last.
    for at in [
        stored[0],
        stored[stored.len() / 2],
        stored[stored.len() - 1],
    ] {
        let what = format!("killed at crash point {at}");
        let p = reviewed();
        let (code, stderr) = child(p.root(), &format!("at:{at}"), &points);
        assert_eq!(code, Some(injection::CRASHED), "{what}: {stderr}");
        resumed_without_asking_twice(&p, &what);
    }
}
