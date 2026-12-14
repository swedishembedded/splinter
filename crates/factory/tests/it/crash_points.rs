// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements experiment controllers proven to resume
// after a crash at every durability boundary without losing or repeating
// committed work, for its clients. If your team needs expertise in durable
// machine-learning orchestration, you can procure our services by sending an
// email to info@swedishembedded.com.

//! Spec, by enumeration: a controller killed at each crash point of every
//! stage its run passes (each run-state commit, a product's first blob, a
//! product committed before the run state records it) resumes without
//! computing a committed stage again. A child
//! process carries the run out and is ended at one boundary, as a crash
//! would end it; then, in this process:
//!
//! * the run state never says a stage completed whose product is not
//!   committed;
//! * killed between a run-state commit and its event line, the run state
//!   holds the change and the trail lacks only that line;
//! * a resume takes the dead controller's lease at once, finishes the run,
//!   and reuses every product committed before the crash.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::process::Command;

use splinter_factory::resolve::resolve;
use splinter_factory::run::{controller_owner, Factory, RunManifest, Services};
use splinter_store::factory::products::ProductStore;
use splinter_store::factory::runstate::{RunState, EVENTS_FILE};
use splinter_store::faults::injection;

use crate::fakes::{FakeBackend, FakeTrainer, Outcome};
use crate::repo::{connections, Repo, RECIPE};

const PROBE: &str = "crash_points::probe";
const REPO_ARG: &str = "factory-crash-repo=";
const DIR_ARG: &str = "factory-crash-dir=";
const AT_ARG: &str = "factory-crash-at=";
/// What the recording child writes the boundaries it passed to.
const BOUNDARIES: &str = "boundaries.txt";
/// The boundary between a run-state commit and its event line.
const STATE_COMMITTED: &str = "run state: stage transition committed";
/// Where the recipe is cut: the tasks pinned and attempted, no more.
const REMOTE: &str = "  - id: remote";
/// The boundary just after a product's manifest is committed.
const PRODUCT_COMMITTED: &str = "publish: intent removed";
/// The host the controllers name themselves on.
const HOST: &str = "host";

/// The run the crash interrupts: the tasks pinned and attempted, one stage
/// at a time.
fn carry_out(repo: &Path, dir: &Path) -> RunManifest {
    let resolved = resolve(repo, RECIPE.split(REMOTE).next().unwrap(), connections()).unwrap();
    let backend = FakeBackend::with(Outcome::Pass);
    let trainer = FakeTrainer::default();
    let services = Services {
        backend: &backend,
        trainer: Some(&trainer),
        models: None,
        variables: None,
        online: None,
        build: splinter_core::build::BuildInfo::this_executable(),
    };
    let mut factory = Factory::open(&resolved, dir, services, &controller_owner(HOST))
        .unwrap()
        .with_concurrent_stages(std::num::NonZeroUsize::MIN);
    factory.run().unwrap()
}

/// Run as a child: record the boundaries, or crash at the one named.
#[test]
#[ignore = "a child process of the crash enumeration, run by it"]
fn probe() {
    let args: Vec<String> = std::env::args().collect();
    let arg = |prefix: &str| {
        args.iter()
            .find_map(|a| a.strip_prefix(prefix))
            .unwrap_or_else(|| panic!("the crash enumeration passes {prefix}"))
            .to_owned()
    };
    let (repo, dir) = (PathBuf::from(arg(REPO_ARG)), PathBuf::from(arg(DIR_ARG)));
    match arg(AT_ARG).as_str() {
        "record" => {
            injection::record_process();
            carry_out(&repo, &dir);
            std::fs::write(dir.join(BOUNDARIES), injection::seen_process().join("\n")).unwrap();
        }
        at => {
            injection::arm_process(at.parse().unwrap());
            carry_out(&repo, &dir);
        }
    }
}

/// The child run: its exit code and stderr.
fn child(repo: &Path, dir: &Path, at: &str) -> (Option<i32>, String) {
    let output = Command::new(std::env::current_exe().unwrap())
        .args([
            "--ignored",
            "--exact",
            PROBE,
            "--test-threads=1",
            "--quiet",
            "--nocapture",
        ])
        .arg(format!("{REPO_ARG}{}", repo.display()))
        .arg(format!("{DIR_ARG}{}", dir.display()))
        .arg(format!("{AT_ARG}{at}"))
        .output()
        .unwrap();
    (
        output.status.code(),
        String::from_utf8_lossy(&output.stderr).into_owned(),
    )
}

/// The stage keys whose products are committed in `dir`.
fn committed(dir: &Path) -> BTreeSet<String> {
    ProductStore::new(dir, Box::new(splinter_core::clock::SystemClock))
        .list()
        .unwrap()
        .into_iter()
        .map(|m| m.name)
        .collect()
}

/// How many stage transitions the event trail of `dir` holds.
fn transitions_in_trail(dir: &Path) -> u64 {
    std::fs::read_to_string(dir.join(EVENTS_FILE))
        .unwrap_or_default()
        .lines()
        .filter(|line| line.contains("\"stage.transition\""))
        .count() as u64
}

#[test]
fn a_controller_killed_at_any_durability_boundary_resumes_without_repeating_a_committed_stage() {
    let repo = Repo::new();
    let recording = tempfile::tempdir().unwrap();
    let (code, stderr) = child(&repo.root, recording.path(), "record");
    assert_eq!(code, Some(0), "the recording run: {stderr}");
    let boundaries: Vec<String> = std::fs::read_to_string(recording.path().join(BOUNDARIES))
        .unwrap()
        .lines()
        .map(str::to_owned)
        .collect();
    assert!(
        boundaries.iter().any(|b| b == STATE_COMMITTED),
        "{boundaries:?}"
    );
    // Every crash point a stage passes: each run-state commit (a stage
    // started, before anything of it is committed, and a stage recorded
    // completed), the first blob of each product (killed mid-publish), and
    // each product's commit before the run state records it.
    let points = boundaries.iter().enumerate().filter(|(at, name)| {
        let first_blob =
            name.starts_with("blob:") && !boundaries[at.saturating_sub(1)].starts_with("blob:");
        *name == STATE_COMMITTED || *name == PRODUCT_COMMITTED || first_blob
    });
    for (at, name) in points {
        let crash = format!("boundary {at} ({name})");
        let dir = tempfile::tempdir().unwrap();
        let (code, stderr) = child(&repo.root, dir.path(), &at.to_string());
        assert_eq!(
            code,
            Some(injection::CRASHED),
            "{crash}: the child did not end there: {stderr}"
        );
        assert!(
            stderr.contains(&format!("crashed at boundary {at}: {name}")),
            "{crash}: {stderr}"
        );

        let products = committed(dir.path());
        if let Some(state) = RunState::open_read_only(dir.path()).unwrap() {
            let stages = state.list().unwrap();
            for stage in &stages {
                if stage.state.as_str() == "completed" {
                    assert!(
                        products.contains(&stage.name),
                        "{crash}: the run state says {} completed, its product is not committed",
                        stage.name
                    );
                }
            }
            // Every transition raises a stage's version by one; the trail
            // holds one line per transition but the one a crash cut off.
            let recorded: u64 = stages.iter().map(|s| s.version).sum();
            let lost = u64::from(name == STATE_COMMITTED);
            assert_eq!(
                transitions_in_trail(dir.path()) + lost,
                recorded,
                "{crash}: the trail and the run state disagree"
            );
        }

        let resumed = carry_out(&repo.root, dir.path());
        for stage in &resumed.stages {
            if products.contains(&stage.key) {
                assert!(
                    !stage.computed,
                    "{crash}: {} was committed before the crash and computed again",
                    stage.key
                );
            }
        }
        assert_eq!(resumed.stages.len(), 2, "{crash}: the run finished");
    }
}
