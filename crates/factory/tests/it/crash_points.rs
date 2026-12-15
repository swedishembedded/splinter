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
//!
//! The same holds for a disk that fills: at each write of a product (its
//! blobs, intent, view and manifest) and each run-state commit, the
//! controller stops with the full disk named instead of proceeding, its run
//! verifies, and a resume once space returns finishes the run reusing every
//! product committed before.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::process::Command;

use splinter_factory::resolve::resolve;
use splinter_factory::run::{controller_owner, verify, Factory, RunError, RunManifest, Services};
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
/// What the recording child writes the writes that took space to.
const WRITES: &str = "writes.txt";
/// The probe's argument that fills the disk from the write it numbers.
const FULL: &str = "full:";
/// The exit status of a child whose controller stopped on a full disk.
const STOPPED: i32 = 87;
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
    try_carry_out(repo, dir).unwrap()
}

/// [`carry_out`], its failure returned.
fn try_carry_out(repo: &Path, dir: &Path) -> Result<RunManifest, RunError> {
    let resolved = resolve(repo, RECIPE.split(REMOTE).next().unwrap(), connections()).unwrap();
    let backend = FakeBackend::with(Outcome::Pass);
    let trainer = FakeTrainer::default();
    let services = Services {
        withdrawals: None,
        backend: &backend,
        trainer: Some(&trainer),
        models: None,
        variables: None,
        online: None,
        build: splinter_core::build::BuildInfo::this_executable(),
    };
    let mut factory = Factory::open(&resolved, dir, services, &controller_owner(HOST))?
        .with_concurrent_stages(std::num::NonZeroUsize::MIN);
    factory.run()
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
            std::fs::write(dir.join(WRITES), injection::writes_process().join("\n")).unwrap();
        }
        at if at.starts_with(FULL) => {
            injection::fill_disk_process(at[FULL.len()..].parse().unwrap());
            let stopped = try_carry_out(&repo, &dir)
                .expect_err("the controller carried on with the disk full");
            eprintln!("stopped: {stopped}");
            std::process::exit(STOPPED);
        }
        at => {
            injection::arm_process(at.parse().unwrap());
            carry_out(&repo, &dir);
        }
    }
}

/// Each completed stage of the run state in `dir` has its product
/// committed: the run state is never ahead of the products.
fn run_state_behind_products(dir: &Path, products: &BTreeSet<String>, what: &str) {
    let Some(state) = RunState::open_read_only(dir).unwrap() else {
        return;
    };
    for stage in state.list().unwrap() {
        if stage.state.as_str() == "completed" {
            assert!(
                products.contains(&stage.name),
                "{what}: the run state says {} completed, its product is not committed",
                stage.name
            );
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
        run_state_behind_products(dir.path(), &products, &crash);
        if let Some(state) = RunState::open_read_only(dir.path()).unwrap() {
            let stages = state.list().unwrap();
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

#[test]
fn a_controller_that_finds_the_disk_full_stops_and_a_resume_completes_without_repeating_a_committed_stage(
) {
    let repo = Repo::new();
    let recording = tempfile::tempdir().unwrap();
    let (code, stderr) = child(&repo.root, recording.path(), "record");
    assert_eq!(code, Some(0), "the recording run: {stderr}");
    let writes: Vec<String> = std::fs::read_to_string(recording.path().join(WRITES))
        .unwrap()
        .lines()
        .map(str::to_owned)
        .collect();
    for name in [
        "run state: commit",
        "blob: bytes written",
        "atomic write: bytes written",
        "new write: bytes written",
    ] {
        assert!(writes.iter().any(|w| w == name), "{name}: {writes:?}");
    }
    // Every write that takes space (a product's, a run-state commit, and
    // the event line and status file written after a commit) up to the
    // last commit: the lease given up once the run is done, which a failure
    // leaves for the next controller to take over from the dead holder.
    let released = writes
        .iter()
        .rposition(|w| w == "run state: commit")
        .unwrap();
    let points = writes[..released].iter().enumerate();
    for (at, name) in points {
        let full = format!("disk full from write {at} ({name})");
        let dir = tempfile::tempdir().unwrap();
        let (code, stderr) = child(&repo.root, dir.path(), &format!("{FULL}{at}"));
        assert_eq!(
            code,
            Some(STOPPED),
            "{full}: the child did not stop: {stderr}"
        );
        assert!(
            stderr.contains("No space left on device")
                || stderr.contains("database or disk is full"),
            "{full}: the stop does not name the full disk: {stderr}"
        );

        let products = committed(dir.path());
        run_state_behind_products(dir.path(), &products, &full);
        match verify(dir.path()) {
            Ok(problems) => assert_eq!(problems, Vec::<String>::new(), "{full}"),
            Err(RunError::NotARun(_)) => {}
            Err(e) => panic!("{full}: the run cannot be verified: {e}"),
        }

        let resumed = try_carry_out(&repo.root, dir.path())
            .unwrap_or_else(|e| panic!("{full}: the resume: {e}"));
        for stage in &resumed.stages {
            if products.contains(&stage.key) {
                assert!(
                    !stage.computed,
                    "{full}: {} was committed before the disk filled and computed again",
                    stage.key
                );
            }
        }
        assert_eq!(resumed.stages.len(), 2, "{full}: the run finished");
        assert_eq!(verify(dir.path()).unwrap(), Vec::<String>::new(), "{full}");
    }
}
