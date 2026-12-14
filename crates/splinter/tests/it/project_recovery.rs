// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements research projects whose runs restart where
// they stopped after any crash, for its clients. If your team needs expertise
// in durable experiment workspaces, you can procure our services by sending
// an email to info@swedishembedded.com.

//! Spec: a run carried out as a detached job is followed by
//! `project status` and restarted by `project recover` after its controller
//! is killed: once, with no committed stage computed again, never beside a
//! live controller, never on a changed recipe, and with the home directory's
//! state gone as long as the project pins its own.
//!
//! The controller is the real binary in a real job; the execution worker is
//! a stand-in program that tells the test through a FIFO when the run has
//! reached its attempt stage (the first stage committed) and then waits to
//! be killed, so every crash lands at the same point without a timed sleep.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::mpsc;
use std::time::{Duration, Instant};

use serde_json::Value;

use crate::project_cli::{write, Project};

/// The longest a step of a detached run may take before the test fails.
const BOUND: Duration = Duration::from_secs(60);

/// A project whose recipe pins its tasks and then attempts them on the
/// stand-in worker, with the worker and its FIFO.
struct Detachable {
    project: Project,
    worker: PathBuf,
    started: PathBuf,
}

impl Detachable {
    fn new(name: &str) -> Self {
        let project = Project::new(name);
        write(
            &project.root.join("connections.yaml"),
            "connections:\n  hosted: { protocol: openai, url: \"https://example.invalid/v1\" }\n",
        );
        write(
            &project.root.join("environments/demo.yaml"),
            "schema: splinter.environment/v1\nnetwork: { mode: model-gateway-only }\n",
        );
        // seed: a recipe states its pass's seed; the stand-in worker draws nothing.
        write(
            &project.root.join("recipes/hosted.yaml"),
            "schema: splinter.recipe/v2\nname: hosted\n\
             inputs: { course: { kind: files, path: collections/demo.yaml } }\n\
             models: { teacher: \"hosted:some/model\" }\nstages:\n\
             \x20 - { id: tasks, uses: tasks.pin, inputs: { collection: $inputs.course }, with: { split: train } }\n\
             \x20 - { id: hosted, uses: attempt.collect, inputs: { tasks: $stages.tasks.tasks }, \
             with: { agent: sven, model: teacher, environment: environments/demo.yaml, attempts: 1, seed: 1 } }\n",
        );
        let started = project.home.join("started");
        let status = Command::new("mkfifo").arg(&started).status().unwrap();
        assert!(status.success(), "mkfifo");
        let count = project.home.join("batches");
        let worker = project.home.join("worker.sh");
        // The first batch says where it runs and waits to be killed; every
        // later one fails, so a restarted controller ends on its own.
        write(
            &worker,
            &format!(
                "#!/bin/sh\n[ \"$1\" = --version ] && {{ echo stand-in 1; exit 0; }}\n\
                 n=$(/bin/cat '{count}' 2>/dev/null || echo 0); n=$((n + 1)); echo $n > '{count}'\n\
                 if [ \"$n\" = 1 ]; then echo \"$PPID $$\" > '{started}'; exec /bin/sleep 600; fi\n\
                 exit 3\n",
                count = count.display(),
                started = started.display(),
            ),
        );
        std::fs::set_permissions(&worker, std::os::unix::fs::PermissionsExt::from_mode(0o755))
            .unwrap();
        Self {
            project,
            worker,
            started,
        }
    }

    /// `splinter --json --harbor-worker WORKER args...`.
    fn json(&self, args: &[&str]) -> (i32, Value) {
        let mut all = vec!["--harbor-worker", self.worker.to_str().unwrap()];
        all.extend_from_slice(args);
        self.project.json(&all)
    }

    /// The controller's and the stand-in worker's pids, once the first batch
    /// starts: the first stage is committed by then.
    fn first_batch(&self) -> (u32, u32) {
        let fifo = self.started.clone();
        let (sent, received) = mpsc::channel();
        std::thread::spawn(move || {
            let _ = sent.send(std::fs::read_to_string(fifo));
        });
        let line = received
            .recv_timeout(BOUND)
            .expect("the run reached its attempt stage")
            .unwrap();
        let mut pids = line.split_whitespace().map(|p| p.parse::<u32>().unwrap());
        (pids.next().unwrap(), pids.next().unwrap())
    }
}

/// Kills `pid` (its process group too, for the stand-in worker) and waits
/// until it is gone.
fn kill(pid: u32, group: bool) {
    let target = if group {
        format!("-{pid}")
    } else {
        pid.to_string()
    };
    let _ = Command::new("kill").args(["-9", "--", &target]).status();
    let began = Instant::now();
    while alive(pid) {
        assert!(began.elapsed() < BOUND, "process {pid} outlived SIGKILL");
        std::thread::yield_now();
    }
}

/// Whether `pid` runs (a zombie does not).
fn alive(pid: u32) -> bool {
    std::fs::read_to_string(format!("/proc/{pid}/stat")).is_ok_and(|stat| {
        stat.rsplit_once(')')
            .is_some_and(|(_, rest)| !rest.trim_start().starts_with('Z'))
    })
}

/// The one run `status` lists.
fn only_run(status: &Value) -> &Value {
    let runs = status["runs"].as_array().unwrap();
    assert_eq!(runs.len(), 1, "{status}");
    &runs[0]
}

/// `project status` until the run's verdict is `wanted`.
fn until_verdict(detachable: &Detachable, wanted: &str) -> Value {
    let began = Instant::now();
    loop {
        let (code, status) = detachable.json(&["project", "status"]);
        assert_eq!(code, 0, "{status}");
        if only_run(&status)["verdict"] == wanted {
            return status;
        }
        assert!(
            began.elapsed() < BOUND,
            "the run never became {wanted}: {status}"
        );
        std::thread::yield_now();
    }
}

/// How often the stage `name` of `run` was committed, by its event trail.
fn commits_of(run: &Path, name: &str) -> usize {
    let events = std::fs::read_to_string(run.join("state/events.jsonl")).unwrap();
    let lines: Vec<Value> = events
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    let id = lines
        .iter()
        .find(|e| e["kind"] == "stage.pending" && e["detail"]["name"] == name)
        .map(|e| e["subject"].clone())
        .unwrap();
    lines
        .iter()
        .filter(|e| {
            e["kind"] == "stage.transition"
                && e["subject"] == id
                && e["detail"]["to"] == "completed"
        })
        .count()
}

#[test]
fn a_detached_runs_dead_controller_is_restarted_once_and_repeats_no_committed_stage() {
    let detachable = Detachable::new("restart");
    let (code, detached) =
        detachable.json(&["run", "recipes/hosted.yaml", "--out", "runs/a", "--detach"]);
    assert_eq!(code, 0, "{detached}");
    assert_eq!(detached["launched"], true, "{detached}");
    let job = detached["job"]["spec"].as_str().unwrap().to_owned();
    let run = PathBuf::from(detached["run"].as_str().unwrap());
    let (controller, worker) = detachable.first_batch();

    let status = until_verdict(&detachable, "running");
    assert_eq!(only_run(&status)["job"]["record"]["spec"], job.as_str());
    // A second detach, or a controller of this process, never runs beside it.
    let (code, again) = detachable.json(&["resume", "runs/a", "--detach"]);
    assert_eq!(code, 0, "{again}");
    assert_eq!(again["launched"], false, "{again}");
    assert_eq!(again["job"]["spec"], job.as_str(), "{again}");
    let (code, _, text) = detachable.project.run(&[
        "--harbor-worker",
        detachable.worker.to_str().unwrap(),
        "resume",
        "runs/a",
    ]);
    assert_ne!(code, 0, "a second controller ran: {text}");
    assert!(text.contains("lease"), "{text}");

    kill(controller, false);
    kill(worker, true);
    let status = until_verdict(&detachable, "resumable");
    assert_eq!(
        only_run(&status)["job"]["live"],
        false,
        "the job's worker is gone: {status}"
    );

    // A dry run changes nothing; applied, the controller is restarted once.
    let (code, dry) = detachable.json(&["project", "recover"]);
    assert_eq!(code, 0, "{dry}");
    assert_eq!(dry["applied"], false, "{dry}");
    assert_eq!(dry["restarted"][0]["launched"], false, "{dry}");
    let (code, applied) = detachable.json(&["project", "recover", "--apply"]);
    assert_eq!(code, 0, "{applied}");
    let restarted = applied["restarted"].as_array().unwrap();
    assert_eq!(restarted.len(), 1, "{applied}");
    assert_eq!(restarted[0]["how"], "relaunch", "{applied}");
    assert_eq!(restarted[0]["launched"], true, "{applied}");
    assert_eq!(restarted[0]["job"]["spec"], job.as_str(), "{applied}");
    assert_eq!(restarted[0]["job"]["attempt"], 2, "{applied}");
    let (code, twice) = detachable.json(&["project", "recover", "--apply"]);
    assert_eq!(code, 0, "{twice}");
    assert_eq!(
        twice["restarted"],
        serde_json::json!([]),
        "a restarted controller is not restarted again: {twice}"
    );

    // The restarted controller ends on the worker's failure; the stage the
    // killed one committed was not computed again.
    let status = until_verdict(&detachable, "attention");
    let reason = only_run(&status)["reason"].as_str().unwrap().to_owned();
    assert!(reason.contains("stage hosted failed"), "{status}");
    assert_eq!(
        commits_of(&run, "tasks"),
        1,
        "the committed stage was repeated"
    );
}

#[test]
fn a_changed_recipe_is_never_restarted_and_a_lost_home_keeps_the_projects_state() {
    let detachable = Detachable::new("changed");
    write(
        &detachable.project.root.join("splinter.yaml"),
        "schema: splinter.project/v1\nruns: [runs]\nstate: .state\n",
    );
    let (code, detached) =
        detachable.json(&["run", "recipes/hosted.yaml", "--out", "runs/a", "--detach"]);
    assert_eq!(code, 0, "{detached}");
    let (controller, worker) = detachable.first_batch();
    kill(controller, false);
    kill(worker, true);

    // The home directory is gone (a restarted container): the project's own
    // state root still holds the job.
    std::fs::remove_dir_all(detachable.project.home.join(".splinter")).ok();
    let status = until_verdict(&detachable, "resumable");
    assert_eq!(
        only_run(&status)["job"]["record"]["spec"],
        detached["job"]["spec"],
        "{status}"
    );

    // A task the run pinned changes: the run is never resumed, a fork is.
    let instruction = detachable
        .project
        .root
        .join("tasks/demo/train/001-one/instruction.md");
    write(&instruction, "Do something else.\n");
    let status = until_verdict(&detachable, "changed");
    let run = only_run(&status);
    assert!(
        run["action"].as_str().unwrap().contains("splinter fork"),
        "{status}"
    );
    let (code, recovered) = detachable.json(&["project", "recover", "--apply"]);
    assert_eq!(code, 0, "{recovered}");
    assert_eq!(recovered["restarted"], serde_json::json!([]), "{recovered}");
    let (code, _, text) = detachable.project.run(&[
        "--harbor-worker",
        detachable.worker.to_str().unwrap(),
        "resume",
        "runs/a",
    ]);
    assert_ne!(code, 0, "{text}");
    assert!(text.contains("changed"), "{text}");

    // Put back, it is resumable again and restarted.
    write(&instruction, "Do it.\n");
    until_verdict(&detachable, "resumable");
    let (code, recovered) = detachable.json(&["project", "recover", "--apply"]);
    assert_eq!(code, 0, "{recovered}");
    assert_eq!(recovered["restarted"][0]["launched"], true, "{recovered}");
    until_verdict(&detachable, "attention");
}
