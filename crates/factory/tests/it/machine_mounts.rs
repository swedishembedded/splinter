// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
//! Machine mounts: a toolchain the machine has (a Zephyr tree, an SDK, an
//! emulator) an environment names and the machine grants, by a path of its
//! own and the files that identify it. The attempt sees it read-only where
//! the environment says; what it computes depends on what identifies the
//! toolchain, never on where this machine keeps it.

use splinter_factory::machine_config::MachineConfig;
use splinter_factory::resolve::resolve_on;

use splinter_factory::run::{fork, Factory, Services};

use crate::fakes::{FakeBackend, FakeTrainer, Outcome};
use crate::repo::{connections, Repo};

// seed: a recipe states every pass's seed; the fake backend draws nothing from it.
const RECIPE: &str = "schema: splinter.recipe/v2
name: firmware
inputs: { course: { kind: files, path: collections/vim.yaml } }
models: { student: \"brain:Qwen/Qwen3-4B\" }
stages:
  - { id: tasks, uses: tasks.pin, inputs: { collection: $inputs.course }, with: { split: train } }
  - { id: local, uses: attempt.collect, inputs: { tasks: $stages.tasks.tasks },
      with: { agent: sven, model: student, environment: environments/firmware.yaml, attempts: 1, seed: 1 } }
";

const ENVIRONMENT: &str = "schema: splinter.environment/v1
isolation: confined
machine_mounts:
  - { name: zephyr, target: /toolchains/zephyr }
";

/// A machine keeping the toolchain at `path`, identified by its VERSION file.
fn machine(path: &std::path::Path) -> MachineConfig {
    MachineConfig::parse(&format!(
        "schema: splinter.config/v1\nmounts: {{ zephyr: {{ path: {}, identify: [VERSION] }} }}\n",
        path.display()
    ))
    .unwrap()
}

fn toolchain(version: &str) -> tempfile::TempDir {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("VERSION"), version).unwrap();
    dir
}

/// `local` run on `machine` into `dir` (a fork of `from`, when given): whether
/// it was computed, the attempt's spec and the mounts the worker was told of.
fn attempted(
    repo: &Repo,
    machine: &MachineConfig,
    dir: &std::path::Path,
    from: Option<&std::path::Path>,
) -> (bool, serde_json::Value, Vec<(String, std::path::PathBuf)>) {
    if let Some(from) = from {
        fork(from, dir).unwrap();
    }
    let resolved = resolve_on(&repo.root, RECIPE, connections(), machine).unwrap();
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
    let manifest = Factory::open(&resolved, dir, services, "test")
        .and_then(|mut f| f.run())
        .unwrap();
    let computed = manifest
        .stages
        .iter()
        .any(|s| s.key == "local" && s.computed);
    let spec = backend
        .executed()
        .first()
        .map(|s| serde_json::to_value(s).unwrap())
        .unwrap_or_default();
    let mounts = backend.machine_mounts.lock().unwrap().clone();
    (computed, spec, mounts)
}

#[test]
fn a_granted_toolchain_reaches_the_attempt_identified_by_its_files_wherever_it_is() {
    let repo = Repo::new();
    repo.write("environments/firmware.yaml", ENVIRONMENT);
    let (here, there, newer) = (
        toolchain("4.4.0\n"),
        toolchain("4.4.0\n"),
        toolchain("4.5.0\n"),
    );
    let runs = tempfile::tempdir().unwrap();
    let first = runs.path().join("first");
    let (computed, spec, mounts) = attempted(&repo, &machine(here.path()), &first, None);
    assert!(computed);
    let mount = &spec["sandbox"]["machine_mounts"][0];
    assert_eq!(
        (mount["name"].as_str(), mount["target"].as_str()),
        (Some("zephyr"), Some("/toolchains/zephyr"))
    );
    assert!(
        mount["identity"].as_str().is_some_and(|d| d.contains(':')),
        "{mount}"
    );
    assert!(
        mount.get("path").is_none(),
        "where it is is no part of the spec"
    );
    assert_eq!(
        mounts,
        [("zephyr".to_owned(), here.path().to_owned())],
        "the worker is told where it is"
    );

    // The same toolchain kept elsewhere is the same stage; another version is another.
    let elsewhere = runs.path().join("elsewhere");
    assert!(!attempted(&repo, &machine(there.path()), &elsewhere, Some(&first)).0);
    let upgraded = runs.path().join("upgraded");
    assert!(attempted(&repo, &machine(newer.path()), &upgraded, Some(&first)).0);

    // A machine that grants no such mount is refused, naming it.
    let none = MachineConfig::parse("schema: splinter.config/v1\n").unwrap();
    let refused = resolve_on(&repo.root, RECIPE, connections(), &none)
        .unwrap_err()
        .0
        .join("\n");
    assert!(
        refused.contains("zephyr") && refused.contains("mounts"),
        "{refused}"
    );
}
