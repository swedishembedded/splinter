// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements demonstrations of learning pipelines that
// run the real controller end to end on any laptop, for its clients. If
// your team needs expertise in reproducible machine-learning demos, you can
// procure our services by sending an email to info@swedishembedded.com.

//! The demo project: a task repository and four real runs of its recipes,
//! made by the learning factory's own controller on a scripted worker and
//! trainer ([`worker`]). Nothing in it is written by hand but the
//! repository's inputs: the run directories, their run state, products,
//! trials and event trails are what the controller wrote.
//!
//! - [`RUN`]: the recipe run to the end (attempts by a student and a
//!   teacher, a dataset, a trained adapter and its evaluation);
//! - [`FORKED_RUN`]: a fork of it with another adapter rank, reusing what
//!   the change leaves unchanged;
//! - [`FAILED_RUN`]: the recipe whose teacher pass lost its worker, so its
//!   later stages wait;
//! - [`PLAYED_RUN`]: a recipe whose attempt stage people play
//!   (`interactive: true`), with one session played.
//!
//! Its trajectories start as recorded; [`refine`] refines one of [`RUN`]'s
//! ([`REFINED_SLOT`]) as the workbench guide shows it, and branches it at
//! its failed action (a counterfactual not run yet).
//!
//! The repository also holds a recipe of the teacher's attempts alone,
//! which needs no trainer, to start a new run from.
//!
//! [`snapshot::snapshot`] adds a dataset snapshot built over [`RUN`].
//!
//! The workbench's `--demo`, its tests and its screenshots all use it.

pub mod snapshot;
pub mod worker;

use std::path::{Path, PathBuf};
use std::sync::Arc;

use splinter_sdk::factory::connections_of;
use splinter_sdk::factory::resolution::{resolve, Resolved};
use splinter_sdk::factory::run::{fork, Factory, Services};
use splinter_sdk::vocabulary::build::BuildInfo;
use splinter_sdk::{Config, Splinter};

use splinter_sdk::project::ControllerCommand;
use splinter_sdk::trajectories::Marking;

use crate::control::{ProjectControl, SdkControl};
use crate::read::{ProjectServices, SdkServices};

use worker::{DemoTrainer, DemoWorker};

/// The run made to the end.
pub const RUN: &str = "runs/vim";

/// The dataset stage of the demo's run.
pub const DATASET_STAGE: &str = "sft";
/// The fork of [`RUN`] with another adapter rank.
pub const FORKED_RUN: &str = "runs/fork-r16";
/// The run whose teacher pass lost its worker.
pub const FAILED_RUN: &str = "runs/interrupted";
/// The run whose interactive stage has one session played.
pub const PLAYED_RUN: &str = "runs/played";
/// Its interactive stage.
pub const PLAYED_STAGE: &str = "played";
/// The task of the session played in it.
pub const PLAYED_TASK: &str = "train/001-first";
/// The recipe's name.
pub const RECIPE_NAME: &str = "vim-mastery";
/// The trial of [`RUN`]'s student attempts whose trajectory the demo
/// refined, as the SDK names its slot.
pub const REFINED_SLOT: &str = "local/train/001-first/1";
/// The steps of the refined trajectory set to a disposition: its failed
/// action (the character under the cursor replaced instead of the one
/// meant) kept as context only, and a check that changed nothing omitted.
pub const REFINED_STEPS: [(u64, Marking); 2] = [(2, Marking::ContextOnly), (7, Marking::Omit)];

/// Who holds the demo runs' leases.
const OWNER: &str = "splinter-demo";

// seed: a recipe states every seed it uses; the scripted worker and
// trainer draw nothing from them.
const RECIPE: &str = r#"schema: splinter.recipe/v2
name: vim-mastery
inputs:
  course: { kind: files, path: collections/vim.yaml }
models:
  student: "brain:Qwen/Qwen3-4B"
  teacher: "hosted:deepseek/deepseek-v4.1-flash"
stages:
  - id: tasks
    uses: tasks.pin
    inputs: { collection: $inputs.course }
    with: { split: train }
  - id: local
    uses: attempt.collect
    inputs: { tasks: $stages.tasks.tasks }
    with: { agent: sven, model: student, environment: environments/vim.yaml, attempts: 3, seed: 11 }
  - id: remote
    uses: attempt.collect
    inputs: { tasks: $stages.tasks.tasks, unsolved_by: [$stages.local.attempts] }
    with: { agent: sven, model: teacher, environment: environments/vim.yaml, attempts: 2, seed: 12 }
  - id: sft
    uses: dataset.project
    inputs: { attempts: [$stages.local.attempts, $stages.remote.attempts] }
    with: { target: student, seed: 13 }
  - id: lora-r8
    uses: model.train
    inputs: { dataset: $stages.sft.dataset }
    with: { base: student, method: lora, params: { rank: 8, steps: 40 }, seed: 1 }
  - id: eval-lora-r8
    uses: evaluation
    inputs: { candidate: $stages.lora-r8.model }
    with: { plan: eval/dev.yaml, agent: sven, baseline: student }
  - id: release
    uses: promotion
    inputs: { evaluations: [$stages.eval-lora-r8.evaluation] }
    with: { promote: true, requires: [target] }
"#;

/// A recipe of the teacher's attempts alone, which needs no trainer: what a
/// new run is started from in the demo. Its seed is left to the runner, so
/// it is drawn when the run starts.
const TEACHER_RECIPE: &str = r#"schema: splinter.recipe/v2
name: vim-teacher
params:
  seed: { type: integer, description: the attempts' seed }
inputs:
  course: { kind: files, path: collections/vim.yaml }
models:
  teacher: "hosted:deepseek/deepseek-v4.1-flash"
stages:
  - id: tasks
    uses: tasks.pin
    inputs: { collection: $inputs.course }
    with: { split: train }
  - id: remote
    uses: attempt.collect
    inputs: { tasks: $stages.tasks.tasks }
    with: { agent: sven, model: teacher, environment: environments/vim.yaml, attempts: 1, seed: $params.seed }
"#;

/// A recipe whose attempt stage people play (`splinter play`), never run
/// unattended.
// seed: a recipe states every seed it uses; a played session draws
// nothing from it.
const PLAYED_RECIPE: &str = r#"schema: splinter.recipe/v2
name: vim-played
inputs:
  course: { kind: files, path: collections/vim.yaml }
models:
  teacher: "hosted:deepseek/deepseek-v4.1-flash"
stages:
  - id: tasks
    uses: tasks.pin
    inputs: { collection: $inputs.course }
    with: { split: train }
  - id: played
    uses: attempt.collect
    inputs: { tasks: $stages.tasks.tasks }
    with: { agent: sven, model: teacher, environment: environments/vim.yaml, interactive: true, seed: 14 }
"#;

const CONNECTIONS: &str = r#"connections:
  brain: { protocol: openai, url: "http://127.0.0.1:8990/v1" }
  hosted: { protocol: openai, url: "https://example.invalid/v1" }
"#;

/// The tasks: id, family, instruction.
const TASKS: &[(&str, &str)] = &[
    (
        "train/001-first",
        "Replace one character: correct `cot` to `cat`.",
    ),
    ("train/002-second", "Delete the second line of `main.txt`."),
    (
        "train/003-third",
        "Join the two lines of `main.txt` with one space.",
    ),
    ("eval/001-held", "Swap the two words of `main.txt`."),
    ("eval/002-held", "Upper-case the first word of `main.txt`."),
];

/// The demo project, once built.
#[derive(Clone, Debug)]
pub struct Project {
    /// The task repository; its runs are under `runs/`.
    pub root: PathBuf,
}

fn write(root: &Path, path: &str, text: &str) -> Result<(), String> {
    let path = root.join(path);
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).map_err(|e| format!("{}: {e}", parent.display()))?;
    }
    std::fs::write(&path, text).map_err(|e| format!("{}: {e}", path.display()))
}

/// Writes the task repository's inputs into `root`.
fn repository(root: &Path) -> Result<(), String> {
    for (id, instruction) in TASKS {
        let name = id.replace('/', "-");
        write(
            root,
            &format!("tasks/vim/{id}/task.toml"),
            &format!("[task]\nname = \"vim/{name}\"\n[metadata]\nbench_family = \"editing\"\n"),
        )?;
        write(
            root,
            &format!("tasks/vim/{id}/instruction.md"),
            &format!("{instruction}\n"),
        )?;
        write(root, &format!("tasks/vim/{id}/tests/test.sh"), "exit 0\n")?;
    }
    write(
        root,
        "collections/vim.yaml",
        "schema: splinter.collection/v1\nname: vim\nroot: tasks/vim\n",
    )?;
    write(
        root,
        "environments/vim.yaml",
        "schema: splinter.environment/v1\nsandbox: { provider: proot, resources: { timeout: 10m } }\nnetwork: { mode: open }\n",
    )?;
    // seed: an evaluation plan states its seed; the scripted worker draws
    // nothing from it.
    write(
        root,
        "eval/dev.yaml",
        "schema: splinter.evalplan/v1\ncollection: collections/vim.yaml\nsplit: eval\n\
         environment: environments/vim.yaml\nattempts: 4\nseed: 5\ndecision: { alpha: 0.05 }\n",
    )?;
    write(root, "recipes/vim.yaml", RECIPE)?;
    write(root, "recipes/teacher.yaml", TEACHER_RECIPE)?;
    write(root, "recipes/vim-played.yaml", PLAYED_RECIPE)?;
    write(root, "connections.yaml", CONNECTIONS)
}

/// The configuration of a machine whose home is the project's hidden
/// `.home`: nothing configured beyond the repository's own connections.
fn config(root: &Path) -> Config {
    let mut config = Config::from_vars(|_| None, &root.join(".home"));
    config.working_dir = root.to_path_buf();
    config
}

/// `recipe` resolved as `splinter run` resolves it on that machine, so
/// `project status` finds each run's lock as it made it.
fn resolved(root: &Path, recipe: &str) -> Result<Resolved, String> {
    let connections = connections_of(&config(root), root).map_err(|e| e.to_string())?;
    resolve(root, recipe, connections).map_err(|e| format!("the demo recipe does not resolve: {e}"))
}

/// Runs `resolved` into `run` on the scripted worker and trainer.
fn run(resolved: &Resolved, run: &Path, worker: &DemoWorker) -> Result<(), String> {
    let trainer = DemoTrainer;
    let build = &BuildInfo::this_executable();
    let services = Services {
        withdrawals: None,
        backend: worker,
        trainer: Some(&trainer),
        models: None,
        variables: None,
        online: None,
        build,
    };
    let mut factory = Factory::open(resolved, run, services, OWNER)
        .map_err(|e| format!("{}: {e}", run.display()))?;
    factory
        .run()
        .map(|_| ())
        .map_err(|e| format!("{}: {e}", run.display()))
}

/// Forks the run `from` of the demo project in `root` into `to` (both
/// relative to it) and runs `recipe` there on the scripted worker and
/// trainer, reusing what `from` computed: a run a spec makes over the
/// demo's own.
///
/// # Errors
/// The recipe does not resolve, the fork is refused, or the run fails.
pub fn fork_run(root: &Path, from: &str, to: &str, recipe: &str) -> Result<(), String> {
    let resolved = resolved(root, recipe)?;
    fork(&root.join(from), &root.join(to)).map_err(|e| format!("fork: {e}"))?;
    run(&resolved, &root.join(to), &DemoWorker { lose_pass: None })
}

/// Plays one session of [`PLAYED_TASK`] in `run` of `resolved` on the
/// scripted worker, then runs it so its interactive stage takes the session.
fn played(resolved: &Resolved, run: &Path, worker: &DemoWorker) -> Result<(), String> {
    let build = &BuildInfo::this_executable();
    let services = Services {
        withdrawals: None,
        backend: worker,
        trainer: None,
        models: None,
        variables: None,
        online: None,
        build,
    };
    let failed = |e: splinter_sdk::factory::run::RunError| format!("{}: {e}", run.display());
    let mut factory = Factory::open(resolved, run, services, OWNER).map_err(failed)?;
    factory
        .play(PLAYED_STAGE, PLAYED_TASK, None)
        .map_err(failed)?;
    factory.run().map(|_| ()).map_err(failed)
}

/// Refines [`REFINED_SLOT`] of [`RUN`] in the demo project in `root` as
/// [`REFINED_STEPS`] say (its failed action kept as context only, a check
/// the record does not need omitted) and commits it as a derived
/// trajectory that needs a replay, through the SDK's own refinement
/// operations.
///
/// # Errors
/// The trial cannot be read, or the annotation file or the derived
/// trajectory cannot be written.
pub fn refine(root: &Path) -> Result<(), String> {
    use splinter_sdk::trajectories::{self, AnnotateRequest, CommitRequest};
    let failed = |e: trajectories::RefineError| format!("refining the demo trajectory: {e}");
    let trial = trajectories::TrialName {
        run: root.join(RUN),
        stage: "local".into(),
        slot: REFINED_SLOT.into(),
    };
    for (step, marking) in REFINED_STEPS {
        let messages = trajectories::message_ids(&trial, &[step]).map_err(failed)?;
        trajectories::annotate(
            root,
            &AnnotateRequest {
                trial: trial.clone(),
                messages,
                disposition: marking,
                reason: match step {
                    2 => "the action replaced the character under the cursor, not the one meant",
                    _ => "a check that changed nothing: the record needs no place for it",
                }
                .into(),
                author: OWNER.into(),
            },
        )
        .map_err(failed)?;
    }
    trajectories::commit(
        root,
        &CommitRequest {
            trial: trial.clone(),
            edits: Vec::new(),
            author: OWNER.into(),
        },
    )
    .map_err(failed)?;
    splinter_sdk::counterfactuals::derive(
        root,
        &splinter_sdk::counterfactuals::CounterfactualRequest {
            trial,
            transformation: splinter_sdk::counterfactuals::Transformation::Branch {
                at: REFINED_STEPS[0].0,
            },
            reason: "go on again from the failed action".into(),
            author: OWNER.into(),
            proposal: None,
        },
    )
    .map(|_| ())
    .map_err(failed)
}

/// The project status and jobs of the demo project in `root`, answered by a
/// Splinter handle whose state root is the project's own hidden `.home`
/// (no job ran there, so every run's verdict is read from its records).
///
/// # Errors
/// The handle cannot be built.
pub fn services(root: &Path) -> Result<Arc<dyn ProjectServices>, String> {
    let splinter = Splinter::builder(config(root))
        .build()
        .map_err(|e| format!("the demo's Splinter handle: {e}"))?;
    Ok(Arc::new(SdkServices::new(
        Arc::new(splinter),
        root.to_path_buf(),
    )))
}

/// The control of the demo project in `root`: `base`'s machine settings
/// (its execution worker, its connections) over the demo's own state root,
/// each run's controller started as `controller` says with that state root,
/// so the demo's status reads the jobs its controls submit; comparisons
/// draw their intervals with `seed`.
///
/// # Errors
/// The handle cannot be built.
pub fn control(
    root: &Path,
    base: &Config,
    controller: Option<&ControllerCommand>,
    seed: u64,
) -> Result<Arc<dyn ProjectControl>, String> {
    let demo = config(root);
    let mut config = base.clone();
    config.working_dir = root.to_path_buf();
    config.state_root = demo.state_root;
    config.jobs.attempt_root = demo.jobs.attempt_root;
    let controller = controller.map(|c| c.rooted(&config));
    let splinter = Splinter::builder(config)
        .build()
        .map_err(|e| format!("the demo's Splinter handle: {e}"))?;
    Ok(Arc::new(
        SdkControl::new(Arc::new(splinter), controller).with_seed(seed),
    ))
}

/// Builds the demo project in `root` (an empty or new directory): the
/// repository, then its runs.
///
/// # Errors
/// A file cannot be written, or a run fails other than as scripted.
pub fn build(root: &Path) -> Result<Project, String> {
    repository(root)?;
    let worker = DemoWorker { lose_pass: None };
    let main = resolved(root, RECIPE)?;
    run(&main, &root.join(RUN), &worker)?;

    let forked = RECIPE
        .replace("lora-r8", "lora-r16")
        .replace("rank: 8", "rank: 16");
    fork(&root.join(RUN), &root.join(FORKED_RUN)).map_err(|e| format!("fork: {e}"))?;
    run(&resolved(root, &forked)?, &root.join(FORKED_RUN), &worker)?;

    played(
        &resolved(root, PLAYED_RECIPE)?,
        &root.join(PLAYED_RUN),
        &worker,
    )?;

    let losing = DemoWorker {
        lose_pass: Some("remote".into()),
    };
    match run(&main, &root.join(FAILED_RUN), &losing) {
        Err(e) if e.contains("connection was lost") => {}
        Err(e) => return Err(e),
        Ok(()) => return Err("the interrupted demo run finished".into()),
    }
    Ok(Project {
        root: root.to_path_buf(),
    })
}
