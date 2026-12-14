// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements agent rollouts in which no graded trial is
// lost and no completed one is run twice, for its clients. If your team
// needs expertise in large-scale agent evaluation, you can procure our
// services by sending an email to info@swedishembedded.com.

//! A rollout pass: agents attempt tasks, every attempt is graded by the one
//! classifier, and the pass's trials become an immutable collection.
//!
//! **Selection is frozen.** A pass that takes the tasks unsolved by earlier
//! passes reads their committed products once: the tasks with no verified
//! success are part of its identity and written to `selected-tasks.jsonl`.
//!
//! **Slots and attempts.** Each selected task gets `attempts` logical slots.
//! A slot is filled by physical attempts in batches handed to the execution
//! backend. A graded attempt (pass or fail, whatever its score) finishes its
//! slot. An attempt the infrastructure decided (sandbox, model endpoint,
//! verifier, agent crash) returns its slot for another attempt, at most
//! `retries` more times; the last one then finishes the slot as it is, so
//! the trial is kept and counted as what it was. Every attempt's report is
//! kept in the product, the failed ones too. A slot whose attempts all went
//! without a report from batches the worker ran to their end (the worker
//! lost them) fails the stage once its retries are spent: nothing is
//! invented for it. An attempt lost because the run itself was stopped
//! before its batch reported (found when a restarted controller reconciles)
//! says nothing about the task and spends no retry.
//!
//! **Crash recovery.** Each batch writes into its own directory under the
//! stage's work directory, named in the attempt's backend handle. A
//! restarted controller first asks the backend to reconcile each batch of
//! its unfinished attempts; those with a report are recorded, the others are
//! marked lost and their slots launched again.
//!
//! The same machinery runs an evaluation's arms.
//!
//! The product holds `trials.jsonl` (one [`TrialResult`] per slot, by slot),
//! `attempts.jsonl` (every physical attempt), `selected-tasks.jsonl`,
//! `files/` (the agent files and mounts the pass pinned), `batches/<n>/`
//! (each batch's native output; `batches/<n>/harbor` opens in Harbor's
//! viewer) and `report.md`.

pub(crate) mod plan;
mod replay;

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use splinter_core::clock::unix_now;
use splinter_core::digest::{digest_of, Digest};
use splinter_core::factory::attempt::AttemptReport;
use splinter_core::factory::execution::{
    AgentInvocation, Continuation, EnvValue, ExecutionSpec, FileRef, MachineMount, ModelBinding,
    Mount, SandboxSpec, SlotKey, EXECUTION_SCHEMA,
};
use splinter_core::factory::identity::StageIdentity;
use splinter_core::factory::product::{AgentIdentity, TrialResult, TRIAL_SCHEMA};
use splinter_core::factory::task::TaskRef;
use splinter_core::factory::trial::{grade, GradingPolicy};
use splinter_store::factory::products::Staging;
use splinter_store::factory::runstate::{AttemptRecord, SlotState};

use super::models::{binding_of, serve};
use super::pass::{pass, pin, RolloutPass};
use super::rollout_record::{record, Lost};
use super::rollout_report::report;
use super::{io, read_lines, stage_error, write_lines, Factory, RunError};
use crate::backend::{BackendError, Batch};
use crate::champion::Champion;
use crate::plan::PlannedStage;
use crate::tree::{link_tree, tree_digest};
use crate::view::TRIALS_FILE;

/// Every physical attempt of a rollout product.
pub const ATTEMPTS_FILE: &str = "attempts.jsonl";
/// The tasks a pass selected.
pub const SELECTED_FILE: &str = "selected-tasks.jsonl";

/// One physical attempt as the product keeps it.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AttemptEntry {
    /// The batch it ran in.
    pub batch: u64,
    /// Whether its trial finished its slot.
    pub finished_slot: bool,
    /// The graded trial (paths relative to the rollout product).
    pub trial: TrialResult,
}

/// One set of tasks attempted by one agent on one model in one environment:
/// a rollout pass, or an arm of an evaluation.
#[derive(Clone)]
pub(crate) struct Arm<'r> {
    /// The slot namespace in the run state, unique in the run.
    pub name: String,
    /// The stage key (errors, the work directory).
    pub key: String,
    /// The settings.
    pub pass: RolloutPass,
    /// The tasks, in order.
    pub tasks: Vec<&'r TaskRef>,
    /// The directory the task ids are relative to (a tasks product view).
    pub task_root: PathBuf,
    /// The model, as the arm's identity sees it: a champion by its digest.
    pub model: Option<ModelBinding>,
    /// The champion the model is, served when the arm runs.
    pub champion: Option<Champion>,
    /// The briefs a briefed pass shows (a collection product's view).
    pub briefs: Option<PathBuf>,
    /// The stage whose failed attempts a fork correction continues.
    pub continue_from: Option<String>,
    /// The derived trajectory a replay continues: its path in the task
    /// repository and the digest the run pinned.
    pub replay: Option<(String, Digest)>,
}

/// The binding an arm's agent is given: a champion served from its base and
/// adapter through the trainer.
fn served(factory: &Factory<'_>, arm: &Arm<'_>) -> Result<Option<ModelBinding>, RunError> {
    arm.model
        .as_ref()
        .map(|binding| serve(factory, &arm.key, binding, arm.champion.as_ref()))
        .transpose()
}

/// A file pinned by its SHA-256, which the worker checks before it runs.
fn file_ref(repository: &Path, relative: &str) -> Result<FileRef, RunError> {
    let path = repository.join(relative);
    let file = std::fs::File::open(&path).map_err(io(&path))?;
    Ok(FileRef {
        path: relative.to_owned(),
        digest: Digest::sha256_of_reader(file).map_err(io(&path))?,
    })
}

/// The published path of a harness the run made, at `made`.
fn made_path(made: &Path) -> String {
    format!(
        "harness/{}",
        made.file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("harness.yaml")
    )
}

/// A harness the run made, pinned by its SHA-256 under its published path.
fn made_ref(made: &Path) -> Result<FileRef, RunError> {
    let file = std::fs::File::open(made).map_err(io(made))?;
    Ok(FileRef {
        path: made_path(made),
        digest: Digest::sha256_of_reader(file).map_err(io(made))?,
    })
}

/// The sandbox the environment at `path` (repository-relative) runs a stage
/// `key` in, and the environment's digest: what a computation run in it is
/// identified by, its mounts by the digest of their trees.
pub(crate) fn sandbox_of(
    factory: &Factory<'_>,
    key: &str,
    path: &str,
) -> Result<(SandboxSpec, Digest), RunError> {
    let environment = factory
        .resolved
        .environments
        .get(path)
        .ok_or_else(|| stage_error(key, format!("environment {path} is not resolved")))?;
    let mut mounts = Vec::new();
    for mount in &environment.mounts {
        mounts.push(Mount {
            source: mount.source.clone(),
            digest: tree_digest(&factory.resolved.repository.join(&mount.source))?,
            target: mount.target.clone(),
            read_only: mount.read_only,
        });
    }
    let mut machine_mounts = Vec::new();
    for mount in &environment.machine_mounts {
        let mounted = factory
            .resolved
            .machine_mounts
            .get(&mount.name)
            .ok_or_else(|| {
                stage_error(key, format!("machine mount {} is not resolved", mount.name))
            })?;
        machine_mounts.push(MachineMount {
            name: mount.name.clone(),
            target: mount.target.clone(),
            identity: mounted.identity.clone(),
        });
    }
    let spec = SandboxSpec {
        provider: environment.sandbox.provider.clone(),
        image: environment.sandbox.image.clone(),
        cpus: environment.sandbox.resources.cpus,
        memory_mib: environment.sandbox.resources.memory_gb.map(|g| g * 1024),
        timeout_seconds: environment.timeout_seconds(),
        network: environment.network.mode,
        mounts,
        machine_mounts,
        isolation: environment.isolation,
    };
    Ok((spec, digest_of(environment)))
}

impl Arm<'_> {
    fn sandbox(&self, factory: &Factory<'_>) -> Result<(SandboxSpec, Digest), RunError> {
        sandbox_of(factory, &self.key, &self.pass.environment)
    }

    fn invocation(&self, factory: &Factory<'_>) -> Result<AgentInvocation, RunError> {
        let repository = &factory.resolved.repository;
        let mut files: Vec<FileRef> = self
            .pass
            .files
            .iter()
            .map(|f| file_ref(repository, f))
            .collect::<Result<_, _>>()?;
        if let Some((published, made)) = &self.pass.made_config {
            let file = std::fs::File::open(made).map_err(io(made))?;
            files.push(FileRef {
                path: published.clone(),
                digest: Digest::sha256_of_reader(file).map_err(io(made))?,
            });
        }
        let system_prompt = self
            .pass
            .system_prompt
            .as_deref()
            .map(|f| file_ref(repository, f))
            .transpose()?;
        let harness = match &self.pass.made_harness {
            Some(made) => Some(made_ref(made)?),
            None => self
                .pass
                .harness
                .as_deref()
                .map(|f| file_ref(repository, f))
                .transpose()?,
        };
        let env = self
            .pass
            .environment_variables
            .iter()
            .map(|(name, value)| {
                let value = match value.strip_prefix("env:") {
                    Some(variable) => EnvValue::FromEnv(variable.to_owned()),
                    None => EnvValue::Literal(value.clone()),
                };
                (name.clone(), value)
            })
            .collect();
        Ok(AgentInvocation {
            name: self.pass.agent.clone(),
            version: None,
            args: self.pass.args.clone(),
            files,
            env,
            system_prompt,
            harness,
            continuation: None,
            live: self.pass.live,
        })
    }

    /// What the arm's identity is computed from, beside its inputs.
    pub(crate) fn parameters(&self, factory: &Factory<'_>) -> Result<Value, RunError> {
        let (sandbox, environment) = self.sandbox(factory)?;
        let tasks: Vec<_> = self.tasks.iter().map(|t| json!([t.id, t.digest])).collect();
        // Serving the session live changes nothing an attempt does by itself
        // (a correction is recorded in its trajectory), so it is no part of
        // the arm's identity.
        let mut agent = serde_json::to_value(self.invocation(factory)?)
            .map_err(|e| stage_error(&self.key, e.to_string()))?;
        if let Some(fields) = agent.as_object_mut() {
            fields.remove("live");
        }
        let mut parameters = json!({
            "agent": agent,
            "model": self.model,
            "environment": environment,
            "sandbox": sandbox,
            "tasks": tasks,
            "attempts": self.pass.attempts,
            "retries": self.pass.retries,
            "budget": self.pass.budget,
            "timeout_policy": self.pass.timeout_policy,
            "hint": self.pass.hint,
        });
        // Absent unless set, so a stage that replays nothing keeps its identity.
        if let Some((_, digest)) = &self.replay {
            parameters["replay"] = json!(digest);
        }
        Ok(parameters)
    }
}

/// The arm of the rollout pass `stage`, its tasks frozen from the committed
/// upstream products.
pub(crate) fn arm<'r>(factory: &'r Factory<'_>, stage: &PlannedStage) -> Result<Arm<'r>, RunError> {
    let pass = pass(factory, stage)?;
    let pin = pin(stage)?;
    let tasks = &factory
        .collection(pin)
        .ok_or_else(|| stage_error(&stage.key, format!("{pin} pins no tasks")))?
        .collection
        .tasks;
    let selected = super::pass::select(factory, &pass.tasks, tasks)?;
    let (model, champion) = match &pass.model {
        Some(m) => {
            let (binding, champion) = binding_of(factory, &stage.key, m)?;
            (Some(binding), champion)
        }
        None => (None, None),
    };
    Ok(Arm {
        name: pass.name.clone(),
        key: stage.key.clone(),
        pass,
        tasks: selected,
        task_root: factory.view(pin),
        model,
        champion,
        briefs: stage.source("briefs").map(|s| factory.view(s)),
        continue_from: stage.source("continue_from").map(str::to_owned),
        replay: replay::pinned(factory, stage)?,
    })
}

/// The operation's stage, as the controller and resolving carry it out.
pub(crate) const STAGE: super::BuiltIn = super::BuiltIn {
    check: Some(plan::check),
    describe: Some(plan::describe),
    identity,
    produce,
    records_revisions: false,
};

pub(crate) fn identity(
    factory: &Factory<'_>,
    stage: &PlannedStage,
) -> Result<StageIdentity, RunError> {
    let arm = arm(factory, stage)?;
    if arm.pass.interactive {
        return super::play::identity(factory, stage, &arm);
    }
    let pin = pin(stage)?;
    let mut inputs = vec![(pin.to_owned(), factory.product(pin)?.1.digest())];
    for upstream in arm
        .pass
        .tasks
        .unsolved_by
        .iter()
        .chain(&arm.pass.tasks.solved_by)
        .map(String::as_str)
        .chain(stage.source("briefs"))
        .chain(stage.source("continue_from"))
    {
        inputs.push((upstream.to_owned(), factory.product(upstream)?.1.digest()));
    }
    Ok(factory.identity_of(
        &stage.versioned_operation(),
        &arm.key,
        arm.parameters(factory)?,
        inputs,
        &factory.services.backend.identity(),
        Some(arm.pass.seed),
    ))
}

pub(crate) fn produce(
    factory: &Factory<'_>,
    stage: &PlannedStage,
    identity: &StageIdentity,
    staging: &Staging,
) -> Result<(), RunError> {
    let arm = arm(factory, stage)?;
    if arm.pass.interactive {
        return super::play::produce(factory, &arm, staging);
    }
    run_arm(factory, &arm, &identity.digest(), staging)
}

/// The handle a batch's attempts carry in the run state.
#[derive(Serialize, Deserialize)]
struct Handle {
    batch: u64,
}

/// An arm with everything resolved for execution.
pub(crate) struct Running<'a, 'r> {
    pub(crate) arm: &'a Arm<'r>,
    pub(crate) work: PathBuf,
    tasks: BTreeMap<String, &'r TaskRef>,
    /// The model the agent is given (a champion, served).
    model: Option<ModelBinding>,
    agent: AgentInvocation,
    /// Each task's continued conversation, in a fork correction.
    continuations: BTreeMap<String, Continuation>,
    sandbox: SandboxSpec,
    policy: GradingPolicy,
}

impl<'a, 'r> Running<'a, 'r> {
    /// `arm` resolved to run with its work (batches, pinned files) under
    /// `work`.
    pub(crate) fn new(
        factory: &Factory<'_>,
        arm: &'a Arm<'r>,
        work: PathBuf,
    ) -> Result<Self, RunError> {
        let (sandbox, _) = arm.sandbox(factory)?;
        let continuations = match (&arm.continue_from, &arm.briefs, &arm.replay) {
            (_, _, Some((path, pinned))) => replay::continuations(
                &arm.key,
                &factory.resolved.repository,
                (path, pinned),
                &arm.tasks,
                &work.join("files"),
            )?,
            (Some(from), Some(briefs), None) => super::fork::continuations(
                &arm.key,
                &factory.view(from),
                briefs,
                &arm.tasks,
                &work.join("files"),
            )?,
            (Some(_), None, None) => {
                return Err(stage_error(
                    &arm.key,
                    "a fork correction reads its fork points from briefs",
                ))
            }
            (None, _, None) => BTreeMap::new(),
        };
        Ok(Self {
            arm,
            continuations,
            work,
            tasks: arm.tasks.iter().map(|t| (t.id.clone(), *t)).collect(),
            model: served(factory, arm)?,
            agent: arm.invocation(factory)?,
            sandbox,
            policy: GradingPolicy {
                timeout: arm.pass.timeout_policy,
                budget: arm.pass.budget,
            },
        })
    }
}

impl Running<'_, '_> {
    pub(crate) fn spec(&self, slot: &SlotKey, attempt: u32) -> ExecutionSpec {
        let task = self.tasks[&slot.task];
        ExecutionSpec {
            schema: EXECUTION_SCHEMA.into(),
            slot: slot.clone(),
            attempt,
            task: task.clone(),
            task_dir: task.id.clone(),
            agent: AgentInvocation {
                continuation: self.continuations.get(&slot.task).cloned(),
                ..self.agent.clone()
            },
            model: self.model.clone(),
            sandbox: self.sandbox.clone(),
            seed: digest_of(&(self.arm.pass.seed, &slot.task, slot.slot, attempt)).leading_u64(),
            budget: self.arm.pass.budget,
            timeout_policy: self.arm.pass.timeout_policy,
        }
    }

    pub(crate) fn batch_dir(&self, batch: u64) -> PathBuf {
        self.work.join("batches").join(batch.to_string())
    }

    /// The graded trial of `report`, with paths relative to the product.
    pub(crate) fn trial(
        &self,
        report: &AttemptReport,
        batch: u64,
    ) -> Result<TrialResult, RunError> {
        let task = self.tasks.get(&report.slot.task).ok_or_else(|| {
            stage_error(
                &self.arm.key,
                format!(
                    "the backend reported task {}, which the arm did not run",
                    report.slot.task
                ),
            )
        })?;
        let prefix = format!("batches/{batch}");
        let out = self.batch_dir(batch);
        let pinned = |relative: &str| pin_file(&out, &prefix, relative);
        Ok(TrialResult {
            schema: TRIAL_SCHEMA.into(),
            slot: report.slot.clone(),
            attempt: report.attempt,
            task: task.id.clone(),
            task_digest: task.digest.clone(),
            agent: AgentIdentity {
                name: self.agent.name.clone(),
                version: report.agent_version.clone(),
                invocation: digest_of(&self.agent),
            },
            model: self.model.as_ref().map(ModelBinding::reference),
            grade: grade(&report.evidence, &self.policy),
            trace: report.trace.as_deref().map(pinned).transpose()?,
            native_dir: format!("{prefix}/{}", report.native_dir),
            native: report
                .native_files
                .iter()
                .map(|f| pinned(f))
                .collect::<Result<_, _>>()?,
            started_at: report.started_at.clone(),
            finished_at: report.finished_at.clone(),
            usage: report.usage.clone(),
            guided: guided(report),
            sandbox: report.sandbox.clone(),
            live: report.live.clone(),
            imported: None,
        })
    }
}

/// The file `relative` below a backend's output `out`, pinned by its digest
/// under the path it has in the product: `prefix/relative`.
pub(crate) fn pin_file(out: &Path, prefix: &str, relative: &str) -> Result<FileRef, RunError> {
    let path = out.join(relative);
    let file = std::fs::File::open(&path).map_err(io(&path))?;
    Ok(FileRef {
        path: format!("{prefix}/{relative}"),
        digest: Digest::of_reader(file).map_err(io(&path))?,
    })
}

/// Whether a person typed into the attempt: the worker marks a played
/// trial in its Harbor config (`config.agent.kwargs.human_guided`).
pub(crate) fn guided(report: &AttemptReport) -> bool {
    report
        .evidence
        .result
        .pointer("/config/agent/kwargs/human_guided")
        .and_then(Value::as_bool)
        == Some(true)
}

/// Record what `reports` say about the attempts of one batch. An attempt
/// with no report is lost (its slot goes back for another attempt, unless
/// its retries are spent, which fails the stage).
/// An attempt's number among its slot's attempts, from 0.
pub(super) fn attempt_number(
    factory: &Factory<'_>,
    attempt: &AttemptRecord,
) -> Result<u32, RunError> {
    let all = factory.state.attempts(&attempt.slot)?;
    let index = all
        .iter()
        .position(|a| a.id == attempt.id)
        .unwrap_or(all.len());
    u32::try_from(index).map_err(|e| stage_error(&attempt.slot.pass, e))
}

/// Run `arm` to completion and write its product into `staging`.
pub(crate) fn run_arm(
    factory: &Factory<'_>,
    arm: &Arm<'_>,
    stage: &Digest,
    staging: &Staging,
) -> Result<(), RunError> {
    let run = Running::new(factory, arm, factory.work(&arm.key))?;
    std::fs::create_dir_all(&run.work).map_err(io(&run.work))?;
    pin_files(factory, &run)?;
    // A hinted pass runs the run's own copies of its tasks, the hint in
    // their instruction.
    let hinted = run.work.join("hinted");
    let task_root = match arm.pass.hint {
        Some(hint) => {
            crate::hint::stage(
                &arm.task_root,
                &arm.tasks,
                hint,
                arm.briefs.as_deref(),
                &hinted,
            )
            .map_err(|e| stage_error(&arm.key, e))?;
            &hinted
        }
        None => &arm.task_root,
    };
    let ids: Vec<String> = arm.tasks.iter().map(|t| t.id.clone()).collect();
    factory.state.ensure_slots(
        &factory.fence,
        stage,
        &arm.name,
        &ids,
        arm.pass.attempts,
        unix_now(),
    )?;

    // Reconcile what an interrupted invocation left running.
    let mut unfinished: BTreeMap<u64, Vec<AttemptRecord>> = BTreeMap::new();
    for attempt in factory.state.unfinished_attempts()? {
        if attempt.slot.pass == arm.name {
            let handle: Handle =
                serde_json::from_str(&attempt.backend).map_err(|e| stage_error(&arm.key, e))?;
            unfinished.entry(handle.batch).or_default().push(attempt);
        }
    }
    for (batch, attempts) in &unfinished {
        let reports = factory.services.backend.reconcile(&run.batch_dir(*batch))?;
        record(factory, &run, *batch, attempts, &reports, Lost::Interrupted)?;
    }

    let mut batch = next_batch(&run.work);
    loop {
        factory.cancelled()?;
        let handle =
            serde_json::to_string(&Handle { batch }).map_err(|e| stage_error(&arm.key, e))?;
        let mut claimed = Vec::new();
        while let Some(attempt) =
            factory
                .state
                .claim_next(&factory.fence, &arm.name, &handle, unix_now())?
        {
            claimed.push(attempt);
        }
        if claimed.is_empty() {
            break;
        }
        let mut specs = Vec::new();
        for attempt in &claimed {
            specs.push(run.spec(&attempt.slot, attempt_number(factory, attempt)?));
        }
        // A cancel kills the batch while it runs, its sandboxes with it: a
        // batch can run for hours. What it claimed stays unfinished, and the
        // resume reconciles it as interrupted, spending no retry.
        let cancelled = || factory.cancelled().is_err();
        let reports = factory
            .services
            .backend
            .execute_cancellable(
                Batch {
                    specs: &specs,
                    tasks: task_root,
                    files: &run.work.join("files"),
                    out: &run.batch_dir(batch),
                    concurrency: arm.pass.concurrency,
                    machine_mounts: &machine_paths(factory),
                },
                &cancelled,
            )
            .map_err(|e| match e {
                BackendError::Cancelled => RunError::Cancelled,
                other => other.into(),
            })?;
        record(factory, &run, batch, &claimed, &reports, Lost::Unreported)?;
        batch += 1;
    }
    publish_into(factory, &run, staging)
}

/// Where this machine keeps each toolchain the environments mount.
pub(crate) fn machine_paths(factory: &Factory<'_>) -> BTreeMap<String, PathBuf> {
    factory
        .resolved
        .machine_mounts
        .iter()
        .map(|(name, mounted)| (name.clone(), mounted.path.clone()))
        .collect()
}

/// The first batch number no earlier invocation used.
fn next_batch(work: &Path) -> u64 {
    std::fs::read_dir(work.join("batches"))
        .into_iter()
        .flatten()
        .flatten()
        .filter_map(|e| e.file_name().to_str().and_then(|n| n.parse::<u64>().ok()))
        .map(|n| n + 1)
        .max()
        .unwrap_or(0)
}

/// Copy the agent files, prompt and mount sources into the arm's work, at
/// their repository paths, so the worker reads the run's copy.
pub(crate) fn pin_files(factory: &Factory<'_>, run: &Running<'_, '_>) -> Result<(), RunError> {
    let repository = &factory.resolved.repository;
    let files = run.work.join("files");
    let wanted = run
        .agent
        .files
        .iter()
        .chain(run.agent.system_prompt.iter())
        .chain(run.agent.harness.iter())
        .map(|f| (f.path.clone(), f.digest.clone()));
    for (relative, digest) in wanted {
        let to = files.join(&relative);
        if !to.exists() {
            if let Some(parent) = to.parent() {
                std::fs::create_dir_all(parent).map_err(io(parent))?;
            }
            let from = match (&run.arm.pass.made_harness, &run.arm.pass.made_config) {
                (Some(made), _) if made_path(made) == relative => made.clone(),
                (_, Some((published, made))) if *published == relative => made.clone(),
                _ => repository.join(&relative),
            };
            std::fs::copy(&from, &to).map_err(io(&to))?;
        }
        let file = std::fs::File::open(&to).map_err(io(&to))?;
        if Digest::sha256_of_reader(file).map_err(io(&to))? != digest {
            return Err(stage_error(
                &run.arm.key,
                format!("{relative} changed while the arm ran"),
            ));
        }
    }
    for mount in &run.sandbox.mounts {
        let to = files.join(&mount.source);
        if !to.exists() {
            link_tree(&repository.join(&mount.source), &to)?;
        }
        if tree_digest(&to)? != mount.digest {
            return Err(stage_error(
                &run.arm.key,
                format!("mount {} changed while the arm ran", mount.source),
            ));
        }
    }
    Ok(())
}

fn publish_into(
    factory: &Factory<'_>,
    run: &Running<'_, '_>,
    staging: &Staging,
) -> Result<(), RunError> {
    let slots = factory.state.list_slots(&run.arm.name)?;
    let unfinished: Vec<String> = slots
        .iter()
        .filter(|s| s.state != SlotState::Finished)
        .map(|s| s.key.to_string())
        .collect();
    if !unfinished.is_empty() {
        return Err(stage_error(
            &run.arm.key,
            format!("slots without a trial: {}", unfinished.join(", ")),
        ));
    }
    let path = run.work.join(ATTEMPTS_FILE);
    let mut entries: Vec<AttemptEntry> = if path.exists() {
        read_lines(&path)?
    } else {
        Vec::new()
    };
    // A trial is written down before the run state records its attempt, so
    // the log can hold one whose record a stop cut off and whose attempt was
    // then lost: a finishing trial counts only as its slot's committed one.
    let committed: BTreeMap<&SlotKey, &Digest> = slots
        .iter()
        .filter_map(|s| s.trial.as_ref().map(|t| (&s.key, t)))
        .collect();
    entries
        .retain(|e| !e.finished_slot || committed.get(&e.trial.slot) == Some(&&e.trial.digest()));
    let mut trials: Vec<TrialResult> = entries
        .iter()
        .filter(|e| e.finished_slot)
        .map(|e| e.trial.clone())
        .collect();
    trials.sort_by(|a, b| a.slot.cmp(&b.slot));
    if trials.len() != slots.len() {
        return Err(stage_error(
            &run.arm.key,
            format!("{} slots and {} trials", slots.len(), trials.len()),
        ));
    }
    write_lines(&staging.path().join(TRIALS_FILE), &trials)?;
    write_lines(&staging.path().join(ATTEMPTS_FILE), &entries)?;
    let selected: Vec<Value> = run
        .arm
        .tasks
        .iter()
        .map(|t| json!({ "id": t.id, "digest": t.digest }))
        .collect();
    write_lines(&staging.path().join(SELECTED_FILE), &selected)?;
    for name in ["files", "batches"] {
        let source = run.work.join(name);
        if source.is_dir() {
            link_tree(&source, &staging.path().join(name))?;
        }
    }
    std::fs::write(
        staging.path().join("report.md"),
        report(&run.arm.name, &trials, &entries),
    )
    .map_err(io(staging.path()))
}
