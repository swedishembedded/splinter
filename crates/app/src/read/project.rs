// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements research workbenches that answer what a
// project holds and what needs a person from the records alone, for its
// clients. If your team needs expertise in operating learning pipelines,
// you can procure our services by sending an email to
// info@swedishembedded.com.

//! What the project-wide views read beyond run directories: the project's
//! status and its jobs (behind [`ProjectServices`], which the SDK's
//! [`Splinter`] handle answers), and each run's observation by the
//! factory, turned into the read model's rows.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use splinter_sdk::capabilities::RequirementState;
use splinter_sdk::factory::observe::findings::{self, Evidence as FoundIn, Severity as Found};
use splinter_sdk::factory::observe::{self, capability, training, RunObservation};
use splinter_sdk::project::{self as sdk_project, Project, ProjectStatus, Verdict as SdkVerdict};
use splinter_sdk::query::{self, compute::Recorded};
use splinter_sdk::store::jobs::JobRecord;
use splinter_sdk::vocabulary::clock::parse_utc;
use splinter_sdk::vocabulary::job::JobSpec;
use splinter_sdk::{attempts, capabilities, dataset_specs, lineage, trajectories, Splinter};

use crate::model::{
    Arm, CandidateDetail, CapabilityRow, EvaluationRow, Evidence, Finding, JobRow, Judgement,
    ModelKind, ModelRow, Observation, Parent, Refinement, ReleaseDecision, Requirement, RunId,
    Severity, Share, Stage, TrainedLink, TrainingConfiguration, Verdict,
};
use crate::sanitize::clean_line;

/// What only the machine's Splinter configuration can answer.
pub trait ProjectServices: Send + Sync {
    /// The project's runs and what each needs (`splinter project status`).
    ///
    /// # Errors
    /// The project file or the job records cannot be read.
    fn status(&self) -> Result<ProjectStatus, String>;
    /// The jobs of the state root, newest change first, each with the
    /// specification it runs when stored (`splinter jobs list`).
    ///
    /// # Errors
    /// The job records cannot be read.
    fn jobs(&self) -> Result<Vec<(JobRecord, Option<JobSpec>)>, String>;
    /// The releases of the state root's release store, oldest first, each
    /// with the lineage it came by (`splinter release list --lineage`).
    ///
    /// # Errors
    /// The release store cannot be read.
    fn releases(&self) -> Result<Vec<ModelRow>, String>;
    /// The project's dataset snapshots, oldest first, each verified
    /// (`splinter dataset snapshot list`).
    ///
    /// # Errors
    /// The store cannot be read, or a snapshot does not verify.
    fn snapshots(&self) -> Result<Vec<dataset_specs::Snapshot>, String>;
    /// A page of the records of `split` of the snapshot `id`, each with the
    /// trial it was made from.
    ///
    /// # Errors
    /// The snapshot is not found or does not verify, or a file cannot be
    /// read.
    fn snapshot_records(
        &self,
        id: &str,
        split: query::Split,
        page: query::Page,
    ) -> Result<query::Paged<query::Record>, String>;
    /// The project's capabilities, each judged by the project's evaluations
    /// (`splinter capability status`) with `seed` drawing their intervals;
    /// one whose file is refused is listed with why.
    ///
    /// # Errors
    /// The project file cannot be read.
    fn capabilities(&self, seed: u64) -> Result<Vec<CapabilityRow>, String>;
    /// The unfinished attempts of the runs in `runs` that recorded a live
    /// session, each with where it stands (`splinter attempts live`).
    fn running(&self, runs: &[PathBuf]) -> Vec<attempts::RunningAttempt>;
    /// Follows the running attempt `name` of the run in `run`
    /// (`splinter attempts follow`).
    ///
    /// # Errors
    /// It is not running, has no live session, or cannot be reached.
    fn follow(&self, run: &Path, name: &str) -> Result<attempts::Follower, String>;
    /// A page of the recorded trajectories of the runs in `runs` that
    /// `filter` keeps (`splinter trajectories list`).
    ///
    /// # Errors
    /// The filter does not parse; the annotation file, a run's stages or
    /// trials do not read.
    fn trajectories(
        &self,
        runs: &[PathBuf],
        filter: &str,
        offset: u64,
        limit: u64,
    ) -> Result<trajectories::Paged<trajectories::TrajectoryRow>, String>;
    /// The refinement of `trial`: its annotations, and its current record
    /// projected under the run's own dataset (`splinter trajectories
    /// annotations` and `preview`), or why that record cannot be made.
    ///
    /// # Errors
    /// The trial or the annotation file cannot be read.
    fn refinement(&self, trial: &trajectories::TrialName) -> Result<Refinement, String>;
}

/// The services of a [`Splinter`] handle, over the project in `project`.
pub struct SdkServices {
    splinter: Arc<Splinter>,
    project: PathBuf,
}

impl SdkServices {
    /// The services `splinter` answers, for the project in `project`.
    #[must_use]
    pub fn new(splinter: Arc<Splinter>, project: PathBuf) -> Self {
        Self { splinter, project }
    }
}

impl SdkServices {
    /// The machine's configuration, working in the project.
    fn config(&self) -> splinter_sdk::Config {
        let mut config = self.splinter.runtime().config().clone();
        config.working_dir.clone_from(&self.project);
        config
    }
}

impl ProjectServices for SdkServices {
    fn status(&self) -> Result<ProjectStatus, String> {
        let project = Project::load(&self.project).map_err(|e| e.to_string())?;
        sdk_project::status(
            self.splinter.runtime().config(),
            &self.splinter.jobs(),
            &project,
        )
        .map_err(|e| e.to_string())
    }

    fn jobs(&self) -> Result<Vec<(JobRecord, Option<JobSpec>)>, String> {
        let jobs = self.splinter.jobs();
        let mut records = jobs.list().map_err(|e| e.to_string())?;
        records.sort_by(|a, b| b.updated_at.cmp(&a.updated_at));
        Ok(records
            .into_iter()
            .map(|record| {
                // A record whose specification is not stored is still listed.
                let spec = jobs.spec(&record.spec).ok().flatten();
                (record, spec)
            })
            .collect())
    }

    fn snapshots(&self) -> Result<Vec<dataset_specs::Snapshot>, String> {
        dataset_specs::snapshots(&self.config()).map_err(|e| clean_line(&e.to_string()))
    }

    fn snapshot_records(
        &self,
        id: &str,
        split: query::Split,
        page: query::Page,
    ) -> Result<query::Paged<query::Record>, String> {
        dataset_specs::snapshot_records(&self.config(), id, split, page)
            .map_err(|e| clean_line(&e.to_string()))
    }

    fn capabilities(&self, seed: u64) -> Result<Vec<CapabilityRow>, String> {
        let project = Project::load(&self.project).map_err(|e| clean_line(&e.to_string()))?;
        let config = self.splinter.runtime().config();
        Ok(capabilities::list(&self.project)
            .iter()
            .map(|listed| {
                let judged = listed
                    .capability
                    .as_ref()
                    .and_then(|_| capabilities::status(config, &project, &listed.name, seed).ok());
                super::capabilities::row(&self.project, listed, judged.as_ref())
            })
            .collect())
    }

    fn running(&self, runs: &[PathBuf]) -> Vec<attempts::RunningAttempt> {
        attempts::live_attempts(self.splinter.runtime().config(), runs)
    }

    fn trajectories(
        &self,
        runs: &[PathBuf],
        filter: &str,
        offset: u64,
        limit: u64,
    ) -> Result<trajectories::Paged<trajectories::TrajectoryRow>, String> {
        let filter: trajectories::TrajectoryFilter = filter
            .parse()
            .map_err(|e: splinter_sdk::query::QueryError| clean_line(&e.to_string()))?;
        let page =
            trajectories::Page::new(offset, limit).map_err(|e| clean_line(&e.to_string()))?;
        trajectories::list_runs(
            self.splinter.runtime().config(),
            &self.project,
            runs,
            &filter,
            page,
        )
        .map_err(|e| clean_line(&e.to_string()))
    }

    fn refinement(&self, trial: &trajectories::TrialName) -> Result<Refinement, String> {
        let annotations = trajectories::annotations(&self.project, trial)
            .map_err(|e| clean_line(&e.to_string()))?;
        let subject = super::refinement::current_subject(&annotations);
        let projected =
            trajectories::preview_as_built(self.splinter.runtime().config(), trial, subject)
                .map_err(|e| e.to_string());
        let mut refinement = super::refinement::refinement(&annotations, projected);
        super::refinement::with_counterfactuals(&mut refinement, &self.project, trial)?;
        Ok(refinement)
    }

    fn follow(&self, run: &Path, name: &str) -> Result<attempts::Follower, String> {
        let attempt = attempts::find(run, name).map_err(|e| clean_line(&e.to_string()))?;
        attempts::follow(
            self.splinter.runtime().config(),
            &attempt,
            super::attempts::FOLLOWER_CAPACITY,
        )
        .map_err(|e| clean_line(&e.to_string()))
    }

    fn releases(&self) -> Result<Vec<ModelRow>, String> {
        let chains = lineage::releases(&self.splinter.context(), Some(RELEASE_LINEAGE_DEPTH))
            .map_err(|e| clean_line(&e.to_string()))?;
        Ok(chains
            .releases
            .iter()
            .map(|chain| {
                let r = &chain.release;
                stored_release(
                    &r.id.to_string(),
                    &r.candidate,
                    &r.created_at,
                    &r.aliases,
                    &chain.lineage,
                )
            })
            .collect())
    }
}

/// How far a stored release's lineage is walked up.
pub const RELEASE_LINEAGE_DEPTH: usize = 8;

/// A release of the release store as a model row: its id, when it was
/// released, the candidate it was and its aliases, and every artifact its
/// lineage reached, nearest first.
#[must_use]
pub fn stored_release(
    id: &str,
    candidate: &str,
    created_at: &str,
    aliases: &[String],
    walked: &lineage::Lineage,
) -> ModelRow {
    let short = id.split_once(':').map_or(id, |(_, hex)| hex);
    let mut summary = format!(
        "released {} from candidate {}",
        clean_line(created_at),
        clean_line(candidate)
    );
    if !aliases.is_empty() {
        let names: Vec<String> = aliases.iter().map(|a| clean_line(a)).collect();
        summary.push_str(&format!(" as {}", names.join(", ")));
    }
    ModelRow {
        kind: ModelKind::Stored,
        stage: format!(
            "release {}",
            clean_line(&short.chars().take(12).collect::<String>())
        ),
        generation: 0,
        summary,
        lineage: walked
            .nodes
            .iter()
            .filter(|n| n.id != id)
            .map(|n| format!("{}: {}", n.kind.as_str(), clean_line(&n.label)))
            .collect(),
        trained: Some(Err(STORED_NAMES_NO_RUN.to_owned())),
        candidate: None,
    }
}

/// Why a release of the state root's store leads to no factory record.
pub const STORED_NAMES_NO_RUN: &str = "a release of the state root's store names no factory run, \
     training stage or dataset product: it was made outside a factory run (absorb, consolidation \
     or predictive release); its lineage is listed below it";

/// What trained the candidate the release stage `stage` of the run in `dir`
/// promoted, as the release names it (`query::release`), or why that is not
/// known.
fn trained_by(dir: &std::path::Path, stage: &str, host: &str) -> Result<TrainedLink, String> {
    let origin = query::release(dir, stage, host).map_err(|e| clean_line(&e.to_string()))?;
    match origin.trained {
        Recorded::Recorded(t) => Ok(TrainedLink {
            training: clean_line(&t.training),
            dataset: clean_line(&t.dataset),
            product: clean_line(&t.dataset_product),
        }),
        Recorded::Absent(why) => Err(clean_line(&why)),
    }
}

/// A digest's first twelve hexadecimal digits.
fn short(digest: &str) -> String {
    let hex = digest.split_once(':').map_or(digest, |(_, hex)| hex);
    hex.chars().take(12).collect()
}

/// A verdict of the SDK, in the read model's words.
#[must_use]
pub fn verdict(v: SdkVerdict) -> Verdict {
    match v {
        SdkVerdict::Complete => Verdict::Complete,
        SdkVerdict::Running => Verdict::Running,
        SdkVerdict::Resumable => Verdict::Resumable,
        SdkVerdict::Changed => Verdict::Changed,
        SdkVerdict::Cancelled => Verdict::Cancelled,
        SdkVerdict::Attention => Verdict::Attention,
    }
}

/// One job as the jobs view lists it.
#[must_use]
pub fn job_row(record: &JobRecord, spec: Option<&JobSpec>) -> JobRow {
    let label = spec.map_or_else(
        || "its specification is not stored".to_owned(),
        |s| clean_line(&s.command.join(" ")),
    );
    let mut detail = Vec::new();
    if let Some(launch) = &record.launch {
        detail.push(format!("launch: {}", clean_line(launch)));
    }
    if let Some(code) = record.exit_code {
        detail.push(format!("exit code: {code}"));
    }
    if let Some(d) = &record.detail {
        detail.push(clean_line(d));
    }
    if let Some(lease) = &record.lease {
        detail.push(format!("held by {}", clean_line(&lease.owner)));
    }
    JobRow {
        id: clean_line(record.spec.as_str()),
        label,
        state: clean_line(record.state.as_str()),
        attempts: record.attempt,
        launcher: clean_line(&record.launcher),
        updated: parse_utc(&record.updated_at).map(|s| s as u64),
        detail,
    }
}

/// The run in `dir` observed with `seed`, as the read model's rows; `stages`
/// are its stages, which name each evaluation's arms.
///
/// # Errors
/// The run's recipe or records cannot be read.
pub fn observation(
    run: &RunId,
    dir: &std::path::Path,
    stages: &[Stage],
    seed: u64,
    host: &str,
) -> Result<Observation, String> {
    let observed = observe::observe(
        dir,
        &observe::Options {
            seed,
            utilisation: None,
        },
    )
    .map_err(|e| clean_line(&e.to_string()))?;
    let mut models = models(&observed);
    for row in models.iter_mut().filter(|m| m.kind == ModelKind::Release) {
        let trained = trained_by(dir, &row.stage, host);
        row.lineage.insert(
            0,
            match &trained {
                Ok(link) => format!(
                    "trained by {} on {} (product {})",
                    link.training,
                    link.dataset,
                    short(&link.product)
                ),
                Err(why) => format!("names no training: {why}"),
            },
        );
        row.trained = Some(trained);
    }
    Ok(Observation {
        seed,
        evaluations: evaluations(&observed, stages),
        models,
        findings: findings::findings(&observed)
            .into_iter()
            .map(|f| Finding {
                run: run.clone(),
                severity: match f.severity {
                    Found::Problem => Severity::Problem,
                    Found::Warning => Severity::Warning,
                    Found::Note => Severity::Note,
                },
                rule: f.rule.to_owned(),
                text: clean_line(&f.text),
                evidence: match f.evidence {
                    FoundIn::Evaluation(s) => Evidence::Evaluation(clean_line(&s)),
                    FoundIn::Release(s) => Evidence::Release(clean_line(&s)),
                    FoundIn::Training(s) => Evidence::Training(clean_line(&s)),
                    FoundIn::Attempts(s) => Evidence::Attempts(clean_line(&s)),
                },
            })
            .collect(),
    })
}

fn share(s: &observe::Share) -> Share {
    Share {
        successes: s.successes,
        total: s.total,
        value: s.value,
        low: s.low,
        high: s.high,
    }
}

fn arm(a: &capability::Arm) -> Arm {
    Arm {
        model: a.model.as_deref().map(clean_line),
        pass_rate: a.pass_rate.as_ref().map(share),
        trials: a.trials,
    }
}

/// Every evaluation of the run once, under the first generation that read
/// it: an evaluation several releases list is one evaluation, with the
/// purpose a release gave it (one that did not read it records none).
fn evaluations(observed: &RunObservation, stages: &[Stage]) -> Vec<EvaluationRow> {
    let mut listed: Vec<(usize, &capability::Evaluation)> = Vec::new();
    for generation in &observed.generations {
        for e in &generation.evaluations {
            match listed.iter_mut().find(|(_, seen)| seen.stage == e.stage) {
                Some(seen) if seen.1.purpose.is_none() && e.purpose.is_some() => seen.1 = e,
                Some(_) => {}
                None => listed.push((generation.number, e)),
            }
        }
    }
    listed
        .into_iter()
        .map(|(generation, e)| EvaluationRow {
            stage: clean_line(&e.stage),
            candidate: clean_line(&e.candidate),
            generation,
            purpose: e.purpose.as_deref().map(clean_line),
            task_set: clean_line(&e.task_set.label),
            tasks: e.task_set.tasks,
            decision: e.decision.as_deref().map(clean_line),
            baseline: arm(&e.baseline),
            candidate_arm: arm(&e.candidate_arm),
            wins: e.wins,
            losses: e.losses,
            pairs: e.pairs,
            p: e.p,
            difference: e.difference,
            interval: e.interval.as_ref().map(|i| (i.low, i.high)),
            interval_tasks: e.interval_tasks,
            uncounted_share: e.uncounted_share,
            task_rates: e
                .candidate_tasks
                .iter()
                .map(|(task, rate)| (clean_line(task), *rate))
                .collect(),
            // Its arms, whose trials are read from the products its result
            // names.
            arms: stages
                .iter()
                .filter(|s| super::arm_of(&s.key).is_some_and(|(eval, _)| eval == e.stage))
                .map(|s| s.key.clone())
                .collect(),
        })
        .collect()
}

/// How `candidate` was trained; absent when its training was not recorded.
/// Its decisions are each release's that read it ([`release_decision`]).
fn candidate_detail(candidate: &observe::Candidate) -> Option<CandidateDetail> {
    let training = candidate.training.as_ref()?;
    let c = &training.configuration;
    let text = |v: &Option<String>| v.as_deref().map(clean_line);
    Some(CandidateDetail {
        parent: match &training.parent {
            training::Parent::Base => Parent::Base,
            training::Parent::Candidate(stage) => Parent::Candidate(clean_line(stage)),
            training::Parent::Champion { adapter, release } => Parent::Champion {
                adapter: short(&clean_line(adapter)),
                release: release.as_deref().map(clean_line),
            },
        },
        configuration: TrainingConfiguration {
            base: text(&c.base),
            method: text(&c.method),
            rank: c.rank,
            steps: training.steps,
            epochs: training.epochs_asked,
            learning_rate: c.learning_rate,
            precision: text(&c.precision),
            max_block: c.max_block,
            grad_accum: c.grad_accum,
            seed: c.seed,
        },
        datasets: std::iter::once(&training.dataset)
            .chain(&training.replay)
            .map(|d| clean_line(d))
            .collect(),
        decisions: Vec::new(),
    })
}

/// What `release` decided about the candidate `candidate`; absent when it
/// did not read it.
fn release_decision(candidate: &str, release: &observe::Release) -> Option<ReleaseDecision> {
    let d = release
        .decisions
        .iter()
        .find(|d| d.candidate == candidate)?;
    Some(ReleaseDecision {
        release: clean_line(&release.stage),
        promoted: release.promoted.as_deref() == Some(candidate),
        eligible: d.eligible,
        gates: d
            .gates
            .iter()
            .map(|(purpose, state)| (clean_line(purpose), clean_line(state)))
            .collect(),
        capability: d.capability.as_deref().map(clean_line),
        requirements: d
            .requirements
            .iter()
            .map(|r| Judgement {
                requirement: clean_line(&r.requirement),
                limit: r.limit,
                state: match r.state {
                    RequirementState::Met => Requirement::Met,
                    RequirementState::Failed => Requirement::Failed,
                    RequirementState::Unmeasured => Requirement::Unmeasured,
                },
                measured: r.measured,
                evaluation: r.evaluation.as_deref().map(clean_line),
                why: clean_line(&r.why),
            })
            .collect(),
    })
}

/// The models `source`'s records came from, in words: each named model,
/// and each agent that brought its own model, which its records do not name.
fn source_models(source: &observe::data::Source) -> String {
    let named = source.models.iter().cloned();
    let own = source
        .own_model_agents
        .iter()
        .map(|agent| format!("{agent} with the model it brings"));
    let all: Vec<String> = named.chain(own).collect();
    if all.is_empty() {
        "no model recorded".to_owned()
    } else {
        all.join(", ")
    }
}

fn models(observed: &RunObservation) -> Vec<ModelRow> {
    let mut out: Vec<ModelRow> = Vec::new();
    for generation in &observed.generations {
        let mut chains: Vec<(String, Vec<String>)> = Vec::new();
        for candidate in &generation.candidates {
            let decision = release_decision(&candidate.stage, &generation.release);
            // A candidate several releases read is one row, each release's
            // decision under it.
            let stage = clean_line(&candidate.stage);
            if let Some(row) = out
                .iter_mut()
                .find(|m| m.kind == ModelKind::Candidate && m.stage == stage)
            {
                if let (Some(detail), Some(decision)) = (row.candidate.as_mut(), decision) {
                    detail.decisions.push(decision);
                }
                chains.push((candidate.stage.clone(), row.lineage.clone()));
                continue;
            }
            let mut summary = Vec::new();
            let mut lineage = Vec::new();
            if let Some(t) = &candidate.training {
                let mut trained = format!("{} trained on {}", t.stage, t.dataset);
                if !t.replay.is_empty() {
                    trained.push_str(&format!(", replaying {}", t.replay.join(", ")));
                }
                lineage.push(trained);
                if let Some(step) = t.selected_step {
                    summary.push(format!("step {step} selected"));
                }
                if let (Some(done), Some(of)) = (t.steps_completed, t.steps) {
                    summary.push(format!("{done} of {of} steps"));
                }
                if let Some(e) = t.epochs_at_selected {
                    summary.push(format!("{e:.2} epochs at the selected step"));
                }
                if let Some(v) = t.validation_loss_selected {
                    let base = t
                        .validation_loss_base
                        .map_or(String::new(), |b| format!(" (base {b:.4})"));
                    summary.push(format!("validation loss {v:.4}{base}"));
                }
                if let Some(v) = t.train_fit_loss_selected {
                    let base = t
                        .train_fit_loss_base
                        .map_or(String::new(), |b| format!(" (base {b:.4})"));
                    summary.push(format!("training-set fit {v:.4}{base}, not held out"));
                }
            }
            if let Some(d) = &candidate.data {
                lineage.push(format!(
                    "{} holds {} training and {} validation records for {}",
                    d.stage, d.train.records, d.validation.records, d.target
                ));
                for source in &d.sources {
                    let policy = match source.policy {
                        observe::data::Policy::Own => "the target's own",
                        observe::data::Policy::Other => "another model's",
                    };
                    lineage.push(format!(
                        "{} drew {} records from {} ({policy}: {})",
                        d.stage,
                        source.train.records + source.validation.records,
                        source.stage,
                        source_models(source)
                    ));
                }
            }
            let lineage: Vec<String> = lineage.iter().map(|l| clean_line(l)).collect();
            chains.push((candidate.stage.clone(), lineage.clone()));
            out.push(ModelRow {
                kind: ModelKind::Candidate,
                stage,
                generation: generation.number,
                summary: clean_line(&if summary.is_empty() {
                    "its training was not recorded".to_owned()
                } else {
                    summary.join(", ")
                }),
                lineage,
                trained: None,
                candidate: candidate_detail(candidate).map(|mut detail| {
                    detail.decisions.extend(decision);
                    detail
                }),
            });
        }
        let release = &generation.release;
        let summary = match &release.promoted {
            Some(c) => format!("promoted {c}"),
            None => "promoted no candidate".to_owned(),
        };
        let mut lineage: Vec<String> = release.why.iter().map(|w| clean_line(w)).collect();
        if let Some(champion) = &release.champion {
            lineage.push(format!("the champion in use is {}", clean_line(champion)));
        }
        if let Some((_, chain)) = release
            .promoted
            .as_ref()
            .and_then(|p| chains.iter().find(|(stage, _)| p.contains(stage.as_str())))
        {
            lineage.extend(chain.iter().cloned());
        }
        out.push(ModelRow {
            kind: ModelKind::Release,
            stage: clean_line(&release.stage),
            generation: generation.number,
            summary: clean_line(&summary),
            lineage,
            trained: None,
            candidate: None,
        });
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn source(models: &[&str], agents: &[&str]) -> observe::data::Source {
        observe::data::Source {
            stage: "attempts".into(),
            models: models.iter().map(|m| (*m).to_owned()).collect(),
            own_model_agents: agents.iter().map(|a| (*a).to_owned()).collect(),
            policy: observe::data::Policy::Other,
            train: observe::data::Amount::default(),
            validation: observe::data::Amount::default(),
            pass_rate: None,
            mean_task_pass_rate: None,
            tasks_attempted: 0,
        }
    }

    #[test]
    fn a_source_names_its_models_and_each_agent_that_brought_its_own() {
        assert_eq!(
            source_models(&source(&["brain:teacher"], &["sven"])),
            "brain:teacher, sven with the model it brings"
        );
        assert_eq!(
            source_models(&source(&[], &["sven"])),
            "sven with the model it brings"
        );
        assert_eq!(source_models(&source(&[], &[])), "no model recorded");
    }
}
