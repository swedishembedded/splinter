// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements research workbenches that start, stop and
// branch long training runs without ever holding one in their own process,
// for its clients. If your team needs expertise in operating learning
// pipelines, you can procure our services by sending an email to
// info@swedishembedded.com.

//! The requests performed by a [`Splinter`] handle over the project in its
//! working directory, each through the SDK call its CLI verb makes.

mod recipes;
mod runs;

use std::path::{Component, Path, PathBuf};
use std::sync::Arc;

use splinter_sdk::factory::run;
use splinter_sdk::project::{ControllerCommand, Project};
use splinter_sdk::query::{self, views};
use splinter_sdk::router::{GenerativeClassifier, IntentClassifier};
use splinter_sdk::{attempts, Config, Error, Splinter};

use super::{Outcome, ProjectControl, Request};
use crate::document::DocumentKind;
use crate::model::RunId;
use crate::sanitize::clean_line;

/// Where the project keeps its recipes.
const RECIPES: &str = "recipes";

/// The project's control through `splinter`: the project is its working
/// directory, and runs are carried out by detached controllers started as
/// `controller` says.
pub struct SdkControl {
    splinter: Arc<Splinter>,
    controller: Option<ControllerCommand>,
    /// The seed comparisons draw their intervals with.
    seed: u64,
    /// What reads a sentence typed on the `:` line.
    classifier: Arc<dyn IntentClassifier + Send + Sync>,
}

impl SdkControl {
    /// Control of the project in `splinter`'s working directory; a run is
    /// carried out by a controller started as `controller` says (`None`:
    /// nothing that carries a run out can be done, and says why).
    #[must_use]
    pub fn new(splinter: Arc<Splinter>, controller: Option<ControllerCommand>) -> Self {
        Self {
            splinter,
            controller,
            seed: splinter_sdk::model::seed::draw().value(),
            classifier: Arc::new(GenerativeClassifier),
        }
    }

    /// This control, reading sentences with `classifier` instead of the
    /// model playing the router role.
    #[must_use]
    pub fn with_classifier(mut self, classifier: Arc<dyn IntentClassifier + Send + Sync>) -> Self {
        self.classifier = classifier;
        self
    }

    /// This control, drawing comparisons' intervals with `seed` (the seed
    /// the views' intervals are drawn with) instead of one drawn when it was
    /// made.
    #[must_use]
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    fn config(&self) -> &Config {
        self.splinter.runtime().config()
    }

    fn root(&self) -> &Path {
        &self.config().working_dir
    }

    fn controller(&self) -> Result<&ControllerCommand, String> {
        self.controller.as_ref().ok_or_else(|| {
            "this executable cannot name itself, so no controller can be started as a job".into()
        })
    }

    /// The directory of `run`, which the project names relative to itself.
    fn dir(&self, run: &RunId) -> PathBuf {
        self.root().join(&run.0)
    }

    /// `relative` inside the project, refused when it leaves it.
    fn inside(&self, relative: &str) -> Result<PathBuf, String> {
        let path = Path::new(relative.trim());
        let plain = !path.as_os_str().is_empty()
            && path
                .components()
                .all(|c| matches!(c, Component::Normal(_) | Component::CurDir));
        if plain {
            Ok(self.root().join(path))
        } else {
            Err(format!(
                "{}: a path inside the project, relative, without ..",
                clean_line(relative)
            ))
        }
    }

    /// The run in `dir` named as the project lists it.
    fn named(&self, dir: &Path) -> RunId {
        let root = self
            .root()
            .canonicalize()
            .unwrap_or_else(|_| self.root().to_path_buf());
        let dir = dir.canonicalize().unwrap_or_else(|_| dir.to_path_buf());
        RunId(
            dir.strip_prefix(&root)
                .map_or_else(|_| dir.display().to_string(), |r| r.display().to_string()),
        )
    }

    fn act(&self, request: &Request) -> Result<Outcome, String> {
        let text = |e: Error| e.to_string();
        Ok(match request {
            Request::Recipes => Outcome::Recipes(self.recipes()),
            Request::Describe { recipe } => self.describe(recipe),
            Request::Check {
                recipe,
                bindings,
                generation,
            } => self.check(recipe, bindings, *generation),
            Request::Start(launch) => self.start(launch)?,
            Request::Fork { from, launch } => self.fork(from, launch)?,
            Request::Replicate { from, out } => self.replicate(from, out)?,
            Request::Resume { run } => self.resume(run)?,
            Request::Cancel { run } => {
                run::request_cancel(&self.dir(run)).map_err(|e| e.to_string())?;
                Outcome::Done(format!(
                    "asked the controller of {} to stop and kill the attempts it runs",
                    run.0
                ))
            }
            Request::Verify { run } => {
                let problems = run::verify(&self.dir(run)).map_err(|e| e.to_string())?;
                let failed = !problems.is_empty();
                Outcome::Report {
                    title: format!("verify {}", run.0),
                    lines: if failed {
                        problems.iter().map(|p| clean_line(p)).collect()
                    } else {
                        vec!["every product matches its blobs and its view".into()]
                    },
                    failed,
                }
            }
            Request::Export { run, out } => {
                let file = self.inside(out)?;
                if let Some(parent) = file.parent() {
                    std::fs::create_dir_all(parent)
                        .map_err(|e| format!("{}: {e}", parent.display()))?;
                }
                splinter_sdk::factory::export(&self.dir(run), &file).map_err(text)?;
                Outcome::Done(format!(
                    "wrote {}; `splinter verify` checks it once unpacked",
                    clean_line(out)
                ))
            }
            Request::Retry => {
                let retried = self.splinter.jobs().retry().map_err(text)?;
                Outcome::Done(match retried.len() {
                    0 => "no failed job may be retried".to_owned(),
                    n => format!("retried {n} jobs"),
                })
            }
            Request::Review {
                run,
                target,
                decision,
                note,
            } => self.review(run, target, *decision, note)?,
            Request::Exclude { trial, reason } => self.exclude(trial, reason)?,
            Request::Annotate(ask) => super::refine::annotate(self.config(), ask)?,
            Request::NoteMessages(ask) => {
                super::refine::note(self.config(), &ask.trial, &ask.messages, &ask.text)?
            }
            Request::CommitRefinement { trial } => super::refine::commit(self.config(), trial)?,
            Request::CompareRevisions(revisions) => super::refine::compare(
                self.config(),
                &revisions.trial,
                revisions.from.as_deref(),
                revisions.to.as_deref(),
            )?,
            Request::Replay { trial, derived } => super::refine::replay(
                self.config(),
                &self.splinter.jobs(),
                self.controller()?,
                trial,
                derived,
            )?,
            Request::Counterfactual(act) => super::counterfactual::perform(
                self.config(),
                &self.splinter.jobs(),
                self.controller(),
                act,
            )?,
            Request::CounterfactualBatch(ask) => super::counterfactual::start_batch(
                self.config(),
                &self.splinter.jobs(),
                self.controller()?,
                ask,
            )?,
            Request::SaveView(to_save) => {
                let super::ViewToSave {
                    name,
                    run,
                    stage,
                    filter,
                    sort,
                } = to_save.as_ref();
                let view = views::SavedView {
                    schema: views::VIEW_SCHEMA.to_owned(),
                    name: name.clone(),
                    kind: views::ViewKind::Trials,
                    runs: vec![run.0.clone()],
                    recipe: None,
                    stage: Some(stage.clone()),
                    dataset: None,
                    validation: false,
                    filter: filter.clone(),
                    sort: sort.clone(),
                    columns: Vec::new(),
                };
                let path = views::save(self.root(), &view).map_err(|e| e.to_string())?;
                Outcome::Done(format!(
                    "saved the view {} ({})",
                    clean_line(name),
                    clean_line(&path.display().to_string())
                ))
            }
            Request::Campaign(read) => self.campaign(read)?,
            Request::Steer { run, attempt, text } => {
                let found = attempts::find(&self.dir(run), attempt)
                    .map_err(|e| clean_line(&e.to_string()))?;
                attempts::correct(self.config(), &found, text)
                    .map_err(|e| clean_line(&e.to_string()))?;
                Outcome::Done(format!(
                    "sent to {}; its trajectory records it as an intervention",
                    clean_line(attempt)
                ))
            }
            Request::Compute { run } => {
                let mut compute = splinter_sdk::compute::of_reader(
                    &self.splinter.jobs(),
                    &self.dir(run),
                    &self.config().jobs.owner,
                )
                .map_err(|e| e.to_string())?;
                // The run as the project names it, not where it lies.
                compute.recorded.run = PathBuf::from(&run.0);
                Outcome::Report {
                    title: format!("the compute of {}", run.0),
                    lines: report_lines(&splinter_sdk::report::compute(&compute)),
                    failed: false,
                }
            }
            Request::Correct(ask) => {
                let controller = self.controller()?;
                let out = self.inside(&ask.out)?;
                let seed = splinter_sdk::model::seed::draw().value();
                let detached = super::derived::correct(
                    &self.splinter,
                    controller,
                    &self.dir(&ask.run),
                    &out,
                    ask,
                    seed,
                )?;
                self.launched(
                    &detached,
                    &[("the continuations' seed".to_owned(), seed)],
                    None,
                )
            }
            Request::Validate { tasks } => {
                super::tasks::validate(self.controller()?, self.root(), tasks)?
            }
            Request::OpenDocument(kind) => super::documents::open(self.config(), kind),
            Request::CheckDocument {
                kind,
                text,
                generation,
            } => super::documents::check(self.config(), kind, text, *generation),
            Request::SaveDocument {
                kind: DocumentKind::TaskRun { .. },
                text,
            } => {
                let jobs = self.splinter.jobs();
                let (detached, drawn) =
                    super::tasks::run_start(self.config(), &jobs, self.controller()?, text)?;
                let drawn: Vec<(String, u64)> = drawn
                    .map(|seed| ("the attempts' seed".to_owned(), seed))
                    .into_iter()
                    .collect();
                self.launched(&detached, &drawn, None)
            }
            Request::Evaluate(ask) => {
                let jobs = self.splinter.jobs();
                let forked =
                    super::capabilities::evaluate(self.config(), &jobs, self.controller()?, ask)?;
                self.launched(&forked.detached, &[], None)
            }
            Request::SaveDocument {
                kind: DocumentKind::Training { run, .. },
                text,
            } => {
                let jobs = self.splinter.jobs();
                let forked =
                    super::training::start(self.config(), &jobs, self.controller()?, run, text)?;
                self.launched(&forked.detached, &[], None)
            }
            Request::SaveDocument {
                kind: DocumentKind::ImportTasks,
                text,
            } if super::import::generates(self.root(), text) => {
                let jobs = self.splinter.jobs();
                let detached =
                    super::import::import_start(self.config(), &jobs, self.controller()?, text)?;
                self.launched(&detached, &[], None)
            }
            Request::SaveDocument {
                kind: DocumentKind::TaskVariants { task },
                text,
            } => {
                let jobs = self.splinter.jobs();
                let detached = super::proposals::variants_start(
                    self.config(),
                    &jobs,
                    self.controller()?,
                    task,
                    text,
                )?;
                self.launched(&detached, &[], None)
            }
            Request::SaveDocument {
                kind: kind @ DocumentKind::Written { .. },
                text,
            } => super::written::start_written(
                self.config(),
                &self.splinter.jobs(),
                self.controller()?,
                kind,
                text,
            )?,
            Request::SaveDocument {
                kind: DocumentKind::CurationBatch(_),
                text,
            } => {
                let jobs = self.splinter.jobs();
                let detached =
                    super::curation::batch_start(self.config(), &jobs, self.controller()?, text)?;
                self.launched(&detached, &[], None)
            }
            Request::SaveDocument { kind, text } => {
                super::documents::save(self.config(), kind, text)?
            }
            Request::AcceptProposal { proposal } => {
                Outcome::Done(super::curation::accept(self.config(), proposal)?)
            }
            Request::AcceptRoutine { policy } => {
                Outcome::Done(super::curation::accept_routine(self.config(), policy)?)
            }
            Request::Sentence { text } => super::sentence::route(
                &self.splinter,
                self.classifier.as_ref(),
                self.controller(),
                text,
            )?,
            Request::Snapshots { id } => Outcome::Report {
                title: match id {
                    Some(id) => format!("the snapshot {}", clean_line(id)),
                    None => "the project's dataset snapshots".into(),
                },
                lines: match id {
                    Some(id) => super::datasets::snapshot_lines(self.config(), id)?,
                    None => super::datasets::listing(self.config())?,
                },
                failed: false,
            },
            Request::ExportSnapshot { id, out } => {
                let dir = self.inside(out)?;
                Outcome::Done(super::datasets::export(self.config(), id, &dir, out)?)
            }
            Request::Release(ask) => {
                let out = match ask.as_ref() {
                    super::releases::ReleaseAsk::Export { out, .. }
                    | super::releases::ReleaseAsk::Merge { out, .. }
                    | super::releases::ReleaseAsk::Gguf { out, .. } => Some(self.inside(out)?),
                    _ => None,
                };
                super::releases::perform(&self.splinter, self.root(), out, ask)?
            }
            Request::SnapshotRecord { id, split, line } => {
                let (run, stage, task, slot) =
                    super::datasets::record_trial(self.config(), id, split, *line)?;
                Outcome::Trial {
                    notice: clean_line(&format!(
                        "{split} record {line} of {id} was made from {task} of {run}/{stage}"
                    )),
                    run: RunId(run),
                    stage,
                    task,
                    slot,
                }
            }
            Request::ListViews => Outcome::Report {
                title: format!("the views of {}", views::VIEWS_DIR),
                lines: super::saved::listing(&views::list(self.root()).map_err(|e| e.to_string())?),
                failed: false,
            },
            Request::RunView { name } => {
                let view = views::load(self.root(), name).map_err(|e| e.to_string())?;
                let roots: Vec<PathBuf> = Project::load(self.root())
                    .map_err(|e| e.to_string())?
                    .runs
                    .into_iter()
                    .filter(|root| root.is_dir())
                    .collect();
                let page = query::Page::new(0, query::MAX_PAGE_SIZE).map_err(|e| e.to_string())?;
                let result =
                    views::run(&view, self.root(), &roots, &self.config().jobs.owner, page)
                        .map_err(|e| e.to_string())?;
                Outcome::Report {
                    title: format!("the view {}", clean_line(name)),
                    lines: super::saved::rows(&result),
                    failed: false,
                }
            }
            Request::Compare { runs } => {
                let dirs: Vec<PathBuf> = runs.iter().map(|r| self.dir(r)).collect();
                let mut compared =
                    query::compare::runs(&dirs, self.seed).map_err(|e| e.to_string())?;
                // Each run as the project names it, not where it lies.
                compared.runs = runs.iter().map(|r| PathBuf::from(&r.0)).collect();
                Outcome::Report {
                    title: format!(
                        "{} compared (intervals drawn with seed {})",
                        runs.iter()
                            .map(|r| r.0.as_str())
                            .collect::<Vec<_>>()
                            .join(", "),
                        self.seed
                    ),
                    lines: report_lines(&splinter_sdk::report::compare(&compared)),
                    failed: false,
                }
            }
        })
    }
}

impl ProjectControl for SdkControl {
    fn perform(&self, request: &Request) -> Outcome {
        self.act(request).unwrap_or_else(|error| Outcome::Failed {
            what: request.what(),
            error: clean_line(&error),
        })
    }

    fn attach_command(&self, run: &RunId, attempt: &str) -> Result<Vec<String>, String> {
        let controller = self.controller()?;
        let mut command = vec![controller.program.to_string_lossy().into_owned()];
        command.extend(controller.flags.iter().cloned());
        command.extend([
            "attempts".to_owned(),
            "attach".to_owned(),
            self.dir(run).to_string_lossy().into_owned(),
            attempt.to_owned(),
        ]);
        Ok(command)
    }

    fn play_command(&self, run: &RunId, stage: &str, task: &str) -> Result<Vec<String>, String> {
        let controller = self.controller()?;
        let mut command = vec![controller.program.to_string_lossy().into_owned()];
        command.extend(controller.flags.iter().cloned());
        command.extend([
            "play".to_owned(),
            self.dir(run).to_string_lossy().into_owned(),
            "--stage".to_owned(),
            stage.to_owned(),
            "--task".to_owned(),
            task.to_owned(),
            "--no-run".to_owned(),
        ]);
        Ok(command)
    }
}

/// A report of the command line's as the lines the workbench shows, each
/// sanitised.
fn report_lines(text: &str) -> Vec<String> {
    text.lines().map(clean_line).collect()
}
