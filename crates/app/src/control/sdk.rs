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

use std::path::{Component, Path, PathBuf};
use std::sync::Arc;

use splinter_sdk::factory::bindings::Bindings;
use splinter_sdk::factory::{
    binding_form, builtins, derive, resolve_recipe, resolve_run, run, stdlib,
};
use splinter_sdk::factory::{plan::ExpandedStage, SetupError};
use splinter_sdk::project::{self, ControllerCommand, Detached, Project};
use splinter_sdk::query::{self, views};
use splinter_sdk::review::{self, Review, PROJECT_REVIEWS};
use splinter_sdk::router::{GenerativeClassifier, IntentClassifier};
use splinter_sdk::{attempts, Config, Error, Splinter};

use super::{CampaignRead, Launch, Outcome, ProjectControl, RecipeEntry, Request};
use crate::document::DocumentKind;
use crate::model::{RunId, TrialKey};
use crate::sanitize::{clean, clean_line};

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

    fn recipes(&self) -> Result<Vec<RecipeEntry>, String> {
        let dir = self.root().join(RECIPES);
        let mut found = Vec::new();
        if dir.is_dir() {
            let entries = std::fs::read_dir(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
            for entry in entries.flatten() {
                let path = entry.path();
                let yaml = path.extension().is_some_and(|e| e == "yaml" || e == "yml");
                if !yaml || !path.is_file() {
                    continue;
                }
                let name = std::fs::read_to_string(&path)
                    .ok()
                    .and_then(|text| splinter_sdk::factory::graph::parse(&text).ok())
                    .map(|r| clean_line(&r.name));
                let file = entry.file_name().to_string_lossy().into_owned();
                found.push(RecipeEntry {
                    path: format!("{RECIPES}/{}", clean_line(&file)),
                    name,
                });
            }
        }
        found.sort_by(|a, b| a.path.cmp(&b.path));
        found.extend(stdlib::WORKFLOWS.iter().map(|(name, _)| RecipeEntry {
            path: format!("{}{name}", stdlib::PREFIX),
            name: None,
        }));
        Ok(found)
    }

    /// The text of `recipe`: a standard workflow, or a file of the project.
    fn recipe_text(&self, recipe: &str) -> Result<String, String> {
        if let Some(name) = recipe.strip_prefix(stdlib::PREFIX) {
            return stdlib::workflow(name)
                .map(str::to_owned)
                .ok_or_else(|| format!("no standard workflow {}", clean_line(name)));
        }
        let path = self.inside(recipe)?;
        std::fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))
    }

    /// The project's default bindings document, or an empty one.
    fn default_bindings(&self) -> String {
        Project::load(self.root())
            .ok()
            .and_then(|p| p.bindings)
            .and_then(|file| std::fs::read_to_string(file).ok())
            .unwrap_or_else(|| Bindings::default().to_document())
    }

    fn describe(&self, recipe: &str) -> Outcome {
        let fields = self.recipe_text(recipe).and_then(|text| {
            binding_form::form(&text, &builtins::registry()).map_err(|e| clean_line(&e.to_string()))
        });
        Outcome::Described {
            recipe: recipe.to_owned(),
            fields: fields.map(|fields| fields.into_iter().map(cleaned_field).collect()),
            bindings: clean(&self.default_bindings()),
        }
    }

    fn check(&self, recipe: &str, bindings: &str, generation: u64) -> Outcome {
        let (problems, plan) = match self.resolution(recipe, bindings) {
            Ok(resolution) => (
                Vec::new(),
                resolution
                    .resolved
                    .plan
                    .expanded()
                    .into_iter()
                    .map(cleaned_stage)
                    .collect(),
            ),
            Err(problems) => (problems.iter().map(|p| clean_line(p)).collect(), Vec::new()),
        };
        Outcome::Checked {
            generation,
            problems,
            plan,
        }
    }

    /// `recipe` bound by the document `bindings` and resolved as `validate`
    /// resolves it, or every problem.
    fn resolution(
        &self,
        recipe: &str,
        bindings: &str,
    ) -> Result<splinter_sdk::factory::Resolution, Vec<String>> {
        let problems = |e: SetupError| match e {
            SetupError::Recipe(e) => e.0,
            other => vec![other.to_string()],
        };
        let bindings = Bindings::from_file(bindings).map_err(|e| e.0)?;
        if !recipe.starts_with(stdlib::PREFIX) {
            self.inside(recipe).map_err(|e| vec![e])?;
        }
        resolve_recipe(self.config(), Path::new(recipe), &bindings).map_err(problems)
    }

    /// Writes the bindings of `launch` where it asks, then resolves its
    /// recipe: what a run started from it carries out, and the seeds drawn.
    fn prepared(
        &self,
        launch: &Launch,
    ) -> Result<(splinter_sdk::factory::Resolution, PathBuf), String> {
        let out = self.inside(&launch.out)?;
        let resolution = self
            .resolution(&launch.recipe, &launch.bindings)
            .map_err(|problems| problems.join("; "))?;
        if let Some(save) = &launch.save {
            let file = self.inside(save)?;
            if let Some(parent) = file.parent() {
                std::fs::create_dir_all(parent)
                    .map_err(|e| format!("{}: {e}", parent.display()))?;
            }
            std::fs::write(&file, &launch.bindings)
                .map_err(|e| format!("{}: {e}", file.display()))?;
        }
        Ok((resolution, out))
    }

    fn launched(
        &self,
        detached: &Detached,
        drawn: &[(String, u64)],
        saved: Option<&str>,
    ) -> Outcome {
        let run = self.named(&detached.run);
        let mut notice = if detached.launched {
            format!(
                "run {} launched as job {}",
                run.0,
                clean_line(detached.job.spec.as_str())
            )
        } else {
            format!(
                "run {}: its controller job is {} already",
                run.0,
                clean_line(detached.job.state.as_str())
            )
        };
        for (name, seed) in drawn {
            notice.push_str(&format!("; drew {} = {seed}", clean_line(name)));
        }
        if let Some(saved) = saved {
            notice.push_str(&format!("; bindings written to {}", clean_line(saved)));
        }
        Outcome::Started { run, notice }
    }

    fn start(&self, launch: &Launch) -> Result<Outcome, String> {
        let controller = self.controller()?;
        let (resolution, out) = self.prepared(launch)?;
        let jobs = self.splinter.jobs();
        let detached = project::detach(
            self.config(),
            &jobs,
            controller,
            &resolution.resolved,
            &out,
            None,
        )
        .map_err(|e| e.to_string())?;
        Ok(self.launched(&detached, &resolution.drawn_seeds, launch.save.as_deref()))
    }

    fn fork(&self, from: &RunId, launch: &Launch) -> Result<Outcome, String> {
        let controller = self.controller()?;
        let (resolution, out) = self.prepared(launch)?;
        let source = self.dir(from);
        let jobs = self.splinter.jobs();
        let forked = project::fork(
            self.config(),
            &jobs,
            controller,
            &resolution.resolved,
            &[source.as_path()],
            &out,
        )
        .map_err(|e| e.to_string())?;
        Ok(self.launched(
            &forked.detached,
            &resolution.drawn_seeds,
            launch.save.as_deref(),
        ))
    }

    fn replicate(&self, from: &RunId, out: &str) -> Result<Outcome, String> {
        let controller = self.controller()?;
        let out = self.inside(out)?;
        let jobs = self.splinter.jobs();
        let forked = project::replicate(self.config(), &jobs, controller, &self.dir(from), &out)
            .map_err(|e| e.to_string())?;
        Ok(self.launched(&forked.detached, &forked.drawn, None))
    }

    fn resume(&self, run: &RunId) -> Result<Outcome, String> {
        let controller = self.controller()?;
        let dir = self.dir(run);
        let resolved = resolve_run(self.config(), &dir).map_err(|e| e.to_string())?;
        let jobs = self.splinter.jobs();
        let detached = project::detach(self.config(), &jobs, controller, &resolved, &dir, None)
            .map_err(|e| e.to_string())?;
        Ok(match self.launched(&detached, &[], None) {
            Outcome::Started { notice, .. } => Outcome::Done(notice),
            other => other,
        })
    }

    fn review(
        &self,
        run: &RunId,
        target: &str,
        decision: review::Decision,
        note: &str,
    ) -> Result<Outcome, String> {
        let file = self.root().join(PROJECT_REVIEWS);
        let decided = Review {
            run: self
                .dir(run)
                .file_name()
                .map(|n| n.to_string_lossy().into_owned()),
            target: target.to_owned(),
            decision,
            note: note.to_owned(),
            reviewer: self.config().jobs.owner.clone(),
        };
        review::append(&file, &decided)?;
        Ok(Outcome::Done(format!(
            "{} {} in {PROJECT_REVIEWS}",
            decision.as_str(),
            clean_line(target)
        )))
    }

    /// Rejects `trial` naming its trace, so every later dataset that reads
    /// the project's review file leaves it out.
    fn exclude(&self, trial: &TrialKey, reason: &str) -> Result<Outcome, String> {
        let dir = self.dir(&trial.run);
        let slot = super::derived::slot_of(&dir, trial)?;
        let excluded = derive::review_trial(
            self.root(),
            &dir,
            &trial.stage,
            &slot,
            review::Decision::Rejected,
            reason,
            &self.config().jobs.owner,
        )
        .map_err(|e| e.to_string())?;
        Ok(Outcome::Done(format!(
            "rejected {}; later datasets leave it out ({PROJECT_REVIEWS})",
            clean_line(&excluded.target)
        )))
    }

    /// What a loop, a study or a probe left behind, as a report.
    fn campaign(&self, read: &CampaignRead) -> Result<Outcome, String> {
        let text = |e: query::QueryError| e.to_string();
        let report = match read {
            CampaignRead::Loop { dir } => splinter_sdk::report::loop_generations(
                self.seed,
                &query::campaign::loop_generations(&self.inside(dir)?, self.seed).map_err(text)?,
            ),
            CampaignRead::Study { study, out } => {
                let file = self.inside(study)?;
                let written = std::fs::read_to_string(&file)
                    .map_err(|e| format!("{}: {e}", file.display()))?;
                let parsed = splinter_sdk::factory::study::Study::parse(&written)
                    .map_err(|e| e.to_string())?;
                splinter_sdk::report::study_arms(
                    &parsed.name,
                    self.seed,
                    &query::campaign::study_arms(&self.inside(out)?, &parsed, self.seed)
                        .map_err(text)?,
                )
            }
            CampaignRead::Probe { run } => splinter_sdk::report::probe(
                &query::campaign::probe_result(&self.inside(run)?, self.seed).map_err(text)?,
            ),
        };
        let lines = report_lines(&report);
        Ok(Outcome::Report {
            title: format!(
                "{} (intervals drawn with seed {})",
                clean_line(&read.what()),
                self.seed
            ),
            lines,
            failed: false,
        })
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

/// `field` with every string it read from the recipe sanitised.
fn cleaned_field(mut field: binding_form::BindingField) -> binding_form::BindingField {
    field.name = clean_line(&field.name);
    field.type_name = clean_line(&field.type_name);
    field.description = field.description.map(|d| clean_line(&d));
    field.used_by = field.used_by.iter().map(|u| clean_line(u)).collect();
    field
}

/// `stage` with every name it read from the recipe sanitised; its
/// parameters are drawn as JSON, which escapes them.
fn cleaned_stage(mut stage: ExpandedStage) -> ExpandedStage {
    stage.key = clean_line(&stage.key);
    stage.operation = clean_line(&stage.operation);
    stage.after = stage.after.iter().map(|a| clean_line(a)).collect();
    stage.foreach = stage.foreach.map(|f| clean_line(&f));
    stage.inputs = stage
        .inputs
        .into_iter()
        .map(|(port, sources)| {
            (
                clean_line(&port),
                sources.iter().map(|s| clean_line(s)).collect(),
            )
        })
        .collect();
    stage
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
