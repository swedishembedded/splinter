// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements reproducible training datasets curated
// across many agent runs, each snapshot immutable and checked before it is
// trusted, for its clients. If your team needs expertise in building
// auditable fine-tuning data from agent trajectories, you can procure our
// services by sending an email to info@swedishembedded.com.

//! A specification's inputs read and pinned: each source run resolved
//! again, each of its committed attempt products verified and named by its
//! digest, the project files it honours by theirs; and the
//! `dataset.project` parameters and sources the SFT projection takes.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use serde::Serialize;
use serde_json::json;
use splinter_core::clock::SystemClock;
use splinter_core::digest::{digest_of, Digest};
use splinter_store::factory::products::{ProductManifest, ProductStore, VIEW_MANIFEST};

use super::curated::{curated, CurationSource};
use super::{DatasetSpec, SpecError};
use crate::collection::LoadedCollection;
use crate::eval_plan::EvalPlan;
use crate::ops::{names, Continued, MinStrength, Sessions};
use crate::recipe::ModelRef;
use crate::refine::EvidenceClass;
use crate::resolve::Resolved;
use crate::run::dataset::screen::Curated;
use crate::run::dataset::sft::{AttemptSource, Sources};
use crate::run::dataset::trial_record::Attempted;
use crate::run::dataset::{Dataset, RunPlan};
use crate::training::Trainer;

/// The version of how a specification becomes a snapshot: part of every
/// snapshot's identity, so a change of the build is a new snapshot.
const BUILD_VERSION: u32 = 1;

/// An attempt stage of a source run, pinned.
pub(super) struct GatheredStage {
    pub(super) stage: String,
    pub(super) pass: String,
    pub(super) digest: Digest,
    pub(super) slots: Option<BTreeSet<String>>,
}

/// A source run, resolved again, with its attempt stages.
pub(super) struct GatheredRun {
    pub(super) label: String,
    pub(super) dir: PathBuf,
    pub(super) resolved: Resolved,
    pub(super) stages: Vec<GatheredStage>,
}

/// A project file the build reads, by its path and digest.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, serde::Deserialize)]
pub struct PinnedFile {
    /// The path in the project.
    pub path: String,
    /// What it held.
    pub digest: Digest,
}

/// Everything a specification is built from.
pub(super) struct Gathered {
    pub(super) runs: Vec<GatheredRun>,
    pub(super) dataset: Dataset,
    /// The tasks the project collections admit, when the spec names any.
    pub(super) tasks: Option<(String, BTreeSet<String>)>,
    pub(super) collections: Vec<PinnedFile>,
    /// The transfer plans with the families they examine.
    pub(super) transfer: Vec<(PinnedFile, BTreeSet<String>)>,
    /// Each task's family, from every collection a source pinned.
    pub(super) families: BTreeMap<String, String>,
    /// Who checks the records, when any.
    pub(super) trainer: Option<String>,
    /// The curation policy whose accepted trials alone are admitted.
    pub(super) curated: Option<(Curated, CurationSource)>,
}

fn read_pinned(project: &Path, path: &str) -> Result<PinnedFile, String> {
    let file = project.join(path);
    let bytes = std::fs::read(&file).map_err(|e| format!("{}: {e}", file.display()))?;
    Ok(PinnedFile {
        path: path.to_owned(),
        digest: Digest::of(&bytes),
    })
}

/// The digest of a loaded collection's tasks: their ids and contents.
fn tasks_digest(loaded: &LoadedCollection) -> Digest {
    let tasks: Vec<(&str, &Digest)> = loaded
        .collection
        .tasks
        .iter()
        .map(|t| (t.id.as_str(), &t.digest))
        .collect();
    digest_of(&tasks)
}

/// The committed product of the stage `stage` of the run `dir`, checked
/// against its blobs.
fn committed_product(dir: &Path, stage: &str) -> Result<Option<Digest>, String> {
    let view = dir.join(stage);
    let Ok(bytes) = std::fs::read(view.join(VIEW_MANIFEST)) else {
        return Ok(None);
    };
    let manifest: ProductManifest = serde_json::from_slice(&bytes)
        .map_err(|e| format!("{}: {e}", view.join(VIEW_MANIFEST).display()))?;
    ProductStore::new(dir, Box::new(SystemClock))
        .verify_product(&manifest.stage, &view)
        .map_err(|e| format!("{}: the product does not verify: {e}", view.display()))?;
    Ok(Some(manifest.digest()))
}

fn gather_run(
    project: &Path,
    source: &super::SpecSource,
    resolve: &dyn Fn(&Path) -> Result<Resolved, String>,
    problems: &mut Vec<String>,
) -> Option<GatheredRun> {
    let label = source.run.to_string_lossy().into_owned();
    let dir = project.join(&source.run);
    let resolved = match resolve(&dir) {
        Ok(resolved) => resolved,
        Err(e) => {
            problems.push(format!("source {label}: {e}"));
            return None;
        }
    };
    let attempt_stages: Vec<String> = resolved
        .plan
        .stages
        .iter()
        .filter(|s| s.operation == names::ATTEMPTS || s.operation == names::IMPORT)
        .map(|s| s.key.clone())
        .collect();
    let named: Vec<String> = if source.stages.is_empty() {
        attempt_stages.clone()
    } else {
        source.stages.clone()
    };
    let slots = (!source.slots.is_empty()).then(|| source.slots.iter().cloned().collect());
    let mut stages = Vec::new();
    for stage in named {
        if !attempt_stages.contains(&stage) {
            problems.push(format!(
                "source {label}: {stage} is not an attempt stage of the run (its attempt stages: {})",
                attempt_stages.join(", ")
            ));
            continue;
        }
        match committed_product(&dir, &stage) {
            Ok(Some(digest)) => stages.push(GatheredStage {
                pass: format!("{label}/{stage}"),
                stage,
                digest,
                slots: slots.clone(),
            }),
            // A stage the run never finished is no source; one named is a
            // problem, one found by default is passed over.
            Ok(None) if source.stages.is_empty() => {}
            Ok(None) => problems.push(format!(
                "source {label}: {stage} has committed no product yet"
            )),
            Err(e) => problems.push(format!("source {label}: {e}")),
        }
    }
    if stages.is_empty() {
        problems.push(format!(
            "source {label}: no committed attempt stage to learn from"
        ));
    }
    Some(GatheredRun {
        label,
        dir,
        resolved,
        stages,
    })
}

/// The transfer plan `path` of the project: its digest and the families
/// of the tasks it examines.
fn transfer_plan(project: &Path, path: &str) -> Result<(PinnedFile, BTreeSet<String>), String> {
    let pinned = read_pinned(project, path)?;
    let text = std::fs::read_to_string(project.join(path)).map_err(|e| format!("{path}: {e}"))?;
    let plan = EvalPlan::parse(&text).map_err(|e| format!("{path}: {e}"))?;
    let collection = plan
        .collection
        .as_deref()
        .ok_or_else(|| format!("{path} names no collection, so no family it examines is known"))?;
    let loaded =
        crate::collection::load(project, collection).map_err(|e| format!("{path}: {e}"))?;
    let families = loaded
        .collection
        .tasks
        .iter()
        .filter(|t| plan.split.is_none() || t.split == plan.split)
        .filter_map(|t| t.family.clone())
        .collect();
    Ok((pinned, families))
}

/// The inputs of `spec` in the project `project`: every problem found,
/// together, when any.
pub(super) fn gather(
    project: &Path,
    spec: &DatasetSpec,
    resolve: &dyn Fn(&Path) -> Result<Resolved, String>,
    trainer: Option<&dyn Trainer>,
) -> Result<Gathered, SpecError> {
    let mut problems = spec.problems();
    if !problems.is_empty() {
        return Err(SpecError(problems));
    }
    let runs: Vec<GatheredRun> = spec
        .sources
        .iter()
        .filter_map(|s| gather_run(project, s, resolve, &mut problems))
        .collect();
    let mut collections = Vec::new();
    let mut admitted: Option<BTreeSet<String>> = None;
    for path in &spec.collections {
        match crate::collection::load(project, path) {
            Ok(loaded) => {
                collections.push(PinnedFile {
                    path: path.clone(),
                    digest: tasks_digest(&loaded),
                });
                admitted
                    .get_or_insert_with(BTreeSet::new)
                    .extend(loaded.collection.tasks.iter().map(|t| t.id.clone()));
            }
            Err(e) => problems.push(format!("collection {path}: {e}")),
        }
    }
    let mut pinned = |path: &Option<String>| match path {
        None => None,
        Some(path) => match read_pinned(project, path) {
            Ok(file) => Some(file),
            Err(e) => {
                problems.push(e);
                None
            }
        },
    };
    let annotations = pinned(&spec.annotations);
    let reviews = pinned(&spec.reviews);
    let mut transfer = Vec::new();
    for path in &spec.transfer {
        match transfer_plan(project, path) {
            Ok(found) => transfer.push(found),
            Err(e) => problems.push(format!("transfer plan {e}")),
        }
    }
    let curated = match &spec.curation {
        Some(policy) if problems.is_empty() => match curated(project, policy, &runs) {
            Ok(found) => Some(found),
            Err(e) => {
                problems.push(e);
                None
            }
        },
        _ => None,
    };
    if trainer.is_none() {
        problems.push(
            "no brain service to check the records with the target's tokenizer and chat \
             template: configure one (--brain-endpoint, or brain on PATH)"
                .into(),
        );
    }
    if !problems.is_empty() {
        return Err(SpecError(problems));
    }
    let mut families = BTreeMap::new();
    for run in &runs {
        for loaded in run.resolved.collections.values() {
            for task in &loaded.collection.tasks {
                if let Some(family) = &task.family {
                    families
                        .entry(task.id.clone())
                        .or_insert_with(|| family.clone());
                }
            }
        }
    }
    let target: ModelRef = spec
        .target
        .parse()
        .map_err(|e| SpecError::one(format!("target {}: {e}", spec.target)))?;
    let projection = spec.projection().map_err(SpecError::one)?;
    let dataset = Dataset {
        name: spec.name.clone(),
        sources: Vec::new(),
        answers: Vec::new(),
        tasks: None,
        objective: spec.objective.clone(),
        admission: "verified-success".into(),
        projection,
        preference: None,
        reward: None,
        target,
        max_block: spec.max_seq_len,
        thinking: spec.thinking,
        validation: spec.validation.clone(),
        supervise: spec.supervise,
        per_task: spec.per_task.map(|l| (l, spec.prefer.unwrap_or_default())),
        control: None,
        sessions: Sessions::default(),
        min_strength: MinStrength::default(),
        allow_empty: false,
        continued: Continued::default(),
        solved_alone: Vec::new(),
        reviews: reviews.map(|f| (f.path, f.digest)),
        annotations: annotations.map(|f| (f.path, f.digest)),
        admit: spec
            .admit
            .clone()
            .unwrap_or_else(|| EvidenceClass::DEFAULT_ADMITTED.to_vec()),
        seed: spec.seed,
    };
    Ok(Gathered {
        runs,
        dataset,
        tasks: (!spec.collections.is_empty())
            .then(|| (spec.collections.join(", "), admitted.unwrap_or_default())),
        collections,
        transfer,
        families,
        trainer: trainer.map(Trainer::identity),
        curated,
    })
}

impl Gathered {
    /// The group a task is held out with: itself, or its family when the
    /// split is by family.
    pub(super) fn group_of(&self, task: &str) -> String {
        match self
            .dataset
            .validation
            .as_ref()
            .map(|v| v.group_by.as_str())
        {
            Some("task_family") => self.family_of(task).to_owned(),
            _ => task.to_owned(),
        }
    }

    /// A task's family; the task itself when it has none.
    pub(super) fn family_of<'a>(&'a self, task: &'a str) -> &'a str {
        self.families.get(task).map_or(task, String::as_str)
    }

    /// The sources the SFT projection takes.
    pub(super) fn sources<'a>(
        &'a self,
        repository: &'a Path,
        trainer: Option<&'a dyn Trainer>,
        group_of: &'a dyn Fn(&str) -> String,
    ) -> Sources<'a> {
        let mut attempts = Vec::new();
        let mut tasks_offered = 0;
        for run in &self.runs {
            let plan = RunPlan {
                plan: &run.resolved.plan,
                run: &run.dir,
            };
            let mut pins = BTreeSet::new();
            for stage in &run.stages {
                attempts.push(AttemptSource {
                    attempted: Attempted {
                        plan,
                        stage: &stage.stage,
                        pass: &stage.pass,
                    },
                    digest: stage.digest.clone(),
                    slots: stage.slots.clone(),
                });
                if let Some(pin) = run
                    .resolved
                    .plan
                    .stage(&stage.stage)
                    .and_then(|s| s.source("tasks"))
                {
                    pins.insert(pin);
                }
            }
            tasks_offered += pins
                .iter()
                .filter_map(|p| run.resolved.collections.get(*p))
                .map(|c| c.collection.tasks.len())
                .sum::<usize>();
        }
        Sources {
            attempts,
            tasks: self.tasks.clone(),
            curated: self.curated.as_ref().map(|(c, _)| c.clone()),
            solved_alone: (Vec::new(), BTreeSet::new()),
            repository,
            trainer: trainer.filter(|_| self.dataset.max_block.is_some()),
            group_of,
            tasks_offered,
        }
    }

    /// The snapshot's identity: every input's digest and the build's
    /// version.
    pub(super) fn identity(&self, spec: &DatasetSpec) -> Digest {
        let sources: Vec<_> = self
            .runs
            .iter()
            .flat_map(|r| {
                r.stages.iter().map(|s| {
                    json!({ "run": r.label, "stage": s.stage, "product": s.digest, "slots": s.slots })
                })
            })
            .collect();
        digest_of(&json!({
            "build": BUILD_VERSION,
            "spec": spec,
            "sources": sources,
            "collections": self.collections,
            "annotations": self.dataset.annotations.as_ref().map(|(_, d)| d),
            "reviews": self.dataset.reviews.as_ref().map(|(_, d)| d),
            "transfer": self.transfer.iter().map(|(f, _)| f).collect::<Vec<_>>(),
            "trainer": self.trainer,
            "curation": self.curated.as_ref().map(|(_, s)| s),
        }))
    }

    /// The pinned collection a source stage's trials were made from, and
    /// the run it is in.
    pub(super) fn collection_of(&self, pass: &str) -> Option<&LoadedCollection> {
        self.runs.iter().find_map(|run| {
            let stage = run.stages.iter().find(|s| s.pass == pass)?;
            let pin = run.resolved.plan.stage(&stage.stage)?.source("tasks")?;
            run.resolved.collections.get(pin)
        })
    }
}
