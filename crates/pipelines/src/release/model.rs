// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements model releases that deploy without the
// system that trained them, every artifact verified and its evidence beside
// it, for its clients. If your team needs expertise in shipping fine-tuned
// local models, you can procure our services by sending an email to
// info@swedishembedded.com.

//! A model release as it leaves Splinter, whichever made it: one of the
//! release store's, or one a factory run's `promotion` stage made (its
//! `release.json`). Its weights are an adapter on a base, or (a full
//! candidate's) a checkpoint of every weight ([`ReleasedWeights`]). Export
//! ([`super::standalone`]), merge through brain ([`super::merge`], an adapter
//! only: a checkpoint holds its weights already), a GGUF through brain
//! ([`super::gguf`]) and publication (`hub::publish_model`) take a
//! [`ModelRelease`], so every kind leaves by one way: each is only read into
//! it here.
//!
//! A release is named by an alias, a release id or a unique prefix of its
//! digits (the release store's); or by a run directory (the release its
//! champion is read from, as `champion:RUN` names it) or `RUN#STAGE` (a
//! run's release stage): a name that is an existing directory, or holds a
//! `#`, names a run.

use std::path::{Path, PathBuf};

use serde::Serialize;
use serde_json::{json, Value};
use splinter_core::digest::Digest;
use splinter_core::factory::execution::FileRef;
use splinter_core::release::ReleaseId;
use splinter_core::terms::{Distribution, Terms};
use splinter_factory::promoted::{promoted, PromotedRelease};
use splinter_orchestrator::context::Context;
use splinter_orchestrator::error::{io, OrchestratorError};
use splinter_orchestrator::releases::{ReleasedArtifact, StoredRelease};

/// Where the base checkpoint an adapter release rides on is found, for a
/// merge.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub enum BaseCheckpoint {
    /// The base of the release store's generation it belongs to: the
    /// consolidation it continues, else the configured base.
    Generation(Option<ReleaseId>),
    /// A model of the model store, by name (or a path).
    Named(String),
}

/// What a model card says of a release, in lines, from what it recorded.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize)]
pub struct CardEvidence {
    /// How it was trained.
    pub training: Vec<String>,
    /// What it was trained on.
    pub datasets: Vec<String>,
    /// How it was judged: every check as it was decided.
    pub evaluation: Vec<String>,
}

/// An adapter on a base, as a release carries it.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct AdapterWeights {
    /// The base model, as brain's model store names it.
    pub base_model: String,
    /// Where the base checkpoint is found.
    pub base: BaseCheckpoint,
    /// The digest of the base checkpoint file it was trained against.
    pub base_digest: Digest,
    /// The adapter file.
    pub adapter: PathBuf,
    /// The adapter's digest (SHA-256 of its file).
    pub adapter_digest: Digest,
}

impl AdapterWeights {
    /// The base checkpoint's directory on this machine.
    ///
    /// # Errors
    /// The generation's base cannot be read.
    pub fn base_checkpoint(&self, ctx: &Context) -> Result<PathBuf, OrchestratorError> {
        match &self.base {
            BaseCheckpoint::Generation(Some(consolidation)) => ctx.generation_base(consolidation),
            BaseCheckpoint::Generation(None) => Ok(ctx.config().policy_base.clone()),
            BaseCheckpoint::Named(name) => Ok(splinter_orchestrator::model_ref::checkpoint_path(
                ctx.config(),
                name,
            )),
        }
    }
}

/// Every weight of a model, as a release carries a full candidate: the
/// checkpoint directory brain serves as a base of its own.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct CheckpointWeights {
    /// The base it was trained from, as brain's model store names it.
    pub trained_from: String,
    /// The checkpoint's directory.
    pub dir: PathBuf,
    /// Its files, by path relative to `dir`, each with its SHA-256.
    pub files: Vec<FileRef>,
}

/// What a release's weights are.
#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ReleasedWeights {
    /// An adapter on a base.
    Adapter(AdapterWeights),
    /// A checkpoint of every weight.
    Checkpoint(CheckpointWeights),
}

/// A model release, ready to leave Splinter.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct ModelRelease {
    /// Its name: the release store's id, or `RUN#STAGE`.
    pub id: String,
    /// The digest it is identified by: the release id's, or the digest of
    /// the run release's record and weights.
    pub identity: Digest,
    /// The candidate it was.
    pub candidate: String,
    /// The release it continues, when it records one.
    pub parent: Option<String>,
    /// Its weights.
    pub weights: ReleasedWeights,
    /// The base model's licence, as its checkpoint's metadata states it;
    /// `None` when it states none.
    pub base_license: Option<String>,
    /// The terms of everything it was made from; unknown when none were
    /// stated.
    pub terms: Terms,
    /// How widely it may be released.
    pub distribution: Distribution,
    /// When it was released.
    pub created_at: String,
    /// Its record, as an export's `release.json` holds it.
    pub record: Value,
    /// Its evaluation, as an export's `evaluation.json` holds it.
    pub evaluation: Value,
    /// What its model card says.
    pub card: CardEvidence,
}

fn refused(why: impl Into<String>) -> OrchestratorError {
    OrchestratorError::Refused(why.into())
}

/// The SHA-256 of `path`, refused unless it is `expected`; `what` names the
/// file in the refusal.
fn verify_file(path: &Path, expected: &Digest, what: &str) -> Result<(), OrchestratorError> {
    let file = std::fs::File::open(path).map_err(io(path))?;
    let actual = Digest::sha256_of_reader(file).map_err(io(path))?;
    if &actual != expected {
        return Err(refused(format!(
            "{what} at {} hashes to {actual}, not the {expected} it was released as",
            path.display()
        )));
    }
    Ok(())
}

impl ModelRelease {
    /// Its weights, after every file was read and found to hash to the
    /// digest the release names.
    ///
    /// # Errors
    /// A file cannot be read, or holds other bytes than the release names.
    pub fn verified(&self) -> Result<&ReleasedWeights, OrchestratorError> {
        match &self.weights {
            ReleasedWeights::Adapter(adapter) => verify_file(
                &adapter.adapter,
                &adapter.adapter_digest,
                &format!("the adapter of release {}", self.id),
            )?,
            ReleasedWeights::Checkpoint(checkpoint) => {
                for file in &checkpoint.files {
                    verify_file(
                        &checkpoint.dir.join(&file.path),
                        &file.digest,
                        &format!("the checkpoint file {} of release {}", file.path, self.id),
                    )?;
                }
            }
        }
        Ok(&self.weights)
    }

    /// Its adapter, for what only an adapter goes through.
    ///
    /// # Errors
    /// It is a checkpoint of every weight; `why` says what it does instead.
    pub fn adapter(&self, why: &str) -> Result<&AdapterWeights, OrchestratorError> {
        match &self.weights {
            ReleasedWeights::Adapter(adapter) => Ok(adapter),
            ReleasedWeights::Checkpoint(_) => Err(refused(format!(
                "release {} is a checkpoint of every weight, not an adapter: {why}",
                self.id
            ))),
        }
    }

    /// The base it was trained from, as brain's model store names it: the
    /// base an adapter rides on, or the one a full candidate was trained
    /// from.
    #[must_use]
    pub fn base_model(&self) -> &str {
        match &self.weights {
            ReleasedWeights::Adapter(adapter) => &adapter.base_model,
            ReleasedWeights::Checkpoint(checkpoint) => &checkpoint.trained_from,
        }
    }

    /// The tag a publication of it is made under.
    #[must_use]
    pub fn tag(&self) -> String {
        format!("splinter-release-{}", &self.identity.hex()[..20])
    }

    /// The adapter release `release` of the release store.
    ///
    /// # Errors
    /// It is a single-file full checkpoint (a consolidation), which brain
    /// serves as a base.
    pub fn from_store(release: &StoredRelease) -> Result<Self, OrchestratorError> {
        let m = &release.manifest;
        let ReleasedArtifact::Adapter {
            base_model,
            base_digest,
            adapter_digest,
            ..
        } = &m.artifact
        else {
            return Err(refused(format!(
                "release {} is a full checkpoint, not an adapter: it is served as a base \
                 (`brain serve --checkpoint`), not exported, merged or published as an adapter",
                release.id
            )));
        };
        let mut evaluation = Vec::new();
        let mut training = Vec::new();
        let mut datasets: Vec<String> = m.datasets.iter().map(|d| format!("- `{}`", d.0)).collect();
        if let Some(run) = m.gate.factory() {
            let judged: Vec<&Value> = run.evaluations.iter().collect();
            evaluation = evaluation_lines(&judged);
            training = factory_training_lines(&run.method, &run.trainer, run.seed, &run.params);
            datasets.push(format!(
                "- the dataset stage `{}` of the run `{}`, product {}",
                run.dataset.stage, run.run, run.dataset.product
            ));
        } else {
            let gate = serde_json::to_value(&m.gate).map_err(|e| refused(e.to_string()))?;
            gate_checks(&gate, "", &mut evaluation);
        }
        if let Some(metrics) = &m.metrics {
            for (name, value) in &metrics.values {
                evaluation.push(match metrics.intervals.get(name) {
                    Some((lo, hi)) => format!("- {name}: {value} [{lo}, {hi}]"),
                    None => format!("- {name}: {value}"),
                });
            }
        }
        if let Some(t) = &m.training {
            training.extend([
                format!("- regime: {:?}", t.regime),
                format!("- from: {}", t.from),
                format!("- steps: {}", t.steps),
                format!("- rank: {}", t.rank),
                format!("- records: {}", t.records),
            ]);
        }
        if let Some(parent) = &m.parent {
            training.push(format!("- continues release `{parent}`"));
        }
        if let Some(replay) = &m.replay {
            datasets.push(format!("- replayed: {} earlier records", replay.records));
        }
        Ok(Self {
            id: release.id.to_string(),
            identity: release.id.0.clone(),
            candidate: m.candidate.clone(),
            parent: m.parent.as_ref().map(ToString::to_string),
            weights: ReleasedWeights::Adapter(AdapterWeights {
                base_model: base_model.clone(),
                // A factory run's adapter rides on the base it names, not on
                // this state root's generation.
                base: if m.gate.factory().is_some() {
                    BaseCheckpoint::Named(base_model.clone())
                } else {
                    BaseCheckpoint::Generation(release.base_release())
                },
                base_digest: base_digest.clone(),
                adapter: release.artifact.clone(),
                adapter_digest: adapter_digest.clone(),
            }),
            base_license: m.provenance.base_license.clone(),
            terms: m.terms.clone(),
            distribution: m.distribution,
            created_at: m.created_at.clone(),
            record: json!({ "id": release.id, "manifest": m }),
            evaluation: json!({ "release": release.id, "gate": m.gate, "metrics": m.metrics }),
            card: CardEvidence {
                training,
                datasets,
                evaluation,
            },
        })
    }

    /// The release a factory run's promotion stage made, read by
    /// [`promoted`], on a base whose metadata states `base_license`: the
    /// champion's adapter, or a full candidate's checkpoint.
    ///
    /// # Errors
    /// An adapter release records no adapter digest or base digest.
    pub fn from_run(
        release: &PromotedRelease,
        base_license: Option<String>,
    ) -> Result<Self, OrchestratorError> {
        let candidate = &release.candidate;
        let weights =
            match (release.checkpoint(), &release.champion.record.checkpoint) {
                (Some(dir), Some(kept)) => ReleasedWeights::Checkpoint(CheckpointWeights {
                    trained_from: model_of(&candidate.base),
                    dir: dir.to_path_buf(),
                    files: kept.files.clone(),
                }),
                _ => {
                    let adapter = release
                        .adapter()
                        .ok_or_else(|| refused(format!("{} records no adapter", release.name)))?;
                    let adapter_digest = release
                        .champion
                        .record
                        .adapter_digest
                        .clone()
                        .ok_or_else(|| {
                            refused(format!("{} records no adapter digest", release.name))
                        })?;
                    let base_digest = release.base_digest.clone().ok_or_else(|| {
                        refused(format!("{} records no base digest", release.name))
                    })?;
                    ReleasedWeights::Adapter(AdapterWeights {
                        base_model: release.base().model.clone(),
                        base: BaseCheckpoint::Named(release.base().model.clone()),
                        base_digest,
                        adapter: adapter.to_path_buf(),
                        adapter_digest,
                    })
                }
            };
        let run = release
            .name
            .split_once('#')
            .map_or(release.name.as_str(), |(r, _)| r);
        let id = format!("{run}#{}", release.stage);
        let terms = release
            .terms
            .clone()
            .unwrap_or_else(|| Terms::unknown("unstated"));
        let distribution = if terms.permits_unrestricted_release().is_ok() {
            Distribution::Unrestricted
        } else {
            Distribution::Restricted
        };
        let training = factory_training_lines(
            &candidate.method,
            &candidate.trainer,
            candidate.seed,
            &candidate.params,
        );
        let trained = &release.record["trained_from"];
        let datasets = vec![format!(
            "- the dataset stage `{}` of the run, product {}",
            trained["dataset"].as_str().unwrap_or("unknown"),
            trained["dataset_product"]
                .as_str()
                .unwrap_or(candidate.dataset.as_str())
        )];
        let promoted_name = release.record["promoted"].as_str().unwrap_or_default();
        let judged: Vec<&Value> = release.record["candidates"]
            .as_array()
            .map(|c| {
                c.iter()
                    .filter(|e| e["candidate"].as_str() == Some(promoted_name))
                    .collect()
            })
            .unwrap_or_default();
        let evaluation = evaluation_lines(&judged);
        let created_at = std::fs::read(
            release
                .run
                .join(&release.stage)
                .join(splinter_store::factory::products::VIEW_MANIFEST),
        )
        .ok()
        .and_then(|b| {
            serde_json::from_slice::<splinter_store::factory::products::ProductManifest>(&b).ok()
        })
        .map(|m| m.created_at)
        .unwrap_or_default();
        Ok(Self {
            identity: release.champion.digest.clone(),
            candidate: promoted_name.to_owned(),
            parent: None,
            weights,
            base_license: base_license.clone(),
            terms,
            distribution,
            created_at,
            record: json!({ "id": id, "run": release.run, "stage": release.stage,
                            "release": release.record, "candidate": candidate,
                            "base_license": base_license }),
            evaluation: json!({ "release": id, "candidates": judged }),
            card: CardEvidence {
                training,
                datasets,
                evaluation,
            },
            id,
        })
    }
}

/// How a factory candidate was trained, as model-card lines.
fn factory_training_lines(method: &str, trainer: &str, seed: u64, params: &Value) -> Vec<String> {
    let mut lines = vec![
        format!("- method: {method}"),
        format!("- trainer: {trainer}"),
        format!("- seed: {seed}"),
    ];
    if let Some(params) = params.as_object() {
        lines.extend(params.iter().map(|(k, v)| format!("- {k}: {v}")));
    }
    lines
}

/// A factory release's evaluations of its promoted candidate (entries of
/// its `release.json`), as model-card lines; a difference the run did not
/// measure is said to be unmeasured.
fn evaluation_lines(judged: &[&Value]) -> Vec<String> {
    let mut evaluation = Vec::new();
    for entry in judged {
        let difference = entry["difference"]
            .as_f64()
            .map_or_else(|| "unmeasured".to_owned(), |d| d.to_string());
        evaluation.push(format!(
            "- {} evaluation: {}, difference {difference}",
            entry["purpose"].as_str().unwrap_or("an"),
            entry["decision"].as_str().unwrap_or("undecided"),
        ));
        if let Some(gates) = entry["gates"].as_object() {
            for (purpose, state) in gates {
                let why = entry["gate_reasons"][purpose].as_str().unwrap_or_default();
                evaluation.push(format!(
                    "- {purpose}: {} ({why})",
                    state.as_str().unwrap_or("missing")
                ));
            }
        }
    }
    evaluation
}

/// The checks of a gate, as `name: verdict (reason)` lines with what they
/// measured, from the gate's serialized form.
fn gate_checks(value: &Value, name: &str, out: &mut Vec<String>) {
    let Some(map) = value.as_object() else {
        return;
    };
    if let Some(passed) = map.get("passed").and_then(Value::as_bool) {
        if map.contains_key("measured") || map.contains_key("reason") {
            let verdict = match (passed, map.get("measured")) {
                (_, Some(Value::Null)) | (_, None) => "unmeasured",
                (true, _) => "passed",
                (false, _) => "failed",
            };
            let mut line = format!("- {name}: {verdict}");
            if let Some(reason) = map.get("reason").and_then(Value::as_str) {
                line.push_str(&format!(" ({reason})"));
            }
            if let Some(measured) = map.get("measured").filter(|m| !m.is_null()) {
                line.push_str(&format!("; measured `{measured}`"));
            }
            out.push(line);
            return;
        }
    }
    for (key, child) in map {
        let path = if name.is_empty() {
            key.clone()
        } else {
            format!("{name}.{key}")
        };
        gate_checks(child, &path, out);
    }
}

/// The model a model reference names (`brain:Qwen/Qwen3-4B` names
/// `Qwen/Qwen3-4B`).
fn model_of(reference: &str) -> String {
    reference
        .split_once(':')
        .map_or(reference, |(_, model)| model)
        .to_owned()
}

/// Whether `wanted` names a run's release rather than one of the release
/// store's: an existing directory under `working_dir`, or `RUN#STAGE`.
fn names_a_run(working_dir: &Path, wanted: &str) -> bool {
    wanted.contains('#') || working_dir.join(wanted).is_dir()
}

/// The release `wanted` names (see the module documentation).
///
/// # Errors
/// None or several of the store's releases match; the run has no release
/// of a promoted candidate; the store's release is a single-file
/// checkpoint.
pub fn named(ctx: &Context, wanted: &str) -> Result<ModelRelease, OrchestratorError> {
    let working_dir = &ctx.config().working_dir;
    if names_a_run(working_dir, wanted) {
        let read = promoted(working_dir, wanted, &splinter_factory::builtins::registry())
            .map_err(refused)?;
        // The run records no licence of its base: it is read from the
        // base's own metadata in the model store, and recorded with the
        // release as it leaves.
        // A full candidate's licence is its base's: the one it was trained from.
        let base_model = match read.checkpoint() {
            Some(_) => model_of(&read.candidate.base),
            None => read.base().model.clone(),
        };
        let base = splinter_orchestrator::model_ref::checkpoint_path(ctx.config(), &base_model);
        let licence = splinter_model::licence::checkpoint_licence(&base);
        return ModelRelease::from_run(&read, licence);
    }
    ModelRelease::from_store(&super::standalone::named_release(ctx, wanted)?)
}
