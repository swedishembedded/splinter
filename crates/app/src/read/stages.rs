// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements read models over durable experiment
// records that never trust what they read, for its clients. If your team
// needs expertise in auditable machine-learning tooling, you can procure our
// services by sending an email to info@swedishembedded.com.

//! A run's stages from its records: its status, its manifest, its fork
//! record and its recipe's plan, each stage with its state and the origin of
//! its product.

use std::collections::BTreeMap;
use std::path::Path;

use splinter_sdk::factory::run::{
    self, ForkOrigin, RunManifest, FORK_FILE, RECIPE_FILE, RUN_MANIFEST,
};
use splinter_sdk::factory::view::TRIALS_FILE;
use splinter_sdk::query;

use super::confined;
use crate::model::{Origin, Stage, StageState};
use crate::sanitize::clean_line;

/// A run directory as the project names it: relative to the project root
/// when it is below it, as recorded otherwise.
pub(super) fn named(run: &Path, root: &Path) -> String {
    let root = root.canonicalize().unwrap_or_else(|_| root.to_path_buf());
    let run = run.canonicalize().unwrap_or_else(|_| run.to_path_buf());
    run.strip_prefix(&root)
        .map_or_else(|_| run.display().to_string(), |r| r.display().to_string())
}

/// The recipe's name, from the run's manifest or its recipe.
pub(super) fn recipe_name(dir: &Path) -> Option<String> {
    if let Some(manifest) = manifest(dir) {
        return Some(clean_line(&manifest.recipe));
    }
    let text = std::fs::read_to_string(dir.join(RECIPE_FILE)).ok()?;
    let value: serde_yaml::Value = serde_yaml::from_str(&text).ok()?;
    value.get("name")?.as_str().map(clean_line)
}

fn manifest(dir: &Path) -> Option<RunManifest> {
    let bytes = std::fs::read(dir.join(RUN_MANIFEST)).ok()?;
    serde_json::from_slice(&bytes).ok()
}

/// One stage of the recipe: its id, its operation and whether a person
/// plays it (`with: { interactive: true }`).
struct Planned {
    id: String,
    uses: String,
    interactive: bool,
}

/// The recipe's stages in order.
fn planned(dir: &Path) -> Vec<Planned> {
    let Ok(text) = std::fs::read_to_string(dir.join(RECIPE_FILE)) else {
        return Vec::new();
    };
    let Ok(value) = serde_yaml::from_str::<serde_yaml::Value>(&text) else {
        return Vec::new();
    };
    value
        .get("stages")
        .and_then(serde_yaml::Value::as_sequence)
        .map(|stages| {
            stages
                .iter()
                .filter_map(|s| {
                    let id = s.get("id")?.as_str()?;
                    let uses = s
                        .get("uses")
                        .and_then(serde_yaml::Value::as_str)
                        .unwrap_or("");
                    let interactive = s
                        .get("with")
                        .and_then(|w| w.get("interactive"))
                        .and_then(serde_yaml::Value::as_bool)
                        .unwrap_or(false);
                    Some(Planned {
                        id: id.to_owned(),
                        uses: uses.to_owned(),
                        interactive,
                    })
                })
                .collect()
        })
        .unwrap_or_default()
}

/// Every stage the run knows, recorded or planned, with its origin (a run a
/// product was forked from named as the project names it), read by a reader
/// on the host `host`; the manifest when the run has one; and where its
/// state was read from.
pub(super) fn stage_list(
    dir: &Path,
    root: &Path,
    host: &str,
) -> Result<(Vec<Stage>, Option<RunManifest>, run::ReadFrom), String> {
    let reading = run::read_run(dir, host, splinter_sdk::vocabulary::clock::unix_now())
        .map_err(|e| e.to_string())?;
    let (status, source) = (reading.stages, reading.source);
    let manifest = manifest(dir);
    let forked: Option<ForkOrigin> = std::fs::read(dir.join(FORK_FILE))
        .ok()
        .and_then(|b| serde_json::from_slice(&b).ok());
    let plan = planned(dir);
    let operations: BTreeMap<&str, &str> = plan
        .iter()
        .map(|p| (p.id.as_str(), p.uses.as_str()))
        .collect();
    let interactive = |key: &str| plan.iter().any(|p| p.id == key && p.interactive);
    let mut stages: Vec<Stage> = status
        .into_iter()
        .map(|s| {
            let entry = manifest
                .as_ref()
                .and_then(|m| m.stages.iter().find(|e| e.key == s.key));
            let halted = manifest
                .as_ref()
                .and_then(|m| m.halted.iter().find(|h| h.stage == s.key));
            let fork_source = forked.as_ref().and_then(|f| {
                f.products
                    .iter()
                    .find(|p| {
                        entry.is_some_and(|e| e.stage == p.stage)
                            || (entry.is_none() && p.name == s.key)
                    })
                    .map(|p| named(&p.source, root))
            });
            let origin = match (&s.product, halted, fork_source, entry) {
                (_, Some(h), _, _) => Origin::Halted(clean_line(&h.reason)),
                (None, ..) => Origin::None,
                (Some(_), None, Some(source), _) => Origin::Forked(clean_line(&source)),
                (Some(_), None, None, Some(e)) if e.computed => Origin::Computed,
                (Some(_), None, None, Some(_)) => Origin::Reused,
                (Some(_), None, None, None) => Origin::Unknown,
            };
            let state = match s.state.as_str() {
                "completed" => StageState::Completed,
                "running" => StageState::Running,
                "failed" => StageState::Failed,
                "pending" => StageState::Waiting,
                other => StageState::Other(clean_line(other)),
            };
            let operation = entry
                .map(|e| e.operation.clone())
                .or_else(|| operations.get(s.key.as_str()).map(|o| (*o).to_owned()))
                .filter(|o| !o.is_empty())
                .map(|o| clean_line(&o));
            let has_trials =
                confined(&s.key).is_some_and(|k| dir.join(k).join(TRIALS_FILE).is_file());
            let sealed = query::is_sealed(dir, &s.key);
            Stage {
                interactive: interactive(&s.key),
                sealed,
                key: clean_line(&s.key),
                operation,
                state,
                origin,
                product: s.product.map(|d| d.hex().chars().take(12).collect()),
                error: s.error.map(|e| clean_line(&e)),
                slots: s
                    .slots
                    .into_iter()
                    .map(|(k, n)| (clean_line(&k), n))
                    .collect(),
                has_trials,
            }
        })
        .collect();
    // A stage's own parts (`eval/_arms/baseline`) are not in the manifest:
    // their product came from where their stage's did.
    let roots: BTreeMap<String, Origin> = stages
        .iter()
        .filter(|s| !s.key.contains('/'))
        .map(|s| (s.key.clone(), s.origin.clone()))
        .collect();
    for stage in &mut stages {
        if let (Origin::Unknown, Some((root, _))) = (&stage.origin, stage.key.split_once('/')) {
            if let Some(origin) = roots.get(root) {
                stage.origin = origin.clone();
            }
        }
    }
    for Planned {
        id,
        uses,
        interactive,
    } in &plan
    {
        if !stages.iter().any(|s| &s.key == id) {
            stages.push(Stage {
                key: clean_line(id),
                operation: (!uses.is_empty()).then(|| clean_line(uses)),
                interactive: *interactive,
                sealed: false,
                state: StageState::Waiting,
                origin: Origin::None,
                product: None,
                error: None,
                slots: Vec::new(),
                has_trials: false,
            });
        }
    }
    // Plan order, each stage's parts after it.
    let rank = |key: &str| {
        let root = key.split_once('/').map_or(key, |(r, _)| r);
        plan.iter().position(|p| p.id == root).unwrap_or(plan.len())
    };
    stages.sort_by(|a, b| (rank(&a.key), &a.key).cmp(&(rank(&b.key), &b.key)));
    Ok((stages, manifest, source))
}
