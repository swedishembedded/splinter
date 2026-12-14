// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements pinned, verifiable task collections for
// agent training and evaluation for its clients. If your team needs
// expertise in benchmark task design, you can procure our services by
// sending an email to info@swedishembedded.com.

//! The tasks stage: the selected tasks copied into the run, so every later
//! stage (and every worker) reads the run's copy, never the repository.
//!
//! Its product holds `collection.json` and each task's directory at its id.

use serde_json::json;
use splinter_core::digest::digest_of;
use splinter_core::factory::identity::StageIdentity;
use splinter_store::factory::products::Staging;

use super::{stage_error, write_json, Factory, RunError};
use crate::collection::LoadedCollection;
use crate::describe::Describing;
use crate::graph::Source;
use crate::ops::PinParams;
use crate::plan::PlannedStage;
use crate::resolve::StageCheck;
use crate::tree::link_tree;
use crate::view::COLLECTION_FILE;

/// The operation's stage, as the controller and resolving carry it out.
pub(crate) const STAGE: super::BuiltIn = super::BuiltIn {
    check: Some(check),
    describe: Some(describe),
    identity,
    produce,
    records_revisions: false,
};

pub(crate) fn identity(
    factory: &Factory<'_>,
    stage: &PlannedStage,
) -> Result<StageIdentity, RunError> {
    let loaded = collection(factory, stage)?;
    Ok(factory.identity_of(
        &stage.versioned_operation(),
        &stage.key,
        json!({ "collection": digest_of(&loaded.collection) }),
        Vec::new(),
        "",
        None,
    ))
}

fn collection<'r>(
    factory: &'r Factory<'_>,
    stage: &PlannedStage,
) -> Result<&'r LoadedCollection, RunError> {
    factory
        .collection(&stage.key)
        .ok_or_else(|| stage_error(&stage.key, "its collection was not resolved"))
}

/// The collection a stage produced, or one bound at invocation, as the pin
/// `stage` reads it: every task below the producing stage's view, or below
/// the run's pinned copy of the input (`_inputs/NAME/files`), of the pin's
/// split. Reading the copy, never the host path, keeps a resumed run on what
/// it pinned even when the host folders have changed or gone.
///
/// # Errors
/// The pin is bound to neither, or the product holds no such task.
pub(crate) fn produced_collection(
    factory: &Factory<'_>,
    stage: &PlannedStage,
) -> Result<LoadedCollection, RunError> {
    let (root, source) = match stage.input("collection") {
        Some(name) => {
            let (view, _) = super::compute::product_of(factory, &Source::Input(name.to_owned()))?;
            (
                bound_root(&view.join("files"), name, &stage.key)?,
                format!("input {name}"),
            )
        }
        None => {
            let source = stage
                .source("collection")
                .ok_or_else(|| stage_error(&stage.key, "its collection was not resolved"))?;
            factory.product(source)?;
            (factory.view(source), source.to_owned())
        }
    };
    let params: crate::ops::PinParams = stage.params().map_err(|e| stage_error(&stage.key, e))?;
    let mut loaded =
        crate::collection::scan(&factory.resolved.repository, &root, stage.key.clone(), &[])
            .map_err(|e| stage_error(&stage.key, e))?;
    if let Some(id) = params
        .ids
        .iter()
        .find(|id| loaded.collection.task(id).is_none())
    {
        return Err(stage_error(
            &stage.key,
            format!("{source} produced no task {id}"),
        ));
    }
    loaded
        .collection
        .tasks
        .retain(|t| params.selects(&t.id, t.split.as_deref()));
    if loaded.collection.tasks.is_empty() {
        return Err(stage_error(
            &stage.key,
            format!("{source} produced no task of {}", params.selection()),
        ));
    }
    Ok(loaded)
}

/// The root of a collection bound to the input `name`, whose copy holds one
/// entry per bound path: the one directory bound, whose children are the
/// collection's splits as a repository collection's root's are.
fn bound_root(
    files: &std::path::Path,
    name: &str,
    stage: &str,
) -> Result<std::path::PathBuf, RunError> {
    let entries: Vec<std::path::PathBuf> = std::fs::read_dir(files)
        .map_err(|e| stage_error(stage, format!("input {name}: {e}")))?
        .map(|entry| entry.map(|e| e.path()))
        .collect::<Result<_, _>>()
        .map_err(|e| stage_error(stage, format!("input {name}: {e}")))?;
    match entries.as_slice() {
        [one] if one.is_dir() => Ok(one.clone()),
        _ => Err(stage_error(
            stage,
            format!(
                "input {name} binds {} paths; a collection is one directory of task folders, its splits its children",
                entries.len()
            ),
        )),
    }
}

pub(crate) fn produce(
    factory: &Factory<'_>,
    stage: &PlannedStage,
    _identity: &StageIdentity,
    staging: &Staging,
) -> Result<(), RunError> {
    let loaded = collection(factory, stage)?;
    for task in &loaded.collection.tasks {
        link_tree(&loaded.dir(&task.id), &staging.path().join(&task.id))?;
    }
    write_json(&staging.path().join(COLLECTION_FILE), &loaded.collection)
}

/// Resolving's checks of the stage: a holdout that leaves tasks on both
/// sides, and a collection, read and pinned, that holds tasks of the
/// selection. A collection a stage produces is read when the pin runs.
pub(crate) fn check(c: &mut StageCheck<'_, '_>) {
    let (stage, compiled) = (c.stage, c.compiled);
    let Ok(params) = stage.params::<PinParams>() else {
        return;
    };
    if let Some(holdout) = &params.holdout {
        if !(1..=99).contains(&holdout.percent) {
            c.problem(&format!(
                "a holdout of {} percent keeps every task on one side; name 1 to 99",
                holdout.percent
            ));
        }
    }
    let Some(input) = stage.input("collection") else {
        return;
    };
    let Some(path) = compiled.inputs.get(input).and_then(|i| i.path.clone()) else {
        // A collection bound at invocation is pinned by its digest now and
        // read from the run's copy when the pin runs.
        c.pin_inputs();
        return;
    };
    let Some(mut loaded) = c.collection(&path) else {
        return;
    };
    for id in &params.ids {
        if loaded.collection.task(id).is_none() {
            c.problem(&format!("{path} has no task {id}"));
        }
    }
    loaded
        .collection
        .tasks
        .retain(|t| params.selects(&t.id, t.split.as_deref()));
    if loaded.collection.tasks.is_empty() {
        c.problem(&format!("{path} has no task of {}", params.selection()));
    }
    c.pin(loaded);
}

/// How many tasks of which file it pins, or which stage makes them.
pub(crate) fn describe(stage: &PlannedStage, d: &Describing<'_>) -> String {
    if let Some(loaded) = d.collection(&stage.key) {
        let file = d.located(stage.input("collection"));
        return format!("pin {} tasks of {file}", loaded.collection.tasks.len());
    }
    let selection = stage
        .params::<PinParams>()
        .map_or_else(|_| String::new(), |p| format!(" of {}", p.selection()));
    format!(
        "pin the tasks{selection} that stage {} makes",
        stage.source("collection").unwrap_or("?")
    )
}
