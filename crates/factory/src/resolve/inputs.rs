// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements reproducible experiments whose every input
// is pinned before work starts, for its clients. If your team needs
// expertise in reproducible machine-learning runs, you can procure our
// services by sending an email to info@swedishembedded.com.

//! The recipe inputs a run captures, pinned in the lock: a repository path
//! by the digest of what it holds, an input bound to host paths at
//! invocation (`input:NAME`) by the digest of the entries the run copies.

use splinter_core::factory::task::plain_relative;

use crate::external_input::lock_key;
use crate::graph::{self, CompiledPlan};
use crate::ops::names;
use crate::plan::PlannedStage;

use super::Reader;

/// The recipe inputs a computed stage reads (bound to a port or fanned out
/// over), each pinned in the lock by the digest of what the run copies.
pub(super) fn pin_inputs(stage: &PlannedStage, compiled: &CompiledPlan, reader: &mut Reader<'_>) {
    let named = stage.inputs.values().flatten().chain(stage.foreach.iter());
    for source in named {
        let graph::Source::Input(name) = source else {
            continue;
        };
        let Some(spec) = compiled.inputs.get(name) else {
            continue;
        };
        let Some(path) = &spec.path else {
            pin_bound(name, reader);
            continue;
        };
        if reader.files.contains_key(path) {
            continue;
        }
        if !plain_relative(path) {
            reader.problems.push(format!(
                "input {name}: {path:?} is not a plain path relative to the repository"
            ));
            continue;
        }
        match crate::tree::entry_digest(&reader.repository.join(path)) {
            Ok(digest) => {
                reader.files.insert(path.clone(), digest);
            }
            Err(e) => reader.problems.push(format!("input {name}: {e}")),
        }
    }
}

/// The input `name`, bound to host paths, pinned as `input:NAME`.
fn pin_bound(name: &str, reader: &mut Reader<'_>) {
    let key = lock_key(name);
    if reader.files.contains_key(&key) {
        return;
    }
    match reader.bound.pin(name, reader.repository) {
        Ok(pinned) => {
            if let Some(why) = sealed_reach(reader.repository, &pinned.paths) {
                reader.problems.push(format!("input {name}: {why}"));
                return;
            }
            reader.files.insert(key, pinned.digest);
            reader.external.insert(name.to_owned(), pinned.paths);
        }
        Err(why) => reader.problems.push(format!("input {name}: {why}")),
    }
}

/// Why host paths bound to an input may not be read: one of them is, holds
/// or lies within the task directory of a sealed final collection of the
/// repository's capabilities, whose tasks its examiner alone reads.
fn sealed_reach(repository: &std::path::Path, paths: &[std::path::PathBuf]) -> Option<String> {
    let canonical = |p: &std::path::Path| p.canonicalize().unwrap_or_else(|_| p.to_path_buf());
    for (capability, last) in crate::capability::final_collections(repository) {
        let Ok(sealed) = crate::collection::sealed_task_paths(repository, &last.collection) else {
            continue;
        };
        let sealed: Vec<std::path::PathBuf> = sealed
            .iter()
            .map(|p| canonical(p))
            .chain(std::iter::once(canonical(
                &repository.join(&last.collection),
            )))
            .collect();
        let reaches = paths
            .iter()
            .map(|p| canonical(p))
            .any(|p| sealed.iter().any(|s| p.starts_with(s) || s.starts_with(&p)));
        if reaches {
            return Some(format!(
                "it reaches the tasks of {}, the sealed final collection of capability {capability}; \
                 only its examiner reads them",
                last.collection
            ));
        }
    }
    None
}

/// Why `stage` cannot be given the inputs it is bound to: it reads a path
/// of the repository, and one of them is bound to host paths instead. A
/// `tasks.pin` is not among them: it reads a bound collection from the run's
/// own copy when it runs ([`crate::run::tasks`]).
pub(super) fn repository_reads(stage: &PlannedStage, compiled: &CompiledPlan) -> Option<String> {
    let port = match stage.operation.as_str() {
        names::IMPORT => "jobs",
        names::IMPORT_DATASET => "records",
        _ => return None,
    };
    stage
        .inputs_of(port)
        .into_iter()
        .find(|name| compiled.inputs.get(*name).is_some_and(|i| i.path.is_none()))
        .map(|name| {
            format!("reads {port} from the repository, and input {name} is bound to host paths")
        })
}
