// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements learning pipelines that take a model from a
// folder of documents to a measured, released candidate, for its clients. If
// your team needs expertise in teaching models what your documents say and
// proving that they learned it, you can procure our services by sending an
// email to info@swedishembedded.com.

//! The one workflow, `std:learning.documents@1`, run through the SDK: its
//! documents, three models and parameters bound as the command line binds
//! them, resolved on a machine's connections and carried out into a run
//! directory.

use std::path::Path;

use splinter_sdk::factory::{bindings_of, carry_out, resolve_recipe};
use splinter_sdk::Config;

use crate::report::{summarise, Summary};

/// The standard workflow of the sample.
const WORKFLOW: &str = "std:learning.documents@1";

/// What one run of the workflow came to.
#[derive(Debug)]
pub enum Outcome {
    /// The run completed, and made and measured what the summary says.
    Completed(Summary),
    /// The run started and stopped; what is committed stays, and running the
    /// same command on the same directory continues it.
    Failed(String),
    /// Something the run needs is not there: it was not started, and nothing
    /// is claimed.
    Missing(String),
}

/// What binds the workflow.
pub struct Binding<'a> {
    /// The directory of documents.
    pub documents: &'a Path,
    /// The three roles, each `ROLE=CONNECTION:NAME`.
    pub models: [String; 3],
    /// Parameters, each `NAME=VALUE`; a later one replaces an earlier of the
    /// same name.
    pub params: Vec<String>,
}

/// Runs the workflow bound by `binding` on `config`'s machine into `out`.
pub fn run(config: &Config, binding: &Binding<'_>, out: &Path) -> Outcome {
    let input = format!("documents={}", binding.documents.display());
    let bindings = match bindings_of(config, None, &[input], &binding.models, &binding.params) {
        Ok(bindings) => bindings,
        Err(why) => return Outcome::Missing(why.to_string()),
    };
    let resolution = match resolve_recipe(config, Path::new(WORKFLOW), &bindings) {
        Ok(resolution) => resolution,
        Err(why) => return Outcome::Missing(why.to_string()),
    };
    for (name, seed) in &resolution.drawn_seeds {
        eprintln!("no {name} given, using seed {seed} (pass --seed {seed} to reproduce)");
    }
    match carry_out(config, &resolution.resolved, out) {
        Ok(Ok(_)) => match summarise(out) {
            Ok(summary) => Outcome::Completed(summary),
            Err(why) => Outcome::Failed(format!("the run finished but cannot be read: {why:#}")),
        },
        Ok(Err(why)) => Outcome::Failed(why.to_string()),
        Err(why) => Outcome::Missing(why.to_string()),
    }
}
