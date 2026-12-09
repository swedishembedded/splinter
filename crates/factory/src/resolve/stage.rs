// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements reproducible experiments whose every input
// is pinned before work starts, for its clients. If your team needs
// expertise in reproducible machine-learning runs, you can procure our
// services by sending an email to info@swedishembedded.com.

//! One stage as resolving checks it: what a built-in operation's own check
//! may read and report, so each operation states its checks beside its
//! implementation while resolving keeps the lock and the problems.

use std::path::Path;

use crate::collection::LoadedCollection;
use crate::eval_plan::EvalPlan;
use crate::graph::CompiledPlan;
use crate::plan::PlannedStage;

use super::{inputs, Found, Reader};

/// A stage being checked once the files it names can be read. Every file it
/// reads is pinned in the lock; every problem it reports names the stage.
pub(crate) struct StageCheck<'a, 'r> {
    /// The stage.
    pub(crate) stage: &'a PlannedStage,
    /// The recipe it is a stage of.
    pub(crate) compiled: &'a CompiledPlan,
    reader: &'a mut Reader<'r>,
    found: &'a mut Found,
}

impl<'a, 'r> StageCheck<'a, 'r> {
    pub(super) fn new(
        stage: &'a PlannedStage,
        compiled: &'a CompiledPlan,
        reader: &'a mut Reader<'r>,
        found: &'a mut Found,
    ) -> Self {
        Self {
            stage,
            compiled,
            reader,
            found,
        }
    }

    /// Report `text` as a problem of the stage.
    pub(crate) fn problem(&mut self, text: &str) {
        self.reader
            .problems
            .push(format!("stage {}: {text}", self.stage.key));
    }

    /// Report each of `problems` as a problem of the file `file`.
    pub(crate) fn file_problems(&mut self, file: &str, problems: Vec<String>) {
        self.reader
            .problems
            .extend(problems.into_iter().map(|p| format!("{file}: {p}")));
    }

    /// The repository every path is relative to.
    pub(crate) fn repository(&self) -> &Path {
        self.reader.repository
    }

    /// The text of the file `relative`, pinned; none (and a problem) when
    /// it cannot be read.
    pub(crate) fn read(&mut self, relative: &str) -> Option<String> {
        self.reader.read(relative)
    }

    /// Pin the Harbor job directory `relative` by the digest of its tree.
    pub(crate) fn harbor_job(&mut self, relative: &str) {
        self.reader.harbor_job(relative);
    }

    /// Read and check the environment file `path`, once per resolution.
    pub(crate) fn environment(&mut self, path: &str) {
        self.reader.environment(path, &mut self.found.environments);
    }

    /// The task collection of the file `path`, read and pinned.
    pub(crate) fn collection(&mut self, path: &str) -> Option<LoadedCollection> {
        self.reader.collection(path)
    }

    /// Pin the recipe inputs the stage reads.
    pub(crate) fn pin_inputs(&mut self) {
        inputs::pin_inputs(self.stage, self.compiled, self.reader);
    }

    /// The tasks the `tasks.pin` stage `key` pins, once resolving read them.
    pub(crate) fn pinned(&self, key: &str) -> Option<&LoadedCollection> {
        self.found.collections.get(key)
    }

    /// Record `loaded` as the tasks this stage pins.
    pub(crate) fn pin(&mut self, loaded: LoadedCollection) {
        self.found
            .collections
            .insert(self.stage.key.clone(), loaded);
    }

    /// The evaluation plan of the file `path`, once resolving read it.
    pub(crate) fn eval_plan(&self, path: &str) -> Option<&EvalPlan> {
        self.found.eval_plans.get(path).map(|(plan, _)| plan)
    }

    /// Record the evaluation plan of the file `path`, with the tasks of
    /// its collection when it names one.
    pub(crate) fn keep_eval_plan(
        &mut self,
        path: &str,
        plan: EvalPlan,
        tasks: Option<LoadedCollection>,
    ) {
        self.found.eval_plans.insert(path.to_owned(), (plan, tasks));
    }
}
