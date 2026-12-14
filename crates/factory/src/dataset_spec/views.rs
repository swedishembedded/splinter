// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements reproducible training datasets curated
// across many agent runs, each snapshot immutable and checked before it is
// trusted, for its clients. If your team needs expertise in building
// auditable preference and feedback data from agent trajectories, you can
// procure our services by sending an email to info@swedishembedded.com.

//! The sources a specification of another objective than `sft` gives its
//! objective's own view (`dataset.project`'s, the function a run's dataset
//! stage calls): every trial of the source stages, screened as an SFT
//! dataset screens them (the slots named, the tasks admitted, the curation
//! policy's acceptance, the review file's rejections), each stage under
//! the name its records give it (`RUN/STAGE`), so a preference pair may be
//! made of attempts of one task in two runs.

use std::path::Path;

use super::gather::Gathered;
use super::SpecError;
use crate::run::corpus::Source;
use crate::run::dataset::screen::{outside_tasks, refused_by_people};
use crate::run::dataset::sft::rejected_in_review;
use crate::run::dataset::views::ViewSources;
use crate::run::dataset::Excluded;
use crate::training::Trainer;
use crate::view::read_trials;

impl Gathered {
    /// The sources the objective's view takes, read from the source runs'
    /// stages and screened; what the screening left out goes with them.
    pub(super) fn view_sources<'a>(
        &self,
        repository: &Path,
        trainer: Option<&'a dyn Trainer>,
        group_of: &'a dyn Fn(&str) -> String,
    ) -> Result<ViewSources<'a>, SpecError> {
        let rejected = rejected_in_review(repository, &self.dataset).map_err(SpecError::one)?;
        let curated = self.curated.as_ref().map(|(c, _)| c);
        let (mut attempts, mut digests, mut excluded) = (Vec::new(), Vec::new(), Vec::new());
        for run in &self.runs {
            for stage in &run.stages {
                let view = run.dir.join(&stage.stage);
                let mut kept = Vec::new();
                for trial in read_trials(&view).map_err(|e| SpecError::one(e.to_string()))? {
                    let trial = trial.map_err(|e| SpecError::one(e.to_string()))?;
                    let slot = trial.slot.to_string();
                    if stage.slots.as_ref().is_some_and(|s| !s.contains(&slot)) {
                        continue;
                    }
                    let refused = outside_tasks(&trial, self.tasks.as_ref())
                        .or_else(|| refused_by_people(&trial, &stage.stage, curated, &rejected));
                    match refused {
                        Some((reason, detail)) => excluded.push(Excluded {
                            pass: stage.pass.clone(),
                            slot,
                            task: trial.task.clone(),
                            reason,
                            detail,
                        }),
                        None => kept.push(trial),
                    }
                }
                let tasks = run
                    .resolved
                    .plan
                    .stage(&stage.stage)
                    .and_then(|s| s.source("tasks"))
                    .map(|pin| run.dir.join(pin));
                digests.push(stage.digest.clone());
                attempts.push(Source {
                    name: stage.pass.clone(),
                    view,
                    trials: kept,
                    tasks,
                });
            }
        }
        Ok(ViewSources {
            attempts,
            answers: Vec::new(),
            digests,
            excluded,
            trainer: trainer.filter(|_| self.dataset.max_block.is_some()),
            group_of,
        })
    }
}
