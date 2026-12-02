// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements continual-learning loops whose generations
// are one recipe, for its clients. If your team needs expertise in training
// successive model generations, you can procure our services by sending an
// email to info@swedishembedded.com.

//! What a stage waits for without consuming: the stages its `after` names,
//! and the champions of a run's own release stages (`champion:.#STAGE`),
//! which every stage served one waits for, the release stage being above it.

use std::collections::BTreeMap;

use splinter_core::factory::operation::ArtifactKind;

use splinter_core::factory::operation::plain_name;

use super::{Compiler, Scope, StageSpec};
use crate::recipe::ModelRef;

impl Compiler<'_> {
    /// The compiled ids of the stages `stage` names in `after` (a subrecipe's
    /// are all its stages), those a false `when:` left out excepted, each
    /// once, in the order named; a name that is no stage above it is a
    /// problem.
    pub(super) fn waited_for(
        &mut self,
        id: &str,
        stage: &StageSpec,
        scope: &Scope<'_>,
    ) -> Vec<String> {
        let mut waited: Vec<String> = Vec::new();
        for name in &stage.after {
            let other = format!("{}{name}", scope.prefix);
            if self.left_out.contains(&other) {
                continue;
            }
            if other != id && plain_name(name) && self.ports.contains_key(&other) {
                // A subrecipe that expanded into no stage leaves nothing to wait for.
                for compiled in self.compiled_stages_of(&other) {
                    if !waited.contains(&compiled) {
                        waited.push(compiled);
                    }
                }
            } else {
                self.problems.push(format!(
                    "stage {id}: after: {name:?} is not a stage above this one in its recipe"
                ));
            }
        }
        waited
    }

    /// The compiled stages `other` stands for: itself, or, for a subrecipe
    /// stage (which expands into stages `other.*` and has no stage of its
    /// own), every stage it expanded into.
    fn compiled_stages_of(&self, other: &str) -> Vec<String> {
        let nested = format!("{other}.");
        self.stages
            .iter()
            .map(|s| s.id.as_str())
            .filter(|id| *id == other || id.starts_with(&nested))
            .map(str::to_owned)
            .collect()
    }

    /// Refuses a plan in which a stage depends on an id that is no compiled
    /// stage above it: the scheduler would never find it ready.
    pub(super) fn refuse_unknown_dependencies(&mut self) {
        let mut seen = std::collections::BTreeSet::new();
        for stage in &self.stages {
            for dependency in &stage.depends_on {
                if !seen.contains(dependency.as_str()) {
                    self.problems.push(format!(
                        "stage {}: depends on {dependency}, which is no stage above it",
                        stage.id
                    ));
                }
            }
            seen.insert(stage.id.as_str());
        }
    }

    /// Every stage served a champion of this run (`champion:.#STAGE`) made
    /// to wait for that release stage, which must be above it.
    pub(super) fn wait_for_champions(&mut self, models: &BTreeMap<String, ModelRef>) {
        for i in 0..self.stages.len() {
            for role in self.stages[i].models.clone() {
                let Some(release) = models.get(&role).and_then(crate::champion::in_run) else {
                    continue;
                };
                let id = self.stages[i].id.clone();
                let above = self.stages[..i].iter().any(|s| s.id == release);
                if !above {
                    self.problems.push(format!(
                        "stage {id}: model {role} is the champion of stage {release}, which is not above it"
                    ));
                    continue;
                }
                let releases = self
                    .ports
                    .get(release)
                    .is_some_and(|ports| ports.values().any(|k| *k == ArtifactKind::Release));
                if !releases {
                    self.problems.push(format!(
                        "stage {id}: model {role} is the champion of stage {release}, which makes no release"
                    ));
                    continue;
                }
                let stage = &mut self.stages[i];
                if !stage.depends_on.iter().any(|d| d == release) {
                    stage.depends_on.push(release.to_owned());
                    stage.depends_on.sort();
                }
            }
        }
    }
}
