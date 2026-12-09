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

use std::collections::{BTreeMap, BTreeSet};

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
    /// stage above it: the scheduler would never find it ready. A recipe
    /// already refused for what a stage binds (a stage a false `when:` left
    /// out, a port that is not there) is not refused a second time for the
    /// dependency that binding names.
    pub(super) fn refuse_unknown_dependencies(&mut self) {
        if !self.problems.is_empty() {
            return;
        }
        let refused = unordered(
            self.stages
                .iter()
                .map(|stage| (stage.id.as_str(), stage.depends_on.as_slice())),
        );
        self.problems
            .extend(refused.into_iter().map(|(id, dependency)| {
                format!("stage {id}: depends on {dependency}, which is no stage above it")
            }));
    }

    /// Every stage served a champion of this run (`champion:.#STAGE`) made
    /// to wait for that release stage, which must be above it.
    pub(super) fn wait_for_champions(&mut self, models: &BTreeMap<String, ModelRef>) {
        for i in 0..self.stages.len() {
            for role in self.stages[i].models.clone() {
                let Some(release) = models.get(&role).and_then(ModelRef::champion_in_run) else {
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

/// The dependencies, as (stage, dependency) pairs, that no stage above the
/// stage that names them has: an unknown id and a stage listed later alike,
/// which the scheduler would never find ready. `stages` is each stage's id
/// with the ids it depends on, in listed order.
pub(crate) fn unordered<'a>(
    stages: impl IntoIterator<Item = (&'a str, &'a [String])>,
) -> Vec<(&'a str, &'a str)> {
    let mut above = BTreeSet::new();
    let mut refused = Vec::new();
    for (id, depends_on) in stages {
        refused.extend(
            depends_on
                .iter()
                .map(String::as_str)
                .filter(|dependency| !above.contains(dependency))
                .map(|dependency| (id, dependency)),
        );
        above.insert(id);
    }
    refused
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;
    use crate::registry::Registry;

    fn compiled(id: &str, depends_on: &[&str]) -> super::super::CompiledStage {
        super::super::CompiledStage {
            id: id.into(),
            operation: "test.op".into(),
            revision: 1,
            inputs: BTreeMap::new(),
            params: json!({}),
            foreach: None,
            concurrency: 1,
            concurrency_stated: false,
            tolerate_failed_items: None,
            depends_on: depends_on.iter().map(|d| (*d).to_owned()).collect(),
            after: Vec::new(),
            models: Vec::new(),
        }
    }

    /// The problems the refusal states over `stages`, listed as given.
    fn refusals(stages: Vec<super::super::CompiledStage>, earlier: &[&str]) -> Vec<String> {
        let registry = Registry::default();
        let load = |_: &str| -> Result<String, String> { Err("no files".into()) };
        let mut compiler = Compiler {
            registry: &registry,
            load: &load,
            stages,
            ports: BTreeMap::new(),
            aliases: BTreeMap::new(),
            left_out: Default::default(),
            dropped: Default::default(),
            inputs: BTreeMap::new(),
            problems: earlier.iter().map(|p| (*p).to_owned()).collect(),
        };
        compiler.refuse_unknown_dependencies();
        compiler.problems
    }

    #[test]
    fn a_dependency_that_is_no_stage_above_the_stage_is_refused() {
        let ordered = vec![compiled("a", &[]), compiled("b", &["a"])];
        assert!(refusals(ordered, &[]).is_empty());

        let unknown = vec![compiled("a", &[]), compiled("b", &["ghost"])];
        assert_eq!(
            refusals(unknown, &[]),
            ["stage b: depends on ghost, which is no stage above it"]
        );

        let later = vec![compiled("a", &["b"]), compiled("b", &[])];
        assert_eq!(
            refusals(later, &[]),
            ["stage a: depends on b, which is no stage above it"]
        );
    }

    #[test]
    fn a_recipe_already_refused_is_not_refused_again_for_the_dependency_of_its_refusal() {
        let unknown = vec![compiled("a", &[]), compiled("b", &["ghost"])];
        let earlier = "stage b: files: stage ghost is left out (its `when:` is false)";
        assert_eq!(refusals(unknown, &[earlier]), [earlier]);
    }
}
