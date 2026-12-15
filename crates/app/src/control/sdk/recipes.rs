// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements research workbenches that show what a
// recipe will do before a run carries it out, for its clients. If your team
// needs expertise in operating learning pipelines, you can procure our
// services by sending an email to info@swedishembedded.com.

//! The recipes a run starts from: listed, described, bound by a bindings
//! document and resolved as `validate` resolves them.

use std::path::{Path, PathBuf};

use splinter_sdk::factory::bindings::Bindings;
use splinter_sdk::factory::{binding_form, builtins, resolve_recipe, stdlib};
use splinter_sdk::factory::{plan::ExpandedStage, SetupError};
use splinter_sdk::project::Project;

use super::{SdkControl, RECIPES};
use crate::control::{Launch, Outcome, RecipeEntry};
use crate::sanitize::{clean, clean_line};

impl SdkControl {
    pub(super) fn recipes(&self) -> Result<Vec<RecipeEntry>, String> {
        let dir = self.root().join(RECIPES);
        let mut found = Vec::new();
        if dir.is_dir() {
            let entries = std::fs::read_dir(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
            for entry in entries.flatten() {
                let path = entry.path();
                let yaml = path.extension().is_some_and(|e| e == "yaml" || e == "yml");
                if !yaml || !path.is_file() {
                    continue;
                }
                let name = std::fs::read_to_string(&path)
                    .ok()
                    .and_then(|text| splinter_sdk::factory::graph::parse(&text).ok())
                    .map(|r| clean_line(&r.name));
                let file = entry.file_name().to_string_lossy().into_owned();
                found.push(RecipeEntry {
                    path: format!("{RECIPES}/{}", clean_line(&file)),
                    name,
                });
            }
        }
        found.sort_by(|a, b| a.path.cmp(&b.path));
        found.extend(stdlib::WORKFLOWS.iter().map(|(name, _)| RecipeEntry {
            path: format!("{}{name}", stdlib::PREFIX),
            name: None,
        }));
        Ok(found)
    }

    /// The text of `recipe`: a standard workflow, or a file of the project.
    pub(super) fn recipe_text(&self, recipe: &str) -> Result<String, String> {
        if let Some(name) = recipe.strip_prefix(stdlib::PREFIX) {
            return stdlib::workflow(name)
                .map(str::to_owned)
                .ok_or_else(|| format!("no standard workflow {}", clean_line(name)));
        }
        let path = self.inside(recipe)?;
        std::fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))
    }

    /// The project's default bindings document, or an empty one.
    pub(super) fn default_bindings(&self) -> String {
        Project::load(self.root())
            .ok()
            .and_then(|p| p.bindings)
            .and_then(|file| std::fs::read_to_string(file).ok())
            .unwrap_or_else(|| Bindings::default().to_document())
    }

    pub(super) fn describe(&self, recipe: &str) -> Outcome {
        let fields = self.recipe_text(recipe).and_then(|text| {
            binding_form::form(&text, &builtins::registry()).map_err(|e| clean_line(&e.to_string()))
        });
        Outcome::Described {
            recipe: recipe.to_owned(),
            fields: fields.map(|fields| fields.into_iter().map(cleaned_field).collect()),
            bindings: clean(&self.default_bindings()),
        }
    }

    pub(super) fn check(&self, recipe: &str, bindings: &str, generation: u64) -> Outcome {
        let (problems, plan) = match self.resolution(recipe, bindings) {
            Ok(resolution) => (
                Vec::new(),
                resolution
                    .resolved
                    .plan
                    .expanded()
                    .into_iter()
                    .map(cleaned_stage)
                    .collect(),
            ),
            Err(problems) => (problems.iter().map(|p| clean_line(p)).collect(), Vec::new()),
        };
        Outcome::Checked {
            generation,
            problems,
            plan,
        }
    }

    /// `recipe` bound by the document `bindings` and resolved as `validate`
    /// resolves it, or every problem.
    pub(super) fn resolution(
        &self,
        recipe: &str,
        bindings: &str,
    ) -> Result<splinter_sdk::factory::Resolution, Vec<String>> {
        let problems = |e: SetupError| match e {
            SetupError::Recipe(e) => e.0,
            other => vec![other.to_string()],
        };
        let bindings = Bindings::from_file(bindings).map_err(|e| e.0)?;
        if !recipe.starts_with(stdlib::PREFIX) {
            self.inside(recipe).map_err(|e| vec![e])?;
        }
        resolve_recipe(self.config(), Path::new(recipe), &bindings).map_err(problems)
    }

    /// Writes the bindings of `launch` where it asks, then resolves its
    /// recipe: what a run started from it carries out, and the seeds drawn.
    pub(super) fn prepared(
        &self,
        launch: &Launch,
    ) -> Result<(splinter_sdk::factory::Resolution, PathBuf), String> {
        let out = self.inside(&launch.out)?;
        let resolution = self
            .resolution(&launch.recipe, &launch.bindings)
            .map_err(|problems| problems.join("; "))?;
        if let Some(save) = &launch.save {
            let file = self.inside(save)?;
            if let Some(parent) = file.parent() {
                std::fs::create_dir_all(parent)
                    .map_err(|e| format!("{}: {e}", parent.display()))?;
            }
            std::fs::write(&file, &launch.bindings)
                .map_err(|e| format!("{}: {e}", file.display()))?;
        }
        Ok((resolution, out))
    }
}

/// `field` with every string it read from the recipe sanitised.
fn cleaned_field(mut field: binding_form::BindingField) -> binding_form::BindingField {
    field.name = clean_line(&field.name);
    field.type_name = clean_line(&field.type_name);
    field.description = field.description.map(|d| clean_line(&d));
    field.used_by = field.used_by.iter().map(|u| clean_line(u)).collect();
    field
}

/// `stage` with every name it read from the recipe sanitised; its
/// parameters are drawn as JSON, which escapes them.
fn cleaned_stage(mut stage: ExpandedStage) -> ExpandedStage {
    stage.key = clean_line(&stage.key);
    stage.operation = clean_line(&stage.operation);
    stage.after = stage.after.iter().map(|a| clean_line(a)).collect();
    stage.foreach = stage.foreach.map(|f| clean_line(&f));
    stage.inputs = stage
        .inputs
        .into_iter()
        .map(|(port, sources)| {
            (
                clean_line(&port),
                sources.iter().map(|s| clean_line(s)).collect(),
            )
        })
        .collect();
    stage
}
