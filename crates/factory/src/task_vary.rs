// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements task generation that turns one hand-written
// agent task into many checked variants a person reviews before use, for its
// clients. If your team needs expertise in building transfer and training
// task sets for agents, you can procure our services by sending an email to
// info@swedishembedded.com.

//! The recipe of variants of one task, so that no recipe is written by hand
//! to vary it: an `agent` stage shows the author model the task (its
//! manifest, or its Harbor folder's files) and asks for variants that
//! practise the same procedure with other instructions and other values
//! (`std:prompts/vary-task@1.md`, replies held to
//! `std:schemas/variants@1.json`); `practice.propose` keeps each variant
//! that passes its shape checks and does not quote its answer as a task
//! manifest, graded by its expected files, its reference writing them.
//!
//! The variants are not tasks of the project yet: the product of the
//! [`VARIANTS_STAGE`] stage is proposed ([`crate::task_proposals`]) and each
//! variant inspected, then admitted or rejected.

use crate::task_run::{map, value, yaml};

/// The stage whose product holds the variants.
pub const VARIANTS_STAGE: &str = "variants";

/// The stage that asks the author.
pub const PROPOSE_STAGE: &str = "proposed";

/// The name a generated recipe of variants carries.
pub const RECIPE_NAME: &str = "tasks-vary";

/// The instruction the author is given unless another is named.
pub const DEFAULT_PROMPT: &str = "std:prompts/vary-task@1.md";

/// The schema the author's reply is held to.
pub const SCHEMA: &str = "std:schemas/variants@1.json";

/// The model role the author plays.
pub const AUTHOR_ROLE: &str = "author";

/// Output tokens the author may spend on one reply.
pub const MAX_OUTPUT_TOKENS: u64 = 16_000;

/// How long the author's call may take, every correction included.
pub const DEADLINE_SECONDS: u64 = 900;

/// Variants of one task.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TaskVariants {
    /// The task as the author is shown it: its manifest file or Harbor task
    /// folder, relative to the project.
    pub task: String,
    /// The author model's reference (`brain:Qwen/Qwen3-8B`).
    pub author: String,
    /// The environment file every variant runs in, relative to the project.
    pub environment: String,
    /// The family the variants are of: the task's own, so a split keeps a
    /// task and its variants on one side.
    pub family: String,
    /// The instruction file the author is given.
    pub prompt: String,
}

impl TaskVariants {
    /// The recipe.
    #[must_use]
    pub fn recipe(&self) -> String {
        let propose = map(vec![
            ("id", value(PROPOSE_STAGE)),
            ("uses", value("agent")),
            ("inputs", map(vec![("input", value("$inputs.task"))])),
            (
                "with",
                map(vec![
                    ("instruction", value(&self.prompt)),
                    ("output_schema", value(SCHEMA)),
                    ("model", value(AUTHOR_ROLE)),
                    ("max_output_tokens", value(MAX_OUTPUT_TOKENS)),
                    ("deadline_seconds", value(DEADLINE_SECONDS)),
                ]),
            ),
        ]);
        let made = map(vec![
            ("id", value(VARIANTS_STAGE)),
            ("uses", value("practice.propose")),
            (
                "inputs",
                map(vec![(
                    "proposals",
                    value(vec![format!("$stages.{PROPOSE_STAGE}.output")]),
                )]),
            ),
            (
                "with",
                map(vec![
                    ("environment", value(&self.environment)),
                    ("family", value(&self.family)),
                ]),
            ),
        ]);
        yaml(&map(vec![
            ("schema", value("splinter.recipe/v2")),
            ("name", value(RECIPE_NAME)),
            (
                "inputs",
                map(vec![(
                    "task",
                    map(vec![("kind", value("files")), ("path", value(&self.task))]),
                )]),
            ),
            ("models", map(vec![(AUTHOR_ROLE, value(&self.author))])),
            ("stages", serde_yaml::Value::Sequence(vec![propose, made])),
            (
                "outputs",
                map(vec![(
                    "tasks",
                    value(format!("$stages.{VARIANTS_STAGE}.tasks")),
                )]),
            ),
        ]))
    }
}
