// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements environment generators with trustworthy
// verifiers for reinforcement learning, for its clients. If your team needs
// expertise in procedural environments for agent training, you can procure
// our services by sending an email to info@swedishembedded.com.

//! The environment plugins, in the order the factory builds them.
//!
//! | Plugin | Skill | Oracle |
//! |---|---|---|
//! | [`PROGRAM_OUTPUT_LUA`], [`PROGRAM_OUTPUT_PYTHON`] | predict what a program prints | the interpreter |
//! | [`DB_WORKFLOW`] | complete a workflow through tools over a database | the final database state, diffed against the expected state |
//! | [`REPOSITORY_BUGS`] | fix injected faults in a small embedded library | a hidden test suite, with a canary |
//! | [`REPOSITORY_MUTANTS`] | fix faults mutated into real projects with their own suites | the project's whole suite with hidden tests, with a canary |
//! | [`FIRMWARE_EMULATOR`] | fix faults in a Cortex-M33 firmware library | the emulator's console output against a reference model, on hidden inputs |
//! | [`DOCUMENT_QUESTIONS`] | answer questions a document grounds without it | a number computed from, or a value stated by, the document |
//! | [`CONTEXTUAL_BANDIT`] | choose the action a context calls for, from rewards alone | a reward table known for every action |
//!
//! The contextual bandit is not among [`builtin`]'s: it validates learning
//! methods against exact expectations, and admission rightly refuses it as a
//! campaign environment, since its few answers are guessable by design.

pub mod contextual_bandit;
mod db_tools;
pub mod db_workflow;
pub mod document_questions;
pub mod firmware_emulator;
pub mod program_output;
pub mod repository_bugs;
pub mod repository_mutants;

use std::path::PathBuf;

use super::host::Host;
use super::plugin::Plugin;

/// How a skill is routed to a plugin: the words in it that call for the
/// plugin, and what the classification says of it. Each plugin states its
/// own, beside its generator; [`ROUTES`] orders them.
#[derive(Debug)]
pub struct Route {
    /// The plugin a matching skill is built by.
    pub plugin: &'static str,
    /// A word and another plugin built instead when the skill or the
    /// constraints mention that word (a language the plugin comes in).
    pub variant: Option<(&'static str, &'static str)>,
    /// Words (or stems) of a skill that call for the plugin.
    pub words: &'static [&'static str],
    /// Whether the plugin builds from the objective's sources, so it is
    /// chosen only when a source is given.
    pub needs_sources: bool,
    /// The kind of skill, as the reason names it.
    pub skill: &'static str,
    /// What establishes the reward, as the reason says it.
    pub oracle: &'static str,
    /// The plugin built instead when this one is not available.
    pub stand_in: Option<&'static str>,
}

/// The plugins' routes, in the order a skill is tried against them: the
/// first whose words the skill mentions builds it.
pub const ROUTES: [&Route; 5] = [
    &firmware_emulator::ROUTE,
    &repository_mutants::ROUTE,
    &db_workflow::ROUTE,
    &document_questions::ROUTE,
    &program_output::ROUTE,
];

/// The route of the plugin `id`; `None` for a plugin no skill is routed to.
#[must_use]
pub fn route(id: &str) -> Option<&'static Route> {
    ROUTES
        .into_iter()
        .find(|r| r.plugin == id || r.variant.is_some_and(|(_, other)| other == id))
}

/// Predict the output of Lua 5.1 programs.
pub const PROGRAM_OUTPUT_LUA: &str = "program-output-lua";
/// Predict the output of Python 3 programs.
pub const PROGRAM_OUTPUT_PYTHON: &str = "program-output-python";
/// Tool-use workflows over a database, graded by final-state diff.
pub const DB_WORKFLOW: &str = "db-workflow";
/// Repository bug-fixing, graded by the project's tests.
pub const REPOSITORY_BUGS: &str = "repository-bugs";
/// Repository bug-fixing on real projects with their own suites.
pub const REPOSITORY_MUTANTS: &str = "repository-mutants";
/// Firmware tasks graded by the emulator.
pub const FIRMWARE_EMULATOR: &str = "firmware-emulator";
/// Questions about a document, graded against its text.
pub const DOCUMENT_QUESTIONS: &str = "document-questions";
/// A finite contextual bandit with a known reward for every action.
pub const CONTEXTUAL_BANDIT: &str = "contextual-bandit";

/// Where the plugins that read material from disk find it.
#[derive(Clone, Debug, Default)]
pub struct Locations {
    /// The directory of repositories with their suites (`tasks/`): a
    /// `catalog.toml` and one directory per repository.
    pub repositories: Option<PathBuf>,
    /// The emulator's binary (`vemu`), run as a command and never modified.
    pub emulator: Option<PathBuf>,
    /// A directory of documents (Markdown or text) to compile questions from.
    pub documents: Option<PathBuf>,
}

/// The plugins this build can generate with, without any that need material
/// from disk.
#[must_use]
pub fn builtin() -> Vec<Box<dyn Plugin>> {
    builtin_with(&Locations::default(), &Host::default())
}

/// The plugins this build can generate with, including those whose material
/// `locations` names.
#[must_use]
pub fn builtin_with(locations: &Locations, host: &Host) -> Vec<Box<dyn Plugin>> {
    let mut plugins: Vec<Box<dyn Plugin>> = vec![
        Box::new(program_output::ProgramOutput::lua()),
        Box::new(program_output::ProgramOutput::python()),
        Box::new(db_workflow::DbWorkflow::new()),
        Box::new(repository_bugs::RepositoryBugs::new()),
    ];
    if let Some(emulator) = &locations.emulator {
        let host = host
            .clone()
            .with_variable("VEMU", &emulator.display().to_string());
        plugins.push(Box::new(firmware_emulator::FirmwareEmulator::new(host)));
    }
    if let Some(documents) = &locations.documents {
        plugins.push(Box::new(document_questions::DocumentQuestions::new(
            documents,
        )));
    }
    if let Some(root) = &locations.repositories {
        plugins.push(Box::new(repository_mutants::RepositoryMutants::new(
            root,
            host.clone(),
        )));
    }
    plugins
}
