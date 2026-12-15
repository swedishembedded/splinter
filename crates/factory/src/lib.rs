// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements learning factories that take a model from
// agent rollouts to an evaluated, released candidate, for its clients. If
// your team needs expertise in model fine-tuning pipelines, you can procure
// our services by sending an email to info@swedishembedded.com.

//! The learning factory: one recipe, planned into a graph of reusable
//! stages and carried out by one durable controller.
//!
//! * [`recipe`] - the recipe file and the checks between its sections.
//! * [`connections`], [`environment`], [`collection`], [`eval_plan`] - the
//!   files a recipe refers to: how models are reached, where agents run,
//!   which tasks, and how candidates are judged.
//! * [`authoring`] - tasks written without a recipe, their revisions and
//!   the collection snapshots each change makes, kept in the project's
//!   append-only [`project_records`]; [`task_validation`] checks a task
//!   from its files, from attempts of doing nothing and of its reference
//!   solution, and from attacks on its verifier; [`task_run`] is the recipe
//!   of a run of chosen tasks; [`task_proposals`] are tasks imported or
//!   generated, inspected and admitted to a collection or rejected;
//!   [`task_vary`] is the recipe of variants of one task, and
//!   [`task_import`] the recipe of tasks made from a repository, documents
//!   or recorded sessions ([`session_sections`]).
//! * [`machine_config`] - the one file of this machine's settings:
//!   connections and operator grants, edited by `splinter config`.
//! * [`resolve`] - a recipe with every file it names read, checked and
//!   pinned in a lock.
//! * [`graph`] - a `splinter.recipe/v2` recipe compiled into a typed graph
//!   of operations, with the bounds it puts on a stage run once per item
//!   ([`graph::fan_out`]).
//! * [`builtins`] - every operation a v2 recipe may use, registered.
//! * [`ops`] - the operations the controller runs itself: their names,
//!   contracts and typed parameters.
//! * [`online`] - online policy-gradient runs: groups of rollouts streamed
//!   to a learner as they complete, under staleness and token bounds.
//! * [`plan`] - the graph of stages.
//! * [`run`] - the controller over one run directory, and every stage.
//! * [`backend`] and [`training`] - the seams to the execution worker and
//!   the training engine.
//! * [`capability`] - what a model should learn, stated in a project, and
//!   where it stands by the project's evaluations.
//! * [`champion`] - the model a finished run leaves in use, as a later
//!   recipe's `champion:RUN`.
//! * [`hint`] - hinted passes: tasks worked with their reference solution
//!   shown, learned without it.
//! * [`tree`] - the digest of a directory tree.
//! * [`view`] - reading a committed stage's view: its trials, tasks, dataset.
//! * [`dataset_spec`] - datasets defined once and built across runs into
//!   immutable, checked snapshots.
//! * [`live`] - the attempts of a run that serve their session live, found
//!   again from what their worker recorded.

#![warn(missing_docs)]

pub mod agent_config;
pub mod agent_op;
mod anchor_sizing;
pub mod authoring;
pub mod backend;
pub mod batch_progress;
pub mod binding_form;
pub mod bindings;
pub mod budget;
pub mod builtins;
pub mod capability;
pub mod capability_status;
pub mod champion;
pub mod collection;
pub mod collection_ops;
pub mod connections;
pub mod corrections_op;
pub mod counterfactual_ops;
pub mod curate;
pub mod curation;
pub mod curation_ops;
pub mod curriculum_op;
pub mod dataset_spec;
pub mod derive;
mod describe;
pub mod env_ops;
pub mod environment;
pub mod eval_plan;
pub mod execute;
pub mod export_op;
pub mod external_input;
pub mod external_op;
pub mod failures_op;
pub mod floor_op;
pub mod grants;
pub mod graph;
pub mod harness_op;
pub mod hint;
mod holdout;
pub mod judge_ops;
pub mod knobs;
pub mod knowledge_ops;
pub mod lineage;
pub mod live;
pub mod machine_config;
pub mod model_job;
pub mod observe;
pub mod online;
pub mod ops;
pub mod plan;
pub mod practice_forward;
pub mod practice_ops;
pub mod project_records;
pub mod promoted;
pub mod query;
pub mod recipe;
pub mod refine;
pub mod registry;
pub mod resolve;
pub mod review;
pub mod rlvr_op;
pub mod run;
pub mod sampling;
pub mod select_op;
pub mod session_files;
pub mod session_sections;
pub mod source_ops;
pub mod stdlib;
pub mod study;
pub mod task_import;
pub mod task_manifest;
pub mod task_ops;
pub mod task_proposals;
pub mod task_run;
pub mod task_validation;
pub mod task_vary;
pub mod templates;
pub mod train_form;
pub mod training;
pub mod trajectories;
pub mod transform_proposal;
pub mod tree;
pub mod view;
pub mod vision_ops;
