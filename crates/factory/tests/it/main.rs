// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
//! The factory's integration tests, linked as one binary.

#![allow(clippy::expect_used, clippy::unwrap_used)]

mod agent_op;
mod bindings;
mod brain_trainer;
mod calibration;
mod catalogue;
mod champion_release;
mod closed_book;
mod concurrent_passes;
mod corpus;
mod curriculum;
mod dataset_extend;
mod dataset_import;
mod document_learning;
mod document_workflows;
mod eval_given;
mod exports;
mod external;
mod factory_run;
mod fakes;
mod foreach;
mod fuzz;
mod generations;
mod golden;
mod golden_statistics;
mod graph;
mod graph_conditions;
mod harness_op;
mod harness_pass;
mod harness_search;
mod hinted;
mod import;
mod interrupted_runs;
mod interventions;
mod knowledge;
mod lineage;
mod machine_config;
mod machine_mounts;
mod native;
mod observe;
mod online;
mod operator_security;
mod outcome_first;
mod practice;
mod projections;
mod promotion;
mod qualify;
mod recompute;
mod registry;
mod repo;
mod resolve;
mod reuse;
mod revisions;
mod sampling;
mod sft_arms;
mod stage_concurrency;
mod study;
mod task_manifests;
mod teacher_judge;
mod template_runs;
mod templates;
mod text_dataset;
