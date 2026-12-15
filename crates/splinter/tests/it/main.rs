// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
//! The crate's integration tests, linked as one binary rather than one per
//! file: each links the whole dependency tree, so a binary per file
//! multiplied build time and disk for nothing. A test here must not change
//! process-wide state (the current directory, environment variables): the
//! others run beside it.

mod absorb_json;
mod archived_revision;
mod authoring_cli;
mod counterfactuals_cli;
mod curation_cli;
mod curation_models_cli;
mod dataset_spec_cli;
mod derive_cli;
mod documents_cli;
mod documents_thinking;
mod factory_cli;
mod first_run;
mod harbor_episodes_cli;
mod import_cli;
mod jobs_cli;
mod jobs_distributed_cli;
mod jobs_slurm_cli;
mod json_output;
mod project_cli;
mod project_recovery;
mod pty;
mod report_text;
mod started_brain;
mod trajectories_cli;
mod tui_authoring;
mod tui_counterfactual_batch;
mod tui_counterfactuals;
mod tui_curation;
mod tui_faults;
mod tui_journey;
mod tui_refinement;
mod workbench_control;
