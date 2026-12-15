// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements interfaces specified by what a person does
// and sees, for its clients. If your team needs expertise in testing
// interactive tools, you can procure our services by sending an email to
// info@swedishembedded.com.

//! The workbench's specification, driven through the reducer: keys, mouse
//! and data in, state and effects out, no terminal. The readers are
//! specified on the demo project, real runs of real recipes.

#![allow(clippy::unwrap_used, clippy::expect_used)]

mod acceptance;
mod attempts;
mod campaign;
mod candidates;
mod capabilities;
mod capability_evaluation;
mod compare;
mod configuration;
mod control;
mod conversation;
mod corrections;
mod counterfactual_batches;
mod counterfactuals;
mod cross_host;
mod curation;
mod curation_control;
mod curation_draft;
mod datasets;
mod editor;
mod filter;
mod fixture;
mod mouse;
mod navigation;
mod next;
mod project;
mod proposals;
mod readers;
mod refinement;
mod releases;
mod remote;
mod remote_attempts;
mod remote_faults;
mod reviews;
mod saved_views;
mod selection;
mod sentences;
mod snapshots;
mod task_form;
mod task_runs;
mod tasks;
mod training;
mod trajectories;
