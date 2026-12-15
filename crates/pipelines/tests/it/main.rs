// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
//! The crate's integration tests, linked as one binary rather than one per
//! file: each links the whole dependency tree, so a binary per file
//! multiplied build time and disk for nothing. A test here must not change
//! process-wide state (the current directory, environment variables): the
//! others run beside it.

#[path = "../common/mod.rs"]
mod common;
mod decision_fixtures;
mod erasure;
mod factory_index;
mod factory_release;
mod load_dataset_hub;

mod agent_audit;
mod ask_retrieving;
mod batched_probing;
mod bench_exact_contexts;
mod bench_harness;
mod bench_ingest;
mod bench_pairs;
mod bench_policy_gradient;
mod bench_request_records;
mod capability_curriculum;
mod clusters;
mod commercial_lineage;
mod compare_sets;
mod context_window;
mod coverage;
mod curriculum;
mod dataset_curation;
mod dataset_split;
mod dataset_strata;
mod dataset_views;
mod doctor;
mod exam;
mod exam_set;
mod experience_path;
mod generation_trace;
mod graded_items;
mod guided_tasks;
mod harbor_interop;
mod host_review;
mod hub_bundle;
mod hub_model;
mod improve;
mod judging;
mod lineage;
mod live_model;
mod model_refs;
mod monitoring;
mod observed_intake;
mod online_episodes;
mod online_factory;
mod online_weights;
mod pipeline_seeds;
mod powered;
mod practice_episodes;
mod rehearsal;
mod release_faults;
mod release_full;
mod release_matrix;
mod release_predictive;
mod release_tools;
mod rerank;
mod reserve;
mod router;
mod runtime;
mod sample_anchor;
mod sealed_everywhere;
mod set_import;
mod solve_concurrency;
mod state_layout;
mod subjects;
mod suite_eval;
mod system_prompt;
mod task_pick;
mod timeline_behaviour;
mod timeline_calibration;
mod timeline_certification;
mod timeline_dataset_is_trainable;
mod timeline_properties;
mod timeline_release;
mod timeline_scoring;
mod timeline_serving;
mod timeline_train;
mod timeline_units;
mod train_regimes;
mod train_seed;
mod variants;
mod voice;
